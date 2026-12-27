import * as THREE from 'three'
import { matchingFlows, type Flow } from './flow.ts'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import type { CameraSnapshot, TraceEvent } from '../core/types.ts'
import { buildSceneGraph } from './graphBuilder.ts'
import type { BuildSceneGraphArgs, BuiltGraph, SceneNodeBinding } from './graphBuilder.ts'
import { ScreenLabelProjector } from './labelProjector.ts'
import { CAMERA_PRESETS, disposeObject3D, getSceneThemePalette, SEMANTIC_PALETTE } from './palette.ts'
import type { CameraPresetId, ThemeMode } from './palette.ts'

export type { CameraPresetId } from './palette.ts'

export interface SceneCallbacks {
  readonly onSelectNode: (eventId: string | null, op: string, layer: number | null, track: 'primary' | 'secondary') => void
  readonly onManualCamera: () => void
}

export class InferenceSceneRenderer {
  private readonly container: HTMLElement
  private readonly projector: ScreenLabelProjector
  private readonly renderer: THREE.WebGLRenderer
  private readonly scene: THREE.Scene
  private readonly orthoCamera: THREE.OrthographicCamera
  private readonly perspCamera: THREE.PerspectiveCamera
  private activeCamera: THREE.OrthographicCamera | THREE.PerspectiveCamera
  private projection: 'orthographic' | 'perspective' = 'orthographic'
  private theme: ThemeMode = 'dark'
  private controls: OrbitControls
  private readonly callbacks: SceneCallbacks

  private gridHelper: THREE.GridHelper
  private graphRoot: THREE.Group | null = null
  private haloMesh: THREE.LineSegments | null = null
  private bindings: readonly SceneNodeBinding[] = []
  private flows: Pick<BuiltGraph, 'computeFlows' | 'transferFlows'> = { computeFlows: [], transferFlows: [] }
  private activeComputeCurves: readonly Flow[] = []
  private activeTransferCurves: readonly Flow[] = []
  private readonly computePulses: THREE.Mesh[] = []
  private readonly transferPulses: THREE.Mesh[] = []
  private activeLayer: number | null = 0

  private readonly raycaster = new THREE.Raycaster()
  private readonly pointer = new THREE.Vector2()
  private pointerDownPos: { x: number; y: number } | null = null
  private rafId = 0
  private playing = false
  private reverse = false
  private execProgress = 0
  private reducedMotion = false
  private disposed = false
  private resizeObserver: ResizeObserver
  private targetPos: THREE.Vector3 | null = null
  private targetLookAt: THREE.Vector3 | null = null

  constructor(container: HTMLElement, callbacks: SceneCallbacks, initialTheme: ThemeMode = 'dark') {
    this.container = container
    this.callbacks = callbacks
    this.theme = initialTheme
    this.reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches

    const pal = getSceneThemePalette(initialTheme)
    this.scene = new THREE.Scene()
    this.scene.background = new THREE.Color(pal.bg)

    const width = Math.max(320, container.clientWidth || 800)
    const height = Math.max(240, container.clientHeight || 480)
    const aspect = width / height
    const frustum = 13.5

    this.orthoCamera = new THREE.OrthographicCamera(-frustum * aspect, frustum * aspect, frustum, -frustum, -120, 220)
    this.orthoCamera.position.set(1.5, 16.5, 26)
    this.orthoCamera.zoom = 0.94
    this.orthoCamera.updateProjectionMatrix()

    this.perspCamera = new THREE.PerspectiveCamera(40, aspect, 0.1, 300)
    this.perspCamera.position.set(1.5, 16.5, 28)
    this.activeCamera = this.orthoCamera

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' })
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    this.renderer.setSize(width, height, false)
    this.renderer.domElement.className = 'scene-canvas'
    this.renderer.domElement.setAttribute('aria-label', 'Interactive 3D transformer computational graph')
    container.appendChild(this.renderer.domElement)
    this.projector = new ScreenLabelProjector(container)

    const hemi = new THREE.HemisphereLight(0xffffff, 0x334155, 1.25)
    const dir = new THREE.DirectionalLight(0xffffff, 0.95)
    dir.position.set(16, 28, 20)
    const fill = new THREE.DirectionalLight(0x93c5fd, 0.4)
    fill.position.set(-18, 12, -16)
    this.scene.add(hemi, dir, fill)

    this.gridHelper = new THREE.GridHelper(76, 38, pal.gridMain, pal.gridSub)
    this.gridHelper.position.set(2, -0.15, 0)
    this.scene.add(this.gridHelper)

    // Execution-driven pulse markers (hidden when paused or reduced-motion: zero idle motion)
    const addPulse = (color: number, radius: number, target: THREE.Mesh[]) => {
      const m = new THREE.Mesh(new THREE.SphereGeometry(radius, 14, 14), new THREE.MeshBasicMaterial({ color }))
      m.visible = false
      target.push(m)
      this.scene.add(m)
    }
    for (let i = 0; i < 3; i++) addPulse(0x38bdf8, 0.24, this.computePulses)
    for (let i = 0; i < 2; i++) addPulse(SEMANTIC_PALETTE.transfer.color, 0.28, this.transferPulses)

    this.controls = this.createControls(this.activeCamera)
    this.controls.target.set(1.5, 1.3, 0)
    this.controls.update()

    this.renderer.domElement.addEventListener('pointerdown', this.onPointerDown)
    this.renderer.domElement.addEventListener('pointerup', this.onPointerUp)
    this.resizeObserver = new ResizeObserver(() => this.handleResize())
    this.resizeObserver.observe(container)
    this.animate()
  }

  public setTheme(theme: ThemeMode): void {
    if (theme === this.theme) return
    this.theme = theme
    const pal = getSceneThemePalette(theme)
    this.scene.background = new THREE.Color(pal.bg)
    this.scene.remove(this.gridHelper)
    this.gridHelper.geometry.dispose()
    const gm = this.gridHelper.material
    if (Array.isArray(gm)) gm.forEach((m) => m.dispose()); else gm.dispose()
    this.gridHelper = new THREE.GridHelper(76, 38, pal.gridMain, pal.gridSub)
    this.gridHelper.position.set(2, -0.15, 0)
    this.scene.add(this.gridHelper)
  }

  private createControls(camera: THREE.Camera): OrbitControls {
    const c = new OrbitControls(camera, this.renderer.domElement)
    c.enableDamping = !this.reducedMotion; c.dampingFactor = 0.09; c.screenSpacePanning = true
    c.minZoom = 0.4; c.maxZoom = 4.5; c.maxDistance = 90
    c.addEventListener('start', () => { this.targetPos = null; this.targetLookAt = null; this.callbacks.onManualCamera() })
    return c
  }

  private onPointerDown = (ev: PointerEvent) => {
    if (ev.button === 0) this.pointerDownPos = { x: ev.clientX, y: ev.clientY }
  }

  private onPointerUp = (ev: PointerEvent) => {
    if (ev.button !== 0) return
    const down = this.pointerDownPos
    this.pointerDownPos = null
    if (down && Math.hypot(ev.clientX - down.x, ev.clientY - down.y) > 5) return
    const rect = this.renderer.domElement.getBoundingClientRect()
    this.pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1
    this.pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1
    this.raycaster.setFromCamera(this.pointer, this.activeCamera)
    const hits = this.raycaster.intersectObjects(this.bindings.map((b) => b.mesh), false)
    const hit = hits[0]
    if (hit) {
      const d = hit.object.userData as { eventId?: string | null; op?: string; layer?: number | null; track?: 'primary' | 'secondary' }
      this.callbacks.onSelectNode(d.eventId ?? null, d.op ?? '', d.layer ?? null, d.track ?? 'primary')
    }
  }

  public updateGraph(args: BuildSceneGraphArgs & { readonly followMode: boolean }): void {
    if (this.disposed) return
    this.setTheme(args.theme)
    if (this.graphRoot) {
      this.scene.remove(this.graphRoot)
      disposeObject3D(this.graphRoot)
      this.graphRoot = null
    }
    const built: BuiltGraph = buildSceneGraph(args)
    this.graphRoot = built.group
    this.bindings = built.bindings
    this.flows = built
    this.activeComputeCurves = []
    this.activeTransferCurves = []
    this.scene.add(this.graphRoot)
    this.projector.setAnchors(built.anchors)
    if (args.activeProfile && args.viewMode !== 'micro') {
      this.highlightProfileLayer(args.selectedProfileLayer ?? 0, args.followMode)
    } else {
      this.highlightEvent(args.activeEvent, args.followMode, args.compareRun ? args.selectedTrack : 'primary')
    }
  }

  private clearHalo(): void {
    if (!this.haloMesh) return
    this.scene.remove(this.haloMesh)
    this.haloMesh.geometry.dispose()
    ;(this.haloMesh.material as THREE.Material).dispose()
    this.haloMesh = null
  }

  private attachHalo(mesh: THREE.Mesh, haloColor: number): void {
    const box = new THREE.Box3().setFromObject(mesh)
    const size = box.getSize(new THREE.Vector3()).addScalar(0.28)
    const center = box.getCenter(new THREE.Vector3())
    this.haloMesh = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(size.x, size.y, size.z)), new THREE.LineBasicMaterial({ color: haloColor }))
    this.haloMesh.position.copy(center)
    this.scene.add(this.haloMesh)
  }

  public highlightProfileLayer(layerIdx: number, followMode: boolean): void {
    this.activeLayer = layerIdx
    this.clearHalo()
    const pal = getSceneThemePalette(this.theme)
    let matched: SceneNodeBinding | null = null
    for (const b of this.bindings) {
      const mat = b.mesh.material as THREE.MeshStandardMaterial
      const isMatch = b.layer === layerIdx
      mat.emissive.setHex(isMatch ? pal.halo : 0x000000)
      mat.emissiveIntensity = isMatch ? 0.65 : 0
      mat.opacity = isMatch ? 1 : 0.62
      b.mesh.scale.setScalar(isMatch ? 1.12 : 1.0)
      if (isMatch && !matched) matched = b
    }
    if (matched) {
      this.attachHalo(matched.mesh, pal.halo)
      if (followMode) this.focusOnPoint(matched.focusPoint)
    }
  }

  public setExecutionMotion(playing: boolean, progress: number, reverse: boolean): void {
    this.playing = playing
    this.execProgress = Math.max(0, Math.min(1, progress))
    this.reverse = reverse
  }

  public highlightEvent(event: TraceEvent | null, followMode: boolean, selectedTrack: 'primary' | 'secondary' = 'primary'): void {
    this.activeComputeCurves = matchingFlows(this.flows.computeFlows, event)
    this.activeTransferCurves = matchingFlows(this.flows.transferFlows, event)
    this.activeLayer = event?.layer ?? null
    this.clearHalo()

    let focusTarget: THREE.Vector3 | null = null
    let primaryMatchedMesh: THREE.Mesh | null = null
    const pal = getSceneThemePalette(this.theme)

    for (const b of this.bindings) {
      const mat = b.mesh.material as THREE.MeshStandardMaterial
      const isMatch =
        event !== null && !b.mesh.userData.idleExpert &&
        b.track === selectedTrack &&
        ((b.eventId && b.eventId === event.id) || (b.ops.includes(event.op) && b.layer === event.layer))
      const sameLayer = event !== null && event.layer !== null && b.layer === event.layer && b.track === selectedTrack
      if (isMatch) {
        mat.emissive.setHex(pal.halo)
        mat.emissiveIntensity = 0.65
        mat.opacity = 1
        if (!focusTarget) {
          focusTarget = b.focusPoint
          primaryMatchedMesh = b.mesh
        }
      } else {
        mat.emissive.setHex(0x000000)
        mat.emissiveIntensity = 0
        mat.opacity = event !== null && event.layer !== null && b.layer !== null && !sameLayer
          ? Math.min(b.baseOpacity, 0.52)
          : b.baseOpacity
      }
    }

    if (primaryMatchedMesh && event && focusTarget) {
      this.attachHalo(primaryMatchedMesh, pal.halo)
      this.projector.updateActiveCallout({
        id: 'active-callout',
        title: `ACTIVE: ${event.layer !== null ? `L${event.layer} ` : ''}${event.name}`,
        subtitle: `[${event.output.shape.join('×')}] · ${event.cost.flops.toLocaleString()} FLOPs`,
        accentHex: SEMANTIC_PALETTE[event.category].hex,
        worldPos: focusTarget.clone().add(new THREE.Vector3(0, 3.6, 0)),
        tier: 'active',
        layer: event.layer,
      })
    } else if (!event) {
      this.projector.updateActiveCallout(null)
    }

    if (followMode && focusTarget) this.focusOnPoint(focusTarget)
  }

  public focusOnPoint(point: THREE.Vector3): void {
    const offset = this.activeCamera.position.clone().sub(this.controls.target)
    if (this.reducedMotion) {
      this.controls.target.copy(point)
      this.activeCamera.position.copy(point).add(offset)
      this.controls.update()
    } else {
      this.targetLookAt = point.clone()
      this.targetPos = point.clone().add(offset)
    }
  }

  public setProjection(mode: 'orthographic' | 'perspective'): void {
    if (mode === this.projection) return
    const pos = this.activeCamera.position.clone()
    const target = this.controls.target.clone()
    this.controls.dispose()
    this.projection = mode
    this.activeCamera = mode === 'orthographic' ? this.orthoCamera : this.perspCamera
    this.activeCamera.position.copy(pos)
    this.controls = this.createControls(this.activeCamera)
    this.controls.target.copy(target)
    this.controls.update()
  }

  public applyPreset(preset: CameraPresetId): void {
    const p = CAMERA_PRESETS[preset]
    this.applyCameraSnapshot({ projection: this.projection, position: p.pos, target: p.target, zoom: p.zoom })
  }

  public getCameraSnapshot(): CameraSnapshot {
    return {
      projection: this.projection,
      position: [this.activeCamera.position.x, this.activeCamera.position.y, this.activeCamera.position.z],
      target: [this.controls.target.x, this.controls.target.y, this.controls.target.z],
      zoom: this.orthoCamera.zoom,
    }
  }

  public applyCameraSnapshot(snap: CameraSnapshot): void {
    if (snap.projection !== this.projection) this.setProjection(snap.projection)
    this.orthoCamera.zoom = snap.zoom
    this.orthoCamera.updateProjectionMatrix()
    const nextPos = new THREE.Vector3(...snap.position)
    const nextTarget = new THREE.Vector3(...snap.target)
    if (this.reducedMotion) {
      this.activeCamera.position.copy(nextPos)
      this.controls.target.copy(nextTarget)
      this.controls.update()
    } else {
      this.targetPos = nextPos
      this.targetLookAt = nextTarget
    }
  }

  public handleResize(): void {
    if (this.disposed) return
    const width = Math.max(200, this.container.clientWidth)
    const height = Math.max(180, this.container.clientHeight)
    const aspect = width / height
    const frustum = Math.max(10, 21 / aspect)
    this.orthoCamera.left = -frustum * aspect
    this.orthoCamera.right = frustum * aspect
    this.orthoCamera.top = frustum
    this.orthoCamera.bottom = -frustum
    this.orthoCamera.updateProjectionMatrix()
    this.perspCamera.aspect = aspect
    this.perspCamera.updateProjectionMatrix()
    this.renderer.setSize(width, height, false)
  }

  private animate = () => {
    if (this.disposed) return
    this.rafId = requestAnimationFrame(this.animate)

    if (this.targetPos && this.targetLookAt) {
      this.activeCamera.position.lerp(this.targetPos, 0.14)
      this.controls.target.lerp(this.targetLookAt, 0.14)
      if (this.activeCamera.position.distanceTo(this.targetPos) < 0.08) {
        this.targetPos = null
        this.targetLookAt = null
      }
    }

    const t = this.reverse ? 1 - this.execProgress : this.execProgress
    const showMotion = this.playing && !this.reducedMotion
    const syncPulses = (pulses: readonly THREE.Mesh[], curves: readonly Flow[]) => {
      for (let i = 0; i < pulses.length; i++) {
        const mesh = pulses[i]!
        const flow = curves[i]
        mesh.visible = Boolean(showMotion && flow)
        if (mesh.visible && flow) {
          flow.curve.getPointAt(t, mesh.position)
          mesh.position.z += flow.offset
        }
      }
    }
    syncPulses(this.computePulses, this.activeComputeCurves)
    syncPulses(this.transferPulses, this.activeTransferCurves)

    this.controls.update()
    this.renderer.render(this.scene, this.activeCamera)
    const zoomed = this.projection === 'orthographic' ? this.orthoCamera.zoom >= 1.55 : this.perspCamera.position.length() < 18
    this.projector.project(this.activeCamera, this.container.clientWidth, this.container.clientHeight, zoomed, this.activeLayer)
  }

  public dispose(): void {
    this.disposed = true; cancelAnimationFrame(this.rafId); this.resizeObserver.disconnect()
    this.renderer.domElement.removeEventListener('pointerdown', this.onPointerDown)
    this.renderer.domElement.removeEventListener('pointerup', this.onPointerUp)
    this.controls.dispose()
    if (this.graphRoot) disposeObject3D(this.graphRoot)
    disposeObject3D(this.scene); this.renderer.dispose(); this.renderer.domElement.remove(); this.projector.dispose()
  }
}
