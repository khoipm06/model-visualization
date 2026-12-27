import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { getOverviewCamera } from '../model/steps.ts'
import type { ArchMode, CameraPose, PassMode, StepId, StepSpec } from '../model/types.ts'
import { DraftingLabelProjector } from './labels.ts'
import { buildTransformerModel } from './modelBuilder.ts'
import type { BuiltTransformerModel, ModelNodeBinding } from './modelBuilder.ts'
import { ACCENT_SWATCHES, disposeObject3D, PAPER_PALETTE } from './palette.ts'

export interface SceneCallbacks {
  readonly onSelectStep: (stepId: StepId) => void
}

export function fitCamera(
  camera: THREE.PerspectiveCamera, model: THREE.Group, mode: ArchMode, step: StepSpec | null,
  width: number, height: number, bottom: number, top = 0,
): CameraPose {
  const pose = step?.camera ?? getOverviewCamera(mode)
  const bounds = new THREE.Box3().setFromObject(model).expandByScalar(0.25)
  const target = bounds.getCenter(new THREE.Vector3())
  const back = new THREE.Vector3(...pose.pos).sub(new THREE.Vector3(...pose.lookAt)).normalize()
  if (step) {
    target.x = pose.lookAt[0]
    // Keep adjacent ports and the overhead return path in the local view.
    bounds.min.x = Math.max(bounds.min.x, target.x - 6.5)
    bounds.max.x = Math.min(bounds.max.x, target.x + 6.5)
    if (mode === 'compare') back.setY(0.6).normalize()
  }
  const right = new THREE.Vector3().crossVectors(camera.up, back).normalize()
  const up = new THREE.Vector3().crossVectors(back, right)
  const slope = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * 0.93
  const horizontal = slope * width / height
  const vertical = slope * (height - bottom - top) / height
  camera.setViewOffset(width, height, 0, (bottom - top) / 2, width, height)
  let distance = 0
  for (const x of [bounds.min.x, bounds.max.x]) for (const y of [bounds.min.y, bounds.max.y]) {
    for (const z of [bounds.min.z, bounds.max.z]) {
      const delta = new THREE.Vector3(x, y, z).sub(target)
      const extent = Math.max(Math.abs(delta.dot(right)) / horizontal, Math.abs(delta.dot(up)) / vertical)
      distance = Math.max(distance, delta.dot(back) + extent)
    }
  }
  camera.far = Math.max(220, distance + 80)
  camera.updateProjectionMatrix()
  return { pos: back.multiplyScalar(distance).add(target).toArray(), lookAt: target.toArray() }
}

export class TransformerSceneRenderer {
  private readonly container: HTMLElement
  private readonly renderer: THREE.WebGLRenderer
  private readonly scene: THREE.Scene
  private readonly camera: THREE.PerspectiveCamera
  private readonly controls: OrbitControls
  private readonly labels: DraftingLabelProjector
  private readonly callbacks: SceneCallbacks

  private modelRoot: THREE.Group | null = null
  private bindings: readonly ModelNodeBinding[] = []
  private stepCurves: ReadonlyMap<StepId, readonly THREE.CurvePath<THREE.Vector3>[]> = new Map()
  private selectionFrames: THREE.LineSegments[] = []
  private hoverFrame: THREE.LineSegments | null = null
  private hoveredStepId: StepId | null = null
  private readonly pulses: THREE.Mesh[] = []

  private activeStepId: StepId = 'causal_attn'
  private framing: StepSpec | null = null
  private manualCamera = false
  private bottom = 0
  private top = 0
  private mode: ArchMode = 'dense'
  private playing = false
  private pulseProgress = 0
  private reducedMotion = false
  private disposed = false

  private readonly raycaster = new THREE.Raycaster()
  private readonly pointer = new THREE.Vector2()
  private pointerDownPos: { x: number; y: number } | null = null
  private pendingHoverEv: PointerEvent | null = null
  private hoverRafPending = false
  private isDragging = false

  private glidePos: THREE.Vector3 | null = null
  private glideLook: THREE.Vector3 | null = null
  private rafId = 0
  private readonly resizeObserver: ResizeObserver

  constructor(container: HTMLElement, callbacks: SceneCallbacks) {
    this.container = container
    this.callbacks = callbacks
    this.reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches

    this.scene = new THREE.Scene()
    this.scene.background = new THREE.Color(PAPER_PALETTE.bgColor)

    const width = Math.max(300, container.clientWidth || 800)
    const height = Math.max(220, container.clientHeight || 560)
    this.camera = new THREE.PerspectiveCamera(34, width / height, 0.2, 220)
    const initPose = getOverviewCamera('dense')
    this.camera.position.set(...initPose.pos)

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' })
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    this.renderer.setSize(width, height, false)
    this.renderer.domElement.className = 'scene-canvas'
    this.renderer.domElement.setAttribute('aria-label', 'Interactive 3D Transformer architectural model')
    container.appendChild(this.renderer.domElement)

    this.labels = new DraftingLabelProjector(container, (stepId) => this.callbacks.onSelectStep(stepId))

    const hemi = new THREE.HemisphereLight(0xfffdf8, 0xd8d0c0, 1.2)
    const key = new THREE.DirectionalLight(0xfffaf0, 0.9)
    key.position.set(14, 26, 22)
    const fill = new THREE.DirectionalLight(0xeef4fa, 0.45)
    fill.position.set(-18, 14, -14)
    this.scene.add(hemi, key, fill)

    const grid = new THREE.GridHelper(64, 32, PAPER_PALETTE.gridMajor, PAPER_PALETTE.gridMinor)
    grid.position.set(2.5, 0, 0)
    this.scene.add(grid)

    this.controls = new OrbitControls(this.camera, this.renderer.domElement)
    this.controls.enableDamping = !this.reducedMotion
    this.controls.dampingFactor = 0.08
    this.controls.screenSpacePanning = true
    this.controls.minDistance = 5.5
    this.controls.maxPolarAngle = Math.PI * 0.49
    this.controls.target.set(...initPose.lookAt)
    this.controls.update()
    this.controls.addEventListener('start', () => {
      this.manualCamera = true
      this.glidePos = null
      this.glideLook = null
    })

    this.renderer.domElement.addEventListener('pointerdown', this.onPointerDown)
    this.renderer.domElement.addEventListener('pointermove', this.onPointerMove)
    this.renderer.domElement.addEventListener('pointerup', this.onPointerUp)
    this.renderer.domElement.addEventListener('pointerleave', this.onPointerLeave)
    this.resizeObserver = new ResizeObserver(() => this.handleResize())
    this.resizeObserver.observe(container)
    container.parentElement?.querySelectorAll('.stage-bottom-stack, .stage-stamp').forEach(el => this.resizeObserver.observe(el))
    this.animate()
  }

  private onPointerDown = (ev: PointerEvent) => {
    if (ev.button === 0) {
      this.pointerDownPos = { x: ev.clientX, y: ev.clientY }
      this.isDragging = false
    }
  }

  private onPointerMove = (ev: PointerEvent) => {
    if (this.pointerDownPos && Math.hypot(ev.clientX - this.pointerDownPos.x, ev.clientY - this.pointerDownPos.y) > 5) {
      this.isDragging = true
      this.clearHover()
      return
    }
    if (this.isDragging) return
    this.pendingHoverEv = ev
    if (!this.hoverRafPending) {
      this.hoverRafPending = true
      requestAnimationFrame(() => {
        this.hoverRafPending = false
        const latest = this.pendingHoverEv
        this.pendingHoverEv = null
        if (latest && !this.disposed && !this.isDragging) this.pickHover(latest)
      })
    }
  }

  private onPointerLeave = () => {
    this.pendingHoverEv = null
    this.clearHover()
  }

  private clearHover(): void {
    this.hoveredStepId = null
    this.renderer.domElement.style.cursor = 'grab'
    if (this.hoverFrame) {
      this.scene.remove(this.hoverFrame)
      disposeObject3D(this.hoverFrame)
      this.hoverFrame = null
    }
  }

  private pickStep(ev: PointerEvent): StepId | null {
    const rect = this.renderer.domElement.getBoundingClientRect()
    if (rect.width <= 0 || rect.height <= 0) return null
    this.pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1
    this.pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1
    this.raycaster.setFromCamera(this.pointer, this.camera)
    const hits = this.raycaster.intersectObjects(this.bindings.map((b) => b.mesh), false)
    return (hits[0]?.object.userData as { stepId?: StepId } | undefined)?.stepId ?? null
  }

  private pickHover(ev: PointerEvent): void {
    const hitStep = this.pickStep(ev)
    if (hitStep === this.hoveredStepId) return
    this.clearHover()
    if (!hitStep) return
    this.hoveredStepId = hitStep
    this.renderer.domElement.style.cursor = 'pointer'
    const bounds = new THREE.Box3()
    for (const b of this.bindings) {
      if (b.stepId === hitStep) bounds.expandByObject(b.mesh)
    }
    this.hoverFrame = this.addFrame(bounds, PAPER_PALETTE.edgeInk, 0.6, 0.22)
  }

  private addFrame(bounds: THREE.Box3, color: number, opacity: number, padding: number): THREE.LineSegments {
    const size = bounds.getSize(new THREE.Vector3()).addScalar(padding)
    const frame = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(size.x, size.y, size.z)),
      new THREE.LineBasicMaterial({ color, transparent: true, opacity }),
    )
    bounds.getCenter(frame.position)
    this.scene.add(frame)
    return frame
  }

  private onPointerUp = (ev: PointerEvent) => {
    if (ev.button !== 0) return
    const down = this.pointerDownPos
    this.pointerDownPos = null
    const dragged = this.isDragging || (down !== null && Math.hypot(ev.clientX - down.x, ev.clientY - down.y) > 5)
    this.isDragging = false
    if (dragged) return
    const hit = this.pickStep(ev)
    if (hit) this.callbacks.onSelectStep(hit)
  }

  public rebuildModel(mode: ArchMode, pass: PassMode, activeStep: StepSpec, glideToActive: boolean): void {
    if (this.disposed) return
    if (this.modelRoot) {
      this.scene.remove(this.modelRoot)
      disposeObject3D(this.modelRoot)
      this.modelRoot = null
    }
    const built: BuiltTransformerModel = buildTransformerModel(mode, pass)
    this.mode = mode
    this.modelRoot = built.group
    this.bindings = built.bindings
    this.stepCurves = built.stepCurves
    const maxPaths = Math.max(...Array.from(this.stepCurves.values(), paths => paths.length))
    while (this.pulses.length < maxPaths) {
      const m = new THREE.Mesh(
        new THREE.SphereGeometry(0.135, 12, 12),
        new THREE.MeshBasicMaterial({ color: ACCENT_SWATCHES.blue.color }),
      )
      m.visible = false
      this.pulses.push(m)
      this.scene.add(m)
    }

    this.scene.add(this.modelRoot)
    this.labels.setAnchors(built.labels)
    this.highlightStep(activeStep, glideToActive)
  }

  public highlightStep(step: StepSpec, glideCamera: boolean): void {
    this.activeStepId = step.id
    if (glideCamera) this.framing = step
    this.clearHover()
    for (const f of this.selectionFrames) {
      this.scene.remove(f)
      disposeObject3D(f)
    }
    this.selectionFrames = []

    const inputSet = new Set<StepId>(step.inputSteps)
    const boundsByTrack = new Map<'dense' | 'moe', THREE.Box3>()

    for (const b of this.bindings) {
      const mat = b.mesh.material as THREE.MeshStandardMaterial
      const edgeMat = b.edges.material as THREE.LineBasicMaterial
      const isActive = b.stepId === step.id
      const isInput = inputSet.has(b.stepId)

      if (isActive) {
        mat.opacity = 1
        edgeMat.color.setHex(PAPER_PALETTE.activeInk)
        edgeMat.opacity = 0.92
        b.mesh.scale.setScalar(1.04)
        const box = boundsByTrack.get(b.track) ?? new THREE.Box3()
        box.expandByObject(b.mesh)
        boundsByTrack.set(b.track, box)
      } else {
        mat.opacity = !this.framing ? b.baseOpacity : isInput ? Math.max(0.84, b.baseOpacity) : Math.min(b.baseOpacity, 0.48)
        edgeMat.color.setHex(PAPER_PALETTE.edgeInk)
        edgeMat.opacity = !this.framing ? 0.62 : isInput ? 0.72 : 0.36
        b.mesh.scale.setScalar(1)
      }
    }

    const pulseColor = ACCENT_SWATCHES[step.accent].color
    for (const box of boundsByTrack.values()) {
      this.selectionFrames.push(this.addFrame(box, pulseColor, 0.9, 0.32))
    }
    for (const p of this.pulses) {
      (p.material as THREE.MeshBasicMaterial).color.setHex(pulseColor)
    }

    if (glideCamera) this.reframe()
  }

  public resetView(mode: ArchMode, activeStep?: StepSpec): void {
    this.framing = null
    this.mode = mode
    if (activeStep) this.highlightStep(activeStep, false)
    this.reframe()
  }

  private reframe(): void {
    const { clientWidth: width, clientHeight: height } = this.container
    this.manualCamera = false
    if (!this.modelRoot || !width || !height) return
    const pose = fitCamera(this.camera, this.modelRoot, this.mode, this.framing, width, height, this.bottom, this.top)
    this.controls.maxDistance = this.camera.far - 60
    const nextPos = new THREE.Vector3(...pose.pos)
    const nextLook = new THREE.Vector3(...pose.lookAt)
    if (this.reducedMotion) {
      this.camera.position.copy(nextPos)
      this.controls.target.copy(nextLook)
      this.controls.update()
      this.glidePos = null
      this.glideLook = null
    } else {
      this.glidePos = nextPos
      this.glideLook = nextLook
    }
  }

  public setPlayback(playing: boolean, progress: number): void {
    this.playing = playing
    this.pulseProgress = Math.max(0, Math.min(1, progress))
  }

  public handleResize(): void {
    if (this.disposed) return
    const width = this.container.clientWidth
    const height = this.container.clientHeight
    if (width < 20 || height < 20) return
    const aspect = width / height
    const inset = (selector: string) => (this.container.parentElement?.querySelector<HTMLElement>(selector)?.offsetHeight ?? 0) + 18
    this.bottom = Math.min(height * 0.6, inset('.stage-bottom-stack'))
    this.top = Math.min(height * 0.2, inset('.stage-stamp'))
    this.camera.fov = aspect < 0.9 ? 46 : aspect < 1.2 ? 40 : 34
    if (this.manualCamera) this.camera.setViewOffset(width, height, 0, (this.bottom - this.top) / 2, width, height)
    else this.reframe()
    this.renderer.setSize(width, height, false)
  }

  private animate = () => {
    if (this.disposed) return
    this.rafId = requestAnimationFrame(this.animate)

    if (this.glidePos && this.glideLook) {
      this.camera.position.lerp(this.glidePos, 0.11)
      this.controls.target.lerp(this.glideLook, 0.11)
      if (this.camera.position.distanceTo(this.glidePos) < 0.06 && this.controls.target.distanceTo(this.glideLook) < 0.06) {
        this.camera.position.copy(this.glidePos)
        this.controls.target.copy(this.glideLook)
        this.glidePos = null
        this.glideLook = null
      }
    }

    const curves = this.stepCurves.get(this.activeStepId) ?? []
    const showPulse = this.playing && !this.reducedMotion && curves.length > 0
    for (let i = 0; i < this.pulses.length; i++) {
      const m = this.pulses[i]!
      const curve = curves[i]
      m.visible = Boolean(showPulse && curve)
      if (m.visible && curve) m.position.copy(curve.getPointAt(this.pulseProgress))
    }

    this.controls.update()
    this.renderer.render(this.scene, this.camera)
    this.labels.project(this.camera, this.container.clientWidth, this.container.clientHeight, this.activeStepId, this.bottom, this.top)
  }

  public dispose(): void {
    this.disposed = true
    cancelAnimationFrame(this.rafId)
    this.resizeObserver.disconnect()
    this.clearHover()
    this.renderer.domElement.removeEventListener('pointerdown', this.onPointerDown)
    this.renderer.domElement.removeEventListener('pointermove', this.onPointerMove)
    this.renderer.domElement.removeEventListener('pointerup', this.onPointerUp)
    this.renderer.domElement.removeEventListener('pointerleave', this.onPointerLeave)
    this.controls.dispose()
    if (this.modelRoot) disposeObject3D(this.modelRoot)
    disposeObject3D(this.scene)
    this.renderer.dispose()
    this.renderer.domElement.remove()
    this.labels.dispose()
  }
}
