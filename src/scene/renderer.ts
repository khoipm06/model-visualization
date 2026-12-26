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
  private overviewMode = true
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

    // Calm daylight studio lighting on warm ivory paper
    const hemi = new THREE.HemisphereLight(0xfffdf8, 0xd8d0c0, 1.2)
    const key = new THREE.DirectionalLight(0xfffaf0, 0.9)
    key.position.set(14, 26, 22)
    const fill = new THREE.DirectionalLight(0xeef4fa, 0.45)
    fill.position.set(-18, 14, -14)
    this.scene.add(hemi, key, fill)

    // Subtle drafting paper floor grid
    const grid = new THREE.GridHelper(64, 32, PAPER_PALETTE.gridMajor, PAPER_PALETTE.gridMinor)
    grid.position.set(2.5, 0, 0)
    this.scene.add(grid)

    this.controls = new OrbitControls(this.camera, this.renderer.domElement)
    this.controls.enableDamping = !this.reducedMotion
    this.controls.dampingFactor = 0.08
    this.controls.screenSpacePanning = true
    this.controls.minDistance = 5.5
    this.controls.maxDistance = 160
    this.controls.maxPolarAngle = Math.PI * 0.49
    this.controls.target.set(...initPose.lookAt)
    this.controls.update()
    this.controls.addEventListener('start', () => {
      this.overviewMode = false
      this.glidePos = null
      this.glideLook = null
    })

    this.renderer.domElement.addEventListener('pointerdown', this.onPointerDown)
    this.renderer.domElement.addEventListener('pointermove', this.onPointerMove)
    this.renderer.domElement.addEventListener('pointerup', this.onPointerUp)
    this.renderer.domElement.addEventListener('pointerleave', this.onPointerLeave)
    this.resizeObserver = new ResizeObserver(() => this.handleResize())
    this.resizeObserver.observe(container)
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
      this.hoverFrame.geometry.dispose()
      ;(this.hoverFrame.material as THREE.Material).dispose()
      this.hoverFrame = null
    }
  }

  private pickHover(ev: PointerEvent): void {
    const rect = this.renderer.domElement.getBoundingClientRect()
    if (rect.width <= 0 || rect.height <= 0) return
    this.pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1
    this.pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1
    this.raycaster.setFromCamera(this.pointer, this.camera)
    const hits = this.raycaster.intersectObjects(this.bindings.map((b) => b.mesh), false)
    const hitStep = (hits[0]?.object.userData as { stepId?: StepId } | undefined)?.stepId ?? null
    if (hitStep === this.hoveredStepId) return
    this.clearHover()
    if (!hitStep) return
    this.hoveredStepId = hitStep
    this.renderer.domElement.style.cursor = 'pointer'
    const bounds = new THREE.Box3()
    for (const b of this.bindings) {
      if (b.stepId === hitStep) bounds.expandByObject(b.mesh)
    }
    if (!bounds.isEmpty()) {
      const size = bounds.getSize(new THREE.Vector3()).addScalar(0.22)
      const center = bounds.getCenter(new THREE.Vector3())
      const frame = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(size.x, size.y, size.z)),
        new THREE.LineBasicMaterial({ color: PAPER_PALETTE.edgeInk, transparent: true, opacity: 0.6 }),
      )
      frame.position.copy(center)
      this.hoverFrame = frame
      this.scene.add(frame)
    }
  }

  private onPointerUp = (ev: PointerEvent) => {
    if (ev.button !== 0) return
    const down = this.pointerDownPos
    this.pointerDownPos = null
    const dragged = this.isDragging || (down !== null && Math.hypot(ev.clientX - down.x, ev.clientY - down.y) > 5)
    this.isDragging = false
    if (dragged) return
    const rect = this.renderer.domElement.getBoundingClientRect()
    if (rect.width <= 0 || rect.height <= 0) return
    this.pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1
    this.pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1
    this.raycaster.setFromCamera(this.pointer, this.camera)
    const hits = this.raycaster.intersectObjects(this.bindings.map((b) => b.mesh), false)
    const hit = hits[0]
    if (hit) {
      const stepId = (hit.object.userData as { stepId?: StepId }).stepId
      if (stepId) this.callbacks.onSelectStep(stepId)
    }
  }

  public rebuildModel(mode: ArchMode, pass: PassMode, activeStep: StepSpec, glideToActive: boolean): void {
    if (this.disposed) return
    if (this.modelRoot) {
      this.scene.remove(this.modelRoot)
      disposeObject3D(this.modelRoot)
      this.modelRoot = null
    }
    const built: BuiltTransformerModel = buildTransformerModel(mode, pass)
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
    if (glideCamera) this.overviewMode = false
    this.clearHover()
    for (const f of this.selectionFrames) {
      this.scene.remove(f)
      f.geometry.dispose()
      ;(f.material as THREE.Material).dispose()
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
      } else if (this.overviewMode) {
        mat.opacity = b.baseOpacity
        edgeMat.color.setHex(PAPER_PALETTE.edgeInk)
        edgeMat.opacity = 0.62
        b.mesh.scale.setScalar(1.0)
      } else if (isInput) {
        mat.opacity = Math.max(0.84, b.baseOpacity)
        edgeMat.color.setHex(PAPER_PALETTE.edgeInk)
        edgeMat.opacity = 0.72
        b.mesh.scale.setScalar(1.0)
      } else {
        mat.opacity = Math.min(b.baseOpacity, 0.48)
        edgeMat.color.setHex(PAPER_PALETTE.edgeInk)
        edgeMat.opacity = 0.36
        b.mesh.scale.setScalar(1.0)
      }
    }

    for (const box of boundsByTrack.values()) {
      if (box.isEmpty()) continue
      const size = box.getSize(new THREE.Vector3()).addScalar(0.32)
      const center = box.getCenter(new THREE.Vector3())
      const frame = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(size.x, size.y, size.z)),
        new THREE.LineBasicMaterial({ color: ACCENT_SWATCHES[step.accent].color, transparent: true, opacity: 0.9 }),
      )
      frame.position.copy(center)
      this.selectionFrames.push(frame)
      this.scene.add(frame)
    }

    const pulseColor = ACCENT_SWATCHES[step.accent].color
    for (const p of this.pulses) {
      (p.material as THREE.MeshBasicMaterial).color.setHex(pulseColor)
    }

    if (glideCamera) this.glideTo(step.camera)
  }

  public resetView(mode: ArchMode, activeStep?: StepSpec): void {
    this.overviewMode = true
    this.mode = mode
    if (activeStep) this.highlightStep(activeStep, false)
    this.glideTo(this.overviewPose())
  }

  public glideTo(pose: CameraPose): void {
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

  private overviewPose(): CameraPose {
    const pose = getOverviewCamera(this.mode)
    const target = new THREE.Vector3(...pose.lookAt)
    const offset = new THREE.Vector3(...pose.pos).sub(target)
    // Fit the outer pipe ports with clearance for the nearer track in perspective.
    const halfWidth = 21.4
    const depth = this.mode === 'compare' ? 7 : 3
    const fit = halfWidth / (Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2)) * this.camera.aspect) + depth
    const eye = offset.setLength(Math.max(fit, this.mode === 'compare' ? 39 : 29)).add(target)
    return { pos: [eye.x, eye.y, eye.z], lookAt: pose.lookAt }
  }

  public handleResize(): void {
    if (this.disposed) return
    const width = this.container.clientWidth
    const height = this.container.clientHeight
    if (width < 20 || height < 20) return
    const aspect = width / height
    this.camera.aspect = aspect
    // Gently widen FOV on narrow portrait viewports so architectural framing stays generous
    this.camera.fov = aspect < 0.9 ? 46 : aspect < 1.2 ? 40 : 34
    this.camera.updateProjectionMatrix()
    if (this.overviewMode) this.glideTo(this.overviewPose())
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
    this.labels.project(this.camera, this.container.clientWidth, this.container.clientHeight, this.activeStepId)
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
