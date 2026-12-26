import * as THREE from 'three'
import type { StepId } from '../model/types.ts'

export interface DraftingLabelAnchor {
  readonly id: string
  readonly stepId: StepId | null
  readonly title: string
  readonly detail: string
  readonly worldPos: THREE.Vector3
  readonly priority: 'banner' | 'stage' | 'active'
}

export class DraftingLabelProjector {
  private readonly layerEl: HTMLDivElement
  private anchors: readonly DraftingLabelAnchor[] = []
  private readonly nodes = new Map<string, HTMLButtonElement>()
  private readonly vec = new THREE.Vector3()
  private readonly onClickStep: (stepId: StepId) => void

  constructor(host: HTMLElement, onClickStep: (stepId: StepId) => void) {
    this.onClickStep = onClickStep
    this.layerEl = document.createElement('div')
    this.layerEl.className = 'scene-label-layer'
    host.appendChild(this.layerEl)
  }

  public setAnchors(anchors: readonly DraftingLabelAnchor[]): void {
    this.anchors = anchors
    this.layerEl.innerHTML = ''
    this.nodes.clear()
    for (const a of anchors) {
      const btn = document.createElement('button')
      btn.type = 'button'
      btn.className = `draft-label ${a.priority === 'banner' ? 'is-banner' : ''}`
      btn.disabled = a.stepId === null
      const strong = document.createElement('span')
      strong.className = 'draft-label-title'
      strong.textContent = a.title
      btn.appendChild(strong)
      if (a.detail) {
        const sub = document.createElement('span')
        sub.className = 'draft-label-detail'
        sub.textContent = a.detail
        btn.appendChild(sub)
      }
      if (a.stepId) {
        const id = a.stepId
        btn.addEventListener('click', (e) => {
          e.stopPropagation()
          this.onClickStep(id)
        })
      }
      this.layerEl.appendChild(btn)
      this.nodes.set(a.id, btn)
    }
  }

  public project(
    camera: THREE.Camera,
    width: number,
    height: number,
    activeStepId: StepId,
  ): void {
    if (width < 40 || height < 40) return
    const placed: { x1: number; y1: number; x2: number; y2: number }[] = []

    // Sort active & banner labels first so they always win screen space without overlap
    const ordered = [...this.anchors].sort((a, b) => {
      const score = (x: DraftingLabelAnchor) =>
        x.stepId === activeStepId ? 3 : x.priority === 'banner' ? 2 : 1
      return score(b) - score(a)
    })

    for (const a of ordered) {
      const el = this.nodes.get(a.id)
      if (!el) continue
      const isActive = a.stepId === activeStepId
      el.classList.toggle('is-active', isActive)

      this.vec.copy(a.worldPos).project(camera)
      if (this.vec.z < -1 || this.vec.z > 1) {
        el.style.display = 'none'
        continue
      }
      const rawX = (this.vec.x * 0.5 + 0.5) * width
      const rawY = (-this.vec.y * 0.5 + 0.5) * height
      if (rawX < 16 || rawX > width - 16 || rawY < 32 || rawY > height - 64) {
        el.style.display = 'none'
        continue
      }

      el.style.display = 'flex'
      const bw = Math.max(76, el.offsetWidth || 104)
      const bh = Math.max(24, el.offsetHeight || 30)
      const halfW = bw / 2 + 6
      const x = Math.max(halfW, Math.min(width - halfW, rawX))
      const y = Math.max(bh + 14, Math.min(height - 64, rawY))
      const box = { x1: x - bw / 2 - 4, y1: y - bh - 4, x2: x + bw / 2 + 4, y2: y + 4 }

      const overlaps = !isActive && placed.some(
        (p) => !(box.x2 < p.x1 || box.x1 > p.x2 || box.y2 < p.y1 || box.y1 > p.y2),
      )
      if (overlaps) {
        el.style.display = 'none'
        continue
      }
      placed.push(box)
      el.style.left = `${x.toFixed(1)}px`
      el.style.top = `${y.toFixed(1)}px`
    }
  }

  public dispose(): void {
    this.layerEl.remove()
  }
}
