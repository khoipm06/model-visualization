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

function definition(anchor: DraftingLabelAnchor): string | undefined {
  switch (anchor.stepId) {
    case 'qkv_rope': return 'RoPE encodes position by rotating queries and keys.'
    case 'gqa_kv': return 'Grouped-query attention shares cached keys and values across query heads.'
    case 'ffn_block': return anchor.id.startsWith('moe-')
      ? 'A mixture of experts routes each token to two networks plus a shared one.'
      : 'SwiGLU uses a Swish gate to control which features pass through.'
    case 'causal_attn': return 'Each token can read itself and earlier tokens only.'
  }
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
      btn.style.width = 'max-content'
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
      const meaning = definition(a)
      if (meaning) {
        const tip = document.createElement('span')
        tip.className = 'label-definition'
        tip.id = 'definition-' + a.id
        tip.textContent = meaning
        btn.setAttribute('aria-describedby', tip.id)
        this.layerEl.appendChild(tip)
      }
      this.nodes.set(a.id, btn)
    }
  }

  public project(
    camera: THREE.Camera,
    width: number,
    height: number,
    activeStepId: StepId,
    bottom: number,
    top: number,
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
      this.nodes.get(a.id)?.classList.toggle('is-active', a.stepId === activeStepId)
    }
    // Measure all labels before writing positions to avoid repeated layout during orbit.
    const labels = ordered.map(a => {
      const el = this.nodes.get(a.id)!
      return { a, el, bw: el.offsetWidth, bh: el.offsetHeight }
    })
    const visible = new Set<HTMLButtonElement>()
    for (const { a, el, bw, bh } of labels) {
      const isActive = a.stepId === activeStepId
      this.vec.copy(a.worldPos).project(camera)
      if (Math.abs(this.vec.z) > 1 || Math.abs(this.vec.x) > 1 || Math.abs(this.vec.y) > 1) continue
      const rawX = (this.vec.x * 0.5 + 0.5) * width
      const rawY = (-this.vec.y * 0.5 + 0.5) * height
      if (bw + 12 > width || bh > height - bottom - top) continue
      const x = THREE.MathUtils.clamp(rawX, bw / 2 + 6, width - bw / 2 - 6)
      const y = THREE.MathUtils.clamp(rawY, top + bh, height - bottom)
      if (!isActive && Math.abs(y - rawY) > bh / 2) continue

      // Both tracks can have an active label at the same projected position.
      const candidates = isActive ? [y, y + bh + 8, y - bh - 8] : [y]
      const position = candidates.find(edge => edge >= top + bh && edge <= height - bottom &&
        !placed.some(p => x + bw / 2 + 6 > p.x1 && x - bw / 2 - 6 < p.x2 &&
          edge + 6 > p.y1 && edge - bh - 6 < p.y2))
      if (position === undefined) continue
      placed.push({ x1: x - bw / 2, y1: position - bh, x2: x + bw / 2, y2: position })
      visible.add(el)
      el.style.left = `${x.toFixed(1)}px`
      el.style.top = `${position.toFixed(1)}px`
    }
    for (const { el } of labels) el.style.visibility = visible.has(el) ? 'visible' : 'hidden'
  }

  public dispose(): void {
    this.layerEl.remove()
  }
}
