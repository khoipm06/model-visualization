import * as THREE from 'three'
import { escapeHtml } from '../core/escape.ts'
import type { SceneLabelAnchor } from './graphBuilder.ts'

export class ScreenLabelProjector {
  private readonly layer: HTMLDivElement
  private anchors: readonly SceneLabelAnchor[] = []
  private elements = new Map<string, HTMLDivElement>()

  constructor(container: HTMLElement) {
    this.layer = document.createElement('div')
    this.layer.className = 'scene-label-layer'
    this.layer.setAttribute('aria-hidden', 'true')
    container.appendChild(this.layer)
  }

  public setAnchors(anchors: readonly SceneLabelAnchor[]): void {
    this.anchors = anchors
    this.layer.innerHTML = ''
    this.elements.clear()
    for (const anchor of anchors) {
      const el = document.createElement('div')
      el.className = 'scene-pill'
      if (anchor.tier === 'active') el.classList.add('is-active-callout')
      if (anchor.tier === 'banner') el.classList.add('is-track-banner')
      el.style.setProperty('--pill-accent', anchor.accentHex)
      el.innerHTML = `${escapeHtml(anchor.title)}${anchor.subtitle ? `<small>${escapeHtml(anchor.subtitle)}</small>` : ''}`
      this.layer.appendChild(el)
      this.elements.set(anchor.id, el)
    }
  }

  public project(
    camera: THREE.Camera,
    width: number,
    height: number,
    zoomed: boolean,
    activeLayer: number | null,
  ): void {
    if (width < 60 || height < 60) return
    const placed: { x: number; y: number; w: number; h: number }[] = []
    const order: Record<SceneLabelAnchor['tier'], number> = { active: 0, banner: 1, primary: 2, detail: 3 }
    const sorted = [...this.anchors].sort((a, b) => order[a.tier] - order[b.tier])

    for (const anchor of sorted) {
      const el = this.elements.get(anchor.id)
      if (!el) continue
      const showDetail = anchor.tier !== 'detail' || zoomed || (anchor.layer !== null && anchor.layer === activeLayer)
      if (!showDetail) { el.style.display = 'none'; continue }

      const proj = anchor.worldPos.clone().project(camera)
      if (proj.z > 1 || proj.z < -1) { el.style.display = 'none'; continue }
      const x = (proj.x * 0.5 + 0.5) * width
      const y = (-proj.y * 0.5 + 0.5) * height
      if (x < -40 || x > width + 40 || y < -20 || y > height + 20) { el.style.display = 'none'; continue }

      // Measure actual rendered pill box so clamping never clips text at left/right/top edges!
      el.style.visibility = 'hidden'
      el.style.display = 'block'
      const boxW = Math.max(el.offsetWidth || 84, 56)
      const boxH = Math.max(el.offsetHeight || 28, 22)
      const halfW = boxW * 0.5
      const cx = Math.max(halfW + 8, Math.min(width - halfW - 8, x))
      const cy = Math.max(boxH + 8, Math.min(height - 8, y))
      const centerY = cy - boxH / 2

      const collides = anchor.tier !== 'active' && placed.some(
        (p) => Math.abs(p.x - cx) < (p.w + boxW) * 0.48 && Math.abs(p.y - centerY) < (p.h + boxH) * 0.5 + 3,
      )
      if (collides) {
        el.style.display = 'none'
        continue
      }

      placed.push({ x: cx, y: centerY, w: boxW, h: boxH })
      el.style.visibility = 'visible'
      el.style.left = `${cx.toFixed(1)}px`
      el.style.top = `${cy.toFixed(1)}px`
    }
  }

  public updateActiveCallout(anchor: SceneLabelAnchor | null): void {
    const existingIdx = this.anchors.findIndex((a) => a.id === 'active-callout')
    const next = [...this.anchors]
    if (anchor) {
      if (existingIdx >= 0) next[existingIdx] = anchor
      else next.push(anchor)
    } else if (existingIdx >= 0) {
      next.splice(existingIdx, 1)
    }
    this.setAnchors(next)
  }

  public dispose(): void {
    this.elements.clear()
    this.layer.remove()
  }
}
