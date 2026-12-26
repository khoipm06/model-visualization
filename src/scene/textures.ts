import * as THREE from 'three'
import { makeIllustrativeCells } from '../model/illustrative.ts'
import type { AccentRole, CausalRow } from '../model/types.ts'
import { ACCENT_SWATCHES } from './palette.ts'

function hexToRgb(hex: string): [number, number, number] {
  const n = Number.parseInt(hex.slice(1), 16)
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255]
}

function mixRgb(a: [number, number, number], b: [number, number, number], t: number): string {
  const r = Math.round(a[0] + (b[0] - a[0]) * t)
  const g = Math.round(a[1] + (b[1] - a[1]) * t)
  const bl = Math.round(a[2] + (b[2] - a[2]) * t)
  return `rgb(${r}, ${g}, ${bl})`
}

/**
 * Generate a crisp architectural gridded tensor texture with visible cells.
 * Returns null in headless Node environments without DOM canvas support.
 */
export function createTensorGridTexture(
  rows: number,
  cols: number,
  accent: AccentRole,
  seed: number,
  highlightRow = -1,
): THREE.CanvasTexture | null {
  if (typeof document === 'undefined') return null
  const cellPx = 28
  const w = Math.max(64, cols * cellPx)
  const h = Math.max(64, rows * cellPx)
  const canvas = document.createElement('canvas')
  canvas.width = w
  canvas.height = h
  const ctx = canvas.getContext('2d')
  if (!ctx) return null

  const swatch = ACCENT_SWATCHES[accent]
  const baseRgb = hexToRgb(swatch.tintHex)
  const accentRgb = hexToRgb(swatch.hex)
  const deepRgb = hexToRgb(swatch.deepHex)
  const cells = makeIllustrativeCells(rows, cols, seed)

  ctx.fillStyle = swatch.tintHex
  ctx.fillRect(0, 0, w, h)

  const cw = w / cols
  const ch = h / rows
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const val = cells[r * cols + c] ?? 0.4
      const target = r === highlightRow ? deepRgb : accentRgb
      ctx.fillStyle = mixRgb(baseRgb, target, 0.14 + val * 0.62)
      ctx.fillRect(c * cw + 1, r * ch + 1, cw - 2, ch - 2)
    }
  }

  ctx.strokeStyle = 'rgba(41, 37, 36, 0.24)'
  ctx.lineWidth = 1
  for (let c = 0; c <= cols; c++) {
    const x = Math.round(c * cw) + 0.5
    ctx.beginPath()
    ctx.moveTo(x, 0)
    ctx.lineTo(x, h)
    ctx.stroke()
  }
  for (let r = 0; r <= rows; r++) {
    const y = Math.round(r * ch) + 0.5
    ctx.beginPath()
    ctx.moveTo(0, y)
    ctx.lineTo(w, y)
    ctx.stroke()
  }

  const tex = new THREE.CanvasTexture(canvas)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.anisotropy = 4
  tex.needsUpdate = true
  return tex
}

/**
 * Generate a gridded causal attention matrix texture showing shaded lower-triangular
 * weights (including diagonal) and crisp hatched masking for future positions.
 */
export function createCausalMatrixTexture(rows: readonly CausalRow[]): THREE.CanvasTexture | null {
  if (typeof document === 'undefined' || rows.length === 0) return null
  const numRows = rows.length
  const numCols = rows[0]!.weights.length
  const cellPx = 56
  const w = Math.max(128, numCols * cellPx)
  const h = Math.max(96, numRows * cellPx)
  const canvas = document.createElement('canvas')
  canvas.width = w
  canvas.height = h
  const ctx = canvas.getContext('2d')
  if (!ctx) return null

  const baseRgb = hexToRgb('#f6f3ec')
  const blueRgb = hexToRgb(ACCENT_SWATCHES.blue.hex)
  const cw = w / numCols
  const ch = h / numRows

  ctx.fillStyle = '#fbf9f4'
  ctx.fillRect(0, 0, w, h)

  for (let r = 0; r < numRows; r++) {
    const row = rows[r]!
    for (let c = 0; c < numCols; c++) {
      const weight = row.weights[c]
      const x = c * cw
      const y = r * ch
      if (weight === null || weight === undefined) {
        ctx.save()
        ctx.beginPath()
        ctx.rect(x + 1, y + 1, cw - 2, ch - 2)
        ctx.clip()
        ctx.fillStyle = '#efeae0'
        ctx.fillRect(x + 1, y + 1, cw - 2, ch - 2)
        // Diagonal hatch marks strictly clipped to the masked future cell
        ctx.strokeStyle = 'rgba(87, 83, 78, 0.34)'
        ctx.lineWidth = 1.5
        for (let d = -ch; d < cw + ch; d += 12) {
          ctx.beginPath()
          ctx.moveTo(x + d, y)
          ctx.lineTo(x + d + ch, y + ch)
          ctx.stroke()
        }
        ctx.restore()
      } else {
        ctx.fillStyle = mixRgb(baseRgb, blueRgb, 0.2 + weight * 0.72)
        ctx.fillRect(x + 1, y + 1, cw - 2, ch - 2)
        ctx.fillStyle = weight > 0.45 ? '#fbf9f4' : '#1c1917'
        ctx.font = '600 14px ui-monospace, SFMono-Regular, Menlo, monospace'
        ctx.textAlign = 'center'
        ctx.textBaseline = 'middle'
        ctx.fillText(weight.toFixed(2), x + cw / 2, y + ch / 2)
      }
    }
  }

  ctx.strokeStyle = 'rgba(28, 25, 23, 0.42)'
  ctx.lineWidth = 1.5
  for (let c = 0; c <= numCols; c++) {
    const x = c * cw
    ctx.beginPath()
    ctx.moveTo(x, 0)
    ctx.lineTo(x, h)
    ctx.stroke()
  }
  for (let r = 0; r <= numRows; r++) {
    const y = r * ch
    ctx.beginPath()
    ctx.moveTo(0, y)
    ctx.lineTo(w, y)
    ctx.stroke()
  }

  const tex = new THREE.CanvasTexture(canvas)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.anisotropy = 4
  tex.needsUpdate = true
  return tex
}
