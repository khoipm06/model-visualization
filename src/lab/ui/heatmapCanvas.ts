import { formatShortF32 } from '../core/math.ts'
import type { TensorData } from '../core/types.ts'

export interface HeatmapRenderResult {
  readonly rows: number
  readonly cols: number
  readonly min: number
  readonly max: number
}

function tensorTo2D(tensor: TensorData): { rows: number; cols: number } {
  if (tensor.shape.length === 1) return { rows: 1, cols: tensor.shape[0] ?? 1 }
  if (tensor.shape.length === 2) return { rows: tensor.shape[0] ?? 1, cols: tensor.shape[1] ?? 1 }
  const cols = tensor.shape[tensor.shape.length - 1] ?? 1
  const rows = Math.max(1, Math.floor(tensor.data.length / cols))
  return { rows, cols }
}

function valueToColor(val: number, absMax: number, scale: 'exact' | 'log' | 'normalized'): string {
  if (val === -Infinity) return '#cbd5e1'
  if (!Number.isFinite(val)) return '#fca5a5'
  const denom = Math.max(absMax, 1e-6)
  let t = val / denom
  if (scale === 'log') {
    t = Math.sign(val) * (Math.log1p(Math.abs(val) * 10) / Math.log1p(denom * 10))
  } else if (scale === 'normalized') {
    t = Math.tanh(val)
  }
  t = Math.max(-1, Math.min(1, t))
  if (t >= 0) {
    const r = Math.round(248 - (248 - 225) * t)
    const g = Math.round(250 - (250 - 29) * t)
    const b = Math.round(252 - (252 - 72) * t)
    return `rgb(${r},${g},${b})`
  }
  const u = -t
  const r = Math.round(248 - (248 - 29) * u)
  const g = Math.round(250 - (250 - 78) * u)
  const b = Math.round(252 - (252 - 216) * u)
  return `rgb(${r},${g},${b})`
}

export function renderTensorHeatmap(
  canvas: HTMLCanvasElement,
  tensor: TensorData,
  selectedFlatIndex: number,
  scale: 'exact' | 'log' | 'normalized',
  onSelectCell: (flatIndex: number) => void,
): HeatmapRenderResult {
  const { rows, cols } = tensorTo2D(tensor)
  let min = Infinity
  let max = -Infinity
  let absMax = 0
  for (let i = 0; i < tensor.data.length; i++) {
    const v = tensor.data[i] ?? 0
    if (!Number.isFinite(v)) continue
    if (v < min) min = v
    if (v > max) max = v
    if (Math.abs(v) > absMax) absMax = Math.abs(v)
  }
  if (!Number.isFinite(min)) { min = 0; max = 0 }

  const dpr = Math.min(window.devicePixelRatio || 1, 2)
  const cssW = Math.max(240, canvas.clientWidth || 310)
  const cssH = 156
  canvas.width = Math.round(cssW * dpr)
  canvas.height = Math.round(cssH * dpr)
  const ctx = canvas.getContext('2d')
  if (!ctx) return { rows, cols, min, max }

  ctx.scale(dpr, dpr)
  const isLight = document.documentElement.dataset.theme === 'light'
  ctx.fillStyle = isLight ? '#ffffff' : '#141821'
  ctx.fillRect(0, 0, cssW, cssH)

  const padL = 26
  const padT = 14
  const padR = 6
  const padB = 8
  const plotW = cssW - padL - padR
  const plotH = cssH - padT - padB
  const cellW = plotW / Math.max(1, cols)
  const cellH = plotH / Math.max(1, rows)

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c
      const val = tensor.data[idx] ?? 0
      const x = padL + c * cellW
      const y = padT + r * cellH
      ctx.fillStyle = valueToColor(val, absMax, scale)
      ctx.fillRect(x, y, Math.max(1, cellW - 0.5), Math.max(1, cellH - 0.5))

      if (cellW >= 24 && cellH >= 15) {
        ctx.fillStyle = Math.abs(val) > absMax * 0.62 && Number.isFinite(val) ? '#ffffff' : '#0f172a'
        ctx.font = '10px ui-monospace, SFMono-Regular, monospace'
        ctx.textAlign = 'center'
        ctx.textBaseline = 'middle'
        ctx.fillText(val === -Infinity ? '-∞' : formatShortF32(val), x + cellW / 2, y + cellH / 2, cellW - 2)
      }
    }
  }

  // Highlight selected cell
  const selR = Math.floor(selectedFlatIndex / cols)
  const selC = selectedFlatIndex % cols
  if (selR >= 0 && selR < rows && selC >= 0 && selC < cols) {
    ctx.strokeStyle = isLight ? '#0f172a' : '#f8fafc'
    ctx.lineWidth = 2
    ctx.strokeRect(padL + selC * cellW + 0.5, padT + selR * cellH + 0.5, Math.max(2, cellW - 1), Math.max(2, cellH - 1))
  }

  // Axis ticks
  ctx.fillStyle = isLight ? '#475569' : '#94a3b8'
  ctx.font = '9px ui-monospace, SFMono-Regular, monospace'
  ctx.textAlign = 'right'
  ctx.textBaseline = 'middle'
  const rowStep = Math.max(1, Math.ceil(rows / 6))
  for (let r = 0; r < rows; r += rowStep) {
    ctx.fillText(String(r), padL - 4, padT + (r + 0.5) * cellH)
  }
  ctx.textAlign = 'center'
  ctx.textBaseline = 'bottom'
  const colStep = Math.max(1, Math.ceil(cols / 8))
  for (let c = 0; c < cols; c += colStep) {
    ctx.fillText(String(c), padL + (c + 0.5) * cellW, padT - 2)
  }

  canvas.onclick = (ev: MouseEvent) => {
    const rect = canvas.getBoundingClientRect()
    const x = ev.clientX - rect.left - padL
    const y = ev.clientY - rect.top - padT
    if (x < 0 || y < 0 || x > plotW || y > plotH) return
    const c = Math.min(cols - 1, Math.floor(x / cellW))
    const r = Math.min(rows - 1, Math.floor(y / cellH))
    onSelectCell(r * cols + c)
  }

  return { rows, cols, min, max }
}
