import { explainCompositeOp } from './explain.ts'
import {
  createTensor,
  DEFAULT_RMS_EPS,
  DEFAULT_ROPE_BASE,
  evalDot,
  flatToCoords,
  formatExactF32,
  formatF64,
} from './tensor.ts'
import type { ScalarEval } from './tensor.ts'
import type { OperandTrace, ReductionTerm, ScalarTrace, TensorData, TraceEvent } from './types.ts'

export { createTensor, flatToCoords, formatExactF32, formatF64, formatShortF32 } from './tensor.ts'

export interface KernelContext {
  readonly ropeBase?: number
  readonly rmsEps?: number
}

const SCALAR_OPS = new Set([
  'embed', 'attn_norm', 'ffn_norm', 'final_norm', 'q_proj', 'k_proj', 'v_proj', 'o_proj',
  'gate_proj', 'up_proj', 'down_proj', 'router_logits', 'logits', 'rope_q', 'rope_k',
  'cache_k', 'cache_v', 'scores', 'mask', 'attention', 'probabilities', 'softmax',
  'context', 'mute_head', 'attn_add', 'ffn_add', 'moe_combine', 'silu', 'swiglu', 'greedy',
])

function opTrace(label: string, t: TensorData, index: number): OperandTrace {
  const val = t.data[index] ?? 0
  return { label, tensorName: t.name, index, coords: flatToCoords(index, t.shape), value: val, display: formatExactF32(val) }
}

/**
 * Evaluate one output cell using FP64 accumulation over exact FP32 inputs.
 * Head counts and dimensions are ALWAYS derived from tensor shapes, never hardcoded.
 */
function evalScalar(
  op: string,
  inputs: readonly TensorData[],
  index: number,
  trace: boolean,
  ctx: KernelContext = {},
): ScalarEval {
  const first = inputs[0]
  const second = inputs[1]
  if (!first) throw new RangeError(`Op ${op}: missing primary input`)
  const a = first.data
  const b = second?.data
  const lastDim = first.shape[first.shape.length - 1] ?? 1
  const rowStart = index - (index % lastDim)
  const ropeBase = ctx.ropeBase ?? DEFAULT_ROPE_BASE
  const rmsEps = ctx.rmsEps ?? DEFAULT_RMS_EPS

  switch (op) {
    case 'embed': {
      if (!second || !b) throw new RangeError('embed requires embedding table')
      const dim = second.shape[1] ?? 1
      const tokenId = Math.trunc(a[Math.floor(index / dim)] ?? 0)
      const col = index % dim
      const vocab = second.shape[0] ?? 0
      if (tokenId < 0 || tokenId >= vocab) throw new RangeError(`Token ID ${tokenId} out of [0, ${vocab})`)
      const tableIdx = tokenId * dim + col
      return {
        preRound: b[tableIdx] ?? 0,
        expression: trace ? `${second.name}[${tokenId}, ${col}]` : '',
        operands: trace ? [opTrace('weight', second, tableIdx)] : [],
        terms: [],
      }
    }
    case 'attn_norm':
    case 'ffn_norm':
    case 'final_norm': {
      if (!second || !b) throw new RangeError(`${op} requires gain vector`)
      const col = index % lastDim
      let sqSum = 0
      const terms: ReductionTerm[] = []
      for (let j = 0; j < lastDim; j++) {
        const v = a[rowStart + j] ?? 0
        sqSum += v * v
        if (trace) {
          terms.push({
            step: j,
            leftLabel: `${first.name}[${flatToCoords(rowStart + j, first.shape).join(',')}]`,
            leftDisplay: formatExactF32(v),
            termValue: v * v,
            termDisplay: formatF64(v * v),
            runningSum: sqSum,
            runningSumDisplay: formatF64(sqSum),
          })
        }
      }
      const xVal = a[index] ?? 0
      const gVal = b[col] ?? 1
      return {
        preRound: (xVal * gVal) / Math.sqrt(sqSum / lastDim + rmsEps),
        expression: trace ? `${formatExactF32(xVal)} * ${formatExactF32(gVal)} / sqrt(${formatF64(sqSum)} / ${lastDim} + ${rmsEps})` : '',
        operands: trace ? [opTrace('x', first, index), opTrace('gain', second, col)] : [],
        terms,
      }
    }
    case 'q_proj':
    case 'k_proj':
    case 'v_proj':
    case 'o_proj':
    case 'gate_proj':
    case 'up_proj':
    case 'down_proj':
    case 'router_logits':
    case 'logits': {
      if (!second) throw new RangeError(`${op} requires weight matrix`)
      const rows = second.shape[0] ?? 1
      const cols = second.shape[1] ?? 1
      const start = op === 'logits' ? a.length - rows : Math.floor(index / cols) * rows
      const col = index % cols
      return evalDot(rows, first, second, (j) => start + j, (j) => j * cols + col, trace)
    }
    case 'rope_q':
    case 'rope_k': {
      if (!second || !b) throw new RangeError(`${op} requires positions tensor`)
      const numHeads = first.shape[1] ?? 1
      const headDim = first.shape[2] ?? 1
      const tokenIdx = Math.floor(index / (numHeads * headDim))
      const pos = b[tokenIdx] ?? 0
      const pair = Math.floor((index % headDim) / 2)
      const angle = pos / ropeBase ** ((2 * pair) / headDim)
      const selfVal = a[index] ?? 0
      const mateIdx = index ^ 1
      const mateVal = a[mateIdx] ?? 0
      const sign = index % 2 === 1 ? 1 : -1
      return {
        preRound: selfVal * Math.cos(angle) + sign * mateVal * Math.sin(angle),
        expression: trace
          ? `theta=${pos}/${ropeBase}^(${2 * pair}/${headDim})=${formatF64(angle)}; ${formatExactF32(selfVal)}*cos(theta) ${sign > 0 ? '+' : '-'} ${formatExactF32(mateVal)}*sin(theta)`
          : '',
        operands: trace ? [opTrace('x_self', first, index), opTrace('x_pair', first, mateIdx), opTrace('pos', second, tokenIdx)] : [],
        terms: [],
      }
    }
    case 'cache_k':
    case 'cache_v': {
      const useFirst = !second || !b || index < a.length
      const src = useFirst ? first : second
      const srcIdx = useFirst ? index : index - a.length
      return {
        preRound: src.data[srcIdx] ?? 0,
        expression: trace ? `${src.name}[${flatToCoords(srcIdx, src.shape).join(',')}]` : '',
        operands: trace ? [opTrace('cached', src, srcIdx)] : [],
        terms: [],
      }
    }
    case 'scores': {
      if (!second) throw new RangeError('scores requires key cache')
      const qHeads = first.shape[1] ?? 1
      const headDim = first.shape[2] ?? 1
      const seqLen = second.shape[0] ?? 1
      const kvHeads = second.shape[1] ?? 1
      if (qHeads % kvHeads !== 0) throw new RangeError(`qHeads (${qHeads}) not divisible by kvHeads (${kvHeads})`)
      const queryFlat = Math.floor(index / seqLen)
      const keyPos = index % seqLen
      const kvGroup = Math.floor(((queryFlat % qHeads) * kvHeads) / qHeads)
      const keyBase = (keyPos * kvHeads + kvGroup) * headDim
      return evalDot(headDim, first, second, (j) => queryFlat * headDim + j, (j) => keyBase + j, trace, headDim)
    }
    case 'mask': {
      if (!second || !b) throw new RangeError('mask requires query positions')
      const qHeads = first.shape[1] ?? 1
      const seqLen = first.shape[2] ?? 1
      const tokenIdx = Math.floor(index / (qHeads * seqLen))
      const keyPos = index % seqLen
      const queryPos = b[tokenIdx] ?? 0
      const isFuture = keyPos > queryPos
      const val = a[index] ?? 0
      return {
        preRound: isFuture ? -Infinity : val,
        expression: trace ? `key_pos ${keyPos} ${isFuture ? '>' : '<='} query_pos ${queryPos} -> ${isFuture ? '-Infinity' : formatExactF32(val)}` : '',
        operands: trace ? [opTrace('score', first, index), opTrace('query_pos', second, tokenIdx)] : [],
        terms: [],
      }
    }
    case 'attention':
    case 'probabilities':
    case 'softmax': {
      let maxVal = -Infinity
      for (let j = 0; j < lastDim; j++) {
        const v = a[rowStart + j] ?? -Infinity
        if (Number.isNaN(v)) throw new RangeError(`NaN input in ${op} at index ${rowStart + j}`)
        if (v === Infinity) throw new RangeError(`+Infinity input in ${op} at index ${rowStart + j}`)
        if (v > maxVal) maxVal = v
      }
      if (!Number.isFinite(maxVal)) {
        return {
          preRound: 0,
          expression: trace ? 'Fully masked row (max = -Infinity) -> 0' : '',
          operands: trace ? [opTrace('x', first, index)] : [],
          terms: [],
          note: 'All entries in this softmax row are -Infinity; clamped to 0 to prevent NaN.',
        }
      }
      let denom = 0
      const terms: ReductionTerm[] = []
      const operands: OperandTrace[] = []
      for (let j = 0; j < lastDim; j++) {
        const v = a[rowStart + j] ?? -Infinity
        const e = v === -Infinity ? 0 : Math.exp(v - maxVal)
        denom += e
        if (trace) {
          operands.push(opTrace(`x[${j}]`, first, rowStart + j))
          terms.push({
            step: j,
            leftLabel: `exp(x[${j}] - ${formatExactF32(maxVal)})`,
            leftDisplay: formatExactF32(v),
            termValue: e,
            termDisplay: formatF64(e),
            runningSum: denom,
            runningSumDisplay: formatF64(denom),
          })
        }
      }
      const xSelf = a[index] ?? -Infinity
      const num = xSelf === -Infinity ? 0 : Math.exp(xSelf - maxVal)
      return {
        preRound: denom === 0 ? 0 : num / denom,
        expression: trace ? `exp(${formatExactF32(xSelf)} - ${formatExactF32(maxVal)}) / ${formatF64(denom)}` : '',
        operands,
        terms,
      }
    }
    case 'context': {
      if (!second) throw new RangeError('context requires value cache')
      const qHeads = first.shape[1] ?? 1
      const seqLen = first.shape[2] ?? 1
      const kvHeads = second.shape[1] ?? 1
      const headDim = second.shape[2] ?? 1
      const queryFlat = Math.floor(index / headDim)
      const dimCol = index % headDim
      const kvGroup = Math.floor(((queryFlat % qHeads) * kvHeads) / qHeads)
      return evalDot(seqLen, first, second, (s) => queryFlat * seqLen + s, (s) => (s * kvHeads + kvGroup) * headDim + dimCol, trace)
    }
    case 'mute_head': {
      if (!second || !b) throw new RangeError('mute_head requires target head')
      const qHeads = first.shape[1] ?? 1
      const headDim = first.shape[2] ?? 1
      const head = Math.floor(index / headDim) % qHeads
      const scale = head === Math.trunc(b[0] ?? -1) ? 0 : 1
      const val = a[index] ?? 0
      return {
        preRound: val * scale,
        expression: trace ? `${formatExactF32(val)} * ${scale} (head ${head}${scale === 0 ? ' muted' : ''})` : '',
        operands: trace ? [opTrace('x', first, index)] : [],
        terms: [],
      }
    }
    case 'attn_add':
    case 'ffn_add':
    case 'moe_combine': {
      if (!second || !b) throw new RangeError(`${op} requires two inputs`)
      const lv = a[index] ?? 0
      const rv = b[index] ?? 0
      return {
        preRound: lv + rv,
        expression: trace ? `${formatExactF32(lv)} + (${formatExactF32(rv)})` : '',
        operands: trace ? [opTrace('left', first, index), opTrace('right', second, index)] : [],
        terms: [],
      }
    }
    case 'silu': {
      const v = a[index] ?? 0
      return {
        preRound: v / (1 + Math.exp(-v)),
        expression: trace ? `${formatExactF32(v)} / (1 + exp(${formatExactF32(-v)}))` : '',
        operands: trace ? [opTrace('x', first, index)] : [],
        terms: [],
      }
    }
    case 'swiglu': {
      if (!second || !b) throw new RangeError('swiglu requires gate and up inputs')
      const lv = a[index] ?? 0
      const rv = b[index] ?? 0
      return {
        preRound: lv * rv,
        expression: trace ? `${formatExactF32(lv)} * (${formatExactF32(rv)})` : '',
        operands: trace ? [opTrace('silu_gate', first, index), opTrace('up', second, index)] : [],
        terms: [],
      }
    }
    case 'greedy': {
      let best = 0
      let bestVal = a[0] ?? -Infinity
      for (let j = 1; j < lastDim; j++) {
        if ((a[j] ?? -Infinity) > bestVal) {
          bestVal = a[j] ?? -Infinity
          best = j
        }
      }
      return {
        preRound: best,
        expression: trace ? `argmax([${Array.from(a, formatExactF32).join(', ')}])` : '',
        operands: trace ? Array.from(a, (_, j) => opTrace(`logit[${j}]`, first, j)) : [],
        terms: [],
      }
    }
    default:
      throw new Error(`Unknown scalar kernel op: ${op}`)
  }
}

export function computeTensor(
  id: string,
  op: string,
  name: string,
  shape: readonly number[],
  axes: readonly string[],
  inputs: readonly TensorData[],
  ctx: KernelContext = {},
): TensorData {
  return createTensor(id, name, shape, axes, (i) => evalScalar(op, inputs, i, false, ctx).preRound)
}

export function explainEventCell(event: TraceEvent, flatIndex: number, ctx: KernelContext = {}): ScalarTrace {
  if (!Number.isInteger(flatIndex) || flatIndex < 0 || flatIndex >= event.output.data.length) {
    throw new RangeError(`Cell index ${flatIndex} out of bounds for ${event.name}`)
  }
  const stored = event.output.data[flatIndex] ?? 0
  const coords = flatToCoords(flatIndex, event.output.shape)
  const isSeededSample = event.op === 'greedy' && typeof event.meta?.temperature === 'number' && event.meta.temperature > 0
  if (!SCALAR_OPS.has(event.op) || isSeededSample) {
    return explainCompositeOp(event, flatIndex, coords, stored)
  }
  const res = evalScalar(event.op, event.inputs, flatIndex, true, ctx)
  return {
    eventId: event.id, op: event.op, flatIndex, coords,
    storageDtype: event.output.storageDtype, accumDtype: event.output.accumDtype,
    expression: res.expression, operands: res.operands, terms: res.terms,
    preRoundValue: res.preRound, preRoundDisplay: formatF64(res.preRound),
    storedValue: stored, storedDisplay: formatExactF32(stored),
    roundingDelta: Number.isFinite(res.preRound) ? stored - res.preRound : 0,
    note: res.note,
  }
}
