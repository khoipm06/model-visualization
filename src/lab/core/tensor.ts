import type {
  AccumDtype,
  OperandTrace,
  ReductionTerm,
  StorageDtype,
  TensorData,
} from './types.ts'

export const DEFAULT_RMS_EPS = 1e-5
export const DEFAULT_ROPE_BASE = 10000

export function computeStrides(shape: readonly number[]): number[] {
  const strides = new Array<number>(shape.length)
  let stride = 1
  for (let i = shape.length - 1; i >= 0; i--) {
    strides[i] = stride
    stride *= shape[i] ?? 1
  }
  return strides
}

export function flatToCoords(index: number, shape: readonly number[]): number[] {
  const coords = new Array<number>(shape.length)
  let rem = index
  for (let i = shape.length - 1; i >= 0; i--) {
    const dim = shape[i] ?? 1
    coords[i] = rem % dim
    rem = Math.floor(rem / dim)
  }
  return coords
}

/**
 * Format an IEEE-754 float32 value using its exact binary-preserving decimal
 * representation so Number(s) === Math.fround(value) in both FP64 and FP32.
 * Guarantees displayed operands reproduce 16/16 stored logits bit-for-bit.
 */
export function formatExactF32(value: number): string {
  if (Number.isNaN(value)) return 'NaN'
  if (value === Infinity) return 'Infinity'
  if (value === -Infinity) return '-Infinity'
  if (Object.is(value, -0) || value === 0) return '0'
  return String(Math.fround(value))
}

export function formatShortF32(value: number): string {
  if (!Number.isFinite(value)) return String(value)
  if (Math.abs(value) < 1e-6) return '0'
  return Number(value.toPrecision(4)).toString()
}

export function formatF64(value: number): string {
  if (!Number.isFinite(value)) return String(value)
  if (value === 0) return '0'
  return Number(value.toPrecision(12)).toString()
}

export function createTensor(
  id: string,
  name: string,
  shape: readonly number[],
  axes: readonly string[],
  fill: (index: number) => number,
  storageDtype: StorageDtype = 'fp32',
  accumDtype: AccumDtype = 'fp64',
): TensorData {
  if (shape.length !== axes.length) {
    throw new RangeError(`Tensor ${name}: shape length ${shape.length} != axes length ${axes.length}`)
  }
  let size = 1
  for (const dim of shape) {
    if (!Number.isSafeInteger(dim) || dim < 0) {
      throw new RangeError(`Tensor ${name}: invalid dimension ${dim}`)
    }
    size *= dim
  }
  const data = new Float32Array(size)
  for (let i = 0; i < size; i++) {
    data[i] = Math.fround(fill(i))
  }
  return {
    id,
    name,
    shape: [...shape],
    strides: computeStrides(shape),
    axes: [...axes],
    layout: 'row-major',
    storageDtype,
    accumDtype,
    offset: 0,
    byteLength: data.byteLength,
    data,
  }
}

export interface ScalarEval {
  readonly preRound: number
  readonly expression: string
  readonly operands: OperandTrace[]
  readonly terms: ReductionTerm[]
  readonly note?: string
}

export function evalDot(
  n: number,
  leftTensor: TensorData,
  rightTensor: TensorData,
  leftIdx: (j: number) => number,
  rightIdx: (j: number) => number,
  trace: boolean,
  scaleDivisor = 1,
): ScalarEval {
  let sum = 0
  const operands: OperandTrace[] = []
  const terms: ReductionTerm[] = []
  const exprParts: string[] = []
  for (let j = 0; j < n; j++) {
    const li = leftIdx(j)
    const ri = rightIdx(j)
    const lv = leftTensor.data[li] ?? 0
    const rv = rightTensor.data[ri] ?? 0
    const prod = lv * rv
    sum += prod
    if (trace) {
      const ld = formatExactF32(lv)
      const rd = formatExactF32(rv)
      operands.push(
        { label: `a[${j}]`, tensorName: leftTensor.name, index: li, coords: flatToCoords(li, leftTensor.shape), value: lv, display: ld },
        { label: `b[${j}]`, tensorName: rightTensor.name, index: ri, coords: flatToCoords(ri, rightTensor.shape), value: rv, display: rd },
      )
      terms.push({
        step: j,
        leftLabel: `${leftTensor.name}[${flatToCoords(li, leftTensor.shape).join(',')}]`,
        leftDisplay: ld,
        rightLabel: `${rightTensor.name}[${flatToCoords(ri, rightTensor.shape).join(',')}]`,
        rightDisplay: rd,
        termValue: prod,
        termDisplay: formatF64(prod),
        runningSum: sum,
        runningSumDisplay: formatF64(sum),
      })
      exprParts.push(`(${ld} * ${rd})`)
    }
  }
  const scaled = scaleDivisor === 1 ? sum : sum / Math.sqrt(scaleDivisor)
  const expression = trace
    ? scaleDivisor === 1
      ? exprParts.join(' + ')
      : `(${exprParts.join(' + ')}) / sqrt(${scaleDivisor})`
    : ''
  return { preRound: scaled, expression, operands, terms }
}
