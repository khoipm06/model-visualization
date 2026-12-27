export function makeSamplerRng(seed: number): () => number {
  let state = ((seed ^ 0x9e3779b9) >>> 0) || 1
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0
    return state / 2 ** 32
  }
}

export function sampleNextToken(
  logits: Float32Array,
  temperature: number,
  topK: number,
  rng: () => number,
): {
  readonly id: number
  readonly probs: Float32Array
  readonly draw: number
  readonly candidateIds: readonly number[]
  readonly candidateProbs: readonly number[]
} {
  const n = logits.length
  const probs = new Float32Array(n)
  let maxLogit = -Infinity
  let argmax = 0
  for (let i = 0; i < n; i++) {
    const v = logits[i] ?? -Infinity
    if (Number.isNaN(v)) throw new RangeError(`NaN logit at index ${i}`)
    if (v === Infinity) throw new RangeError(`+Infinity logit at index ${i}`)
    if (v > maxLogit) {
      maxLogit = v
      argmax = i
    }
  }
  const scaled = new Float64Array(n)
  const temp = temperature > 0 ? temperature : 1
  let sumExp = 0
  for (let i = 0; i < n; i++) {
    const v = logits[i] ?? -Infinity
    const e = Number.isFinite(maxLogit) && v !== -Infinity ? Math.exp((v - maxLogit) / temp) : 0
    scaled[i] = e
    sumExp += e
  }
  for (let i = 0; i < n; i++) probs[i] = sumExp > 0 ? Math.fround((scaled[i] ?? 0) / sumExp) : 0
  if (temperature <= 0) {
    return { id: argmax, probs, draw: 0, candidateIds: [argmax], candidateProbs: [probs[argmax] ?? 0] }
  }

  const indices = Array.from({ length: n }, (_, i) => i).sort((a, b) => (logits[b] ?? 0) - (logits[a] ?? 0))
  const candidates = indices.slice(0, Math.max(1, Math.min(topK, n)))
  let topSum = 0
  for (const idx of candidates) topSum += scaled[idx] ?? 0
  const candidateProbs = candidates.map((idx) => (topSum > 0 ? (scaled[idx] ?? 0) / topSum : 0))
  const draw = rng()
  let r = draw * topSum
  for (const idx of candidates) {
    r -= scaled[idx] ?? 0
    if (r <= 0) return { id: idx, probs, draw, candidateIds: candidates, candidateProbs }
  }
  return { id: candidates[0] ?? argmax, probs, draw, candidateIds: candidates, candidateProbs }
}
