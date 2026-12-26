import type {
  ArchMode,
  CausalRow,
  MoeRoutingSample,
  NextTokenCandidate,
  PassContext,
  PassMode,
} from './types.ts'

export const ARCH_CONSTANTS = Object.freeze({
  layers: 4,
  qHeads: 8,
  kvHeads: 2,
  headDim: 4,
  modelDim: 32,
  denseFfnDim: 64,
  moeExperts: 16,
  moeTopK: 2,
})

const PROMPT_TOKENS = ['The', 'cat', 'sat'] as const
const DECODE_TOKEN = 'on'

export function getPassContext(pass: PassMode): PassContext {
  if (pass === 'prefill') {
    return {
      activeTokens: [...PROMPT_TOKENS],
      startPos: 0,
      kvTokens: [...PROMPT_TOKENS],
      queryCount: PROMPT_TOKENS.length,
      kvLength: PROMPT_TOKENS.length,
    }
  }
  return {
    activeTokens: [DECODE_TOKEN],
    startPos: PROMPT_TOKENS.length,
    kvTokens: [...PROMPT_TOKENS, DECODE_TOKEN],
    queryCount: 1,
    kvLength: PROMPT_TOKENS.length + 1,
  }
}

export function getGqaGroups(): readonly (readonly number[])[] {
  const groupSize = ARCH_CONSTANTS.qHeads / ARCH_CONSTANTS.kvHeads
  return Array.from({ length: ARCH_CONSTANTS.kvHeads }, (_, kv) =>
    Array.from({ length: groupSize }, (_, g) => kv * groupSize + g),
  )
}

/**
 * Strictly causal illustrative attention weights (lower-triangular including diagonal).
 * Future positions (k > absPos) are null (masked); active row probabilities sum to 1.00.
 */
export function getCausalAttentionGrid(pass: PassMode): readonly CausalRow[] {
  if (pass === 'prefill') {
    return [
      { queryToken: 'The', absPos: 0, weights: [1.0, null, null] },
      { queryToken: 'cat', absPos: 1, weights: [0.38, 0.62, null] },
      { queryToken: 'sat', absPos: 2, weights: [0.16, 0.34, 0.5] },
    ]
  }
  return [
    { queryToken: 'on', absPos: 3, weights: [0.12, 0.24, 0.41, 0.23] },
  ]
}

/**
 * Illustrative MoE top-2 routing with ascending-index tie-break and normalized pair weights,
 * alongside one always-active shared expert.
 */
export function selectTopKExperts(scores: readonly number[], k = ARCH_CONSTANTS.moeTopK): {
  readonly indices: readonly number[]
  readonly weights: readonly number[]
} {
  const ranked = scores
    .map((score, index) => ({ score, index }))
    .sort((a, b) => (b.score !== a.score ? b.score - a.score : a.index - b.index))
    .slice(0, k)
  const maxS = Math.max(...ranked.map((r) => r.score))
  const exps = ranked.map((r) => Math.exp(r.score - maxS))
  const sum = exps.reduce((a, b) => a + b, 0)
  return {
    indices: ranked.map((r) => r.index),
    weights: exps.map((e) => e / sum),
  }
}

export function getMoeRouting(pass: PassMode): MoeRoutingSample {
  const scores = pass === 'prefill'
    ? [0.18, 0.22, 1.48, 0.31, 0.14, 0.52, 0.27, 0.11, 0.35, 0.19, 0.44, 1.03, 0.25, 0.16, 0.39, 0.21]
    : [0.21, 0.15, 0.46, 0.29, 0.18, 1.34, 0.24, 0.19, 0.31, 0.22, 0.37, 1.18, 0.28, 0.13, 0.33, 0.17]
  const { indices, weights } = selectTopKExperts(scores, 2)
  return {
    token: pass === 'prefill' ? 'sat' : 'on',
    scores,
    activeExperts: [indices[0]!, indices[1]!],
    activeWeights: [weights[0]!, weights[1]!],
    idleCount: ARCH_CONSTANTS.moeExperts - 2,
    sharedLabel: 'Shared expert (always active)',
  }
}

export function getOutputDistribution(pass: PassMode, mode: ArchMode): readonly NextTokenCandidate[] {
  if (pass === 'prefill') {
    return mode === 'moe'
      ? [
          { token: 'on', prob: 0.71 },
          { token: 'in', prob: 0.13 },
          { token: 'quietly', prob: 0.08 },
          { token: 'down', prob: 0.05 },
          { token: 'here', prob: 0.03 },
        ]
      : [
          { token: 'on', prob: 0.68 },
          { token: 'in', prob: 0.14 },
          { token: 'quietly', prob: 0.09 },
          { token: 'down', prob: 0.06 },
          { token: 'here', prob: 0.03 },
        ]
  }
  return mode === 'moe'
    ? [
        { token: 'the', prob: 0.76 },
        { token: 'a', prob: 0.13 },
        { token: 'soft', prob: 0.05 },
        { token: 'warm', prob: 0.04 },
        { token: 'my', prob: 0.02 },
      ]
    : [
        { token: 'the', prob: 0.74 },
        { token: 'a', prob: 0.14 },
        { token: 'soft', prob: 0.06 },
        { token: 'warm', prob: 0.04 },
        { token: 'my', prob: 0.02 },
      ]
}

/**
 * Deterministic normalized [0..1] cell intensities for rendering gridded 3D tensor faces.
 * Purely illustrative — communicates shape and flow rather than exact trained weights.
 */
export function makeIllustrativeCells(rows: number, cols: number, seed: number): readonly number[] {
  const out: number[] = []
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const wave = Math.sin((r + 1) * 1.7 + (c + 1) * 0.9 + seed * 2.3) * 0.5 + 0.5
      const accent = Math.cos((r * 0.8 - c * 1.3) + seed) * 0.25 + 0.5
      out.push(Math.max(0.08, Math.min(0.95, wave * 0.65 + accent * 0.35)))
    }
  }
  return out
}

export function escapeHtml(text: string): string {
  return text
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;')
}
