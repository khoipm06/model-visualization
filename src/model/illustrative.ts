import { routeTopK, runModel } from '../lab/core/engine.ts'
import { DEFAULT_MODEL_CONFIG, DEFAULT_PROMPT_TOKENS, VOCABULARY } from '../lab/core/weights.ts'
import type {
  ArchMode,
  CausalRow,
  MoeRoutingSample,
  NextTokenCandidate,
  PassContext,
  PassMode,
} from './types.ts'

export const ARCH_CONSTANTS = Object.freeze({
  ...DEFAULT_MODEL_CONFIG,
  modelDim: DEFAULT_MODEL_CONFIG.qHeads * DEFAULT_MODEL_CONFIG.headDim,
  denseFfnDim: DEFAULT_MODEL_CONFIG.ffnDim,
})

const PROMPT_TOKENS = DEFAULT_PROMPT_TOKENS.map(id => VOCABULARY[id]!)
const DECODE_TOKEN = 'on'

// Retain only the small slices used by the guide, not the full execution trace.
function runExample(mode: 'dense' | 'moe') {
  const run = runModel({
    mode, config: DEFAULT_MODEL_CONFIG, tokens: DEFAULT_PROMPT_TOKENS,
    generate: 2, seed: 42, temperature: 0, topK: 5, useCache: true,
    intervention: { muteHead: null, forceExpert: null },
  })
  function readPass(phase: PassMode) {
    const events = run.events.filter(e => e.phase === phase)
    const probabilities = events.find(e => e.op === 'probabilities')!.output.data
    const router = events.find(e => e.op === 'router_logits' && e.layer === 0)
    const attention = events.find(e => e.op === 'attention' && e.layer === 0)!.output
    return {
      predictions: Array.from(probabilities, (prob, id) => ({ token: VOCABULARY[id]!, prob }))
        .sort((a, b) => b.prob - a.prob).slice(0, 5),
      scores: Array.from(router?.output.data.slice(-ARCH_CONSTANTS.moeExperts) ?? []),
      attention: attention.data,
    }
  }
  return { prefill: readPass('prefill'), decode: readPass('decode') }
}

const examples: Partial<Record<'dense' | 'moe', ReturnType<typeof runExample>>> = {}

function example(mode: 'dense' | 'moe', pass: PassMode) {
  return (examples[mode] ??= runExample(mode))[pass]
}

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

// Both tracks share the first layer's attention. Show query head zero.
export function getCausalAttentionGrid(pass: PassMode): readonly CausalRow[] {
  const ctx = getPassContext(pass)
  const { attention } = example('dense', pass)
  return ctx.activeTokens.map((queryToken, row) => {
    const absPos = ctx.startPos + row
    const offset = row * ARCH_CONSTANTS.qHeads * ctx.kvLength
    const weights = ctx.kvTokens.map((_, k) => k > absPos ? null : attention[offset + k]!)
    return { queryToken, absPos, weights }
  })
}

export function selectTopKExperts(scores: readonly number[], k = ARCH_CONSTANTS.moeTopK): {
  readonly indices: readonly number[]
  readonly weights: readonly number[]
} {
  const result = routeTopK(Float32Array.from(scores), 1, scores.length, k, null)
  return { indices: Array.from(result.indices), weights: Array.from(result.weights) }
}

export function getMoeRouting(pass: PassMode): MoeRoutingSample {
  const { scores } = example('moe', pass)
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
  return example(mode === 'moe' ? 'moe' : 'dense', pass).predictions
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
