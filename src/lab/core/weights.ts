import { createTensor } from './math.ts'
import type { ModelConfig, ParameterCounts, TensorData } from './types.ts'

export const VOCABULARY = Object.freeze([
  'A', 'The', 'cat', 'sat', 'on', 'the', 'mat', '.',
  'dog', 'ran', 'and', 'slept', 'in', 'a', 'box', 'quietly',
] as const)

export const DEFAULT_PROMPT_TOKENS: readonly number[] = [1, 2, 3] // "The", "cat", "sat"

export const DEFAULT_MODEL_CONFIG: ModelConfig = Object.freeze({
  layers: 4,
  qHeads: 8,
  kvHeads: 2,
  headDim: 4,
  ffnDim: 64,
  moeExperts: 16,
  moeTopK: 2,
  moeExpertDim: 16,
  moeSharedDim: 16,
  ropeBase: 10000,
  rmsEps: 1e-5,
  vocabSize: VOCABULARY.length,
})

export interface ExpertWeights {
  readonly gate: TensorData
  readonly up: TensorData
  readonly down: TensorData
}

export interface BlockWeights {
  readonly attentionGain: TensorData
  readonly wq: TensorData
  readonly wk: TensorData
  readonly wv: TensorData
  readonly wo: TensorData
  readonly ffnGain: TensorData
  readonly dense: ExpertWeights
  readonly router: TensorData
  readonly experts: readonly ExpertWeights[]
  readonly sharedExpert: ExpertWeights
}

export interface ModelWeights {
  readonly identity: string
  readonly seed: number
  readonly config: ModelConfig
  readonly embedding: TensorData
  readonly blocks: readonly BlockWeights[]
  readonly finalGain: TensorData
  readonly lmHead: TensorData
}

// Interpretable next-word grammar transitions on the 16-word vocabulary.
const TRANSITIONS: Readonly<Record<number, readonly [number, number][]>> = {
  0: [[2, 1.3], [8, 1.0], [14, 0.5]],        // A -> cat, dog, box
  1: [[2, 1.4], [8, 1.1], [6, 0.4]],         // The -> cat, dog, mat
  2: [[3, 1.6], [9, 0.7], [11, 0.6]],        // cat -> sat, ran, slept
  3: [[4, 1.7], [12, 0.75], [15, 0.55]],     // sat -> on, in, quietly
  4: [[5, 1.7], [13, 0.85], [6, 0.4]],       // on -> the, a, mat
  5: [[6, 1.75], [14, 0.8], [2, 0.45]],      // the -> mat, box, cat
  6: [[7, 1.8], [10, 0.65], [15, 0.45]],     // mat -> ., and, quietly
  7: [[1, 1.5], [0, 0.8]],                   // . -> The, A
  8: [[9, 1.6], [3, 0.75], [11, 0.6]],       // dog -> ran, sat, slept
  9: [[12, 1.45], [10, 0.9], [15, 0.7]],     // ran -> in, and, quietly
  10: [[11, 1.6], [3, 0.7], [9, 0.6]],       // and -> slept, sat, ran
  11: [[15, 1.5], [4, 0.8], [7, 0.7]],       // slept -> quietly, on, .
  12: [[13, 1.6], [5, 0.95], [14, 0.4]],     // in -> a, the, box
  13: [[14, 1.7], [6, 0.8], [2, 0.45]],      // a -> box, mat, cat
  14: [[7, 1.75], [10, 0.65], [15, 0.5]],    // box -> ., and, quietly
  15: [[7, 1.8], [10, 0.6]],                 // quietly -> ., and
}

export function validateModelConfig(config: ModelConfig): void {
  const {
    layers, qHeads, kvHeads, headDim, ffnDim,
    moeExperts, moeTopK, moeExpertDim, moeSharedDim,
    ropeBase, rmsEps, vocabSize,
  } = config
  if (!Number.isSafeInteger(layers) || layers < 1 || layers > 16) {
    throw new RangeError(`Expected layers in [1, 16], received ${layers}`)
  }
  if (!Number.isSafeInteger(qHeads) || qHeads < 1 || qHeads > 32) {
    throw new RangeError(`Expected qHeads in [1, 32], received ${qHeads}`)
  }
  if (!Number.isSafeInteger(kvHeads) || kvHeads < 1 || kvHeads > qHeads || qHeads % kvHeads !== 0) {
    throw new RangeError(`Expected kvHeads (${kvHeads}) to divide qHeads (${qHeads}) evenly`)
  }
  if (!Number.isSafeInteger(headDim) || headDim < 2 || headDim > 64 || headDim % 2 !== 0) {
    throw new RangeError(`Expected even headDim in [2, 64] for RoPE pairs, received ${headDim}`)
  }
  if (!Number.isSafeInteger(ffnDim) || ffnDim < 4 || ffnDim > 4096) {
    throw new RangeError(`Expected ffnDim in [4, 4096], received ${ffnDim}`)
  }
  if (!Number.isSafeInteger(moeExperts) || moeExperts < 2 || moeExperts > 64 || !Number.isSafeInteger(moeTopK) || moeTopK < 1 || moeTopK > moeExperts) {
    throw new RangeError(`Invalid MoE expert/topK configuration (${moeExperts}/${moeTopK})`)
  }
  if (!Number.isSafeInteger(moeExpertDim) || moeExpertDim < 2 || moeExpertDim > 1024 ||
      !Number.isSafeInteger(moeSharedDim) || moeSharedDim < 2 || moeSharedDim > 1024) {
    throw new RangeError('Expected MoE expert and shared dimensions in [2, 1024]')
  }
  if (typeof ropeBase !== 'number' || !Number.isFinite(ropeBase) || ropeBase <= 0) {
    throw new RangeError(`Expected finite positive ropeBase, received ${ropeBase}`)
  }
  if (typeof rmsEps !== 'number' || !Number.isFinite(rmsEps) || rmsEps <= 0) {
    throw new RangeError(`Expected finite positive rmsEps, received ${rmsEps}`)
  }
  if (!Number.isSafeInteger(vocabSize) || vocabSize < 2 || vocabSize > 1024) {
    throw new RangeError(`Expected vocabSize in [2, 1024], received ${vocabSize}`)
  }
  const moeParams = countParameters(config, 'moe').total
  if (!Number.isSafeInteger(moeParams) || moeParams > 2_000_000) {
    throw new RangeError(`Model config exceeds safe executable parameter bound (${moeParams} > 2,000,000)`)
  }
}

function makeRng(seed: number): () => number {
  let state = (seed >>> 0) || 1
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0
    return state / 2 ** 31 - 1
  }
}

export function buildWeights(seed: number, config: ModelConfig): ModelWeights {
  validateModelConfig(config)
  const rand = makeRng(seed)
  const dim = config.qHeads * config.headDim
  const kvDim = config.kvHeads * config.headDim
  const vocab = config.vocabSize

  const matrix = (id: string, name: string, rows: number, cols: number, scale = 0.24): TensorData => {
    const k = scale * Math.sqrt(3 / rows)
    return createTensor(id, name, [rows, cols], ['in', 'out'], () => rand() * k)
  }

  const gain = (id: string, name: string): TensorData =>
    createTensor(id, name, [dim], ['dim'], () => 1 + rand() * 0.08)

  // Structured embedding: channels 0..vocab-1 carry an identifiable token basis
  // while remaining channels carry deterministic PRNG features across all heads.
  const embedding = createTensor('w.embed', 'Embedding table', [vocab, dim], ['vocab', 'dim'], (idx) => {
    const row = Math.floor(idx / dim)
    const col = idx % dim
    const base = rand() * 0.16
    if (col === row % dim) return 1.15 + base * 0.25
    if (col === (row + Math.floor(dim / 2)) % dim) return 0.35 + base * 0.25
    return base
  })

  const makeExpert = (prefix: string, label: string, width: number, scale: number): ExpertWeights => ({
    gate: matrix(`${prefix}.gate`, `${label} Wgate`, dim, width, scale),
    up: matrix(`${prefix}.up`, `${label} Wup`, dim, width, scale),
    down: matrix(`${prefix}.down`, `${label} Wdown`, width, dim, scale),
  })

  const blocks: BlockWeights[] = Array.from({ length: config.layers }, (_, l) => {
    const p = `w.l${l}`
    // Router matrix maps token subspaces cleanly across the 16 experts so different words
    // route to distinct expert pairs, enabling realistic cache hit/eviction dynamics.
    const router = createTensor(
      `${p}.router`,
      `L${l} Router W`,
      [dim, config.moeExperts],
      ['dim', 'expert'],
      (idx) => {
        const r = Math.floor(idx / config.moeExperts)
        const e = idx % config.moeExperts
        const noise = rand() * 0.22
        const primary = (r + l * 3) % config.moeExperts
        const secondary = (r * 3 + l * 5 + 1) % config.moeExperts
        if (e === primary) return 1.25 + noise
        if (e === secondary) return 0.92 + noise
        return noise
      },
    )
    return {
      attentionGain: gain(`${p}.attn_gain`, `L${l} Attn gain`),
      wq: matrix(`${p}.wq`, `L${l} Wq`, dim, dim, 0.26),
      wk: matrix(`${p}.wk`, `L${l} Wk`, dim, kvDim, 0.26),
      wv: matrix(`${p}.wv`, `L${l} Wv`, dim, kvDim, 0.22),
      wo: matrix(`${p}.wo`, `L${l} Wo`, dim, dim, 0.2),
      ffnGain: gain(`${p}.ffn_gain`, `L${l} FFN gain`),
      dense: makeExpert(`${p}.dense`, `L${l} Dense`, config.ffnDim, 0.2),
      router,
      experts: Array.from({ length: config.moeExperts }, (_, e) =>
        makeExpert(`${p}.e${e}`, `L${l} Expert ${e}`, config.moeExpertDim, 0.22),
      ),
      sharedExpert: makeExpert(`${p}.shared`, `L${l} Shared`, config.moeSharedDim, 0.18),
    }
  })

  const finalGain = gain('w.final_gain', 'Final gain')

  // Structured LM head aligned with token transition grammar + deterministic PRNG variation.
  const lmHead = createTensor('w.lm_head', 'LM head', [dim, vocab], ['dim', 'vocab'], (idx) => {
    const row = Math.floor(idx / vocab)
    const col = idx % vocab
    let val = rand() * 0.14
    const targets = TRANSITIONS[row]
    if (targets) {
      for (const [targetTok, weight] of targets) {
        if (targetTok === col) val += weight
      }
    }
    return val
  })

  return {
    identity: `synthetic-structured-v1-seed${seed}-L${config.layers}-H${config.qHeads}x${config.kvHeads}-D${dim}`,
    seed,
    config,
    embedding,
    blocks,
    finalGain,
    lmHead,
  }
}

export function countParameters(config: ModelConfig, mode: 'dense' | 'moe'): ParameterCounts {
  const d = config.qHeads * config.headDim
  const kv = config.kvHeads * config.headDim
  const embedding = config.vocabSize * d
  const perLayerAttn = d + d * d + d * kv + d * kv + d * d + d // attnGain + Q,K,V,O + ffnGain
  const attention = config.layers * perLayerAttn
  const lmHead = d + d * config.vocabSize

  if (mode === 'dense') {
    const ffn = config.layers * 3 * d * config.ffnDim
    const total = embedding + attention + ffn + lmHead
    return { total, activePerToken: total, embedding, attention, ffnTotal: ffn, ffnActive: ffn, sharedExpert: 0, lmHead }
  }

  const routerParams = config.layers * d * config.moeExperts
  const oneExpert = 3 * d * config.moeExpertDim
  const routedTotal = config.layers * config.moeExperts * oneExpert
  const routedActive = config.layers * config.moeTopK * oneExpert
  const sharedExpert = config.layers * 3 * d * config.moeSharedDim
  const ffnTotal = routerParams + routedTotal + sharedExpert
  const ffnActive = routerParams + routedActive + sharedExpert
  return {
    total: embedding + attention + ffnTotal + lmHead,
    activePerToken: embedding + attention + ffnActive + lmHead,
    embedding,
    attention,
    ffnTotal,
    ffnActive,
    sharedExpert,
    lmHead,
  }
}
