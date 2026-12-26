import { ARCH_CONSTANTS, getPassContext } from './illustrative.ts'
import type { ArchMode, CameraPose, PassMode, StepSpec } from './types.ts'

export function getOverviewCamera(mode: ArchMode): CameraPose {
  return mode === 'compare'
    ? { pos: [2.45, 25.5, 42.0], lookAt: [2.45, 1.4, 0] }
    : { pos: [2.45, 19.5, 37.5], lookAt: [2.45, 1.6, 0] }
}

/**
 * X-axis positions along the architectural drafting floor for each stage.
 * Shared between the step camera poses and the 3D model builder so clicking
 * any block glides the camera cleanly to that exact tensor slab.
 */
export const STAGE_X = Object.freeze({
  embedding: -16.5,
  attn_norm: -12.6,
  qkv_rope: -9.4,
  gqa_kv: -6.1,
  causal_attn: -2.6,
  context_out: 1.0,
  residual_1: 3.9,
  ffn_norm: 6.5,
  ffn_block: 10.2,
  residual_2: 14.3,
  lm_head: 18.2,
  probabilities: 21.4,
})

function closeCamera(x: number, y = 4.8, zDist = 11.2, lookY = 1.6, zCenter = 0): CameraPose {
  return { pos: [x + 1.4, y, zCenter + zDist], lookAt: [x, lookY, zCenter] }
}

export function buildSteps(mode: ArchMode, pass: PassMode): readonly StepSpec[] {
  const ctx = getPassContext(pass)
  const q = ctx.queryCount
  const kv = ctx.kvLength
  const { qHeads, kvHeads, headDim, modelDim, denseFfnDim, moeExperts, moeTopK, layers } = ARCH_CONSTANTS
  const isDecode = pass === 'decode'
  const compareZ = mode === 'compare' ? 14.2 : 10.6

  const ffnTitle = mode === 'dense'
    ? 'Dense SwiGLU Feed-Forward'
    : mode === 'moe'
      ? 'MoE Sparse Routing & Shared Expert'
      : 'Dense SwiGLU vs MoE Routing'

  const ffnSummary = mode === 'dense'
    ? 'Every token passes through Gate and Up projections, applies SiLU gating element-wise, and projects back to model width.'
    : mode === 'moe'
      ? `A linear router scores ${moeExperts} experts and dispatches each token to its top-${moeTopK} experts while the shared expert always runs in parallel.`
      : `Both tracks share the same attention stream, then diverge: Dense activates the full ${denseFfnDim}-wide MLP while MoE activates only ${moeTopK} of ${moeExperts} routed experts plus 1 shared expert.`

  const ffnFormula = mode === 'dense'
    ? 'FFN(z) = (SiLU(z · W_gate) ⊙ (z · W_up)) · W_down'
    : 'MoE(z) = Σ_{k=1..2} w_k · E_{e_k}(z) + E_shared(z)'

  const ffnShape = mode === 'dense'
    ? `[${q} × ${modelDim}] → [${q} × ${denseFfnDim}] → [${q} × ${modelDim}]`
    : `[${q} × ${modelDim}] → top-${moeTopK}/${moeExperts} + shared → [${q} × ${modelDim}]`

  return [
    {
      id: 'embedding',
      index: 0,
      title: isDecode ? 'New Token Embedding' : 'Token Embeddings',
      shortLabel: 'Token Embeddings',
      accent: 'slate',
      stageGroup: 'Input',
      summary: isDecode
        ? 'In cached decode, only the newly generated token "on" (position 3) enters the embedding table. Prior tokens stay in the KV cache.'
        : 'Each input token ("The", "cat", "sat") looks up its dense vector row, forming the initial residual stream entering Layer 0.',
      formulaText: 'X[t] = E[token_id[t]]',
      shapeSummary: `[${q} × ${modelDim}] active token rows`,
      inputSteps: [],
      camera: closeCamera(STAGE_X.embedding, 4.4, compareZ, 1.6),
    },
    {
      id: 'attn_norm',
      index: 1,
      title: 'Attention Pre-Norm (RMSNorm)',
      shortLabel: 'Attention Pre-Norm',
      accent: 'slate',
      stageGroup: 'Attention',
      summary: 'Before attention, each token vector is normalized by its root-mean-square magnitude while an unnormalized copy bypasses straight to the residual add.',
      formulaText: 'x_norm = (x / RMS(x)) ⊙ g_attn',
      shapeSummary: `[${q} × ${modelDim}] normalized stream`,
      inputSteps: ['embedding'],
      camera: closeCamera(STAGE_X.attn_norm, 4.4, compareZ, 1.6),
    },
    {
      id: 'qkv_rope',
      index: 2,
      title: 'Q, K, V Projections & RoPE',
      shortLabel: 'Q / K / V + RoPE',
      accent: 'blue',
      stageGroup: 'Attention',
      summary: `Linear projections create ${qHeads} query heads and ${kvHeads} key/value heads. Rotary embeddings (RoPE) rotate Q and K channel pairs by each token's absolute position.`,
      formulaText: 'Q = RoPE(x_norm · W_q, pos),  K = RoPE(x_norm · W_k, pos)',
      shapeSummary: `Q [${q}×${qHeads}×${headDim}],  K/V [${q}×${kvHeads}×${headDim}]`,
      inputSteps: ['attn_norm'],
      camera: closeCamera(STAGE_X.qkv_rope, 4.8, compareZ, 1.7),
    },
    {
      id: 'gqa_kv',
      index: 3,
      title: 'Grouped-Query Sharing & KV Cache',
      shortLabel: 'GQA 8:2 & KV Cache',
      accent: 'teal',
      stageGroup: 'Attention',
      summary: isDecode
        ? `The new K and V slices append to the cache (now ${kv} positions). Groups of 4 query heads share each cached KV bank, avoiding redundant key/value storage.`
        : `Each KV bank stores keys and values for all ${kv} prompt positions. Four query heads share each KV head (8Q : 2KV) to cut cache footprint 4×.`,
      formulaText: 'K_cache ← concat(K_past, K_new),  head h reads KV[⌊h/4⌋]',
      shapeSummary: `KV cache [${kv} × ${kvHeads} × ${headDim}]`,
      inputSteps: ['qkv_rope'],
      camera: closeCamera(STAGE_X.gqa_kv, 4.8, compareZ, 1.5),
    },
    {
      id: 'causal_attn',
      index: 4,
      title: 'Causal Masked Attention',
      shortLabel: 'Causal Attention',
      accent: 'blue',
      stageGroup: 'Attention',
      summary: isDecode
        ? `Query "on" (pos 3) scores against all ${kv} cached keys and normalizes via softmax—seeing the entire prefix plus itself.`
        : 'Each query scores keys up to its own position (including the diagonal). Future columns above the diagonal are masked to −∞ before softmax.',
      formulaText: 'A = softmax((Q · K^T) / √d_h + M_causal)',
      shapeSummary: `Weights [${q} × ${qHeads} × ${kv}]`,
      inputSteps: ['gqa_kv'],
      camera: closeCamera(STAGE_X.causal_attn, 5.2, compareZ, 1.8),
    },
    {
      id: 'context_out',
      index: 5,
      title: 'Value Mixing & Output Projection',
      shortLabel: 'Context & W_o',
      accent: 'blue',
      stageGroup: 'Attention',
      summary: 'Attention weights form a weighted blend of cached Value vectors per head. All 8 heads concatenate and project through W_o back to model width.',
      formulaText: 'O = concat_h(A_h · V_h) · W_o',
      shapeSummary: `[${q} × ${qHeads} × ${headDim}] → [${q} × ${modelDim}]`,
      inputSteps: ['causal_attn', 'gqa_kv'],
      camera: closeCamera(STAGE_X.context_out, 4.6, compareZ, 1.6),
    },
    {
      id: 'residual_1',
      index: 6,
      title: 'Pre-Norm Residual Addition',
      shortLabel: 'Residual Add 1',
      accent: 'ochre',
      stageGroup: 'Attention',
      summary: 'Each token keeps its original features and adds the information gathered from earlier positions and itself.',
      formulaText: 'x_mid = x_in + Attn(RMSNorm(x_in))',
      shapeSummary: `[${q} × ${modelDim}] updated residual`,
      inputSteps: ['embedding', 'context_out'],
      camera: closeCamera(STAGE_X.residual_1, 5.0, compareZ, 1.9),
    },
    {
      id: 'ffn_norm',
      index: 7,
      title: 'FFN Pre-Norm (RMSNorm)',
      shortLabel: 'FFN Pre-Norm',
      accent: 'slate',
      stageGroup: 'Feed-Forward',
      summary: 'A second RMSNorm stabilizes activations before the feed-forward stage while the residual stream again splits around the sub-layer.',
      formulaText: 'z = (x_mid / RMS(x_mid)) ⊙ g_ffn',
      shapeSummary: `[${q} × ${modelDim}] normalized for FFN`,
      inputSteps: ['residual_1'],
      camera: closeCamera(STAGE_X.ffn_norm, 4.4, compareZ, 1.6),
    },
    {
      id: 'ffn_block',
      index: 8,
      title: ffnTitle,
      shortLabel: mode === 'dense' ? 'Dense SwiGLU' : mode === 'moe' ? 'MoE 16 + Shared' : 'Dense vs MoE FFN',
      accent: 'ochre',
      stageGroup: 'Feed-Forward',
      summary: ffnSummary,
      formulaText: ffnFormula,
      shapeSummary: ffnShape,
      inputSteps: ['ffn_norm'],
      camera: closeCamera(STAGE_X.ffn_block, mode === 'compare' ? 7.8 : 5.4, mode === 'compare' ? 16.5 : 11.4, 1.8),
    },
    {
      id: 'residual_2',
      index: 9,
      title: `Residual Add & Layer Stack (×${layers})`,
      shortLabel: `Residual & Stack (×${layers})`,
      accent: 'ochre',
      stageGroup: 'Feed-Forward',
      summary: `The FFN output adds back into the residual stream, completing Layer 0. Layers 1 through ${layers - 1} repeat the same pre-norm attention + FFN pattern.`,
      formulaText: 'x_out = x_mid + FFN(RMSNorm(x_mid))',
      shapeSummary: `${layers} stacked decoder blocks · [${q} × ${modelDim}]`,
      inputSteps: ['residual_1', 'ffn_block'],
      camera: closeCamera(STAGE_X.residual_2, 6.2, mode === 'compare' ? 16.0 : 12.6, 2.0),
    },
    {
      id: 'lm_head',
      index: 10,
      title: 'Final RMSNorm & LM Head',
      shortLabel: 'Final Norm & Logits',
      accent: 'slate',
      stageGroup: 'Output',
      summary: `After Layer ${layers - 1}, a final RMSNorm scales the last active position (pos ${kv - 1}) and projects it against the vocabulary matrix to produce one score per word.`,
      formulaText: 'logits = RMSNorm(x_final[last]) · W_lm',
      shapeSummary: `[1 × ${modelDim}] → [16 vocab logits]`,
      inputSteps: ['residual_2'],
      camera: closeCamera(STAGE_X.lm_head, 4.6, compareZ, 1.7),
    },
    {
      id: 'probabilities',
      index: 11,
      title: 'Next-Token Distribution',
      shortLabel: 'Next Token',
      accent: 'blue',
      stageGroup: 'Output',
      summary: isDecode
        ? 'Softmax converts vocabulary logits into probabilities, predicting "the" next—which can feed back into the next cached decode step.'
        : 'Softmax converts vocabulary logits into probabilities, predicting "on" next. In decode mode, "on" loops back as the sole new query token.',
      formulaText: 'p[v] = exp(logits[v]) / Σ exp(logits)',
      shapeSummary: 'Five illustrative next-token probabilities',
      inputSteps: ['lm_head'],
      camera: closeCamera(STAGE_X.probabilities, 4.8, compareZ, 1.8),
    },
  ]
}
