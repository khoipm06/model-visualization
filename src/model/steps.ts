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
    ? 'The feed-forward network (FFN) uses the same weights for every token. Its Swish-gated linear unit (SwiGLU) learns how much of each feature to keep.'
    : mode === 'moe'
      ? `In a mixture of experts (MoE), each expert is a feed-forward network. A router picks ${moeTopK} of ${moeExperts} experts per token and combines their outputs with a shared expert.`
      : `The dense feed-forward network (FFN) uses all ${denseFfnDim} features for each token. A mixture of experts (MoE) selects ${moeTopK} of ${moeExperts} networks per token and adds a shared network.`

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
      title: isDecode ? 'Embedding the next token' : 'From text to numbers',
      shortLabel: 'Token Embeddings',
      accent: 'slate',
      stageGroup: 'Input',
      summary: isDecode
        ? `Decode adds one token, “on”. The model looks up its embedding, a list of ${modelDim} numbers. It reuses saved keys and values (KV) for “The cat sat”.`
        : `What comes after “The cat sat”? During prefill, the model reads the whole prompt. Each piece of text, or token, gets an embedding made of ${modelDim} learned numbers.`,
      formulaText: 'X[t] = E[token_id[t]]',
      shapeSummary: `${q} token${q === 1 ? '' : 's'} × ${modelDim} numbers per token`,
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
      summary: 'Root mean square normalization (RMSNorm) rescales each token’s numbers before attention compares tokens. A separate path keeps the original numbers for later.',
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
      summary: 'A query (Q) describes what to look for, a key (K) what to match, and a value (V) what to share. Rotary position embeddings (RoPE) rotate queries and keys so their match reflects distance.',
      formulaText: 'Q = RoPE(x_norm · W_q, pos)\nK = RoPE(x_norm · W_k, pos)\nV = x_norm · W_v',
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
      summary: `Grouped-query attention (GQA) lets ${qHeads / kvHeads} query heads share one set of keys and values (KV). Each head computes its own matches. The KV cache saves these keys and values for later tokens.`,
      formulaText: `Query head h → KV head ⌊h / ${qHeads / kvHeads}⌋`,
      shapeSummary: `Keys and values each [${kv} × ${kvHeads} × ${headDim}]`,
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
        ? `The query for “on” can match all ${kv} keys, including its own. Softmax turns the match scores into weights that sum to one.`
        : 'A token can attend to itself and earlier tokens. A mask blocks future tokens, then softmax turns the remaining match scores into weights that sum to one.',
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
      summary: `Each attention head mixes values according to its weights. The model joins the ${qHeads} results and uses a learned matrix (W_o) to turn them into ${modelDim} numbers per token.`,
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
      summary: 'A residual connection adds the attention result to the original token vector. Each token now carries information from the text it could see.',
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
      summary: 'The feed-forward network (FFN) transforms each token separately. Root mean square normalization (RMSNorm) rescales its input while a copy bypasses the network.',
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
      summary: `The feed-forward network (FFN) adds its result to the saved input. This completes layer 0. The next ${layers - 1} layers repeat attention and feed-forward processing with their own weights.`,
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
      summary: `After ${layers} layers, the model rescales the last token’s vector. The language model (LM) head converts it into a score, called a logit, for each possible next token.`,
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
      summary: 'Softmax turns the raw scores (logits) into probabilities that sum to one across the vocabulary. The model can choose a token and feed it back in to continue the text.',
      formulaText: 'p[v] = exp(logits[v]) / Σ exp(logits)',
      shapeSummary: 'Top 5 of 16 possible next tokens',
      inputSteps: ['lm_head'],
      camera: closeCamera(STAGE_X.probabilities, 4.8, compareZ, 1.8),
    },
  ]
}
