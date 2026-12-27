import type { ArchitectureProfile, LayerKind } from './catalog.ts'
import { estimateProfileMemory } from './estimator.ts'

const SUPPORTED_FAMILIES = new Set([
  'llama',
  'qwen3',
  'qwen3_moe',
  'qwen3_5_text',
  'qwen3_5_moe_text',
  'qwen4_moe_text',
])

function requireInt(obj: Record<string, unknown>, field: string, max = 16777216, fallback?: unknown): number {
  const val = obj[field] === undefined ? fallback : obj[field]
  if (typeof val !== 'number' || !Number.isSafeInteger(val) || val < 1 || val > max) {
    throw new Error(`Invalid "${field}": expected an integer between 1 and ${max}.`)
  }
  return val
}

function optionalBool(obj: Record<string, unknown>, field: string, fallback = false): boolean {
  const val = obj[field]
  if (val === undefined || val === null) return fallback
  if (typeof val !== 'boolean') {
    throw new Error(`Invalid "${field}": expected a boolean, received ${JSON.stringify(val)}.`)
  }
  return val
}

/**
 * Validate and import a local Hugging Face config.json independently of weights.
 * Rejects malformed schemas, unsupported families, sliding windows, non-divisible GQA heads,
 * and integer overflow before allocation or rendering.
 */
export function importConfigJson(rawText: string, fileLabel = 'Local config.json'): ArchitectureProfile {
  let parsed: unknown
  try {
    parsed = JSON.parse(rawText)
  } catch (err) {
    throw new Error(`Malformed JSON: ${err instanceof Error ? err.message : String(err)}`)
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('Config root must be a JSON object.')
  }
  const root = parsed as Record<string, unknown>
  const cfg = (root.text_config && typeof root.text_config === 'object' && !Array.isArray(root.text_config)
    ? root.text_config
    : root) as Record<string, unknown>

  const family = cfg.model_type
  if (typeof family !== 'string' || !SUPPORTED_FAMILIES.has(family)) {
    throw new Error(
      `Unsupported model_type "${String(family)}". Supported: llama, qwen3, qwen3_moe, qwen3_5_text, qwen3_5_moe_text, qwen4_moe_text.`,
    )
  }

  const useSlidingWindow = optionalBool(cfg, 'use_sliding_window', false)
  if (useSlidingWindow || (cfg.sliding_window !== undefined && cfg.sliding_window !== null)) {
    throw new Error('Sliding-window attention configs are not supported in first-release validation.')
  }

  const layers = requireInt(cfg, 'num_hidden_layers', 512)
  const hiddenSize = requireInt(cfg, 'hidden_size', 65536)
  const qHeads = requireInt(cfg, 'num_attention_heads', 1024)
  const kvHeads = requireInt(cfg, 'num_key_value_heads', qHeads, qHeads)
  if (qHeads % kvHeads !== 0) {
    throw new Error(`num_attention_heads (${qHeads}) must be divisible by num_key_value_heads (${kvHeads}).`)
  }
  const derivedHeadDim = hiddenSize / qHeads
  const headDim = requireInt(cfg, 'head_dim', 2048, Number.isInteger(derivedHeadDim) ? derivedHeadDim : undefined)
  if (headDim % 2 !== 0) {
    throw new Error(`head_dim (${headDim}) must be even for rotary embeddings.`)
  }
  const maxPos = requireInt(cfg, 'max_position_embeddings', 16777216)
  const vocabSize = requireInt(cfg, 'vocab_size', 2000000, 151936)
  const intermediateSize = requireInt(
    cfg,
    'intermediate_size',
    262144,
    cfg.moe_intermediate_size ?? hiddenSize * 4,
  )

  const isHybrid = family.endsWith('_text')
  let layerTypes: LayerKind[] = Array.from({ length: layers }, () => 'full_attention')
  if (isHybrid || cfg.layer_types !== undefined) {
    const rawTypes = cfg.layer_types
    if (!Array.isArray(rawTypes) || rawTypes.length !== layers) {
      throw new Error(`layer_types must be an array of length ${layers}.`)
    }
    layerTypes = rawTypes.map((t, idx) => {
      if (t === 'full_attention') return 'full_attention'
      if (isHybrid && t === 'linear_attention') return 'linear_attention'
      throw new Error(`Unsupported layer_types[${idx}]="${String(t)}" for ${family}.`)
    })
  }

  const hasDelta = layerTypes.includes('linear_attention')
  let linearKeyHeads: number | undefined
  let linearValueHeads: number | undefined
  let linearKeyDim: number | undefined
  let linearValueDim: number | undefined
  let linearConvKernel: number | undefined
  if (hasDelta) {
    linearKeyHeads = requireInt(cfg, 'linear_num_key_heads', 1024)
    linearValueHeads = requireInt(cfg, 'linear_num_value_heads', 1024)
    linearKeyDim = requireInt(cfg, 'linear_key_head_dim', 2048)
    linearValueDim = requireInt(cfg, 'linear_value_head_dim', 2048)
    linearConvKernel = requireInt(cfg, 'linear_conv_kernel_dim', 128)
    if (linearValueHeads % linearKeyHeads !== 0) {
      throw new Error(`linear_num_value_heads (${linearValueHeads}) must be divisible by linear_num_key_heads (${linearKeyHeads}).`)
    }
  }

  let numExperts: number | undefined
  let expertsPerToken: number | undefined
  let moeIntermediateSize: number | undefined
  let sharedExpertIntermediateSize: number | undefined
  if (family.includes('_moe')) {
    if (cfg.decoder_sparse_step !== undefined && cfg.decoder_sparse_step !== 1) {
      throw new Error('Mixed decoder_sparse_step != 1 is unsupported.')
    }
    if (cfg.mlp_only_layers !== undefined && (!Array.isArray(cfg.mlp_only_layers) || cfg.mlp_only_layers.length > 0)) {
      throw new Error('Mixed dense/MoE mlp_only_layers is unsupported.')
    }
    numExperts = requireInt(cfg, 'num_experts', 4096)
    expertsPerToken = requireInt(cfg, 'num_experts_per_tok', numExperts)
    moeIntermediateSize = requireInt(cfg, 'moe_intermediate_size', 65536, intermediateSize)
    if (cfg.shared_expert_intermediate_size !== undefined && cfg.shared_expert_intermediate_size !== null && cfg.shared_expert_intermediate_size !== 0) {
      sharedExpertIntermediateSize = requireInt(cfg, 'shared_expert_intermediate_size', 65536)
    } else {
      sharedExpertIntermediateSize = 0
    }
  }

  let indexerBudget: number | undefined
  let indexerCompressRatio: number | undefined
  let indexerHeads: number | undefined
  let indexerKvHeads: number | undefined
  let indexerHeadDim: number | undefined
  if (family === 'qwen4_moe_text') {
    indexerBudget = requireInt(cfg, 'indexer_budget', maxPos)
    indexerCompressRatio = requireInt(cfg, 'indexer_compress_ratio', indexerBudget)
    if (indexerBudget % indexerCompressRatio !== 0) {
      throw new Error('indexer_budget must be divisible by indexer_compress_ratio.')
    }
    indexerHeads = requireInt(cfg, 'indexer_n_heads', 256, 4)
    indexerKvHeads = requireInt(cfg, 'indexer_kv_heads', indexerHeads, 1)
    if (indexerHeads % indexerKvHeads !== 0) {
      throw new Error(`indexer_n_heads (${indexerHeads}) must be divisible by indexer_kv_heads (${indexerKvHeads}).`)
    }
    indexerHeadDim = requireInt(cfg, 'indexer_head_dim', 2048, 128)
  }

  const ropeParams = (cfg.rope_parameters && typeof cfg.rope_parameters === 'object'
    ? cfg.rope_parameters
    : {}) as Record<string, unknown>
  const rawRopeTheta = ropeParams.rope_theta ?? cfg.rope_theta
  let ropeBase = 10000
  if (rawRopeTheta !== undefined) {
    if (typeof rawRopeTheta !== 'number' || !Number.isFinite(rawRopeTheta) || rawRopeTheta <= 0) {
      throw new Error(`Invalid rope_theta "${String(rawRopeTheta)}": expected a finite positive number.`)
    }
    ropeBase = rawRopeTheta
  }
  const rawPartial = ropeParams.partial_rotary_factor ?? cfg.partial_rotary_factor
  let partialRotaryFactor = 1.0
  if (rawPartial !== undefined) {
    if (typeof rawPartial !== 'number' || !Number.isFinite(rawPartial) || rawPartial <= 0 || rawPartial > 1) {
      throw new Error(`Invalid partial_rotary_factor "${String(rawPartial)}": expected a number in (0, 1].`)
    }
    partialRotaryFactor = rawPartial
  }
  const rotaryDim = headDim * partialRotaryFactor
  if (!Number.isInteger(rotaryDim) || rotaryDim < 2 || rotaryDim % 2 !== 0) {
    throw new Error(
      `Invalid rotary dimension (${headDim} * ${partialRotaryFactor} = ${rotaryDim}): must be an even integer >= 2.`,
    )
  }
  const attnOutputGateFlag = optionalBool(cfg, 'attn_output_gate', false)
  const tieWordEmbeddings = cfg.tie_word_embeddings !== undefined
    ? optionalBool(cfg, 'tie_word_embeddings', false)
    : optionalBool(root, 'tie_word_embeddings', false)
  let rmsNormEps = 1e-6
  if (cfg.rms_norm_eps !== undefined) {
    if (typeof cfg.rms_norm_eps !== 'number' || !Number.isFinite(cfg.rms_norm_eps) || cfg.rms_norm_eps <= 0) {
      throw new Error(`Invalid rms_norm_eps "${String(cfg.rms_norm_eps)}": expected a finite positive number.`)
    }
    rmsNormEps = cfg.rms_norm_eps
  }
  const deltaCount = layerTypes.filter((t) => t === 'linear_attention').length
  const fullCount = layers - deltaCount

  const profile: ArchitectureProfile = {
    id: `imported-${family}-${layers}l-${hiddenSize}d`,
    name: `${fileLabel} (${family})`,
    family: family as ArchitectureProfile['family'],
    source: 'imported-config',
    executionSupport: 'metadata-only',
    revision: `Local import (${String(root.transformers_version ?? cfg.transformers_version ?? 'local config.json')})`,
    revisionVerified: false,
    sourceLinks: {},
    layers,
    layerTypes,
    patternSummary: deltaCount > 0
      ? `${layers}L Hybrid (${deltaCount} DeltaNet + ${fullCount} Full Attention)`
      : `${layers} × Full Attention`,
    hiddenSize,
    intermediateSize,
    vocabSize,
    maxPositionEmbeddings: maxPos,
    qHeads,
    kvHeads,
    headDim,
    rmsNormEps,
    ropeBase,
    partialRotaryFactor,
    ropeScalingLabel: partialRotaryFactor < 1 ? `Partial RoPE (${Math.round(partialRotaryFactor * 100)}% dims)` : 'Standard RoPE',
    rotaryPairing: family === 'llama' ? 'Interleaved pairs' : 'Split-half / MRoPE',
    qkNorm: family.startsWith('qwen'),
    attnOutputGate: cfg.output_gate_type ? String(cfg.output_gate_type) : attnOutputGateFlag ? 'gated' : null,
    weightOrientation: '[out_features, in_features] (nn.Linear)',
    defaultDtype: (cfg.dtype === 'float16' || cfg.torch_dtype === 'float16') ? 'fp16' : 'bf16',
    tieWordEmbeddings,
    linearKeyHeads,
    linearValueHeads,
    linearKeyDim,
    linearValueDim,
    linearConvKernel,
    linearStateDtype: hasDelta ? 'fp32' : undefined,
    numExperts,
    expertsPerToken,
    moeIntermediateSize,
    sharedExpertIntermediateSize,
    routingContract: numExperts
      ? `Top-${expertsPerToken} of ${numExperts} routed experts${sharedExpertIntermediateSize ? ` + shared (${sharedExpertIntermediateSize})` : ''}.`
      : undefined,
    indexerBudget,
    indexerCompressRatio,
    indexerHeads,
    indexerKvHeads,
    indexerHeadDim,
  }

  const check = estimateProfileMemory(profile, maxPos, 1)
  if (!Number.isSafeInteger(check.totalParams) || !Number.isSafeInteger(check.activeParamsPerToken) ||
      !Number.isSafeInteger(check.weightStorageBytes) || !Number.isSafeInteger(check.totalStateBytes)) {
    throw new Error('Estimated parameter count, weight storage, or state size exceeds JavaScript safe integer precision.')
  }
  return profile
}
