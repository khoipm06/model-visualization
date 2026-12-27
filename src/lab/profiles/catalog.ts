import type { StorageDtype } from '../core/types.ts'

export type LayerKind = 'full_attention' | 'linear_attention'

export interface ArchitectureProfile {
  readonly id: string
  readonly name: string
  readonly family: 'llama' | 'qwen3' | 'qwen3_moe' | 'qwen3_5_text' | 'qwen3_5_moe_text' | 'qwen4_moe_text'
  readonly source: 'bundled-verified' | 'imported-config'
  readonly executionSupport: 'metadata-only'
  readonly revision: string
  readonly revisionVerified: boolean
  readonly sourceLinks: Readonly<Record<string, string>>
  readonly layers: number
  readonly layerTypes: readonly LayerKind[]
  readonly patternSummary: string
  readonly hiddenSize: number
  readonly intermediateSize: number
  readonly vocabSize: number
  readonly maxPositionEmbeddings: number
  readonly qHeads: number
  readonly kvHeads: number
  readonly headDim: number
  readonly rmsNormEps: number
  readonly ropeBase: number
  readonly partialRotaryFactor: number
  readonly ropeScalingLabel: string
  readonly rotaryPairing: string
  readonly qkNorm: boolean
  readonly attnOutputGate: string | null
  readonly weightOrientation: string
  readonly defaultDtype: StorageDtype
  readonly tieWordEmbeddings: boolean
  // Gated DeltaNet hybrid fields
  readonly linearKeyHeads?: number
  readonly linearValueHeads?: number
  readonly linearKeyDim?: number
  readonly linearValueDim?: number
  readonly linearConvKernel?: number
  readonly linearStateDtype?: StorageDtype
  // MoE fields
  readonly numExperts?: number
  readonly expertsPerToken?: number
  readonly moeIntermediateSize?: number
  readonly sharedExpertIntermediateSize?: number
  readonly routingContract?: string
  // Qwen4 sparse attention indexer fields
  readonly indexerBudget?: number
  readonly indexerCompressRatio?: number
  readonly indexerHeads?: number
  readonly indexerKvHeads?: number
  readonly indexerHeadDim?: number
  readonly pleLayerIds?: readonly number[]
}

function makePattern(pattern: string): LayerKind[] {
  return Array.from(pattern, (ch) => (ch === 'D' ? 'linear_attention' : 'full_attention'))
}

const HYBRID_40 = 'DDDA'.repeat(10)

export const ARCHITECTURE_PROFILES: readonly ArchitectureProfile[] = Object.freeze<ArchitectureProfile[]>([
  {
    id: 'llama-3.1-8b',
    name: 'Llama 3.1 8B',
    family: 'llama',
    source: 'bundled-verified',
    executionSupport: 'metadata-only',
    revision: 'meta-llama/llama-models (Llama 3.1 release)',
    revisionVerified: true,
    sourceLinks: {
      Architecture: 'https://github.com/meta-llama/llama-models/blob/main/models/sku_list.py',
      Reference: 'https://github.com/meta-llama/llama-models/blob/main/models/llama3/reference_impl/model.py',
    },
    layers: 32,
    layerTypes: makePattern('A'.repeat(32)),
    patternSummary: '32 × Full GQA Attention (A×32)',
    hiddenSize: 4096,
    intermediateSize: 14336,
    vocabSize: 128256,
    maxPositionEmbeddings: 131072,
    qHeads: 32,
    kvHeads: 8,
    headDim: 128,
    rmsNormEps: 1e-5,
    ropeBase: 500000,
    partialRotaryFactor: 1.0,
    ropeScalingLabel: 'llama3 (factor 8.0, low 1.0, high 4.0)',
    rotaryPairing: 'Interleaved complex pairs (2j, 2j+1)',
    qkNorm: false,
    attnOutputGate: null,
    weightOrientation: '[out_features, in_features] (nn.Linear)',
    defaultDtype: 'bf16',
    tieWordEmbeddings: false,
  },
  {
    id: 'llama-3.2-3b',
    name: 'Llama 3.2 3B',
    family: 'llama',
    source: 'bundled-verified',
    executionSupport: 'metadata-only',
    revision: 'meta-llama/llama-models (Llama 3.2 release)',
    revisionVerified: true,
    sourceLinks: {
      Architecture: 'https://github.com/meta-llama/llama-models/blob/main/models/sku_list.py',
      Reference: 'https://github.com/meta-llama/llama-models/blob/main/models/llama3/reference_impl/model.py',
    },
    layers: 28,
    layerTypes: makePattern('A'.repeat(28)),
    patternSummary: '28 × Full GQA Attention (A×28)',
    hiddenSize: 3072,
    intermediateSize: 8192,
    vocabSize: 128256,
    maxPositionEmbeddings: 131072,
    qHeads: 24,
    kvHeads: 8,
    headDim: 128,
    rmsNormEps: 1e-5,
    ropeBase: 500000,
    partialRotaryFactor: 1.0,
    ropeScalingLabel: 'llama3 (factor 32.0)',
    rotaryPairing: 'Interleaved complex pairs (2j, 2j+1)',
    qkNorm: false,
    attnOutputGate: null,
    weightOrientation: '[out_features, in_features] (nn.Linear)',
    defaultDtype: 'bf16',
    tieWordEmbeddings: true,
  },
  {
    id: 'qwen3-8b',
    name: 'Qwen3-8B',
    family: 'qwen3',
    source: 'bundled-verified',
    executionSupport: 'metadata-only',
    revision: 'b968826d9c46dd6066d109eabc6255188de91218',
    revisionVerified: true,
    sourceLinks: {
      'Pinned config.json': 'https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json',
      'Model card': 'https://huggingface.co/Qwen/Qwen3-8B',
    },
    layers: 36,
    layerTypes: makePattern('A'.repeat(36)),
    patternSummary: '36 × Full GQA Attention + QK-Norm (A×36)',
    hiddenSize: 4096,
    intermediateSize: 12288,
    vocabSize: 151936,
    maxPositionEmbeddings: 40960,
    qHeads: 32,
    kvHeads: 8,
    headDim: 128,
    rmsNormEps: 1e-6,
    ropeBase: 1000000,
    partialRotaryFactor: 1.0,
    ropeScalingLabel: 'none (standard RoPE)',
    rotaryPairing: 'Split-half rotate_half (i, i + d/2)',
    qkNorm: true,
    attnOutputGate: null,
    weightOrientation: '[out_features, in_features] (nn.Linear)',
    defaultDtype: 'bf16',
    tieWordEmbeddings: false,
  },
  {
    id: 'qwen3-30b-a3b',
    name: 'Qwen3-30B-A3B',
    family: 'qwen3_moe',
    source: 'bundled-verified',
    executionSupport: 'metadata-only',
    revision: 'ad44e777bcd18fa416d9da3bd8f70d33ebb85d39',
    revisionVerified: true,
    sourceLinks: {
      'Pinned config.json': 'https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/config.json',
      'Model card': 'https://huggingface.co/Qwen/Qwen3-30B-A3B',
    },
    layers: 48,
    layerTypes: makePattern('A'.repeat(48)),
    patternSummary: '48 × Full GQA + 128-Expert MoE (A×48)',
    hiddenSize: 2048,
    intermediateSize: 6144,
    vocabSize: 151936,
    maxPositionEmbeddings: 40960,
    qHeads: 32,
    kvHeads: 4,
    headDim: 128,
    rmsNormEps: 1e-6,
    ropeBase: 1000000,
    partialRotaryFactor: 1.0,
    ropeScalingLabel: 'none (standard RoPE)',
    rotaryPairing: 'Split-half rotate_half (i, i + d/2)',
    qkNorm: true,
    attnOutputGate: null,
    weightOrientation: '[out_features, in_features] (nn.Linear)',
    defaultDtype: 'bf16',
    tieWordEmbeddings: false,
    numExperts: 128,
    expertsPerToken: 8,
    moeIntermediateSize: 768,
    sharedExpertIntermediateSize: 0,
    routingContract: 'Top-8 of 128 routed experts, norm_topk_prob=true, no shared expert.',
  },
  {
    id: 'qwen3.5-35b-a3b',
    name: 'Qwen3.5-35B-A3B',
    family: 'qwen3_5_moe_text',
    source: 'bundled-verified',
    executionSupport: 'metadata-only',
    revision: '2508b2437e382c605eb0fc52b83f5545960f6b4a',
    revisionVerified: true,
    sourceLinks: {
      'Pinned config.json': 'https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/2508b2437e382c605eb0fc52b83f5545960f6b4a/config.json',
      'Model card': 'https://huggingface.co/Qwen/Qwen3.5-35B-A3B',
    },
    layers: 40,
    layerTypes: makePattern(HYBRID_40),
    patternSummary: '40L Hybrid (DDDA×10: 30 Gated DeltaNet + 10 Full GQA)',
    hiddenSize: 2048,
    intermediateSize: 512,
    vocabSize: 248320,
    maxPositionEmbeddings: 262144,
    qHeads: 16,
    kvHeads: 2,
    headDim: 256,
    rmsNormEps: 1e-6,
    ropeBase: 10000000,
    partialRotaryFactor: 0.25,
    ropeScalingLabel: 'MRoPE interleaved [11, 11, 10], 25% rotated (64 of 256 dims)',
    rotaryPairing: 'Partial MRoPE interleaved (first 64 dims)',
    qkNorm: true,
    attnOutputGate: 'gated (attn_output_gate=true)',
    weightOrientation: '[out_features, in_features] (nn.Linear)',
    defaultDtype: 'bf16',
    tieWordEmbeddings: false,
    linearKeyHeads: 16,
    linearValueHeads: 32,
    linearKeyDim: 128,
    linearValueDim: 128,
    linearConvKernel: 4,
    linearStateDtype: 'fp32',
    numExperts: 256,
    expertsPerToken: 8,
    moeIntermediateSize: 512,
    sharedExpertIntermediateSize: 512,
    routingContract: 'Top-8 of 256 routed experts (dim 512) + 1 always-active shared expert (dim 512).',
  },
  {
    id: 'qwen3.6-35b-a3b',
    name: 'Qwen3.6-35B-A3B',
    family: 'qwen3_5_moe_text',
    source: 'bundled-verified',
    executionSupport: 'metadata-only',
    revision: '345d467b117d1fd5eda9b879a5988de9ae5f47a7',
    revisionVerified: true,
    sourceLinks: {
      'Pinned config.json': 'https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/config.json',
      'Model card': 'https://huggingface.co/Qwen/Qwen3.6-35B-A3B',
    },
    layers: 40,
    layerTypes: makePattern(HYBRID_40),
    patternSummary: '40L Hybrid (DDDA×10: 30 Gated DeltaNet + 10 Full GQA)',
    hiddenSize: 2048,
    intermediateSize: 512,
    vocabSize: 248320,
    maxPositionEmbeddings: 262144,
    qHeads: 16,
    kvHeads: 2,
    headDim: 256,
    rmsNormEps: 1e-6,
    ropeBase: 10000000,
    partialRotaryFactor: 0.25,
    ropeScalingLabel: 'MRoPE interleaved [11, 11, 10], 25% rotated (64 of 256 dims)',
    rotaryPairing: 'Partial MRoPE interleaved (first 64 dims)',
    qkNorm: true,
    attnOutputGate: 'gated (attn_output_gate=true)',
    weightOrientation: '[out_features, in_features] (nn.Linear)',
    defaultDtype: 'bf16',
    tieWordEmbeddings: false,
    linearKeyHeads: 16,
    linearValueHeads: 32,
    linearKeyDim: 128,
    linearValueDim: 128,
    linearConvKernel: 4,
    linearStateDtype: 'fp32',
    numExperts: 256,
    expertsPerToken: 8,
    moeIntermediateSize: 512,
    sharedExpertIntermediateSize: 512,
    routingContract: 'Top-8 of 256 routed experts (dim 512) + 1 always-active shared expert (dim 512).',
  },
  {
    id: 'qwen4-35b-a3b',
    name: 'Qwen4-35B-A3B',
    family: 'qwen4_moe_text',
    source: 'bundled-verified',
    executionSupport: 'metadata-only',
    revision: 'c93e56b88723044caa5fb44d752795e41f7a0cc8',
    revisionVerified: true,
    sourceLinks: {
      'Pinned config.json': 'https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json',
      'Model card': 'https://huggingface.co/Qwen/Qwen4-35B-A3B',
    },
    layers: 40,
    layerTypes: makePattern(HYBRID_40),
    patternSummary: '40L Sparse/Hybrid (DDDA×10 + 1M ctx Sparse Indexer)',
    hiddenSize: 2048,
    intermediateSize: 512,
    vocabSize: 248320,
    maxPositionEmbeddings: 1048576,
    qHeads: 16,
    kvHeads: 2,
    headDim: 256,
    rmsNormEps: 1e-6,
    ropeBase: 10000000,
    partialRotaryFactor: 0.25,
    ropeScalingLabel: 'MRoPE interleaved [11, 11, 10], 25% rotated, 1M context',
    rotaryPairing: 'Partial MRoPE interleaved (first 64 dims)',
    qkNorm: true,
    attnOutputGate: 'sigmoid (output_gate_type=sigmoid)',
    weightOrientation: '[out_features, in_features] (nn.Linear)',
    defaultDtype: 'bf16',
    tieWordEmbeddings: false,
    linearKeyHeads: 16,
    linearValueHeads: 32,
    linearKeyDim: 128,
    linearValueDim: 128,
    linearConvKernel: 4,
    linearStateDtype: 'fp32',
    numExperts: 256,
    expertsPerToken: 8,
    moeIntermediateSize: 512,
    sharedExpertIntermediateSize: 512,
    routingContract: 'Top-8 of 256 routed experts + shared expert (dim 512); sparse indexer selects KV groups without eviction.',
    indexerBudget: 2048,
    indexerCompressRatio: 4,
    indexerHeads: 4,
    indexerKvHeads: 1,
    indexerHeadDim: 128,
    pleLayerIds: [2],
  },
])

export function getArchitectureProfile(id: string): ArchitectureProfile | undefined {
  return ARCHITECTURE_PROFILES.find((p) => p.id === id)
}
