import type { ProvenanceKind, StorageDtype } from '../core/types.ts'
import { dtypeByteSize } from '../hardware/profiles.ts'
import type { ArchitectureProfile } from './catalog.ts'

export interface ProfileMemoryEstimate {
  readonly provenance: ProvenanceKind
  readonly contextLength: number
  readonly batchSize: number
  readonly weightDtype: StorageDtype
  readonly kvDtype: StorageDtype
  readonly attentionLayers: number
  readonly deltaNetLayers: number
  readonly totalParams: number
  readonly activeParamsPerToken: number
  readonly paramEstimateScopeNote: string
  readonly weightStorageBytes: number
  readonly activeWeightReadBytesPerToken: number
  readonly kvPerTokenPerBatchBytes: number
  readonly retainedKvBytes: number
  readonly recurrentMatrixStateBytes: number
  readonly convStateBytes: number
  readonly sparseIndexStateBytes: number
  readonly totalStateBytes: number
  readonly selectedKvPositionsPerStep: number
  readonly selectedKvReadBytesPerStep: number
  readonly workspaceBytes: number
  readonly sparseEvictionNote: string | null
}

export function estimateProfileMemory(
  profile: ArchitectureProfile,
  contextLength: number,
  batchSize = 1,
  weightDtype: StorageDtype = profile.defaultDtype,
  kvDtype: StorageDtype = 'bf16',
): ProfileMemoryEstimate {
  const ctx = Math.max(1, Math.min(contextLength, profile.maxPositionEmbeddings))
  const batch = Math.max(1, Math.min(batchSize, 256))
  const attnLayers = profile.layerTypes.filter((t) => t === 'full_attention').length
  const deltaLayers = profile.layerTypes.length - attnLayers
  const d = profile.hiddenSize
  const wBytes = dtypeByteSize(weightDtype)
  const kvBytes = dtypeByteSize(kvDtype)

  // Core text backbone parameter estimate (explicitly accounts for attn_output_gate & DeltaNet in_proj_z)
  const embedParams = profile.vocabSize * d
  const lmParams = profile.tieWordEmbeddings ? 0 : profile.vocabSize * d
  const qProjFactor = profile.attnOutputGate ? 2 : 1 // Qwen3.5/3.6/4 doubled Q projection for output gate
  const qProj = d * profile.qHeads * profile.headDim * qProjFactor
  const kvProj = 2 * d * profile.kvHeads * profile.headDim
  const oProj = profile.qHeads * profile.headDim * d
  const attnPerLayer = qProj + kvProj + oProj + 2 * d

  let deltaPerLayer = 0
  if (deltaLayers > 0) {
    const kTotal = (profile.linearKeyHeads ?? 16) * (profile.linearKeyDim ?? 128)
    const vTotal = (profile.linearValueHeads ?? 32) * (profile.linearValueDim ?? 128)
    // in_proj_qkv + in_proj_z (output gate) + out_proj + depthwise conv + decay/beta gates
    deltaPerLayer =
      d * (2 * kTotal + vTotal) +
      d * vTotal +
      vTotal * d +
      (profile.linearConvKernel ?? 4) * (2 * kTotal + vTotal) +
      2 * d * (profile.linearValueHeads ?? 32)
  }

  let ffnTotalPerLayer: number
  let ffnActivePerLayer: number
  if (profile.numExperts && profile.expertsPerToken && profile.moeIntermediateSize) {
    const router = d * profile.numExperts
    const oneExpert = 3 * d * profile.moeIntermediateSize
    const shared = (profile.sharedExpertIntermediateSize ?? 0) > 0
      ? 3 * d * (profile.sharedExpertIntermediateSize ?? 0)
      : 0
    ffnTotalPerLayer = router + profile.numExperts * oneExpert + shared
    ffnActivePerLayer = router + profile.expertsPerToken * oneExpert + shared
  } else {
    ffnTotalPerLayer = 3 * d * profile.intermediateSize
    ffnActivePerLayer = ffnTotalPerLayer
  }

  const totalParams =
    embedParams + lmParams + attnLayers * attnPerLayer + deltaLayers * deltaPerLayer + profile.layers * ffnTotalPerLayer
  const activeParamsPerToken =
    embedParams + lmParams + attnLayers * attnPerLayer + deltaLayers * deltaPerLayer + profile.layers * ffnActivePerLayer

  const omitted: string[] = []
  if (profile.pleLayerIds && profile.pleLayerIds.length > 0) omitted.push('PLE/n-gram tables')
  if (profile.family.includes('3_5') || profile.family.includes('qwen4')) omitted.push('vision tower & MTP head')
  const paramEstimateScopeNote = omitted.length
    ? `Text backbone estimate (includes ${profile.attnOutputGate ? 'attn output gate, ' : ''}${deltaLayers > 0 ? 'DeltaNet in_proj_z, ' : ''}MoE/FFN); excludes ${omitted.join(' & ')}.`
    : 'Core text decoder backbone analytical parameter estimate.'

  const kvPerTokenPerBatchBytes = attnLayers * 2 * profile.kvHeads * profile.headDim * kvBytes
  const retainedKvBytes = batch * ctx * kvPerTokenPerBatchBytes

  const ssmBytes = dtypeByteSize(profile.linearStateDtype ?? 'fp32')
  const recurrentMatrixStateBytes = deltaLayers > 0
    ? batch * deltaLayers * (profile.linearValueHeads ?? 0) * (profile.linearKeyDim ?? 0) * (profile.linearValueDim ?? 0) * ssmBytes
    : 0
  const convStateBytes = deltaLayers > 0
    ? batch * deltaLayers * (profile.linearConvKernel ?? 0) *
      (2 * (profile.linearKeyHeads ?? 0) * (profile.linearKeyDim ?? 0) +
        (profile.linearValueHeads ?? 0) * (profile.linearValueDim ?? 0)) * 2
    : 0

  let sparseIndexStateBytes = 0
  let selectedKvPositionsPerStep = ctx
  let sparseEvictionNote: string | null = null
  if (profile.indexerBudget && profile.indexerCompressRatio) {
    const groups = Math.ceil(ctx / profile.indexerCompressRatio)
    sparseIndexStateBytes =
      batch * attnLayers * groups * (profile.indexerKvHeads ?? 1) * (profile.indexerHeadDim ?? 128) * 2
    selectedKvPositionsPerStep = Math.min(ctx, profile.indexerBudget + (ctx % profile.indexerCompressRatio))
    sparseEvictionNote =
      `Sparse indexer selects ${selectedKvPositionsPerStep.toLocaleString()} of ${ctx.toLocaleString()} positions per decode read ` +
      `(budget ${profile.indexerBudget}, compress ratio ${profile.indexerCompressRatio}). Sparse selection alone implies NO KV eviction: all ${ctx.toLocaleString()} KV positions remain retained.`
  }

  const selectedKvReadBytesPerStep = batch * selectedKvPositionsPerStep * kvPerTokenPerBatchBytes
  const workspaceBytes = batch * (4 * d * 4 + profile.qHeads * selectedKvPositionsPerStep * 4)

  return {
    provenance: 'derived-analytic',
    contextLength: ctx,
    batchSize: batch,
    weightDtype,
    kvDtype,
    attentionLayers: attnLayers,
    deltaNetLayers: deltaLayers,
    totalParams,
    activeParamsPerToken,
    paramEstimateScopeNote,
    weightStorageBytes: Math.round(totalParams * wBytes),
    activeWeightReadBytesPerToken: Math.round(activeParamsPerToken * wBytes),
    kvPerTokenPerBatchBytes,
    retainedKvBytes,
    recurrentMatrixStateBytes,
    convStateBytes,
    sparseIndexStateBytes,
    totalStateBytes: retainedKvBytes + recurrentMatrixStateBytes + convStateBytes + sparseIndexStateBytes,
    selectedKvPositionsPerStep,
    selectedKvReadBytesPerStep,
    workspaceBytes,
    sparseEvictionNote,
  }
}

export interface SelectionMapping {
  readonly matched: boolean
  readonly targetLayer: number | null
  readonly targetLabel: string
  readonly reason: string
}

const ATTN_OPS = new Set([
  'q_proj', 'k_proj', 'v_proj', 'rope_q', 'rope_k', 'cache_k', 'cache_v',
  'scores', 'mask', 'attention', 'context', 'mute_head', 'o_proj',
])
const DENSE_FFN_OPS = new Set(['gate_proj', 'up_proj', 'silu', 'swiglu', 'down_proj'])

export function mapSelectionToProfile(
  op: string,
  layer: number | null,
  profile: ArchitectureProfile,
): SelectionMapping {
  if (layer === null) {
    const label =
      op === 'embed'
        ? `Embedding [${profile.vocabSize} × ${profile.hiddenSize}]`
        : op === 'final_norm'
          ? `Final RMSNorm [${profile.hiddenSize}] (eps=${profile.rmsNormEps})`
          : `Output Head [${profile.hiddenSize} × ${profile.vocabSize}]`
    return {
      matched: true,
      targetLayer: null,
      targetLabel: label,
      reason: `Matched to ${profile.name} ${label} (metadata-only; no miniature synthetic values shown).`,
    }
  }
  const mappedLayer = Math.min(layer, profile.layers - 1)
  const layerKind = profile.layerTypes[mappedLayer] ?? 'full_attention'

  if (ATTN_OPS.has(op) && layerKind === 'linear_attention') {
    const firstFull = profile.layerTypes.indexOf('full_attention')
    return {
      matched: false,
      targetLayer: mappedLayer,
      targetLabel: `Layer ${mappedLayer} (Gated DeltaNet linear_attention)`,
      reason: `Unmatched: "${op}" targets KV attention, but Layer ${mappedLayer} in ${profile.name} is Gated DeltaNet linear_attention (first full_attention layer is Layer ${firstFull}).`,
    }
  }
  const isMoeOp = op.startsWith('moe_') || op === 'router_logits'
  if (isMoeOp && !profile.numExperts) {
    return {
      matched: false,
      targetLayer: mappedLayer,
      targetLabel: `Layer ${mappedLayer} (Dense SwiGLU FFN)`,
      reason: `Unmatched: "${op}" is an MoE op, but ${profile.name} uses a dense SwiGLU FFN (${profile.intermediateSize}).`,
    }
  }
  if (op === 'moe_shared' && profile.numExperts && (profile.sharedExpertIntermediateSize ?? 0) === 0) {
    return {
      matched: false,
      targetLayer: mappedLayer,
      targetLabel: `Layer ${mappedLayer} (Routed-Only ${profile.numExperts}E MoE)`,
      reason: `Unmatched: "moe_shared" targets a shared expert, but ${profile.name} uses routed-only MoE (shared_expert_intermediate_size = 0).`,
    }
  }
  if (DENSE_FFN_OPS.has(op) && profile.numExperts) {
    return {
      matched: false,
      targetLayer: mappedLayer,
      targetLabel: `Layer ${mappedLayer} (${profile.numExperts}-Expert MoE FFN)`,
      reason: `Unmatched: "${op}" is a dense FFN op, whereas ${profile.name} routes tokens across ${profile.numExperts} sparse experts (top-${profile.expertsPerToken}).`,
    }
  }
  return {
    matched: true,
    targetLayer: mappedLayer,
    targetLabel: `Layer ${mappedLayer} (${layerKind === 'linear_attention' ? 'DeltaNet + ' : profile.indexerBudget ? 'Sparse attention + ' : 'Full GQA + '}${profile.numExperts ? `${profile.numExperts}E MoE` : 'Dense SwiGLU'})`,
    reason: `Matched to ${profile.name} Layer ${mappedLayer} metadata contract (analytical shapes & memory only).`,
  }
}
