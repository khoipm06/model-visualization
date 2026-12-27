import type { ModelConfig, MoeLayerSummary, ProvenanceKind, StorageDtype } from '../core/types.ts'
import { dtypeByteSize } from './profiles.ts'
import type { HardwareProfile } from './profiles.ts'

export interface KvAccounting {
  readonly provenance: ProvenanceKind
  readonly layers: number
  readonly kvHeads: number
  readonly headDim: number
  readonly tokens: number
  readonly batchSize: number
  readonly dtype: StorageDtype
  readonly payloadBytesPerToken: number
  readonly payloadBytesTotal: number
  readonly allocatorAlignmentBytes: number
  readonly allocatorOverheadBytes: number
  readonly physicalAllocatedBytes: number
}

export function computeKvAccounting(
  layers: number,
  kvHeads: number,
  headDim: number,
  tokens: number,
  batchSize = 1,
  dtype: StorageDtype = 'fp32',
  alignment = 256,
): KvAccounting {
  const elemBytes = dtypeByteSize(dtype)
  const payloadBytesPerToken = batchSize * layers * 2 * kvHeads * headDim * elemBytes
  const payloadBytesTotal = payloadBytesPerToken * tokens
  const singleBufferBytes = batchSize * tokens * kvHeads * headDim * elemBytes
  const alignedSingle = singleBufferBytes === 0 ? 0 : Math.ceil(singleBufferBytes / alignment) * alignment
  const physicalAllocatedBytes = layers * 2 * alignedSingle
  return {
    provenance: 'derived-analytic',
    layers,
    kvHeads,
    headDim,
    tokens,
    batchSize,
    dtype,
    payloadBytesPerToken,
    payloadBytesTotal,
    allocatorAlignmentBytes: alignment,
    allocatorOverheadBytes: physicalAllocatedBytes - payloadBytesTotal,
    physicalAllocatedBytes,
  }
}

export interface ExpertTransferEvent {
  readonly pass: number
  readonly layer: number
  readonly expert: number
  readonly outcome: 'hit' | 'cold-load' | 'evict-cold' | 'evict-reload' | 'stream-cold' | 'stream-reload'
  readonly evictedExpert: number | null
  readonly transferBytes: number
  readonly transferDurationUs: number
  readonly residentAfter: readonly number[]
}

export interface ResidencySimulation {
  readonly provenance: ProvenanceKind
  readonly policyLabel: string
  readonly slotsPerLayer: number
  readonly pinnedSharedBytes: number
  readonly routedCacheCapacityBytes: number
  readonly stagingCapacityBytes: number
  readonly expertBytesEach: number
  readonly lookups: number
  readonly hits: number
  readonly misses: number
  readonly coldLoads: number
  readonly reloads: number
  readonly evictions: number
  readonly hitRate: number | null
  readonly hitRateDisplay: string
  readonly transferBytes: number
  readonly totalTransferUs: number
  readonly computeBaselineUs: number
  readonly relativeTimePerToken: number | null
  readonly relativeTimeLabel: string
  readonly events: readonly ExpertTransferEvent[]
  readonly finalResidentByLayer: readonly (readonly number[])[]
}

/**
 * Simulate cold-start LRU routed expert residency per layer across passes.
 * Processes each distinct requested expert once per layer per pass in ascending order.
 * Shared experts are pinned separately and never evicted.
 * Capacity 0 streams through a temporary staging buffer with 0 hits and 0 evictions.
 */
export function simulateExpertCacheSequence(args: {
  readonly layerCount: number
  readonly requestsByPassLayer: readonly { readonly pass: number; readonly layer: number; readonly experts: readonly number[] }[]
  readonly slotsPerLayer: number
  readonly expertBytes: number
  readonly sharedExpertBytesPerLayer: number
  readonly hardware: HardwareProfile
  readonly computeBaselineUs: number
}): ResidencySimulation {
  const {
    layerCount,
    requestsByPassLayer,
    slotsPerLayer,
    expertBytes,
    sharedExpertBytesPerLayer,
    hardware,
    computeBaselineUs,
  } = args

  if (!Number.isInteger(slotsPerLayer) || slotsPerLayer < 0 || slotsPerLayer > 16) {
    throw new RangeError(`Expected slotsPerLayer in [0, 16], received ${slotsPerLayer}`)
  }

  // LRU list per layer: index 0 = least recently used, end = most recently used
  const lruByLayer: number[][] = Array.from({ length: layerCount }, () => [])
  // Track experts seen at least once per layer to distinguish true first-access cold loads from reloads
  const seenByLayer: Set<number>[] = Array.from({ length: layerCount }, () => new Set<number>())
  const events: ExpertTransferEvent[] = []

  let lookups = 0
  let hits = 0
  let coldLoads = 0
  let reloads = 0
  let evictions = 0
  let transferBytes = 0
  let totalTransferUs = 0

  const bytesPerUs = hardware.pcieBandwidthGBs * 1e3 // GB/s == 1e9 B/s == 1e3 B/µs
  const singleTransferUs = hardware.pcieStartupLatencyUs + expertBytes / Math.max(1e-6, bytesPerUs)

  for (const item of requestsByPassLayer) {
    const cache = lruByLayer[item.layer]
    const seen = seenByLayer[item.layer]
    if (!cache || !seen) continue
    // Deduplicate while preserving explicit caller dispatch order
    const distinct: number[] = []
    const seenInPass = new Set<number>()
    for (const e of item.experts) {
      if (!seenInPass.has(e)) {
        seenInPass.add(e)
        distinct.push(e)
      }
    }
    for (const expert of distinct) {
      lookups++
      const isFirstAccess = !seen.has(expert)
      seen.add(expert)

      if (slotsPerLayer === 0) {
        if (isFirstAccess) coldLoads++
        else reloads++
        transferBytes += expertBytes
        totalTransferUs += singleTransferUs
        events.push({
          pass: item.pass,
          layer: item.layer,
          expert,
          outcome: isFirstAccess ? 'stream-cold' : 'stream-reload',
          evictedExpert: null,
          transferBytes: expertBytes,
          transferDurationUs: singleTransferUs,
          residentAfter: [],
        })
        continue
      }

      const existingIdx = cache.indexOf(expert)
      if (existingIdx !== -1) {
        hits++
        cache.splice(existingIdx, 1)
        cache.push(expert)
        events.push({
          pass: item.pass,
          layer: item.layer,
          expert,
          outcome: 'hit',
          evictedExpert: null,
          transferBytes: 0,
          transferDurationUs: 0,
          residentAfter: [...cache],
        })
      } else {
        if (isFirstAccess) coldLoads++
        else reloads++
        transferBytes += expertBytes
        totalTransferUs += singleTransferUs
        let evictedExpert: number | null = null
        if (cache.length >= slotsPerLayer) {
          evictedExpert = cache.shift() ?? null
          evictions++
        }
        cache.push(expert)
        const outcome: ExpertTransferEvent['outcome'] =
          evictedExpert !== null
            ? (isFirstAccess ? 'evict-cold' : 'evict-reload')
            : 'cold-load'
        events.push({
          pass: item.pass,
          layer: item.layer,
          expert,
          outcome,
          evictedExpert,
          transferBytes: expertBytes,
          transferDurationUs: singleTransferUs,
          residentAfter: [...cache],
        })
      }
    }
  }

  const misses = lookups - hits
  const hitRate = lookups > 0 ? hits / lookups : null
  const hitRateDisplay = hitRate !== null ? `${hits} / ${lookups} (${(hitRate * 100).toFixed(1)}%)` : 'Unavailable'
  const relativeTime =
    computeBaselineUs > 0 ? (computeBaselineUs + totalTransferUs) / computeBaselineUs : null

  return {
    provenance: 'simulated-policy',
    policyLabel: slotsPerLayer === 0 ? 'Zero-slot staging stream (no cache)' : `Cold-start LRU (${slotsPerLayer} slots/layer)`,
    slotsPerLayer,
    pinnedSharedBytes: layerCount * sharedExpertBytesPerLayer,
    routedCacheCapacityBytes: layerCount * slotsPerLayer * expertBytes,
    stagingCapacityBytes: slotsPerLayer === 0 ? expertBytes : 0,
    expertBytesEach: expertBytes,
    lookups,
    hits,
    misses,
    coldLoads,
    reloads,
    evictions,
    hitRate,
    hitRateDisplay,
    transferBytes,
    totalTransferUs,
    computeBaselineUs,
    relativeTimePerToken: relativeTime,
    relativeTimeLabel: relativeTime !== null
      ? `${relativeTime.toFixed(2)}× (Illustrative vs all-resident VRAM baseline 1.00×)`
      : 'Unavailable',
    events,
    finalResidentByLayer: lruByLayer.map((c) => [...c]),
  }
}

export interface CursorResidencySnapshot {
  readonly residentAtCursor: readonly number[]
  readonly pendingTransfers: readonly number[]
  readonly completedTransfers: readonly number[]
  readonly stage: 'before-dispatch' | 'after-dispatch'
}

const POST_DISPATCH_OPS = new Set([
  'moe_experts', 'moe_unpermute', 'moe_shared', 'moe_combine', 'ffn_add', 'down_proj',
])

/**
 * Return the exact LRU resident set and pending vs completed PCIe misses
 * at a given execution cursor (pass, layer, op), rather than end-of-run state.
 */
export function getResidencyAtEvent(
  residency: ResidencySimulation | null,
  pass: number,
  layer: number | null,
  op: string,
): CursorResidencySnapshot {
  if (!residency || layer === null) {
    return { residentAtCursor: [], pendingTransfers: [], completedTransfers: [], stage: 'before-dispatch' }
  }
  const afterDispatch = POST_DISPATCH_OPS.has(op)
  const priorEvents = residency.events.filter(
    (e) => e.layer === layer && (afterDispatch ? e.pass <= pass : e.pass < pass),
  )
  const residentAtCursor = priorEvents.length > 0 ? priorEvents[priorEvents.length - 1]!.residentAfter : []
  const layerPassMisses = residency.events
    .filter((e) => e.layer === layer && e.pass === pass && e.transferBytes > 0)
    .map((e) => e.expert)
  return {
    residentAtCursor,
    pendingTransfers: afterDispatch ? [] : layerPassMisses,
    completedTransfers: afterDispatch ? layerPassMisses : [],
    stage: afterDispatch ? 'after-dispatch' : 'before-dispatch',
  }
}

export function simulateRunResidency(
  config: ModelConfig,
  moeSummaries: readonly MoeLayerSummary[],
  slotsPerLayer: number,
  hardware: HardwareProfile,
  dtype: StorageDtype = 'fp32',
): ResidencySimulation {
  const dim = config.qHeads * config.headDim
  const elemBytes = dtypeByteSize(dtype)
  // Scale illustrative expert footprint cleanly to the miniature model's exact tensor sizes
  const expertBytes = 3 * dim * config.moeExpertDim * elemBytes
  const sharedBytes = 3 * dim * config.moeSharedDim * elemBytes
  const requests = moeSummaries.map((s) => ({ pass: s.pass, layer: s.layer, experts: s.uniqueExperts }))
  // Illustrative all-resident VRAM compute baseline for the miniature pass sequence
  const totalPasses = Math.max(1, new Set(moeSummaries.map((s) => s.pass)).size)
  const computeBaselineUs = totalPasses * config.layers * 42
  return simulateExpertCacheSequence({
    layerCount: config.layers,
    requestsByPassLayer: requests,
    slotsPerLayer,
    expertBytes,
    sharedExpertBytesPerLayer: sharedBytes,
    hardware,
    computeBaselineUs,
  })
}
