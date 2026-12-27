import type { ProvenanceKind, RunResult, StorageDtype, TraceEvent } from '../core/types.ts'
import type { ExpertTransferEvent, ResidencySimulation } from './memory.ts'
import { dtypeByteSize } from './profiles.ts'
import type { HardwareProfile } from './profiles.ts'

export const TILED_GEMM_OPS = new Set([
  'q_proj', 'k_proj', 'v_proj', 'o_proj',
  'gate_proj', 'up_proj', 'down_proj',
  'router_logits', 'logits', 'scores', 'context',
  'moe_experts', 'moe_shared',
])

export interface OpRooflineAnalysis {
  readonly eventId: string
  readonly provenance: ProvenanceKind
  readonly boundaryName: string
  readonly dtype: StorageDtype
  readonly flops: number
  readonly logicalBytes: number
  readonly physicalBytes: number
  readonly modeledTrafficBytes: number
  readonly arithmeticIntensity: number
  readonly ridgePoint: number
  readonly peakComputeGflops: number
  readonly bandwidthCeilingGflops: number
  readonly rooflineBoundGflops: number
  readonly regime: 'memory-bound' | 'compute-bound' | 'data-movement'
  readonly estimatedDurationUs: number
}

export function analyzeOpRoofline(
  event: TraceEvent,
  hardware: HardwareProfile,
  dtype: StorageDtype = 'fp32',
): OpRooflineAnalysis {
  const flops = event.cost.flops
  const logicalBytes = event.cost.logicalBytesRead + event.cost.logicalBytesWritten
  const physicalBytes = Math.max(1, event.cost.physicalBytesRead + event.cost.physicalBytesWritten)
  const dtypeScale = dtypeByteSize(dtype) / dtypeByteSize(event.output.storageDtype)
  const modeledTrafficBytes = Math.max(1, Math.round(physicalBytes * dtypeScale))
  const intensity = flops / modeledTrafficBytes
  const peakComputeGflops = hardware.peakTflops[dtype] * 1000
  const bandwidthGBs = hardware.memoryBandwidthGBs
  const ridgePoint = peakComputeGflops / Math.max(1e-6, bandwidthGBs)
  const bandwidthCeilingGflops = bandwidthGBs * intensity
  const rooflineBoundGflops = Math.min(peakComputeGflops, bandwidthCeilingGflops)

  let regime: OpRooflineAnalysis['regime'] = 'memory-bound'
  if (flops === 0) regime = 'data-movement'
  else if (intensity >= ridgePoint) regime = 'compute-bound'

  const computeUs = flops / (peakComputeGflops * 1e3)
  const memoryUs = modeledTrafficBytes / (bandwidthGBs * 1e3)
  const estimatedDurationUs = Math.max(computeUs, memoryUs)

  return {
    eventId: event.id,
    provenance: 'derived-analytic',
    boundaryName: hardware.id === 'ref_cpu' ? 'DRAM / L3 boundary' : 'VRAM / HBM boundary',
    dtype, flops, logicalBytes, physicalBytes, modeledTrafficBytes,
    arithmeticIntensity: intensity, ridgePoint, peakComputeGflops,
    bandwidthCeilingGflops, rooflineBoundGflops, regime, estimatedDurationUs,
  }
}

export interface TileSimulationStep {
  readonly kStep: number
  readonly kStart: number
  readonly kEnd: number
  readonly loadTileABytes: number
  readonly loadTileBBytes: number
  readonly syncBarriers: number
  readonly fmaPerThread: number
  readonly cumulativeFlops: number
}

export interface TiledStageSummary {
  readonly stage: string
  readonly m: number
  readonly n: number
  readonly k: number
  readonly gridM: number
  readonly gridN: number
  readonly totalBlocks: number
  readonly kStepCount: number
  readonly syncBarriers: number
  readonly flops: number
}

export interface TiledKernelSimulation {
  readonly applicable: boolean
  readonly inapplicableReason?: string
  readonly provenance: ProvenanceKind
  readonly policyNote: string
  readonly scopeNote: string
  readonly parentEventId: string
  readonly parentOpName: string
  readonly m: number
  readonly n: number
  readonly k: number
  readonly tileM: number
  readonly tileN: number
  readonly tileK: number
  readonly gridM: number
  readonly gridN: number
  readonly totalBlocks: number
  readonly threadsPerBlock: number
  readonly warpsPerBlock: number
  readonly sharedMemBytesPerBlock: number
  readonly registersPerThread: number
  readonly totalSyncBarriers: number
  readonly totalFlops: number
  readonly stages: readonly TiledStageSummary[]
  readonly kSteps: readonly TileSimulationStep[]
}

function buildStageSummary(
  stage: string,
  m: number,
  n: number,
  k: number,
  tileM: number,
  tileN: number,
  tileK: number,
): TiledStageSummary {
  const effM = Math.max(1, Math.min(tileM, Math.max(4, m)))
  const effN = Math.max(1, Math.min(tileN, Math.max(4, n)))
  const effK = Math.max(1, Math.min(tileK, k))
  const gridM = Math.ceil(m / effM)
  const gridN = Math.ceil(n / effN)
  const kStepCount = Math.ceil(k / effK)
  return {
    stage, m, n, k, gridM, gridN,
    totalBlocks: gridM * gridN,
    kStepCount,
    syncBarriers: kStepCount * 2,
    flops: 2 * m * n * k,
  }
}

export function simulateTiledKernel(
  event: TraceEvent,
  hardware: HardwareProfile,
  tileM = 16,
  tileN = 16,
  tileK = 8,
  dtype: StorageDtype = 'fp32',
): TiledKernelSimulation {
  if (!TILED_GEMM_OPS.has(event.op)) {
    return {
      applicable: false,
      inapplicableReason: `Tiled GEMM drill-down applies to matrix projections, attention dot products, and expert MLPs; "${event.name}" (${event.op}) is an element-wise, reduction, or memory-movement operation.`,
      provenance: 'simulated-policy',
      policyNote: `Not a GEMM projection on ${hardware.name}.`,
      scopeNote: 'Not a tiled GEMM operation.',
      parentEventId: event.id, parentOpName: event.name,
      m: 0, n: 0, k: 0, tileM, tileN, tileK,
      gridM: 0, gridN: 0, totalBlocks: 0, threadsPerBlock: 0, warpsPerBlock: 0,
      sharedMemBytesPerBlock: 0, registersPerThread: 0, totalSyncBarriers: 0, totalFlops: 0,
      stages: [], kSteps: [],
    }
  }

  const primary = event.inputs[0]
  const weight = event.inputs[1]
  let m = event.output.shape[0] ?? 1
  let n = event.output.shape[event.output.shape.length - 1] ?? 1
  let k = primary?.shape[primary.shape.length - 1] ?? 1
  let stages: TiledStageSummary[] = []
  let scopeNote = ''

  if (event.op === 'moe_experts' || event.op === 'moe_shared') {
    m = primary?.shape[0] ?? 1
    k = primary?.shape[1] ?? 32
    const width = typeof event.meta?.expertDim === 'number'
      ? event.meta.expertDim
      : typeof event.meta?.sharedDim === 'number'
        ? event.meta.sharedDim
        : 16
    n = width
    const activeExperts = Array.isArray(event.meta?.uniqueExperts) ? event.meta.uniqueExperts.length : 1
    stages = [
      buildStageSummary('gate_proj', m, width, k, tileM, tileN, tileK),
      buildStageSummary('up_proj', m, width, k, tileM, tileN, tileK),
      buildStageSummary('down_proj', m, k, width, tileM, tileN, tileK),
    ]
    const elemwiseFlops = 5 * m * width
    scopeNote = event.op === 'moe_experts'
      ? `Grouped 3-stage SwiGLU (gate + up + down) across ${activeExperts} active experts (${m} token-expert slots); ${elemwiseFlops} element-wise SiLU/mul FLOPs excluded from GEMM.`
      : `Shared 3-stage SwiGLU (gate + up + down) across ${m} tokens; ${elemwiseFlops} element-wise SiLU/mul FLOPs excluded from GEMM.`
  } else if (weight && weight.shape.length === 2) {
    k = weight.shape[0] ?? k
    n = weight.shape[1] ?? n
    m = event.op === 'logits' ? 1 : (primary?.shape[0] ?? 1)
    stages = [buildStageSummary(event.op, m, n, k, tileM, tileN, tileK)]
    scopeNote = `Single GEMM projection (${event.op}): [${m}×${k}] @ [${k}×${n}].`
  } else {
    m = (event.output.shape[0] ?? 1) * (event.output.shape[1] ?? 1)
    n = event.output.shape[2] ?? 1
    k = primary?.shape[2] ?? 4
    stages = [buildStageSummary(event.op, m, n, k, tileM, tileN, tileK)]
    scopeNote = `Batched attention GEMM (${event.op}): [${m}×${k}] @ [${k}×${n}].`
  }

  const effTileM = Math.max(1, Math.min(tileM, Math.max(4, m)))
  const effTileN = Math.max(1, Math.min(tileN, Math.max(4, n)))
  const effTileK = Math.max(1, Math.min(tileK, k))
  const gridM = Math.ceil(m / effTileM)
  const gridN = Math.ceil(n / effTileN)
  const totalBlocks = stages.reduce((acc, st) => acc + st.totalBlocks, 0)
  const totalSyncBarriers = stages.reduce((acc, st) => acc + st.syncBarriers, 0)
  const totalFlops = stages.reduce((acc, st) => acc + st.flops, 0)
  const threadsPerBlock = Math.min(256, Math.max(hardware.warpSize, effTileM * effTileN))
  const warpsPerBlock = Math.ceil(threadsPerBlock / hardware.warpSize)
  const elemBytes = dtypeByteSize(dtype)
  const sharedMemBytesPerBlock = Math.ceil((effTileM * effTileK + effTileK * effTileN) * elemBytes)
  const outputsPerThread = Math.max(1, Math.ceil((effTileM * effTileN) / threadsPerBlock))
  const registersPerThread = 16 + outputsPerThread * 2 + 4

  const numKSteps = Math.ceil(k / effTileK)
  const kSteps: TileSimulationStep[] = []
  let cumulativeFlops = 0
  for (let s = 0; s < numKSteps; s++) {
    const kStart = s * effTileK
    const kEnd = Math.min(k, kStart + effTileK)
    const sliceK = kEnd - kStart
    cumulativeFlops += 2 * m * n * sliceK
    kSteps.push({
      kStep: s, kStart, kEnd,
      loadTileABytes: Math.ceil(effTileM * sliceK * elemBytes),
      loadTileBBytes: Math.ceil(sliceK * effTileN * elemBytes),
      syncBarriers: 2,
      fmaPerThread: outputsPerThread * sliceK,
      cumulativeFlops,
    })
  }

  return {
    applicable: true,
    provenance: 'simulated-policy',
    policyNote: `Simulated tiled GEMM (${dtype.toUpperCase()}) on ${hardware.name} — not measured GPU counters.`,
    scopeNote,
    parentEventId: event.id, parentOpName: event.name,
    m, n, k, tileM: effTileM, tileN: effTileN, tileK: effTileK,
    gridM, gridN, totalBlocks, threadsPerBlock, warpsPerBlock,
    sharedMemBytesPerBlock, registersPerThread, totalSyncBarriers, totalFlops,
    stages, kSteps,
  }
}

export interface ProfilerScheduleItem {
  readonly ev: TraceEvent
  readonly roof: OpRooflineAnalysis
  readonly xferStartUs: number
  readonly xferUs: number
  readonly xferBytes: number
  readonly opStartUs: number
  readonly opDurUs: number
  readonly misses: readonly ExpertTransferEvent[]
  readonly isSync: boolean
  readonly isMem: boolean
}

/**
 * Build an independent per-track derived/simulated timeline schedule.
 * PCIe misses attach strictly to MoE expert compute on MoE tracks, and
 * dependent compute starts strictly AFTER blocking PCIe transfer completes.
 */
export function buildProfilerSchedule(
  run: RunResult,
  hardware: HardwareProfile,
  dtype: StorageDtype,
  residency: ResidencySimulation | null,
): { readonly items: readonly ProfilerScheduleItem[]; readonly totalUs: number } {
  let curTimeUs = 0
  const items: ProfilerScheduleItem[] = run.events.map((ev) => {
    const roof = analyzeOpRoofline(ev, hardware, dtype)
    const isSync = ev.op === 'attention' || ev.op === 'moe_permute' || ev.op === 'moe_unpermute'
    const isMem = ev.op === 'cache_k' || ev.op === 'cache_v' || ev.op === 'embed'
    const attachTransfers = run.mode === 'moe' && residency !== null && ev.layer !== null && ev.op === 'moe_experts'
    const misses = attachTransfers
      ? residency.events.filter((t) => t.pass === ev.pass && t.layer === ev.layer && t.transferBytes > 0)
      : []
    const xferUs = misses.reduce((sum, m) => sum + m.transferDurationUs, 0)
    const xferBytes = misses.reduce((sum, m) => sum + m.transferBytes, 0)
    const xferStartUs = curTimeUs
    const opStartUs = xferStartUs + xferUs
    const opDurUs = roof.estimatedDurationUs
    curTimeUs = opStartUs + opDurUs
    return { ev, roof, xferStartUs, xferUs, xferBytes, opStartUs, opDurUs, misses, isSync, isMem }
  })
  return { items, totalUs: Math.max(1e-6, curTimeUs) }
}
