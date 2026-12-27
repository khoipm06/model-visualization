import { runModel } from './engine.ts'
import type { ExecutionMode, InterventionConfig, ModelConfig, RunResult } from './types.ts'

export interface BatchRunParams {
  readonly mode: ExecutionMode
  readonly promptTokens: readonly number[]
  readonly generate: number
  readonly seed: number
  readonly temperature: number
  readonly topK: number
  readonly useCache: boolean
  readonly lockPrefixes: boolean
  readonly config: ModelConfig
  readonly intervention: InterventionConfig
}

export interface BatchRunResult {
  readonly primaryRun: RunResult
  readonly baselineRun: RunResult | null
  readonly compareRun: RunResult | null
  readonly compareBaselineRun: RunResult | null
  readonly cachedVsFullMaxDiff: number | null
}

export function executeRunBatch(params: BatchRunParams): BatchRunResult {
  const hasPrimaryIntervention =
    params.intervention.muteHead !== null ||
    (params.mode === 'moe' && params.intervention.forceExpert !== null)
  const hasCompareIntervention =
    params.mode === 'compare' &&
    (params.intervention.muteHead !== null || params.intervention.forceExpert !== null)
  const primaryMode: 'dense' | 'moe' = params.mode === 'moe' ? 'moe' : 'dense'
  const baseReq = {
    mode: primaryMode,
    tokens: params.promptTokens,
    generate: params.generate,
    seed: params.seed,
    temperature: params.temperature,
    topK: params.topK,
    useCache: params.useCache,
    config: params.config,
    intervention: { muteHead: null, forceExpert: null } as InterventionConfig,
  }

  const baseline = runModel(baseReq)
  const baselineRun = hasPrimaryIntervention ? baseline : null
  const primaryRun = hasPrimaryIntervention
    ? runModel({
        ...baseReq,
        intervention: params.intervention,
        forcedPrefix: params.lockPrefixes ? baseline.tokens : undefined,
      })
    : baseline

  let compareRun: RunResult | null = null
  let compareBaselineRun: RunResult | null = null
  if (params.mode === 'compare') {
    const moeBase = runModel({
      ...baseReq,
      mode: 'moe',
      forcedPrefix: params.lockPrefixes ? primaryRun.tokens : undefined,
    })
    if (hasCompareIntervention) {
      compareBaselineRun = moeBase
      compareRun = runModel({
        ...baseReq,
        mode: 'moe',
        intervention: params.intervention,
        forcedPrefix: params.lockPrefixes ? primaryRun.tokens : undefined,
      })
    } else {
      compareRun = moeBase
    }
  }

  // Execute cached-vs-full parity under identical intervention and exact primary prefix.
  const altCache = runModel({
    ...baseReq,
    useCache: !params.useCache,
    intervention: params.intervention,
    forcedPrefix: primaryRun.tokens,
  })
  const aLogits = primaryRun.events.filter((e) => e.op === 'logits')
  const bLogits = altCache.events.filter((e) => e.op === 'logits')
  let maxDiff: number | null = aLogits.length > 0 && aLogits.length === bLogits.length ? 0 : null
  if (maxDiff !== null) {
    for (let i = 0; i < aLogits.length; i++) {
      const da = aLogits[i]!.output.data
      const db = bLogits[i]!.output.data
      for (let j = 0; j < da.length; j++) {
        const d = Math.abs((da[j] ?? 0) - (db[j] ?? 0))
        if (d > maxDiff) maxDiff = d
      }
    }
  }

  return { primaryRun, baselineRun, compareRun, compareBaselineRun, cachedVsFullMaxDiff: maxDiff }
}

export interface WorkerRequestMessage {
  readonly kind: 'runBatch'
  readonly requestId: number
  readonly params: BatchRunParams
}

export interface WorkerReplyMessage {
  readonly kind: 'result' | 'error'
  readonly requestId: number
  readonly result?: BatchRunResult
  readonly message?: string
}

const workerScope = typeof self !== 'undefined' && !('document' in self)
  ? (self as unknown as DedicatedWorkerGlobalScope)
  : null

if (workerScope && typeof workerScope.addEventListener === 'function') {
  workerScope.addEventListener('message', (event: MessageEvent<WorkerRequestMessage>) => {
    const msg = event.data
    if (!msg || msg.kind !== 'runBatch') return
    try {
      const result = executeRunBatch(msg.params)
      const reply: WorkerReplyMessage = { kind: 'result', requestId: msg.requestId, result }
      workerScope.postMessage(reply)
    } catch (err) {
      const reply: WorkerReplyMessage = {
        kind: 'error',
        requestId: msg.requestId,
        message: err instanceof Error ? err.message : String(err),
      }
      workerScope.postMessage(reply)
    }
  })
}
