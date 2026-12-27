import assert from 'node:assert/strict'
import test from 'node:test'
import { routeTopK, runModel } from '../src/lab/core/engine.ts'
import { decodeShareHash, encodeShareHash, parseExperiment, serializeExperiment } from '../src/lab/core/experiment.ts'
import { executeRunBatch } from '../src/lab/core/worker.ts'
import type { WorkerReplyMessage, WorkerRequestMessage } from '../src/lab/core/worker.ts'
import { ExecutionClient } from '../src/lab/core/workerClient.ts'
import type { WorkerLike } from '../src/lab/core/workerClient.ts'
import { DEFAULT_MODEL_CONFIG, DEFAULT_PROMPT_TOKENS, VOCABULARY } from '../src/lab/core/weights.ts'
import type { SavedExperiment } from '../src/lab/core/types.ts'
import { WorkspaceStore } from '../src/lab/ui/state.ts'

test('interpretable prediction on "The cat sat" produces coherent tokens', () => {
  const res = runModel({
    mode: 'dense',
    tokens: DEFAULT_PROMPT_TOKENS,
    generate: 4,
    seed: 42,
    temperature: 0,
    topK: 5,
    useCache: true,
    config: DEFAULT_MODEL_CONFIG,
    intervention: { muteHead: null, forceExpert: null },
  })
  const words = res.tokens.map((id) => VOCABULARY[id])
  assert.deepEqual(words.slice(0, 3), ['The', 'cat', 'sat'])
  assert.equal(words[3], 'on')
  assert.equal(words[4], 'the')
  assert.equal(words[5], 'mat')
  assert.equal(words[6], '.')
})

test('cached decode logits match full-prefix recomputation at every step', () => {
  for (const mode of ['dense', 'moe'] as const) {
    const cached = runModel({
      mode,
      tokens: DEFAULT_PROMPT_TOKENS,
      generate: 4,
      seed: 42,
      temperature: 0,
      topK: 5,
      useCache: true,
      config: DEFAULT_MODEL_CONFIG,
      intervention: { muteHead: null, forceExpert: null },
    })
    const full = runModel({
      mode,
      tokens: DEFAULT_PROMPT_TOKENS,
      generate: 4,
      seed: 42,
      temperature: 0,
      topK: 5,
      useCache: false,
      config: DEFAULT_MODEL_CONFIG,
      intervention: { muteHead: null, forceExpert: null },
    })
    assert.deepEqual(cached.tokens, full.tokens)
    const cLogits = cached.events.filter((e) => e.op === 'logits')
    const fLogits = full.events.filter((e) => e.op === 'logits')
    assert.equal(cLogits.length, fLogits.length)
    for (let step = 0; step < cLogits.length; step++) {
      const a = cLogits[step]!.output.data
      const b = fLogits[step]!.output.data
      for (let i = 0; i < a.length; i++) {
        assert.ok(Math.abs(a[i]! - b[i]!) <= 1e-5, `${mode} step ${step} logit ${i} diff ${Math.abs(a[i]! - b[i]!)}`)
      }
    }
  }
})

test('KV cache payload equals 768/1024 B and allocator tracks K/V independently across alignment boundaries', () => {
  const res = runModel({
    mode: 'dense',
    tokens: DEFAULT_PROMPT_TOKENS,
    generate: 2,
    seed: 42,
    temperature: 0,
    topK: 5,
    useCache: true,
    config: DEFAULT_MODEL_CONFIG, // 4 layers, 2 KV heads, headDim 4, FP32 (32 B/tok per K or V buffer)
    intervention: { muteHead: null, forceExpert: null },
  })
  const prefillLogits = res.events.find((e) => e.pass === 0 && e.op === 'logits')!
  const decode1Logits = res.events.find((e) => e.pass === 1 && e.op === 'logits')!
  assert.equal(prefillLogits.kvPayloadBytes, 768)
  assert.equal(decode1Logits.kvPayloadBytes, 1024)
  // 4 layers * 2 (K,V) * align256(96 or 128) = 8 * 256 = 2048 B on BOTH prefill and decode 1
  assert.equal(prefillLogits.kvAllocatedBytes, 2048)
  assert.equal(decode1Logits.kvAllocatedBytes, 2048)

  // Boundary crossing: 8 tokens -> 256 B/buffer (2048 B total), 9 tokens -> 288 B -> align 512 B (4096 B total)
  const boundary = runModel({
    mode: 'dense',
    tokens: [1, 2, 3, 4, 5, 6, 7, 1], // 8 prompt tokens
    generate: 2, // pass 0: 8 tokens, pass 1: 9 tokens
    seed: 42,
    temperature: 0,
    topK: 5,
    useCache: true,
    config: DEFAULT_MODEL_CONFIG,
    intervention: { muteHead: null, forceExpert: null },
  })
  const p0Logits = boundary.events.find((e) => e.pass === 0 && e.op === 'logits')!
  const p1Logits = boundary.events.find((e) => e.pass === 1 && e.op === 'logits')!
  assert.equal(p0Logits.kvPayloadBytes, 8 * 256)
  assert.equal(p0Logits.kvAllocatedBytes, 2048)
  assert.equal(p1Logits.kvPayloadBytes, 9 * 256)
  assert.equal(p1Logits.kvAllocatedBytes, 4096)

  // Verify corrected einsum notation uses repeated head axis h, not g
  const scoresEv = res.events.find((e) => e.op === 'scores')!
  const ctxEv = res.events.find((e) => e.op === 'context')!
  assert.ok(scoresEv.code.includes('thd,shd->ths'))
  assert.ok(ctxEv.code.includes('ths,shd->thd'))
  assert.ok(!scoresEv.code.includes('sgd') && !ctxEv.code.includes('sgd'))
})

test('executeRunBatch verifies cached-vs-full parity under active interventions', () => {
  const batch = executeRunBatch({
    mode: 'dense',
    promptTokens: DEFAULT_PROMPT_TOKENS,
    generate: 3,
    seed: 42,
    temperature: 0,
    topK: 5,
    useCache: true,
    lockPrefixes: true,
    config: DEFAULT_MODEL_CONFIG,
    intervention: { muteHead: 0, forceExpert: null },
  })
  assert.ok(batch.baselineRun !== null)
  assert.ok(batch.cachedVsFullMaxDiff !== null)
  assert.ok(batch.cachedVsFullMaxDiff! <= 1e-5, `Expected cached parity under muteHead, got ${batch.cachedVsFullMaxDiff}`)
})

test('ExecutionClient drops superseded worker replies and terminates stale in-flight workers', () => {
  const delivered: number[] = []
  let terminated = 0
  const pending: { msg: WorkerRequestMessage; deliver: (r: WorkerReplyMessage) => void }[] = []

  const client = new ExecutionClient(
    {
      onResult: (_res, reqId) => delivered.push(reqId),
      onError: () => { throw new Error('unexpected error') },
    },
    (): WorkerLike => {
      let onMsg: ((ev: MessageEvent<WorkerReplyMessage>) => void) | null = null
      return {
        postMessage(message) {
          pending.push({
            msg: message,
            deliver: (reply) => onMsg?.({ data: reply } as MessageEvent<WorkerReplyMessage>),
          })
        },
        addEventListener(type: string, listener: unknown) {
          if (type === 'message') onMsg = listener as (ev: MessageEvent<WorkerReplyMessage>) => void
        },
        terminate() {
          terminated++
        },
      }
    },
  )

  const params = {
    mode: 'dense' as const,
    promptTokens: DEFAULT_PROMPT_TOKENS,
    generate: 1,
    seed: 42,
    temperature: 0,
    topK: 5,
    useCache: true,
    lockPrefixes: true,
    config: DEFAULT_MODEL_CONFIG,
    intervention: { muteHead: null, forceExpert: null },
  }
  const req1 = client.dispatch(params)
  const req2 = client.dispatch({ ...params, seed: 99 })
  assert.equal(terminated, 1, 'Superseded in-flight worker must be terminated')
  // Deliver stale reply 1 first, then fresh reply 2
  const fakeRes = executeRunBatch(params)
  pending[0]!.deliver({ kind: 'result', requestId: req1, result: fakeRes })
  pending[1]!.deliver({ kind: 'result', requestId: req2, result: fakeRes })
  assert.deepEqual(delivered, [req2], 'Only latest non-superseded requestId should be applied')
  client.dispose()
})

test('MoE top-2 routing breaks ties by ascending index, sums weights to 1, and tracks active < total params', () => {
  const tiedLogits = new Float32Array(16).fill(1.0)
  const { indices, weights } = routeTopK(tiedLogits, 1, 16, 2, null)
  assert.deepEqual(Array.from(indices), [0, 1])
  assert.ok(Math.abs((weights[0]! + weights[1]!) - 1) < 1e-6)
  assert.ok(Math.abs(weights[0]! - 0.5) < 1e-6)

  const moe = runModel({
    mode: 'moe',
    tokens: DEFAULT_PROMPT_TOKENS,
    generate: 2,
    seed: 42,
    temperature: 0,
    topK: 5,
    useCache: true,
    config: DEFAULT_MODEL_CONFIG,
    intervention: { muteHead: null, forceExpert: null },
  })
  assert.ok(moe.params.activePerToken < moe.params.total)
  assert.ok(moe.params.sharedExpert > 0)
  assert.equal(moe.moeSummaries.length, 4 * 2)
  // Verify inverse permutation restores exact token count [T, d]
  const unperm = moe.events.find((e) => e.pass === 0 && e.op === 'moe_unpermute')!
  assert.deepEqual(unperm.output.shape, [3, 32])
})

test('muting a query head preserves baseline comparison and changes logits measurably', () => {
  const base = runModel({
    mode: 'dense',
    tokens: DEFAULT_PROMPT_TOKENS,
    generate: 2,
    seed: 42,
    temperature: 0,
    topK: 5,
    useCache: true,
    config: DEFAULT_MODEL_CONFIG,
    intervention: { muteHead: null, forceExpert: null },
  })
  const muted = runModel({
    mode: 'dense',
    tokens: DEFAULT_PROMPT_TOKENS,
    generate: 2,
    seed: 42,
    temperature: 0,
    topK: 5,
    useCache: true,
    config: DEFAULT_MODEL_CONFIG,
    intervention: { muteHead: 0, forceExpert: null },
  })
  const baseLogits = base.events.find((e) => e.pass === 0 && e.op === 'logits')!.output.data
  const mutedLogits = muted.events.find((e) => e.pass === 0 && e.op === 'logits')!.output.data
  const maxDiff = Math.max(...Array.from(baseLogits, (v, i) => Math.abs(v - mutedLogits[i]!)))
  assert.ok(maxDiff > 1e-4, `Expected measurable logit delta when muting head 0, got ${maxDiff}`)
})

test('experiment save/restore round-trip and privacy-safe share hash preserve state', () => {
  const sample: SavedExperiment = {
    schemaVersion: 1,
    savedAt: '2026-12-27T00:00:00Z',
    mode: 'moe',
    viewMode: 'micro',
    depth: 'numerical',
    layout: 'comparison',
    promptTokens: [1, 2, 3],
    generate: 3,
    seed: 42,
    temperature: 0,
    topK: 5,
    useCache: true,
    lockPrefixes: true,
    config: DEFAULT_MODEL_CONFIG,
    intervention: { muteHead: 2, forceExpert: null },
    hardwareId: 'h100_sxm5',
    expertCacheSlots: 2,
    activeProfileId: 'qwen4-35b-a3b',
    cursor: 17,
    selectedEventId: 'p0.e17.scores.l0',
    selectedCellIndex: 5,
    camera: { projection: 'orthographic', position: [10, 12, 22], target: [0, 0, 0], zoom: 1.4 },
    bookmarks: [],
  }
  const restored = parseExperiment(serializeExperiment(sample))
  assert.deepEqual(restored, sample)

  const hash = encodeShareHash(sample)
  assert.ok(!hash.includes('promptTokens'), 'Share hash omits private prompt tokens by default')
  const overrides = decodeShareHash(hash)
  assert.equal(overrides.mode, 'moe')
  assert.equal(overrides.expertCacheSlots, 2)
  assert.equal(overrides.activeProfileId, 'qwen4-35b-a3b')

  // Reject invalid mode, out-of-range tokens, generate, zoom, slots, cell index, interventions, flags, bookmarks, config
  assert.throws(() => parseExperiment(JSON.stringify({ ...sample, mode: 'invalid' })), /mode/)
  assert.throws(() => parseExperiment(JSON.stringify({ ...sample, promptTokens: [999] })), /promptTokens/)
  assert.throws(() => parseExperiment(JSON.stringify({ ...sample, promptTokens: Array(17).fill(1) })), /promptTokens/)
  assert.throws(() => parseExperiment(JSON.stringify({ ...sample, generate: 99 })), /generate/)
  assert.throws(() => parseExperiment(JSON.stringify({ ...sample, expertCacheSlots: 25 })), /expertCacheSlots/)
  assert.throws(() => parseExperiment(JSON.stringify({ ...sample, camera: { ...sample.camera, zoom: -1 } })), /zoom/)
  assert.throws(() => parseExperiment(JSON.stringify({ ...sample, selectedCellIndex: -5 })), /selectedCellIndex/)
  assert.throws(() => parseExperiment(JSON.stringify({ ...sample, layout: 'bogus' })), /layout/)
  assert.throws(() => parseExperiment(JSON.stringify({ ...sample, useCache: 'yes' })), /useCache/)
  assert.throws(() => parseExperiment(JSON.stringify({ ...sample, hardwareId: 'fake_gpu' })), /hardwareId/)
  assert.throws(() => parseExperiment(JSON.stringify({ ...sample, bookmarks: null })), /bookmarks/)
  assert.throws(() => parseExperiment(JSON.stringify({ ...sample, intervention: { muteHead: 99, forceExpert: null } })), /muteHead/)
  assert.throws(() => parseExperiment(JSON.stringify({ ...sample, intervention: { muteHead: null, forceExpert: { layer: 9, expert: 0 } } })), /forceExpert/)
  assert.throws(() => parseExperiment(JSON.stringify({ ...sample, config: { ...sample.config, ropeBase: 0 } })), /ropeBase/)
  assert.throws(() => parseExperiment(JSON.stringify({ ...sample, config: { ...sample.config, rmsEps: -1e-5 } })), /rmsEps/)
  assert.throws(() => parseExperiment(JSON.stringify({ ...sample, config: { ...sample.config, ffnDim: 999999 } })), /ffnDim/)

  // Share hash omitting slots/seed must NOT coerce them to 0
  const partialHash = decodeShareHash('#mode=moe')
  assert.equal(partialHash.mode, 'moe')
  assert.equal(partialHash.expertCacheSlots, undefined)
  assert.equal(partialHash.seed, undefined)
  assert.equal(partialHash.layers, undefined)
  assert.equal(partialHash.kvHeads, undefined)

  // Atomic restore preserves previous state completely on failure
  const store = new WorkspaceStore()
  const prevMode = store.state.mode
  const prevSeed = store.state.seed
  const prevEventId = store.state.selectedEventId
  const prevRunId = store.state.primaryRun.id
  assert.throws(
    () => store.restoreExperiment(JSON.stringify({ ...sample, mode: 'moe', seed: 777, selectedEventId: 'nonexistent.event' })),
    /selectedEventId/,
  )
  assert.equal(store.state.mode, prevMode)
  assert.equal(store.state.seed, prevSeed)
  assert.equal(store.state.selectedEventId, prevEventId)
  assert.equal(store.state.primaryRun.id, prevRunId)
  store.dispose()
})

test('disabled KV cache persists 0 B and records transient K/V, NaN routing & bad forced expert throw', () => {
  const noCache = runModel({
    mode: 'dense', tokens: DEFAULT_PROMPT_TOKENS, generate: 2, seed: 42,
    temperature: 0, topK: 5, useCache: false, config: DEFAULT_MODEL_CONFIG,
    intervention: { muteHead: null, forceExpert: null },
  })
  const lastLogits = [...noCache.events].reverse().find((e) => e.op === 'logits')!
  assert.equal(lastLogits.kvPayloadBytes, 0)
  assert.equal(lastLogits.kvAllocatedBytes, 0)
  const kEv = noCache.events.find((e) => e.op === 'cache_k')!
  assert.equal(kEv.meta?.persistent, false)
  assert.ok((kEv.meta?.transientKvBytes as number) > 0)

  const nanRouter = new Float32Array(16)
  nanRouter[3] = Number.NaN
  assert.throws(() => routeTopK(nanRouter, 1, 16, 2, null), /NaN/)

  assert.throws(
    () =>
      runModel({
        mode: 'moe', tokens: DEFAULT_PROMPT_TOKENS, generate: 1, seed: 42,
        temperature: 0, topK: 5, useCache: true, config: DEFAULT_MODEL_CONFIG,
        intervention: { muteHead: null, forceExpert: { layer: 0, expert: 99 } },
      }),
    /Forced expert/,
  )

  // Compare mode with forceExpert creates separate MoE baseline
  const cmp = executeRunBatch({
    mode: 'compare', promptTokens: DEFAULT_PROMPT_TOKENS, generate: 2, seed: 42,
    temperature: 0, topK: 5, useCache: true, lockPrefixes: true, config: DEFAULT_MODEL_CONFIG,
    intervention: { muteHead: null, forceExpert: { layer: 0, expert: 0 } },
  })
  assert.ok(cmp.compareBaselineRun !== null)
  assert.equal(cmp.compareBaselineRun!.mode, 'moe')
})
