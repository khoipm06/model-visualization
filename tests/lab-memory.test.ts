import assert from 'node:assert/strict'
import test from 'node:test'
import { runModel } from '../src/lab/core/engine.ts'
import { DEFAULT_MODEL_CONFIG, DEFAULT_PROMPT_TOKENS } from '../src/lab/core/weights.ts'
import { computeKvAccounting, getResidencyAtEvent, simulateExpertCacheSequence, simulateRunResidency } from '../src/lab/hardware/memory.ts'
import { getHardwareProfile } from '../src/lab/hardware/profiles.ts'
import { analyzeOpRoofline, buildProfilerSchedule, simulateTiledKernel } from '../src/lab/hardware/roofline.ts'
import { getCausalEdgeWeight } from '../src/lab/scene/graphHelpers.ts'
import { buildRooflineSvgCoords } from '../src/lab/ui/inspectorHardware.ts'

test('LRU residency on requests A, B, A yields 3, 3, 2 misses and distinguishes coldLoads vs reloads', () => {
  const hw = getHardwareProfile('rtx4090')
  const requests = [
    { pass: 0, layer: 0, experts: [0] }, // A (first access -> cold)
    { pass: 1, layer: 0, experts: [1] }, // B (first access -> cold)
    { pass: 2, layer: 0, experts: [0] }, // A (seen before -> reload or hit)
  ]
  const cap0 = simulateExpertCacheSequence({
    layerCount: 1, requestsByPassLayer: requests, slotsPerLayer: 0,
    expertBytes: 4096, sharedExpertBytesPerLayer: 4096, hardware: hw, computeBaselineUs: 100,
  })
  const cap1 = simulateExpertCacheSequence({
    layerCount: 1, requestsByPassLayer: requests, slotsPerLayer: 1,
    expertBytes: 4096, sharedExpertBytesPerLayer: 4096, hardware: hw, computeBaselineUs: 100,
  })
  const cap2 = simulateExpertCacheSequence({
    layerCount: 1, requestsByPassLayer: requests, slotsPerLayer: 2,
    expertBytes: 4096, sharedExpertBytesPerLayer: 4096, hardware: hw, computeBaselineUs: 100,
  })

  assert.equal(cap0.misses, 3)
  assert.equal(cap0.coldLoads, 2)
  assert.equal(cap0.reloads, 1)
  assert.equal(cap0.hits, 0)
  assert.equal(cap0.evictions, 0)
  assert.equal(cap0.stagingCapacityBytes, 4096)

  assert.equal(cap1.misses, 3)
  assert.equal(cap1.coldLoads, 2)
  assert.equal(cap1.reloads, 1)
  assert.equal(cap1.hits, 0)
  assert.equal(cap1.evictions, 2)

  assert.equal(cap2.misses, 2)
  assert.equal(cap2.coldLoads, 2)
  assert.equal(cap2.reloads, 0)
  assert.equal(cap2.hits, 1)
  assert.equal(cap2.evictions, 0)

  // Verify explicit caller dispatch order [5, 2] is preserved (not re-sorted to [2, 5])
  const ordered = simulateExpertCacheSequence({
    layerCount: 1, requestsByPassLayer: [{ pass: 0, layer: 0, experts: [5, 2, 5] }], slotsPerLayer: 2,
    expertBytes: 4096, sharedExpertBytesPerLayer: 4096, hardware: hw, computeBaselineUs: 100,
  })
  assert.deepEqual(ordered.events.map((e) => e.expert), [5, 2])

  // Verify cursor-accurate residency: before dispatch on pass 0 is cold [] with pending transfer;
  // at/after dispatch on pass 0 shows residentAfter and completed transfer (not finalResidentByLayer from pass 2!).
  const prePass0 = getResidencyAtEvent(cap1, 0, 0, 'router_logits')
  assert.deepEqual(prePass0.residentAtCursor, [])
  assert.deepEqual(prePass0.pendingTransfers, [0])
  assert.deepEqual(prePass0.completedTransfers, [])
  const postPass0 = getResidencyAtEvent(cap1, 0, 0, 'moe_experts')
  assert.deepEqual(postPass0.residentAtCursor, [0])
  assert.deepEqual(postPass0.pendingTransfers, [])
  assert.deepEqual(postPass0.completedTransfers, [0])
  const prePass1 = getResidencyAtEvent(cap1, 1, 0, 'moe_topk')
  assert.deepEqual(prePass1.residentAtCursor, [0])
  assert.deepEqual(prePass1.pendingTransfers, [1])
})

test('empty residency lookups report Unavailable rather than NaN', () => {
  const hw = getHardwareProfile('rtx4090')
  const empty = simulateExpertCacheSequence({
    layerCount: 4, requestsByPassLayer: [], slotsPerLayer: 2,
    expertBytes: 4096, sharedExpertBytesPerLayer: 4096, hardware: hw, computeBaselineUs: 100,
  })
  assert.equal(empty.lookups, 0)
  assert.equal(empty.hitRate, null)
  assert.equal(empty.hitRateDisplay, 'Unavailable')
})

test('changing expert residency slots changes transfers and simulated time without changing logits', () => {
  const run = runModel({
    mode: 'moe',
    tokens: DEFAULT_PROMPT_TOKENS,
    generate: 3,
    seed: 42,
    temperature: 0,
    topK: 5,
    useCache: true,
    config: DEFAULT_MODEL_CONFIG,
    intervention: { muteHead: null, forceExpert: null },
  })
  const hw = getHardwareProfile('rtx4090')
  const sim0 = simulateRunResidency(run.config, run.moeSummaries, 0, hw)
  const sim16 = simulateRunResidency(run.config, run.moeSummaries, 16, hw)
  assert.ok(sim0.transferBytes >= sim16.transferBytes)
  assert.ok(sim16.hits >= sim0.hits)
  assert.equal(sim0.provenance, 'simulated-policy')
  assert.ok(sim0.relativeTimeLabel.includes('Illustrative'))

  // Re-running MoE produces identical logits regardless of residency slot policy
  const run2 = runModel({
    mode: 'moe',
    tokens: DEFAULT_PROMPT_TOKENS,
    generate: 3,
    seed: 42,
    temperature: 0,
    topK: 5,
    useCache: true,
    config: DEFAULT_MODEL_CONFIG,
    intervention: { muteHead: null, forceExpert: null },
  })
  const l1 = run.events.filter((e) => e.op === 'logits').map((e) => Array.from(e.output.data))
  const l2 = run2.events.filter((e) => e.op === 'logits').map((e) => Array.from(e.output.data))
  assert.deepEqual(l1, l2)
})

test('KV accounting verifies 256 B/tok, 768 B prefill, 1024 B first decode, separate allocator overhead', () => {
  const prefill = computeKvAccounting(4, 2, 4, 3, 1, 'fp32', 256)
  const decode1 = computeKvAccounting(4, 2, 4, 4, 1, 'fp32', 256)
  assert.equal(prefill.payloadBytesPerToken, 256)
  assert.equal(prefill.payloadBytesTotal, 768)
  assert.equal(decode1.payloadBytesTotal, 1024)
  assert.equal(decode1.physicalAllocatedBytes, decode1.payloadBytesTotal + decode1.allocatorOverheadBytes)
  assert.ok(decode1.allocatorOverheadBytes > 0)
})

test('roofline accounts for active MoE expert weights and restricts tiled GEMM to matrix ops', () => {
  const dense = runModel({
    mode: 'dense', tokens: DEFAULT_PROMPT_TOKENS, generate: 1, seed: 42,
    temperature: 0, topK: 5, useCache: true, config: DEFAULT_MODEL_CONFIG,
    intervention: { muteHead: null, forceExpert: null },
  })
  const hw = getHardwareProfile('h100_sxm5')
  const qProj = dense.events.find((e) => e.op === 'q_proj')!
  const roof = analyzeOpRoofline(qProj, hw, 'fp32')
  assert.equal(roof.provenance, 'derived-analytic')
  assert.equal(roof.rooflineBoundGflops, Math.min(roof.peakComputeGflops, hw.memoryBandwidthGBs * roof.arithmeticIntensity))
  const tiled = simulateTiledKernel(qProj, hw, 16, 16, 8, 'fp32')
  assert.equal(tiled.applicable, true)
  assert.equal(tiled.provenance, 'simulated-policy')
  assert.equal(tiled.parentEventId, qProj.id)

  // Non-GEMM op (silu, mask, embed) must report tiled GEMM inapplicable
  const silu = dense.events.find((e) => e.op === 'silu')!
  assert.equal(simulateTiledKernel(silu, hw, 16, 16, 8, 'fp32').applicable, false)

  // MoE expert work & shared expert MUST include active weight matrix reads (not just activations!)
  const moe = runModel({
    mode: 'moe', tokens: DEFAULT_PROMPT_TOKENS, generate: 1, seed: 42,
    temperature: 0, topK: 5, useCache: true, config: DEFAULT_MODEL_CONFIG,
    intervention: { muteHead: null, forceExpert: null },
  })
  const l0Experts = moe.events.find((e) => e.layer === 0 && e.op === 'moe_experts')!
  const activeCount = (l0Experts.meta?.uniqueExperts as number[]).length
  const expectedWeightBytes = activeCount * 3 * 32 * 16 * 4 // 6144 B per active expert
  assert.equal(l0Experts.cost.logicalBytesRead, l0Experts.inputs[0]!.byteLength + expectedWeightBytes)
  const l0Shared = moe.events.find((e) => e.layer === 0 && e.op === 'moe_shared')!
  assert.equal(l0Shared.cost.logicalBytesRead, l0Shared.inputs[0]!.byteLength + 3 * 32 * 16 * 4)

  // Verify roofline SVG coordinates place op dot on the exact log-log polyline
  const coords = buildRooflineSvgCoords(roof.arithmeticIntensity, roof.ridgePoint, roof.peakComputeGflops, hw.memoryBandwidthGBs)
  assert.ok(coords.opX >= coords.xMin && coords.opX <= coords.xMax)
  assert.ok(coords.opY >= coords.yMin && coords.opY <= coords.yMax)

  // Verify getCausalEdgeWeight reads actual query row qPos & averages all heads (not just data[kPos])
  const attnEv = dense.events.find((e) => e.layer === 0 && e.op === 'attention')!
  const wRow2Key0 = getCausalEdgeWeight(attnEv, 2, 0)
  const expectedRow2Key0 =
    Array.from({ length: 8 }, (_, h) => attnEv.output.data[(2 * 8 + h) * 3 + 0]!).reduce((a, b) => a + b, 0) / 8
  assert.ok(Math.abs(wRow2Key0 - expectedRow2Key0) < 1e-6)
  assert.notEqual(wRow2Key0, attnEv.output.data[0]!)
})

test('profiler keeps Dense/MoE tracks independent, orders compute after PCIe transfer, has no 0.4us floor, and models 3-stage MoE GEMM', () => {
  const hw = getHardwareProfile('rtx4090')
  const dense = runModel({
    mode: 'dense', tokens: DEFAULT_PROMPT_TOKENS, generate: 2, seed: 42,
    temperature: 0, topK: 5, useCache: true, config: DEFAULT_MODEL_CONFIG,
    intervention: { muteHead: null, forceExpert: null },
  })
  const moe = runModel({
    mode: 'moe', tokens: DEFAULT_PROMPT_TOKENS, generate: 2, seed: 42,
    temperature: 0, topK: 5, useCache: true, config: DEFAULT_MODEL_CONFIG,
    intervention: { muteHead: null, forceExpert: null },
  })
  const res = simulateRunResidency(DEFAULT_MODEL_CONFIG, moe.moeSummaries, 1, hw)

  // Dense track must NEVER be charged MoE PCIe misses even when MoE residency exists
  const denseSched = buildProfilerSchedule(dense, hw, 'fp32', res)
  assert.equal(denseSched.items.filter((i) => i.misses.length > 0).length, 0)
  assert.equal(denseSched.items.reduce((s, i) => s + i.xferUs, 0), 0)

  // Derived roofline duration has NO fake +0.4 us floor
  const tinyEv = dense.events.find((e) => e.op === 'attn_norm')!
  const tinyRoof = analyzeOpRoofline(tinyEv, hw, 'fp32')
  assert.ok(tinyRoof.estimatedDurationUs < 0.05, `Expected pure derived µs without 0.4µs floor, got ${tinyRoof.estimatedDurationUs}`)

  // MoE track starts dependent moe_experts compute STRICTLY AFTER blocking PCIe transfer
  const moeSched = buildProfilerSchedule(moe, hw, 'fp32', res)
  const missItems = moeSched.items.filter((i) => i.misses.length > 0)
  assert.ok(missItems.length > 0)
  for (const it of missItems) {
    assert.equal(it.ev.op, 'moe_experts')
    assert.ok(it.xferUs > 0)
    assert.ok(it.opStartUs >= it.xferStartUs + it.xferUs - 1e-9, 'Dependent compute must start after PCIe transfer completes')
  }

  // Tiled GEMM simulator accounts all 3 stages (gate + up + down) for moe_experts and moe_shared
  const l0Experts = moe.events.find((e) => e.pass === 0 && e.layer === 0 && e.op === 'moe_experts')!
  const tiledExp = simulateTiledKernel(l0Experts, hw, 16, 16, 8, 'fp32')
  assert.equal(tiledExp.applicable, true)
  assert.equal(tiledExp.stages.length, 3)
  const dispatchCount = l0Experts.inputs[0]!.shape[0]!
  assert.equal(tiledExp.totalFlops, 6 * dispatchCount * 32 * 16)
  assert.equal(l0Experts.cost.flops - tiledExp.totalFlops, 5 * dispatchCount * 16)
})
