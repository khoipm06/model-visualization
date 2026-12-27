import assert from 'node:assert/strict'
import test from 'node:test'
import { runModel } from '../src/lab/core/engine.ts'
import { DEFAULT_MODEL_CONFIG, DEFAULT_PROMPT_TOKENS } from '../src/lab/core/weights.ts'
import { ARCHITECTURE_PROFILES } from '../src/lab/profiles/catalog.ts'
import { estimateProfileMemory } from '../src/lab/profiles/estimator.ts'
import { buildSceneGraph, findMatchingBinding, getCausalEdgeWeight, resolvePassTokenWindow } from '../src/lab/scene/graphBuilder.ts'

test('cached decode builds only active query column ("on" at pos 3) attending all 4 KV positions, while full recompute builds all 4', () => {
  const cached = runModel({
    mode: 'dense', tokens: DEFAULT_PROMPT_TOKENS, generate: 2, seed: 42,
    temperature: 0, topK: 5, useCache: true, config: DEFAULT_MODEL_CONFIG,
    intervention: { muteHead: null, forceExpert: null },
  })
  const full = runModel({
    mode: 'dense', tokens: DEFAULT_PROMPT_TOKENS, generate: 2, seed: 42,
    temperature: 0, topK: 5, useCache: false, config: DEFAULT_MODEL_CONFIG,
    intervention: { muteHead: null, forceExpert: null },
  })

  const cachedWin = resolvePassTokenWindow(cached, 1)
  assert.equal(cachedWin.activeQueryCount, 1)
  assert.equal(cachedWin.startPos, 3)
  assert.equal(cachedWin.kvSeqLen, 4)
  assert.deepEqual(cachedWin.activeTokenIds, [4]) // "on"

  const decodeEvent = cached.events.find((e) => e.pass === 1 && e.op === 'logits')!
  assert.equal(decodeEvent.kvPayloadBytes, 1024)
  const cachedGraph = buildSceneGraph({
    primaryRun: cached, compareRun: null, activeEvent: decodeEvent, selectedTrack: 'primary',
    viewMode: 'micro', activeProfile: null, residency: null, collapsedBlocks: false, theme: 'dark',
  })
  const cachedEmbedBindings = cachedGraph.bindings.filter((b) => b.op === 'embed')
  assert.equal(cachedEmbedBindings.length, 1, 'Cached decode pass 1 must render exactly 1 active query column')
  const tokAnchors = cachedGraph.anchors.filter((a) => a.id.startsWith('tok-'))
  assert.equal(tokAnchors.length, 1)
  assert.equal(tokAnchors[0]!.title, '"on"')
  assert.equal(tokAnchors[0]!.subtitle, 'pos 3')

  // Verify exact causal edge weights for single decode query row 0 across all 4 KV positions sum to ~1
  const attnEv = cached.events.find((e) => e.pass === 1 && e.layer === 0 && e.op === 'attention')!
  let wSum = 0
  for (let k = 0; k < 4; k++) {
    const w = getCausalEdgeWeight(attnEv, 0, k)
    assert.ok(w > 0 && w <= 1)
    wSum += w
  }
  assert.ok(Math.abs(wSum - 1) < 1e-5, `Expected averaged attention weights across 4 KV positions to sum to 1, got ${wSum}`)

  // Full-prefix recompute renders all 4 query columns
  const fullWin = resolvePassTokenWindow(full, 1)
  assert.equal(fullWin.activeQueryCount, 4)
  assert.equal(fullWin.startPos, 0)
  assert.equal(fullWin.kvSeqLen, 4)
  const fullDecodeEvent = full.events.find((e) => e.pass === 1 && e.op === 'logits')!
  const fullGraph = buildSceneGraph({
    primaryRun: full, compareRun: null, activeEvent: fullDecodeEvent, selectedTrack: 'primary',
    viewMode: 'micro', activeProfile: null, residency: null, collapsedBlocks: false, theme: 'dark',
  })
  assert.equal(fullGraph.bindings.filter((b) => b.op === 'embed').length, 4)
})

test('every emitted Dense and MoE operator binds cleanly and Compare secondary track highlights MoE track', () => {
  const dense = runModel({
    mode: 'dense', tokens: DEFAULT_PROMPT_TOKENS, generate: 1, seed: 42,
    temperature: 0, topK: 5, useCache: true, config: DEFAULT_MODEL_CONFIG,
    intervention: { muteHead: null, forceExpert: null },
  })
  const moe = runModel({
    mode: 'moe', tokens: DEFAULT_PROMPT_TOKENS, generate: 1, seed: 42,
    temperature: 0, topK: 5, useCache: true, config: DEFAULT_MODEL_CONFIG,
    intervention: { muteHead: null, forceExpert: null },
  })
  const moeTopk = moe.events.find((e) => e.pass === 0 && e.layer === 0 && e.op === 'moe_topk')!
  const cmpGraph = buildSceneGraph({
    primaryRun: dense, compareRun: moe, activeEvent: moeTopk, selectedTrack: 'secondary',
    viewMode: 'micro', activeProfile: null, residency: null, collapsedBlocks: false, theme: 'dark',
  })

  for (const ev of dense.events) {
    const match = findMatchingBinding(cmpGraph.bindings, ev, 'primary')
    assert.ok(match, `Missing primary Compare binding for Dense op ${ev.op} (layer ${ev.layer})`)
    assert.equal(match.track, 'primary')
  }
  for (const ev of moe.events) {
    const match = findMatchingBinding(cmpGraph.bindings, ev, 'secondary')
    assert.ok(match, `Missing secondary Compare binding for MoE op ${ev.op} (layer ${ev.layer})`)
    assert.equal(match.track, 'secondary')
  }

  const callout = cmpGraph.anchors.find((a) => a.id === 'active-callout')
  assert.ok(callout, 'Active callout must be placed for secondary MoE track event')
  assert.ok(callout.worldPos.z > 0, `Expected secondary MoE callout at z > 0, got z=${callout.worldPos.z}`)
})

test('profile Logical vs Physical graphs distinguish topology from storage and call out selectedProfileLayer', () => {
  const dense = runModel({
    mode: 'dense', tokens: DEFAULT_PROMPT_TOKENS, generate: 1, seed: 42,
    temperature: 0, topK: 5, useCache: true, config: DEFAULT_MODEL_CONFIG,
    intervention: { muteHead: null, forceExpert: null },
  })
  const q4 = ARCHITECTURE_PROFILES.find((p) => p.id === 'qwen4-35b-a3b')!
  const est = estimateProfileMemory(q4, 65536, 1)

  const logical = buildSceneGraph({
    primaryRun: dense, compareRun: null, activeEvent: null, selectedTrack: 'primary',
    viewMode: 'logical', activeProfile: q4, selectedProfileLayer: 7, profileEstimate: est,
    residency: null, collapsedBlocks: false, theme: 'dark',
  })
  const physical = buildSceneGraph({
    primaryRun: dense, compareRun: null, activeEvent: null, selectedTrack: 'primary',
    viewMode: 'physical', activeProfile: q4, selectedProfileLayer: 7, profileEstimate: est,
    residency: null, collapsedBlocks: false, theme: 'dark',
  })
  const logBanner = logical.anchors.find((a) => a.id === 'prof-banner')!
  const phyBanner = physical.anchors.find((a) => a.id === 'prof-banner')!
  assert.ok(logBanner.title.includes('LOGICAL TOPOLOGY'))
  assert.ok(phyBanner.title.includes('PHYSICAL STORAGE'))
  assert.ok(physical.group.children.length > logical.group.children.length, 'Physical view adds weight storage base slabs')
  const callout = physical.anchors.find((a) => a.id === 'active-callout')!
  assert.equal(callout.layer, 7)
  assert.ok(callout.title.includes('L7'))
})
