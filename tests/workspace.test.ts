import assert from 'node:assert/strict'
import test from 'node:test'
import { executeRunBatch } from '../src/lab/core/worker.ts'
import { DEFAULT_MODEL_CONFIG, DEFAULT_PROMPT_TOKENS } from '../src/lab/core/weights.ts'
import { buildSteps } from '../src/model/steps.ts'
import { guideStep, operationFor, selectionFrom } from '../src/navigation.ts'

test('every guide selection opens an operation in the corresponding inference pass', () => {
  for (const mode of ['dense', 'moe', 'compare'] as const) {
    const { primaryRun } = executeRunBatch({
      mode, promptTokens: DEFAULT_PROMPT_TOKENS, generate: 2, seed: 42,
      temperature: 0, topK: 5, useCache: true, lockPrefixes: true,
      config: DEFAULT_MODEL_CONFIG, intervention: { muteHead: null, forceExpert: null },
    })
    for (const pass of ['prefill', 'decode'] as const) {
      for (const { id: step } of buildSteps(mode, pass)) {
        const query = new URLSearchParams({ mode, pass, step })
        const selection = selectionFrom(query)
        assert.deepEqual(selection, { mode, pass, step })
        const op = operationFor(selection)
        assert.equal(guideStep(op), step)
        const event = primaryRun.events.find(e => e.phase === pass && e.op === op)
        assert.ok(event, query.toString())
        if (step === 'embedding') assert.equal(event.output.shape[0], pass === 'prefill' ? 3 : 1)
        if (step === 'ffn_block') assert.equal(event.category, mode === 'moe' ? 'routing' : 'ffn')
      }
    }
  }
})

test('empty and invalid links start at dense prefill embeddings', () => {
  for (const query of ['', 'mode=x&pass=y&step=constructor']) {
    assert.deepEqual(selectionFrom(new URLSearchParams(query)), {
      mode: 'dense', pass: 'prefill', step: 'embedding',
    })
  }
})

test('playback follows the selected layer and returns the sampled token to the input', async () => {
  const { buildSceneGraph } = await import('../src/lab/scene/graphBuilder.ts')
  const { matchingFlows } = await import('../src/lab/scene/flow.ts')
  const { primaryRun, compareRun } = executeRunBatch({
    mode: 'compare', promptTokens: DEFAULT_PROMPT_TOKENS, generate: 2, seed: 42,
    temperature: 2, topK: 16, useCache: true, lockPrefixes: false,
    config: DEFAULT_MODEL_CONFIG, intervention: { muteHead: null, forceExpert: null },
  })
  assert.ok(compareRun)
  for (const selectedTrack of ['primary', 'secondary'] as const) {
    const run: typeof primaryRun = selectedTrack === 'primary' ? primaryRun : compareRun
    const event = (op: string, layer: number | null) =>
      run.events.find(e => e.pass === 1 && e.op === op && e.layer === layer)!
    const graph = buildSceneGraph({
      primaryRun, compareRun, activeEvent: event('mask', 0), selectedTrack,
      viewMode: 'micro', activeProfile: null, residency: null, collapsedBlocks: false, theme: 'light',
    })
    const first = matchingFlows(graph.computeFlows, event('attn_add', 0))
    const last = matchingFlows(graph.computeFlows, event('ffn_add', 3))
    assert.equal(first.length, 1)
    assert.equal(last.length, 1)
    assert.ok(first[0]!.curve.getPoint(1).x < last[0]!.curve.getPoint(0).x)
    const sample = event('greedy', null)
    const [feedback] = matchingFlows(graph.computeFlows, sample)
    assert.ok(feedback)
    const input = graph.bindings.find(b => b.track === selectedTrack && b.op === 'embed')!
    const end = feedback.curve.getPoint(1)
    assert.equal(end.x, input.focusPoint.x)
    assert.equal(end.z + feedback.offset, input.focusPoint.z)
    const output = graph.anchors.find(a => a.id === 'out-' + selectedTrack)!
    assert.ok(output.title.includes('"' + run.vocabulary[sample.output.data[0]!] + '"'))
  }
})

test('restoring a saved run pauses playback at its saved operation', async () => {
  const { WorkspaceStore } = await import('../src/lab/ui/state.ts')
  const store = new WorkspaceStore('moe')
  const saved = store.getActiveEvent()
  const data = store.serialize({ projection: 'orthographic', position: [1, 10, 20], target: [0, 0, 0], zoom: 1 })
  store.stepCursor(1)
  store.state.playing = true
  store.restoreExperiment(data)
  assert.equal(store.state.playing, false)
  assert.equal(store.getActiveEvent().id, saved.id)
  assert.equal(store.getActiveRun().mode, 'moe')
  store.dispose()
})
