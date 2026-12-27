import assert from 'node:assert/strict'
import test from 'node:test'
import { buildSteps } from '../src/model/steps.ts'
import { guideLink, labLink, selectionFrom } from '../src/navigation.ts'
import { AtlasStore } from '../src/ui/state.ts'

test('AtlasStore steps, mode switches, and Focus mode state transitions stay consistent', () => {
  const store = new AtlasStore()
  const steps = buildSteps('dense', 'prefill')
  assert.equal(steps.length, 12)
  assert.equal(store.getActiveStep().id, 'embedding')
  store.selectStepId('ffn_block')
  assert.equal(store.getActiveStep().id, 'ffn_block')
  store.setMode('compare')
  assert.ok(store.getActiveStep().title.includes('Dense'))
  store.setMobileGuideOpen(true)
  store.setFocusMode(true)
  assert.equal(store.state.focusMode, true)
  assert.equal(store.state.mobileGuideOpen, false, 'Entering Focus closes mobile guide drawer')
  store.setFocusMode(false)
  assert.equal(store.state.focusMode, false)
})

test('Guide retains its selection when a Lab investigation changes architecture, pass and operation', () => {
  const original = { mode: 'compare', pass: 'decode', step: 'ffn_block' } as const
  const entry = new URLSearchParams(labLink(original))
  assert.equal(entry.get('view'), 'lab')
  assert.deepEqual(selectionFrom(entry), original)
  const investigation = { mode: 'dense', pass: 'prefill', step: 'causal_attn' } as const
  const link = guideLink(entry, investigation)
  assert.equal(link.label, '← Resume Guide')
  const back = new URLSearchParams(link.href)
  assert.equal(back.has('view'), false)
  assert.deepEqual(selectionFrom(back), original)
})

test('direct Lab links open Guide at the current operation', () => {
  const current = { mode: 'moe', pass: 'decode', step: 'ffn_block' } as const
  for (const query of ['view=lab', 'view=lab&mode=dense&step=embedding', '']) {
    const back = guideLink(new URLSearchParams(query), current)
    assert.equal(back.label, 'Open Guide')
    assert.deepEqual(selectionFrom(new URLSearchParams(back.href)), current)
  }
})
