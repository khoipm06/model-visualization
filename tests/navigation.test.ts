import assert from 'node:assert/strict'
import test from 'node:test'
import { buildSteps } from '../src/model/steps.ts'
import { AtlasStore } from '../src/ui/state.ts'

test('AtlasStore steps, mode switches, and Focus mode state transitions stay consistent', () => {
  const store = new AtlasStore()
  const steps = buildSteps('dense', 'prefill')
  assert.equal(steps.length, 12)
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
