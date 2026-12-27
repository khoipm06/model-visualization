import assert from 'node:assert/strict'
import test from 'node:test'
import katex from 'katex'
import { buildSteps } from '../src/model/steps.ts'

test('Guide equations render as accessible math for every architecture and pass', () => {
  for (const mode of ['dense', 'moe', 'compare'] as const) {
    for (const pass of ['prefill', 'decode'] as const) {
      for (const step of buildSteps(mode, pass)) {
        const comparison = mode === 'compare' && step.id === 'ffn_block'
        assert.equal(step.equations.length, comparison ? 2 : 1)
        for (const { tex, note } of step.equations) {
          const html = katex.renderToString(tex, { displayMode: true, strict: 'error' })
          assert.match(html, /<math /)
          assert.match(html, /class="katex-html"/)
          assert.ok(note.trim())
        }
      }
    }
  }
})
