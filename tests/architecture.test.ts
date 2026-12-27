import assert from 'node:assert/strict'
import test from 'node:test'
import {
  ARCH_CONSTANTS,
  getCausalAttentionGrid,
  getGqaGroups,
  getMoeRouting,
  getOutputDistribution,
  getPassContext,
  selectTopKExperts,
} from '../src/model/illustrative.ts'

test('prefill and cached decode pass contexts model 3->4 KV progression accurately', () => {
  const pre = getPassContext('prefill')
  assert.deepEqual(pre.activeTokens, ['The', 'cat', 'sat'])
  assert.equal(pre.startPos, 0)
  assert.equal(pre.queryCount, 3)
  assert.equal(pre.kvLength, 3)

  const dec = getPassContext('decode')
  assert.deepEqual(dec.activeTokens, ['on'])
  assert.equal(dec.startPos, 3)
  assert.equal(dec.queryCount, 1)
  assert.equal(dec.kvLength, 4)
  assert.deepEqual(dec.kvTokens, ['The', 'cat', 'sat', 'on'])
})

test('causal attention grid enforces lower-triangular masking with diagonal and normalized rows', () => {
  const preRows = getCausalAttentionGrid('prefill')
  assert.equal(preRows.length, 3)
  for (const row of preRows) {
    let sum = 0
    for (let k = 0; k < row.weights.length; k++) {
      const w = row.weights[k]
      if (k > row.absPos) {
        assert.equal(w, null, `Future key ${k} must be masked for query pos ${row.absPos}`)
      } else {
        assert.ok(typeof w === 'number' && w > 0, `Causal key ${k} <= ${row.absPos} must be active`)
        sum += w
      }
    }
    assert.ok(Math.abs(sum - 1) < 1e-6, `Row ${row.absPos} weights must sum to 1, got ${sum}`)
  }

  const decRows = getCausalAttentionGrid('decode')
  assert.equal(decRows.length, 1)
  assert.equal(decRows[0]!.absPos, 3)
  assert.equal(decRows[0]!.weights.length, 4)
  const decSum = decRows[0]!.weights.reduce<number>((acc, w) => acc + (w ?? 0), 0)
  assert.ok(Math.abs(decSum - 1) < 1e-6)
})

test('GQA 8:2 grouping, MoE top-2 tie-breaking, and output probabilities preserve architectural invariants', () => {
  const groups = getGqaGroups()
  assert.equal(groups.length, ARCH_CONSTANTS.kvHeads)
  assert.deepEqual(groups, [[0, 1, 2, 3], [4, 5, 6, 7]])

  const tied = selectTopKExperts(Array(16).fill(1.0), 2)
  assert.deepEqual(tied.indices, [0, 1])
  assert.ok(Math.abs((tied.weights[0]! + tied.weights[1]!) - 1) < 1e-6)

  const moePre = getMoeRouting('prefill')
  const moeDec = getMoeRouting('decode')
  assert.equal(moePre.idleCount, 14)
  assert.equal(moeDec.idleCount, 14)
  assert.ok(Math.abs(moePre.activeWeights[0]! + moePre.activeWeights[1]! - 1) < 1e-6)

  const outPre = getOutputDistribution('prefill', 'dense')
  const outDec = getOutputDistribution('decode', 'moe')
  assert.equal(outPre[0]!.token, 'on')
  assert.equal(outDec[0]!.token, 'the')
})

test('guide matches the default lab predictions and last-token routing', () => {
  for (const [pass, dense, moe, experts] of [
    ['prefill', '96.9', '96.8', [3, 10]],
    ['decode', '93.7', '93.8', [4, 13]],
  ] as const) {
    for (const mode of ['dense', 'moe'] as const) {
      const predictions = getOutputDistribution(pass, mode)
      assert.equal(predictions.length, 5)
      assert.equal((predictions[0]!.prob * 100).toFixed(1), mode === 'dense' ? dense : moe)
      assert.ok(predictions.reduce((sum, c) => sum + c.prob, 0) < 1, 'Other tokens retain probability mass')
    }
    assert.deepEqual(getMoeRouting(pass).activeExperts, experts)
  }
})
