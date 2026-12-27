import assert from 'node:assert/strict'
import test from 'node:test'
import { computeTensor, createTensor, explainEventCell, formatExactF32 } from '../src/lab/core/math.ts'
import { runModel } from '../src/lab/core/engine.ts'
import { DEFAULT_MODEL_CONFIG, DEFAULT_PROMPT_TOKENS } from '../src/lab/core/weights.ts'

test('8-head causal mask isolates all future scores across heads 0..7', () => {
  const res = runModel({
    mode: 'dense',
    tokens: DEFAULT_PROMPT_TOKENS,
    generate: 2,
    seed: 42,
    temperature: 0,
    topK: 5,
    useCache: true,
    config: DEFAULT_MODEL_CONFIG, // 8 Q heads, 2 KV heads
    intervention: { muteHead: null, forceExpert: null },
  })
  const prefillMasks = res.events.filter((e) => e.pass === 0 && e.op === 'mask')
  assert.equal(prefillMasks.length, 4)
  for (const ev of prefillMasks) {
    const [T, Hq, S] = ev.output.shape
    assert.equal(T, 3)
    assert.equal(Hq, 8)
    assert.equal(S, 3)
    for (let t = 0; t < T!; t++) {
      for (let h = 0; h < Hq!; h++) {
        for (let s = 0; s < S!; s++) {
          const val: number = ev.output.data[(t * Hq! + h) * S! + s]!
          if (s > t) {
            assert.equal(val, -Infinity, `Future leak at layer=${ev.layer} t=${t} h=${h} s=${s}`)
          } else {
            assert.ok(Number.isFinite(val), `Expected finite causal/diagonal score at t=${t} h=${h} s=${s}`)
          }
        }
      }
    }
  }
})

test('fully masked softmax row returns 0 without NaN and reports note in trace', () => {
  const allMasked = createTensor('t.masked', 'Masked row', [2, 3], ['row', 'col'], (i) =>
    i < 3 ? -Infinity : i - 3,
  )
  const probs = computeTensor('t.probs', 'softmax', 'Softmax', [2, 3], ['row', 'col'], [allMasked])
  for (let j = 0; j < 3; j++) {
    assert.equal(probs.data[j], 0, 'Fully masked row must output 0, never NaN')
    assert.ok(!Number.isNaN(probs.data[j]))
  }
  const sumRow1 = (probs.data[3] ?? 0) + (probs.data[4] ?? 0) + (probs.data[5] ?? 0)
  assert.ok(Math.abs(sumRow1 - 1) < 1e-6)
})

test('displayed operands from explainEventCell reproduce 16/16 logits bit-for-bit', () => {
  const res = runModel({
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
  const logitsEvents = res.events.filter((e) => e.op === 'logits')
  assert.equal(logitsEvents.length, 2)
  for (const ev of logitsEvents) {
    assert.equal(ev.output.data.length, 16)
    for (let i = 0; i < 16; i++) {
      const trace = explainEventCell(ev, i)
      assert.equal(trace.terms.length, DEFAULT_MODEL_CONFIG.qHeads * DEFAULT_MODEL_CONFIG.headDim)
      // Recompute strictly by parsing the displayed decimal strings using FP64 accum -> FP32 round
      let acc = 0
      for (const term of trace.terms) {
        const left = Number(term.leftDisplay)
        const right = Number(term.rightDisplay!)
        acc += left * right
      }
      const recomputed = Math.fround(acc)
      assert.equal(
        recomputed,
        ev.output.data[i],
        `Logit ${i} mismatch: recomputed=${recomputed} vs stored=${ev.output.data[i]}`,
      )
      assert.equal(Math.fround(Number(trace.storedDisplay)), ev.output.data[i])
      assert.equal(formatExactF32(recomputed), trace.storedDisplay)
    }
  }
})

test('NaN and +Infinity inputs in softmax are rejected cleanly', () => {
  const badNan = createTensor('t.bad', 'Bad row', [1, 3], ['r', 'c'], (i) => (i === 1 ? Number.NaN : 1))
  assert.throws(() => computeTensor('t.out', 'softmax', 'Softmax', [1, 3], ['r', 'c'], [badNan]), /NaN/)
  const badInf = createTensor('t.inf', 'Inf row', [1, 3], ['r', 'c'], (i) => (i === 2 ? Infinity : 1))
  assert.throws(() => computeTensor('t.out2', 'softmax', 'Softmax', [1, 3], ['r', 'c'], [badInf]), /\+Infinity/)
})

test('seeded sampling explainEventCell traces actual sampled token and RNG draw rather than argmax', () => {
  const res = runModel({
    mode: 'moe',
    tokens: DEFAULT_PROMPT_TOKENS,
    generate: 4,
    seed: 3,
    temperature: 1.5,
    topK: 10,
    useCache: true,
    config: DEFAULT_MODEL_CONFIG,
    intervention: { muteHead: null, forceExpert: null },
  })
  const samples = res.events.filter((e) => e.op === 'greedy')
  assert.equal(samples.length, 4)
  for (const ev of samples) {
    const tr = explainEventCell(ev, 0)
    assert.equal(tr.storedValue, ev.output.data[0])
    assert.equal(tr.preRoundValue, ev.output.data[0])
    assert.ok(tr.expression.includes(`token ${ev.output.data[0]}`), `Expected seeded trace to match stored token ${ev.output.data[0]}, got: ${tr.expression}`)
    assert.ok(tr.terms.length > 0)
  }
})

test('MoE composite ops explain real gate/up/SiLU/down weights, topk softmax, and reproduce to 0 ULP', () => {
  const res = runModel({
    mode: 'moe',
    tokens: DEFAULT_PROMPT_TOKENS,
    generate: 1,
    seed: 42,
    temperature: 0,
    topK: 5,
    useCache: true,
    config: DEFAULT_MODEL_CONFIG,
    intervention: { muteHead: null, forceExpert: null },
  })

  // 1. moe_topk shows real top-2 softmax normalization and reproduces selected weight to 0 ULP
  const topk = res.events.find((e) => e.op === 'moe_topk' && e.layer === 0)!
  const selectedCell = Array.from(topk.output.data).findIndex((v) => v > 0)
  assert.ok(selectedCell >= 0)
  const topkTrace = explainEventCell(topk, selectedCell)
  assert.equal(topkTrace.terms.length, 2)
  assert.equal(Math.fround(topkTrace.preRoundValue), topk.output.data[selectedCell])
  assert.ok(topkTrace.expression.includes('exp('))

  // 2. moe_experts recomputes real gate/up/SiLU/product/down using actual selected expert weights
  const experts = res.events.find((e) => e.op === 'moe_experts' && e.layer === 0)!
  let sawNonZeroRoundingDelta = false
  for (let i = 0; i < 16; i++) {
    const tr = explainEventCell(experts, i)
    assert.equal(tr.terms.length, DEFAULT_MODEL_CONFIG.moeExpertDim)
    let acc = 0
    for (const term of tr.terms) acc += Number(term.leftDisplay) * Number(term.rightDisplay!)
    assert.equal(Math.fround(acc), experts.output.data[i])
    assert.equal(Math.fround(tr.preRoundValue), experts.output.data[i])
    if (Math.abs(tr.roundingDelta) > 0) sawNonZeroRoundingDelta = true
  }
  assert.ok(sawNonZeroRoundingDelta, 'Expected genuine FP64 preRoundValue distinct from FP32 storedValue')

  // 3. moe_shared recomputes real shared expert weights to 0 ULP
  const shared = res.events.find((e) => e.op === 'moe_shared' && e.layer === 0)!
  for (let i = 0; i < 8; i++) {
    const tr = explainEventCell(shared, i)
    assert.equal(tr.terms.length, DEFAULT_MODEL_CONFIG.moeSharedDim)
    let acc = 0
    for (const term of tr.terms) acc += Number(term.leftDisplay) * Number(term.rightDisplay!)
    assert.equal(Math.fround(acc), shared.output.data[i])
  }

  // 4. moe_unpermute & moe_permute
  const unperm = res.events.find((e) => e.op === 'moe_unpermute' && e.layer === 0)!
  for (let i = 0; i < 16; i++) {
    const tr = explainEventCell(unperm, i)
    assert.equal(tr.terms.length, 2)
    let acc = 0
    for (const term of tr.terms) acc += Number(term.leftDisplay) * Number(term.rightDisplay!)
    assert.equal(Math.fround(acc), unperm.output.data[i])
  }
  const perm = res.events.find((e) => e.op === 'moe_permute' && e.layer === 0)!
  const permTrace = explainEventCell(perm, 5)
  assert.equal(permTrace.operands.length, 1)
  assert.equal(permTrace.operands[0]!.value, perm.output.data[5])
})
