import assert from 'node:assert/strict'
import test from 'node:test'
import { ARCHITECTURE_PROFILES } from '../src/lab/profiles/catalog.ts'
import { estimateProfileMemory, mapSelectionToProfile } from '../src/lab/profiles/estimator.ts'
import { importConfigJson } from '../src/lab/profiles/importer.ts'
import { WorkspaceStore } from '../src/lab/ui/state.ts'

const HYBRID_LAYERS_40 = Array.from({ length: 40 }, (_, i) => (i % 4 === 3 ? 'full_attention' : 'linear_attention'))

const PORTABLE_CONFIG_FIXTURES: readonly { readonly name: string; readonly json: Record<string, unknown> }[] = [
  {
    name: 'Qwen3-8B.json',
    json: {
      model_type: 'qwen3', num_hidden_layers: 36, hidden_size: 4096, intermediate_size: 12288,
      num_attention_heads: 32, num_key_value_heads: 8, head_dim: 128, max_position_embeddings: 40960,
      rms_norm_eps: 1e-6, rope_theta: 1000000, vocab_size: 151936, torch_dtype: 'bfloat16',
    },
  },
  {
    name: 'Qwen3-30B-A3B.json',
    json: {
      model_type: 'qwen3_moe', num_hidden_layers: 48, hidden_size: 2048, intermediate_size: 6144,
      moe_intermediate_size: 768, num_attention_heads: 32, num_key_value_heads: 4, head_dim: 128,
      num_experts: 128, num_experts_per_tok: 8, decoder_sparse_step: 1, mlp_only_layers: [],
      max_position_embeddings: 40960, rms_norm_eps: 1e-6, rope_theta: 1000000, vocab_size: 151936,
    },
  },
  {
    name: 'Qwen3.5-35B-A3B.json',
    json: {
      model_type: 'qwen3_5_moe',
      text_config: {
        model_type: 'qwen3_5_moe_text', num_hidden_layers: 40, hidden_size: 2048, head_dim: 256,
        num_attention_heads: 16, num_key_value_heads: 2, layer_types: HYBRID_LAYERS_40,
        linear_num_key_heads: 16, linear_num_value_heads: 32, linear_key_head_dim: 128,
        linear_value_head_dim: 128, linear_conv_kernel_dim: 4, num_experts: 256, num_experts_per_tok: 8,
        moe_intermediate_size: 512, shared_expert_intermediate_size: 512, max_position_embeddings: 262144,
        rms_norm_eps: 1e-6, vocab_size: 248320, attn_output_gate: true,
        rope_parameters: { rope_theta: 10000000, partial_rotary_factor: 0.25 },
      },
    },
  },
  {
    name: 'Qwen4-35B-A3B.json',
    json: {
      model_type: 'qwen4_moe',
      text_config: {
        model_type: 'qwen4_moe_text', num_hidden_layers: 40, hidden_size: 2048, head_dim: 256,
        num_attention_heads: 16, num_key_value_heads: 2, layer_types: HYBRID_LAYERS_40,
        linear_num_key_heads: 16, linear_num_value_heads: 32, linear_key_head_dim: 128,
        linear_value_head_dim: 128, linear_conv_kernel_dim: 4, num_experts: 256, num_experts_per_tok: 8,
        moe_intermediate_size: 512, shared_expert_intermediate_size: 512, max_position_embeddings: 1048576,
        indexer_budget: 2048, indexer_compress_ratio: 4, indexer_n_heads: 4, indexer_kv_heads: 1,
        indexer_head_dim: 128, output_gate_type: 'sigmoid', rms_norm_eps: 1e-6, vocab_size: 248320,
        rope_parameters: { rope_theta: 10000000, partial_rotary_factor: 0.25 },
      },
    },
  },
]

test('bundled revision-pinned Llama and Qwen profiles include all 7 architectures and metadata-only flags', () => {
  const ids = ARCHITECTURE_PROFILES.map((p) => p.id)
  assert.deepEqual(ids, [
    'llama-3.1-8b', 'llama-3.2-3b', 'qwen3-8b', 'qwen3-30b-a3b',
    'qwen3.5-35b-a3b', 'qwen3.6-35b-a3b', 'qwen4-35b-a3b',
  ])
  for (const p of ARCHITECTURE_PROFILES) {
    assert.equal(p.executionSupport, 'metadata-only')
    assert.equal(p.layerTypes.length, p.layers)
    const est = estimateProfileMemory(p, 8192, 1)
    assert.equal(est.provenance, 'derived-analytic')
    assert.ok(est.totalParams > 1e9)
    assert.ok(est.retainedKvBytes > 0)
  }
})

test('Qwen4 supports full 1M context without 262k cap and sparse selection implies NO KV eviction', () => {
  const q4 = ARCHITECTURE_PROFILES.find((p) => p.id === 'qwen4-35b-a3b')!
  const est = estimateProfileMemory(q4, 1048576, 1)
  assert.equal(est.contextLength, 1048576)
  assert.equal(est.attentionLayers, 10)
  assert.equal(est.deltaNetLayers, 30)
  assert.equal(est.selectedKvPositionsPerStep, 2048)
  assert.ok(est.selectedKvReadBytesPerStep < est.retainedKvBytes)
  assert.ok(est.sparseEvictionNote?.includes('NO KV eviction'))
  assert.ok(est.paramEstimateScopeNote.includes('PLE'))
})

test('mapSelectionToProfile guards incompatible dense FFN vs MoE, moe_shared without shared expert, mute_head vs DeltaNet, and context clamping', () => {
  const q35 = ARCHITECTURE_PROFILES.find((p) => p.id === 'qwen3.5-35b-a3b')!
  const q30 = ARCHITECTURE_PROFILES.find((p) => p.id === 'qwen3-30b-a3b')!
  assert.equal(mapSelectionToProfile('scores', 0, q35).matched, false)
  assert.equal(mapSelectionToProfile('mute_head', 0, q35).matched, false)
  assert.equal(mapSelectionToProfile('gate_proj', 3, q35).matched, false)
  assert.equal(mapSelectionToProfile('scores', 3, q35).matched, true)
  assert.equal(mapSelectionToProfile('moe_shared', 0, q30).matched, false, 'Qwen3-30B-A3B has no shared expert')
  assert.equal(mapSelectionToProfile('moe_shared', 0, q35).matched, true, 'Qwen3.5-35B-A3B has a shared expert')
  const fn = mapSelectionToProfile('final_norm', null, q35)
  assert.equal(fn.matched, true)
  assert.ok(fn.targetLabel.includes('Final RMSNorm'))

  const store = new WorkspaceStore()
  store.selectProfile('qwen4-35b-a3b')
  store.state.profileContextLen = 1048576
  store.selectProfile('qwen3-8b')
  assert.equal(store.state.profileContextLen, 40960, 'Switching to Qwen3-8B must clamp context length to 40,960')
  store.dispose()
})

test('portable config importer validates all Qwen schemas and rejects malformed rotary, eps, head, and sliding configs', () => {
  for (const fx of PORTABLE_CONFIG_FIXTURES) {
    const profile = importConfigJson(JSON.stringify(fx.json), fx.name)
    assert.equal(profile.source, 'imported-config')
    assert.equal(profile.executionSupport, 'metadata-only')
    const est = estimateProfileMemory(profile, 4096, 1)
    assert.ok(Number.isSafeInteger(est.totalStateBytes))
  }

  assert.throws(() => importConfigJson('{bad json'), /Malformed JSON/)
  assert.throws(() => importConfigJson('{"model_type":"unknown_arch"}'), /Unsupported model_type/)
  assert.throws(
    () => importConfigJson(JSON.stringify({ ...PORTABLE_CONFIG_FIXTURES[0]!.json, num_key_value_heads: 3 })),
    /divisible/,
  )
  assert.throws(
    () => importConfigJson(JSON.stringify({ ...PORTABLE_CONFIG_FIXTURES[0]!.json, use_sliding_window: true })),
    /Sliding-window/,
  )
  assert.throws(
    () => importConfigJson(JSON.stringify({ ...PORTABLE_CONFIG_FIXTURES[0]!.json, rope_theta: -10 })),
    /rope_theta/,
  )
  assert.throws(
    () => importConfigJson(JSON.stringify({ ...PORTABLE_CONFIG_FIXTURES[0]!.json, partial_rotary_factor: 1.5 })),
    /partial_rotary_factor/,
  )
  assert.throws(
    () => importConfigJson(JSON.stringify({ ...PORTABLE_CONFIG_FIXTURES[0]!.json, rms_norm_eps: 0 })),
    /rms_norm_eps/,
  )
  // Guard fractional/odd rotary dim, non-divisible indexer heads, string booleans, and unsafe integer sizes
  assert.throws(
    () => importConfigJson(JSON.stringify({ ...PORTABLE_CONFIG_FIXTURES[0]!.json, partial_rotary_factor: 0.3 })),
    /rotary dimension/,
  )
  assert.throws(
    () => importConfigJson(JSON.stringify({ ...PORTABLE_CONFIG_FIXTURES[0]!.json, head_dim: 6, partial_rotary_factor: 0.5 })),
    /rotary dimension/,
  )
  assert.throws(
    () => importConfigJson(JSON.stringify({ ...PORTABLE_CONFIG_FIXTURES[0]!.json, use_sliding_window: 'false' })),
    /use_sliding_window/,
  )
  assert.throws(
    () => importConfigJson(JSON.stringify({ ...PORTABLE_CONFIG_FIXTURES[0]!.json, tie_word_embeddings: 'true' })),
    /tie_word_embeddings/,
  )
  const badQwen4 = structuredClone(PORTABLE_CONFIG_FIXTURES[3]!.json) as { text_config: Record<string, unknown> }
  badQwen4.text_config.indexer_n_heads = 5
  badQwen4.text_config.indexer_kv_heads = 2
  assert.throws(() => importConfigJson(JSON.stringify(badQwen4)), /indexer_n_heads/)
  const hugeCfg = {
    ...PORTABLE_CONFIG_FIXTURES[1]!.json,
    num_hidden_layers: 512, hidden_size: 65536, num_experts: 4096, moe_intermediate_size: 65536,
  }
  assert.throws(() => importConfigJson(JSON.stringify(hugeCfg)), /safe integer/)
})
