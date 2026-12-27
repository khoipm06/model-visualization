import { computeTensor, createTensor, formatExactF32 } from './math.ts'
import { executeMoeLayer } from './moe.ts'
import { makeSamplerRng, sampleNextToken } from './sampler.ts'
import { buildWeights, countParameters, validateModelConfig, VOCABULARY } from './weights.ts'
import type { BlockWeights, ModelWeights } from './weights.ts'
import type {
  MoeLayerSummary,
  OpCategory,
  RunRequest,
  RunResult,
  TensorData,
  TraceEvent,
} from './types.ts'

export { routeTopK } from './moe.ts'
export { sampleNextToken } from './sampler.ts'

const tex = String.raw
const ALLOC_ALIGNMENT = 256

function alignBytes(bytes: number): number {
  return bytes === 0 ? 0 : Math.ceil(bytes / ALLOC_ALIGNMENT) * ALLOC_ALIGNMENT
}

interface CacheEntry {
  k: TensorData
  v: TensorData
}

function executePass(
  model: ModelWeights,
  mode: 'dense' | 'moe',
  ids: readonly number[],
  cache: CacheEntry[],
  pass: number,
  events: TraceEvent[],
  moeSummaries: MoeLayerSummary[],
  req: RunRequest,
  rng: () => number,
): number {
  const cfg = model.config
  const dim = cfg.qHeads * cfg.headDim
  const count = ids.length
  const offset = cache[0]?.k.shape[0] ?? 0
  const seqLen = offset + count
  const phase: 'prefill' | 'decode' = pass === 0 ? 'prefill' : 'decode'
  const kCtx = { ropeBase: cfg.ropeBase, rmsEps: cfg.rmsEps }

  const tokenVec = createTensor(`p${pass}.ids`, 'Token IDs', [count], ['pos'], (i) => ids[i] ?? 0)
  const positions = createTensor(`p${pass}.pos`, 'Positions', [count], ['pos'], (i) => offset + i)
  const kAllocByLayer = Array.from({ length: cfg.layers }, (_, idx) =>
    cache[idx] ? alignBytes(cache[idx]!.k.byteLength) : 0,
  )
  const vAllocByLayer = Array.from({ length: cfg.layers }, (_, idx) =>
    cache[idx] ? alignBytes(cache[idx]!.v.byteLength) : 0,
  )
  let kvPayload = cache.reduce((s, e) => s + e.k.byteLength + e.v.byteLength, 0)
  let kvAlloc = kAllocByLayer.reduce((a, b) => a + b, 0) + vAllocByLayer.reduce((a, b) => a + b, 0)
  let peakBytes = kvAlloc + model.embedding.byteLength
  let layer: number | null = null

  function record(
    op: string, name: string, category: OpCategory, inputs: readonly TensorData[], output: TensorData,
    formula: string, code: string, frameworkCall: string, explanation: string, flops: number,
    meta?: Readonly<Record<string, number | string | boolean | readonly number[]>>,
  ): TensorData {
    if (op === 'cache_k' && layer !== null) {
      if (req.useCache) {
        kvPayload += inputs[inputs.length - 1]!.byteLength
        kAllocByLayer[layer] = alignBytes(output.byteLength)
        kvAlloc = kAllocByLayer.reduce((a, b) => a + b, 0) + vAllocByLayer.reduce((a, b) => a + b, 0)
      }
    } else if (op === 'cache_v' && layer !== null) {
      if (req.useCache) {
        kvPayload += inputs[inputs.length - 1]!.byteLength
        vAllocByLayer[layer] = alignBytes(output.byteLength)
        kvAlloc = kAllocByLayer.reduce((a, b) => a + b, 0) + vAllocByLayer.reduce((a, b) => a + b, 0)
      }
    }
    const readLogical = inputs.reduce((s, t) => s + t.byteLength, 0)
    const writeLogical = output.byteLength
    const actReadBytes = inputs.filter((t) => !t.id.startsWith('w.')).reduce((s, t) => s + t.byteLength, 0)
    const liveBytes = kvAlloc + writeLogical + actReadBytes
    if (liveBytes > peakBytes) peakBytes = liveBytes
    const index = events.length
    events.push({
      id: `p${pass}.e${index}.${op}${layer !== null ? `.l${layer}` : ''}`,
      index, op, name, category, layer, pass, phase,
      provenance: 'computed-cpu', backend: 'CPU FP32-storage / FP64-accum',
      inputIds: inputs.map((t) => t.id), inputs, output,
      formula, code, frameworkCall, explanation,
      cost: {
        flops,
        logicalBytesRead: readLogical,
        logicalBytesWritten: writeLogical,
        physicalBytesRead: inputs.reduce((s, t) => s + alignBytes(t.byteLength), 0),
        physicalBytesWritten: alignBytes(writeLogical),
        liveBytes, peakBytes,
      },
      kvPayloadBytes: kvPayload, kvAllocatedBytes: kvAlloc, meta,
    })
    return output
  }

  function emit(
    op: string, name: string, category: OpCategory, inputs: readonly TensorData[],
    shape: readonly number[], axes: readonly string[],
    formula: string, code: string, frameworkCall: string, explanation: string, flops: number,
    meta?: Readonly<Record<string, number | string | boolean | readonly number[]>>,
  ): TensorData {
    const out = computeTensor(`t.p${pass}.${events.length}.${op}`, op, name, shape, axes, inputs, kCtx)
    return record(op, name, category, inputs, out, formula, code, frameworkCall, explanation, flops, meta)
  }

  let x = emit(
    'embed', 'Token embeddings', 'activation', [tokenVec, model.embedding], [count, dim], ['pos', 'dim'],
    tex`X_{t,:} = E_{s_t,:}`, 'x = embedding[token_ids]', 'F.embedding(ids, E)',
    'Gather one embedding vector per input token position.', 0, { tokenIds: [...ids], startPos: offset },
  )

  for (let l = 0; l < model.blocks.length; l++) {
    layer = l
    const w: BlockWeights = model.blocks[l]!
    const nIn = emit(
      'attn_norm', 'Attention RMSNorm', 'norm', [x, w.attentionGain], [count, dim], ['pos', 'dim'],
      tex`\tilde{x}_i = \frac{x_i g_i}{\sqrt{\frac{1}{d}\sum_j x_j^2 + \varepsilon}}`,
      'x_norm = x * g / sqrt(mean(x**2, -1) + eps)', 'F.rms_norm(x, (d,), g, eps)',
      'Pre-normalize residual stream before Q/K/V; residual bypass taps x before this norm.', count * (4 * dim + 3),
    )
    const q = emit(
      'q_proj', 'Q projection', 'attention', [nIn, w.wq], [count, cfg.qHeads, cfg.headDim], ['pos', 'q_head', 'head_dim'],
      tex`Q = \tilde{X} W_Q`, 'q = (x_norm @ Wq).reshape(T, Hq, dh)', 'F.linear(x_norm, Wq.T).view(T, Hq, dh)',
      `Project into ${cfg.qHeads} query heads of width ${cfg.headDim}.`, 2 * count * dim * dim,
    )
    const k = emit(
      'k_proj', 'K projection', 'attention', [nIn, w.wk], [count, cfg.kvHeads, cfg.headDim], ['pos', 'kv_head', 'head_dim'],
      tex`K = \tilde{X} W_K`, 'k = (x_norm @ Wk).reshape(T, Hkv, dh)', 'F.linear(x_norm, Wk.T).view(T, Hkv, dh)',
      `Project into ${cfg.kvHeads} shared KV heads (${cfg.qHeads / cfg.kvHeads} Q heads per KV head).`,
      2 * count * dim * cfg.kvHeads * cfg.headDim,
    )
    const v = emit(
      'v_proj', 'V projection', 'attention', [nIn, w.wv], [count, cfg.kvHeads, cfg.headDim], ['pos', 'kv_head', 'head_dim'],
      tex`V = \tilde{X} W_V`, 'v = (x_norm @ Wv).reshape(T, Hkv, dh)', 'F.linear(x_norm, Wv.T).view(T, Hkv, dh)',
      'Project value vectors stored alongside keys in KV cache.', 2 * count * dim * cfg.kvHeads * cfg.headDim,
    )
    const qRot = emit(
      'rope_q', 'RoPE queries', 'attention', [q, positions], q.shape, q.axes,
      tex`q'_{p,2j:2j+2} = R(\theta_{p,j}) q_{p,2j:2j+2}`, 'q_rot = apply_rope(q, positions)', 'apply_rotary_emb(q, cos, sin)',
      'Rotate query channel pairs by absolute token position.', 3 * q.data.length,
    )
    const kRot = emit(
      'rope_k', 'RoPE keys', 'attention', [k, positions], k.shape, k.axes,
      tex`k'_{p,2j:2j+2} = R(\theta_{p,j}) k_{p,2j:2j+2}`, 'k_rot = apply_rope(k, positions)', 'apply_rotary_emb(k, cos, sin)',
      'Rotate key channel pairs by absolute token position before caching.', 3 * k.data.length,
    )
    const past = req.useCache ? cache[l] : undefined
    const kCache = emit(
      'cache_k', req.useCache ? 'Key cache append' : 'Transient keys (no KV cache)', 'kv', past ? [past.k, kRot] : [kRot],
      [seqLen, cfg.kvHeads, cfg.headDim], ['kv_pos', 'kv_head', 'head_dim'],
      req.useCache ? tex`K_{\text{cache}}' = \operatorname{concat}_0(K_{\text{cache}}, K')` : tex`K_{\text{transient}} = K'_{0:T}`,
      req.useCache ? 'k_cache = cat([past_k, k_rot], 0)' : 'k_transient = k_rot  # recomputed full prefix, not persisted',
      req.useCache ? 'past_key_values.update(k_rot, v, layer_idx)' : 'k_transient = k_rot',
      req.useCache
        ? 'Append rotated keys at absolute position; decode appends 1 token while reading all prior positions.'
        : 'KV cache disabled: transient K vectors recomputed for full prefix and discarded after this pass.',
      0, { persistent: req.useCache, transientKvBytes: kRot.byteLength },
    )
    const vCache = emit(
      'cache_v', req.useCache ? 'Value cache append' : 'Transient values (no KV cache)', 'kv', past ? [past.v, v] : [v],
      [seqLen, cfg.kvHeads, cfg.headDim], ['kv_pos', 'kv_head', 'head_dim'],
      req.useCache ? tex`V_{\text{cache}}' = \operatorname{concat}_0(V_{\text{cache}}, V)` : tex`V_{\text{transient}} = V_{0:T}`,
      req.useCache ? 'v_cache = cat([past_v, v], 0)' : 'v_transient = v  # recomputed full prefix, not persisted',
      req.useCache ? 'past_key_values.update(k_rot, v, layer_idx)' : 'v_transient = v',
      req.useCache
        ? 'Append value vectors to per-layer KV cache.'
        : 'KV cache disabled: transient V vectors recomputed for full prefix and discarded after this pass.',
      0, { persistent: req.useCache, transientKvBytes: v.byteLength },
    )
    if (req.useCache) cache[l] = { k: kCache, v: vCache }

    const cells = count * cfg.qHeads * seqLen
    const scores = emit(
      'scores', 'Scaled dot products', 'attention', [qRot, kCache], [count, cfg.qHeads, seqLen], ['pos', 'q_head', 'kv_pos'],
      tex`\begin{aligned}g(h) &= \lfloor h H_{kv}/H_q \rfloor \\ S_{t,h,s} &= \frac{Q'_{t,h} \cdot K'_{s,g(h)}}{\sqrt{d_h}}\end{aligned}`,
      'scores = einsum("thd,shd->ths", q_rot, repeat_kv(k_cache)) / sqrt(dh)', 'matmul(q, k.T) / sqrt(dh)',
      'Compute GQA query-key similarity across all cached positions.', cells * (2 * cfg.headDim + 1),
    )
    const masked = emit(
      'mask', 'Causal mask', 'attention', [scores, positions], scores.shape, scores.axes,
      tex`M_{t,h,s} = \begin{cases} S_{t,h,s} & s \le p_t \\ -\infty & s > p_t \end{cases}`,
      'masked = where(key_pos <= query_pos, scores, -inf)', 'scores.masked_fill(causal_mask, -inf)',
      'Enforce autoregressive causality including the self-attention diagonal s = p_t.', 0,
    )
    const attn = emit(
      'attention', 'Attention softmax', 'attention', [masked], scores.shape, scores.axes,
      tex`P_{t,h,s} = \frac{e^{M_{t,h,s}-m}}{\sum_{s'} e^{M_{t,h,s'}-m}}`,
      'attn = softmax(masked, dim=-1)', 'torch.softmax(masked, dim=-1)',
      'Row-wise stable softmax over key positions; fully masked rows clamp to 0 without NaN.', 4 * cells,
    )
    let ctx = emit(
      'context', 'Weighted values', 'attention', [attn, vCache], [count, cfg.qHeads, cfg.headDim], ['pos', 'q_head', 'head_dim'],
      tex`C_{t,h,:} = \sum_s P_{t,h,s} V_{s,g(h),:}`, 'ctx = einsum("ths,shd->thd", attn, repeat_kv(v_cache))',
      'torch.matmul(attn, repeat_kv(v_cache))', 'Weighted sum of shared KV value vectors per query head.', 2 * cells * cfg.headDim,
    )
    if (req.intervention.muteHead !== null) {
      const mVec = createTensor(`p${pass}.l${l}.mh`, 'Muted head', [1], ['id'], () => req.intervention.muteHead!)
      ctx = emit(
        'mute_head', `Mute Q-head ${req.intervention.muteHead}`, 'error', [ctx, mVec], ctx.shape, ctx.axes,
        tex`C'_{t,h,:} = C_{t,h,:} \cdot \mathbf{1}_{h \ne m}`, `ctx[:, ${req.intervention.muteHead}, :] = 0`,
        'ctx.index_fill_(1, muted_head, 0.0)',
        `Intervention: zero query head ${req.intervention.muteHead} before Wo while preserving baseline.`, 0,
      )
    }
    const oProj = emit(
      'o_proj', 'Output projection Wo', 'attention', [ctx, w.wo], [count, dim], ['pos', 'dim'],
      tex`O = \operatorname{concat}_h(C) W_O`, 'out = ctx.reshape(T, d) @ Wo', 'F.linear(ctx.flatten(1), Wo.T)',
      'Merge all query heads back into the residual stream.', 2 * count * dim * dim,
    )
    x = emit(
      'attn_add', 'Attention residual', 'residual', [x, oProj], [count, dim], ['pos', 'dim'],
      tex`\begin{aligned}O &= \operatorname{concat}_h(C) W_O \\ u &= x + O\end{aligned}`, 'u = x + attn_out', 'u = residual + hidden_states',
      'Rejoin pre-norm residual bypass with attention output.', count * dim,
    )
    const ffnNorm = emit(
      'ffn_norm', 'FFN RMSNorm', 'norm', [x, w.ffnGain], [count, dim], ['pos', 'dim'],
      tex`z = \operatorname{RMSNorm}(u)`, 'z = rms_norm(u, ffn_gain)', 'F.rms_norm(u, (d,), ffn_gain, eps)',
      'Pre-normalize u before FFN/MoE; second residual bypass taps u before this norm.', count * (4 * dim + 3),
    )

    if (mode === 'dense') {
      const gate = emit(
        'gate_proj', 'Gate projection', 'ffn', [ffnNorm, w.dense.gate], [count, cfg.ffnDim], ['pos', 'ffn'],
        tex`G = z W_{\text{gate}}`, 'gate = z @ W_gate', 'F.linear(z, W_gate.T)',
        'Dense SwiGLU gate projection across all FFN channels.', 2 * count * dim * cfg.ffnDim,
      )
      const up = emit(
        'up_proj', 'Up projection', 'ffn', [ffnNorm, w.dense.up], [count, cfg.ffnDim], ['pos', 'ffn'],
        tex`U = z W_{\text{up}}`, 'up = z @ W_up', 'F.linear(z, W_up.T)',
        'Dense SwiGLU up projection.', 2 * count * dim * cfg.ffnDim,
      )
      const act = emit(
        'silu', 'SiLU activation', 'ffn', [gate], gate.shape, gate.axes,
        tex`\operatorname{SiLU}(g) = \frac{g}{1 + e^{-g}}`, 'act = gate * sigmoid(gate)', 'F.silu(gate)',
        'Element-wise SiLU gating nonlinearity.', 4 * gate.data.length,
      )
      const prod = emit(
        'swiglu', 'SwiGLU product', 'ffn', [act, up], up.shape, up.axes,
        tex`H = \operatorname{SiLU}(G) \odot U`, 'h = act * up', 'act * up',
        'Hadamard product of activated gate and up features.', up.data.length,
      )
      const down = emit(
        'down_proj', 'Down projection', 'ffn', [prod, w.dense.down], [count, dim], ['pos', 'dim'],
        tex`D = H W_{\text{down}}`, 'down = h @ W_down', 'F.linear(h, W_down.T)',
        'Project expanded dense features back to model width.', 2 * count * cfg.ffnDim * dim,
      )
      x = emit(
        'ffn_add', 'FFN residual', 'residual', [x, down], [count, dim], ['pos', 'dim'],
        tex`y = u + D`, 'y = u + down', 'y = residual + ffn_out',
        'Rejoin pre-norm residual u with dense SwiGLU output.', count * dim,
      )
    } else {
      x = executeMoeLayer({
        cfg, layer: l, pass, offset, ids, ffnNorm, residualX: x, w,
        forcedExpert: req.intervention.forceExpert?.layer === l ? req.intervention.forceExpert.expert : null,
        emit, record, moeSummaries,
      })
    }
  }

  layer = null
  const finalNorm = emit(
    'final_norm', 'Final RMSNorm', 'norm', [x, model.finalGain], [count, dim], ['pos', 'dim'],
    tex`h = \operatorname{RMSNorm}(y)`, 'h = rms_norm(x, final_gain)', 'F.rms_norm(x, (d,), final_gain, eps)',
    'Final RMSNorm before projecting the last token position into vocabulary logits.', count * (4 * dim + 3),
    { logitSourcePosition: seqLen - 1 },
  )
  const logits = emit(
    'logits', 'Vocabulary logits', 'output', [finalNorm, model.lmHead], [cfg.vocabSize], ['vocab'],
    tex`\ell_v = \sum_{j=0}^{d-1} h_{T-1,j} W_{j,v}`, 'logits = h[-1] @ lm_head', 'F.linear(h[-1], lm_head.T)',
    `Project last position (${seqLen - 1}) into full ${cfg.vocabSize}-token vocabulary logits.`,
    2 * dim * cfg.vocabSize, { logitSourcePosition: seqLen - 1 },
  )
  const probs = emit(
    'probabilities', 'Full distribution softmax', 'output', [logits], [cfg.vocabSize], ['vocab'],
    tex`p_v = \frac{e^{\ell_v - m}}{\sum_{v'} e^{\ell_{v'} - m}}`, 'probs = softmax(logits, dim=-1)', 'torch.softmax(logits, dim=-1)',
    'Full vocabulary probability distribution; top-5 are read from this complete distribution.', 4 * cfg.vocabSize,
  )
  const sampled = sampleNextToken(logits.data, req.temperature, req.topK, rng)
  const sampledTensor = createTensor(`t.p${pass}.sample`, 'Sampled token', [1], ['token'], () => sampled.id)
  const top5 = Array.from(probs.data, (p, id) => ({ id, p })).sort((a, b) => b.p - a.p).slice(0, 5)
    .map((e) => `${VOCABULARY[e.id]}:${formatExactF32(e.p)}`)
  record(
    'greedy', req.temperature <= 0 ? 'Greedy selection' : `Seeded sampling (T=${req.temperature})`,
    'output', [logits, probs], sampledTensor,
    req.temperature <= 0 ? tex`s_{T} = \arg\max_v \ell_v` : tex`s_T \sim \operatorname{TopK}(\operatorname{softmax}(\ell / \tau))`,
    req.temperature <= 0 ? 'next_id = argmax(logits)' : `next_id = sample_topk(logits, temp=${req.temperature}, k=${req.topK})`,
    req.temperature <= 0 ? 'torch.argmax(logits)' : 'torch.multinomial(probs, 1)',
    `Selected "${VOCABULARY[sampled.id]}" (id ${sampled.id}); enters KV cache on next forward pass. Top-5: ${top5.join(', ')}`,
    0,
    {
      sampledId: sampled.id,
      sampledToken: VOCABULARY[sampled.id] ?? '?',
      temperature: req.temperature,
      topK: req.topK,
      rngDraw: sampled.draw,
      candidateIds: sampled.candidateIds,
      candidateProbs: sampled.candidateProbs,
    },
  )
  return sampled.id
}

export function runModel(req: RunRequest): RunResult {
  validateModelConfig(req.config)
  if (!req.tokens.length) throw new RangeError('Prompt must contain at least one token')
  for (const id of req.tokens) {
    if (!Number.isInteger(id) || id < 0 || id >= req.config.vocabSize) {
      throw new RangeError(`Token ID ${id} out of vocabulary range [0, ${req.config.vocabSize})`)
    }
  }
  if (!Number.isSafeInteger(req.generate) || req.generate < 0 || req.generate > 12) {
    throw new RangeError(`Expected generate count in [0, 12], received ${req.generate}`)
  }
  if (req.intervention.muteHead !== null) {
    if (!Number.isInteger(req.intervention.muteHead) || req.intervention.muteHead < 0 || req.intervention.muteHead >= req.config.qHeads) {
      throw new RangeError(`Muted head ${req.intervention.muteHead} out of range [0, ${req.config.qHeads})`)
    }
  }
  if (req.intervention.forceExpert !== null) {
    const fe = req.intervention.forceExpert
    if (!Number.isInteger(fe.layer) || fe.layer < 0 || fe.layer >= req.config.layers) {
      throw new RangeError(`Forced expert layer ${fe.layer} out of range [0, ${req.config.layers})`)
    }
    if (!Number.isInteger(fe.expert) || fe.expert < 0 || fe.expert >= req.config.moeExperts) {
      throw new RangeError(`Forced expert ${fe.expert} out of range [0, ${req.config.moeExperts})`)
    }
  }

  const weights = buildWeights(req.seed, req.config)
  const events: TraceEvent[] = []
  const moeSummaries: MoeLayerSummary[] = []
  const cache: CacheEntry[] = []
  const sequence = [...req.tokens]
  const rng = makeSamplerRng(req.seed)
  const passes = Math.max(1, req.generate)

  for (let pass = 0; pass < passes; pass++) {
    const ids = req.useCache && pass > 0 ? sequence.slice(-1) : [...sequence]
    const next = executePass(weights, req.mode, ids, req.useCache ? cache : [], pass, events, moeSummaries, req, rng)
    if (req.generate > 0) {
      const forcedNext = req.forcedPrefix?.[req.tokens.length + pass]
      sequence.push(forcedNext !== undefined ? forcedNext : next)
    }
  }

  const lastLogits = [...events].reverse().find((e) => e.op === 'logits')?.output.data
  const lastProbs = [...events].reverse().find((e) => e.op === 'probabilities')?.output.data
  const finalTop5 = lastLogits && lastProbs
    ? Array.from({ length: req.config.vocabSize }, (_, id) => ({
        id, token: VOCABULARY[id] ?? `#${id}`, prob: lastProbs[id] ?? 0, logit: lastLogits[id] ?? 0,
      })).sort((a, b) => b.prob - a.prob).slice(0, 5)
    : []

  return {
    id: `${req.mode}-${req.seed}-${req.useCache ? 'kv' : 'full'}-${sequence.join('_')}`,
    mode: req.mode, weightIdentity: weights.identity, provenance: 'computed-cpu',
    backend: 'CPU FP32-storage / FP64-accum', config: req.config, vocabulary: VOCABULARY,
    promptTokens: [...req.tokens], tokens: sequence, useCache: req.useCache, seed: req.seed,
    temperature: req.temperature, topK: req.topK, intervention: req.intervention,
    events, moeSummaries, params: countParameters(req.config, req.mode), finalTop5,
  }
}
