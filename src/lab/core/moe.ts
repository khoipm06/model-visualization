import { createTensor } from './tensor.ts'
import { VOCABULARY } from './weights.ts'
import type { BlockWeights, ExpertWeights } from './weights.ts'
import type { ModelConfig, MoeLayerSummary, OpCategory, TensorData } from './types.ts'

const tex = String.raw

export type RecordFn = (
  op: string,
  name: string,
  category: OpCategory,
  inputs: readonly TensorData[],
  output: TensorData,
  formula: string,
  code: string,
  frameworkCall: string,
  explanation: string,
  flops: number,
  meta?: Readonly<Record<string, number | string | boolean | readonly number[]>>,
) => TensorData

export type EmitFn = (
  op: string,
  name: string,
  category: OpCategory,
  inputs: readonly TensorData[],
  shape: readonly number[],
  axes: readonly string[],
  formula: string,
  code: string,
  frameworkCall: string,
  explanation: string,
  flops: number,
  meta?: Readonly<Record<string, number | string | boolean | readonly number[]>>,
) => TensorData

/**
 * Rank expert logits, reject NaN, break ties deterministically by ascending expert index,
 * and apply stable softmax over the selected top-k logits.
 */
export function routeTopK(
  logits: Float32Array,
  tokenCount: number,
  numExperts: number,
  topK: number,
  forcedExpert: number | null,
): { readonly indices: Int32Array; readonly weights: Float32Array } {
  for (let i = 0; i < logits.length; i++) {
    if (Number.isNaN(logits[i])) {
      throw new RangeError(`NaN detected in router logits at index ${i}`)
    }
  }
  if (forcedExpert !== null && (!Number.isInteger(forcedExpert) || forcedExpert < 0 || forcedExpert >= numExperts)) {
    throw new RangeError(`Forced expert ${forcedExpert} out of range [0, ${numExperts})`)
  }
  const indices = new Int32Array(tokenCount * topK)
  const weights = new Float32Array(tokenCount * topK)
  for (let t = 0; t < tokenCount; t++) {
    const base = t * numExperts
    const ranked = Array.from({ length: numExperts }, (_, e) => ({ e, v: logits[base + e] ?? -Infinity }))
    ranked.sort((a, b) => (b.v !== a.v ? b.v - a.v : a.e - b.e))
    let chosen = ranked.slice(0, topK)
    if (forcedExpert !== null && !chosen.some((c) => c.e === forcedExpert)) {
      chosen = [{ e: forcedExpert, v: logits[base + forcedExpert] ?? 0 }, ...chosen.slice(0, topK - 1)]
    }
    let maxV = -Infinity
    for (const c of chosen) {
      if (c.v === Infinity) throw new RangeError(`+Infinity in router logits for token ${t}`)
      if (c.v > maxV) maxV = c.v
    }
    let sumExp = 0
    const exps = chosen.map((c) => {
      const e = Number.isFinite(maxV) && c.v !== -Infinity ? Math.exp(c.v - maxV) : 0
      sumExp += e
      return e
    })
    for (let k = 0; k < topK; k++) {
      indices[t * topK + k] = chosen[k]?.e ?? 0
      weights[t * topK + k] = sumExp > 0 ? Math.fround((exps[k] ?? 0) / sumExp) : 0
    }
  }
  return { indices, weights }
}

export function runExpertSwiGLU(xRow: Float32Array, expert: ExpertWeights, dim: number): Float32Array {
  const width = expert.gate.shape[1] ?? 1
  const gated = new Float32Array(width)
  for (let c = 0; c < width; c++) {
    let gSum = 0
    let uSum = 0
    for (let j = 0; j < dim; j++) {
      const xv = xRow[j] ?? 0
      gSum += xv * (expert.gate.data[j * width + c] ?? 0)
      uSum += xv * (expert.up.data[j * width + c] ?? 0)
    }
    const gF = Math.fround(gSum)
    const uF = Math.fround(uSum)
    const silu = Math.fround(gF / (1 + Math.exp(-gF)))
    gated[c] = Math.fround(silu * uF)
  }
  const out = new Float32Array(dim)
  for (let c = 0; c < dim; c++) {
    let sum = 0
    for (let j = 0; j < width; j++) {
      sum += (gated[j] ?? 0) * (expert.down.data[j * dim + c] ?? 0)
    }
    out[c] = Math.fround(sum)
  }
  return out
}

export function executeMoeLayer(args: {
  readonly cfg: ModelConfig
  readonly layer: number
  readonly pass: number
  readonly offset: number
  readonly ids: readonly number[]
  readonly ffnNorm: TensorData
  readonly residualX: TensorData
  readonly w: BlockWeights
  readonly forcedExpert: number | null
  readonly emit: EmitFn
  readonly record: RecordFn
  readonly moeSummaries: MoeLayerSummary[]
}): TensorData {
  const { cfg, layer: l, pass, offset, ids, ffnNorm, residualX, w, forcedExpert, emit, record, moeSummaries } = args
  const count = ids.length
  const dim = cfg.qHeads * cfg.headDim

  const rLogits = emit(
    'router_logits', 'Router logits', 'routing', [ffnNorm, w.router], [count, cfg.moeExperts], ['pos', 'expert'],
    tex`R = z W_{\text{router}}`, 'router_logits = z @ W_router', 'F.linear(z, router.weight)',
    `Score all ${cfg.moeExperts} routed experts per token.`, 2 * count * dim * cfg.moeExperts,
  )
  const { indices: topIdx, weights: topW } = routeTopK(rLogits.data, count, cfg.moeExperts, cfg.moeTopK, forcedExpert)

  const sparseWeights = createTensor(
    `t.p${pass}.l${l}.topk`, 'Top-2 routing weights', [count, cfg.moeExperts], ['pos', 'expert'],
    (i) => {
      const t = Math.floor(i / cfg.moeExperts)
      const e = i % cfg.moeExperts
      for (let k = 0; k < cfg.moeTopK; k++) {
        if (topIdx[t * cfg.moeTopK + k] === e) return topW[t * cfg.moeTopK + k] ?? 0
      }
      return 0
    },
  )
  const uniqueSet = new Set<number>()
  for (let i = 0; i < topIdx.length; i++) uniqueSet.add(topIdx[i]!)
  const uniqueExperts = Array.from(uniqueSet).sort((a, b) => a - b)
  const idleExperts = Array.from({ length: cfg.moeExperts }, (_, e) => e).filter((e) => !uniqueSet.has(e))

  record(
    'moe_topk', 'Top-2 route & softmax', 'routing', [rLogits], sparseWeights,
    tex`w_k = \operatorname{softmax}(\operatorname{TopK}_2(R))`,
    'topk_val, topk_idx = topk_stable(router_logits, k=2); w = softmax(topk_val)',
    'torch.topk(router_logits, 2, dim=-1)',
    'Select top-2 experts (tie-break by ascending index) and apply softmax over the chosen pair.',
    count * (cfg.moeExperts + 4 * cfg.moeTopK),
    {
      uniqueExperts,
      idleExperts,
      forcedExpert: forcedExpert ?? -1,
      topIndices: Array.from(topIdx),
      topK: cfg.moeTopK,
    },
  )

  const dispatch: { expert: number; tokenPos: number; weight: number }[] = []
  for (const e of uniqueExperts) {
    for (let t = 0; t < count; t++) {
      for (let k = 0; k < cfg.moeTopK; k++) {
        if (topIdx[t * cfg.moeTopK + k] === e) {
          dispatch.push({ expert: e, tokenPos: t, weight: topW[t * cfg.moeTopK + k] ?? 0 })
        }
      }
    }
  }
  const permuted = createTensor(
    `t.p${pass}.l${l}.perm`, 'Permuted dispatch', [dispatch.length, dim], ['dispatch_slot', 'dim'],
    (i) => ffnNorm.data[dispatch[Math.floor(i / dim)]!.tokenPos * dim + (i % dim)] ?? 0,
  )
  const dispatchExperts = dispatch.map((d) => d.expert)
  const dispatchTokens = dispatch.map((d) => d.tokenPos)
  record(
    'moe_permute', 'Token permutation & dispatch', 'routing', [ffnNorm, sparseWeights], permuted,
    tex`\tilde{Z}_{\pi(t,k)} = z_t`, 'permuted = z[dispatch_token_indices]  # grouped by expert ID',
    'moe_permute(hidden_states, topk_ids)',
    `Group ${dispatch.length} token-expert slots across ${uniqueExperts.length} active experts (${idleExperts.length} idle).`,
    0, { uniqueExperts, dispatchExperts, dispatchTokens },
  )

  const groupedData = new Float32Array(dispatch.length * dim)
  for (let s = 0; s < dispatch.length; s++) {
    const slot = dispatch[s]!
    groupedData.set(runExpertSwiGLU(permuted.data.subarray(s * dim, (s + 1) * dim), w.experts[slot.expert]!, dim), s * dim)
  }
  const groupedOut = createTensor(
    `t.p${pass}.l${l}.grp`, 'Grouped expert SwiGLU', [dispatch.length, dim], ['dispatch_slot', 'dim'],
    (i) => groupedData[i] ?? 0,
  )
  // Attach ALL active expert weight matrices (gate, up, down) directly in inputs for provenance & memory accounting
  const activeWeightTensors: TensorData[] = []
  for (const e of uniqueExperts) {
    const ew = w.experts[e]!
    activeWeightTensors.push(ew.gate, ew.up, ew.down)
  }
  record(
    'moe_experts', 'Grouped expert work', 'ffn', [permuted, ...activeWeightTensors], groupedOut,
    tex`\begin{aligned}G &= z W_{\text{gate}}^{(e)} \\ U &= z W_{\text{up}}^{(e)} \\ H &= \operatorname{SiLU}(G) \odot U \\ E_e(z) &= H W_{\text{down}}^{(e)}\end{aligned}`,
    'out_grouped = grouped_swiglu(permuted, active_experts)', 'grouped_gemm(permuted, expert_weights, group_sizes)',
    `Run SwiGLU on ${uniqueExperts.length} active experts [${uniqueExperts.join(', ')}]; idle experts perform 0 FLOPs.`,
    dispatch.length * (6 * dim * cfg.moeExpertDim + 5 * cfg.moeExpertDim),
    { uniqueExperts, idleExperts, dispatchExperts, dispatchTokens, expertDim: cfg.moeExpertDim },
  )

  const unpermData = new Float64Array(count * dim)
  for (let s = 0; s < dispatch.length; s++) {
    const slot = dispatch[s]!
    for (let c = 0; c < dim; c++) {
      unpermData[slot.tokenPos * dim + c] =
        (unpermData[slot.tokenPos * dim + c] ?? 0) + slot.weight * (groupedOut.data[s * dim + c] ?? 0)
    }
  }
  const routedOut = createTensor(
    `t.p${pass}.l${l}.unperm`, 'Inverse permute & weight', [count, dim], ['pos', 'dim'],
    (i) => unpermData[i] ?? 0,
  )
  record(
    'moe_unpermute', 'Inverse permute & combine', 'routing', [groupedOut, sparseWeights], routedOut,
    tex`Y_{\text{routed},t} = \sum_{k=1}^{2} w_{t,k} E_{e_{t,k}}(z_t)`,
    'routed = scatter_add(grouped_out * weights, token_indices)', 'moe_unpermute_and_reduce(grouped_out, topk_weights)',
    'Restore original token order and weight-sum the two selected expert outputs per token.',
    count * cfg.moeTopK * dim * 2,
    { dispatchExperts, dispatchTokens },
  )

  const sharedData = new Float32Array(count * dim)
  for (let t = 0; t < count; t++) {
    sharedData.set(runExpertSwiGLU(ffnNorm.data.subarray(t * dim, (t + 1) * dim), w.sharedExpert, dim), t * dim)
  }
  const sharedOut = createTensor(
    `t.p${pass}.l${l}.shared`, 'Shared expert SwiGLU', [count, dim], ['pos', 'dim'],
    (i) => sharedData[i] ?? 0,
  )
  record(
    'moe_shared', 'Always-active shared expert', 'ffn',
    [ffnNorm, w.sharedExpert.gate, w.sharedExpert.up, w.sharedExpert.down], sharedOut,
    tex`Y_{\text{shared}} = E_{\text{shared}}(z)`, 'shared = swiglu(z, W_shared)', 'shared_expert(z)',
    'Run the always-active shared expert pinned in VRAM for every token.',
    count * (6 * dim * cfg.moeSharedDim + 5 * cfg.moeSharedDim),
    { sharedDim: cfg.moeSharedDim },
  )

  const combined = emit(
    'moe_combine', 'MoE routed + shared', 'ffn', [routedOut, sharedOut], [count, dim], ['pos', 'dim'],
    tex`Y_{\text{MoE}} = Y_{\text{routed}} + Y_{\text{shared}}`, 'moe_out = routed + shared', 'routed_out + shared_out',
    'Add weighted routed expert outputs and always-active shared expert.', count * dim,
  )
  const out = emit(
    'ffn_add', 'FFN residual', 'residual', [residualX, combined], [count, dim], ['pos', 'dim'],
    tex`y = u + Y_{\text{MoE}}`, 'y = u + moe_out', 'y = residual + moe_out',
    'Rejoin pre-norm residual u with MoE output.', count * dim,
  )

  moeSummaries.push({
    layer: l,
    pass,
    tokenAssignments: Array.from({ length: count }, (_, t) => ({
      position: offset + t,
      token: VOCABULARY[ids[t] ?? 0] ?? '?',
      experts: Array.from({ length: cfg.moeTopK }, (_, k) => topIdx[t * cfg.moeTopK + k] ?? 0),
      weights: Array.from({ length: cfg.moeTopK }, (_, k) => topW[t * cfg.moeTopK + k] ?? 0),
    })),
    uniqueExperts,
    idleExperts,
  })
  return out
}
