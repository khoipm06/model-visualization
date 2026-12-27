import type { ArchMode, PassMode, StepId } from './model/types.ts'

interface Selection {
  mode: ArchMode
  pass: PassMode
  step: StepId
}

const operations: Record<StepId, string> = {
  embedding: 'embed',
  attn_norm: 'attn_norm',
  qkv_rope: 'q_proj',
  gqa_kv: 'cache_k',
  causal_attn: 'mask',
  context_out: 'context',
  residual_1: 'attn_add',
  ffn_norm: 'ffn_norm',
  ffn_block: 'swiglu',
  residual_2: 'ffn_add',
  lm_head: 'logits',
  probabilities: 'probabilities',
}

export function selectionFrom(query: URLSearchParams): Selection {
  const mode = query.get('mode')
  const step = query.get('step')
  return {
    mode: mode === 'compare' || mode === 'moe' ? mode : 'dense',
    pass: query.get('pass') === 'decode' ? 'decode' : 'prefill',
    step: step && Object.hasOwn(operations, step) ? step as StepId : 'embedding',
  }
}

export function operationFor({ mode, step }: Selection): string {
  return step === 'ffn_block' && mode === 'moe' ? 'moe_topk' : operations[step]
}

export function guideStep(op: string): StepId {
  switch (op) {
    case 'embed': return 'embedding'
    case 'attn_norm': return 'attn_norm'
    case 'q_proj': case 'k_proj': case 'v_proj': case 'rope_q': case 'rope_k': return 'qkv_rope'
    case 'cache_k': case 'cache_v': return 'gqa_kv'
    case 'scores': case 'mask': case 'attention': return 'causal_attn'
    case 'context': case 'mute_head': case 'o_proj': return 'context_out'
    case 'attn_add': return 'residual_1'
    case 'ffn_norm': return 'ffn_norm'
    case 'ffn_add': return 'residual_2'
    case 'final_norm': case 'logits': return 'lm_head'
    case 'probabilities': case 'greedy': return 'probabilities'
    default: return 'ffn_block'
  }
}

export function labLink({ mode, pass, step }: Selection): string {
  return '?' + new URLSearchParams({ view: 'lab', mode, pass, step, from: 'guide' })
}

export function guideLink(entry: URLSearchParams, current: Selection) {
  const returning = entry.get('from') === 'guide' && entry.has('step')
  const { mode, pass, step } = returning ? selectionFrom(entry) : current
  return {
    href: '?' + new URLSearchParams({ mode, pass, step }),
    label: returning ? '← Resume Guide' : 'Open Guide',
  }
}
