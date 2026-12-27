export type ArchMode = 'dense' | 'moe' | 'compare'
export type PassMode = 'prefill' | 'decode'
export type AccentRole = 'blue' | 'teal' | 'ochre' | 'slate'

export type StepId =
  | 'embedding'
  | 'attn_norm'
  | 'qkv_rope'
  | 'gqa_kv'
  | 'causal_attn'
  | 'context_out'
  | 'residual_1'
  | 'ffn_norm'
  | 'ffn_block'
  | 'residual_2'
  | 'lm_head'
  | 'probabilities'

export interface CameraPose {
  readonly pos: readonly [number, number, number]
  readonly lookAt: readonly [number, number, number]
}

export interface GuideEquation {
  readonly tex: string
  readonly note: string
}

export interface StepSpec {
  readonly id: StepId
  readonly index: number
  readonly title: string
  readonly shortLabel: string
  readonly accent: AccentRole
  readonly stageGroup: 'Input' | 'Attention' | 'Feed-Forward' | 'Output'
  readonly summary: string
  readonly equations: readonly GuideEquation[]
  readonly shapeSummary: string
  readonly inputSteps: readonly StepId[]
  readonly camera: CameraPose
}

export interface PassContext {
  readonly activeTokens: readonly string[]
  readonly startPos: number
  readonly kvTokens: readonly string[]
  readonly queryCount: number
  readonly kvLength: number
}

export interface CausalRow {
  readonly queryToken: string
  readonly absPos: number
  readonly weights: readonly (number | null)[]
}

export interface MoeRoutingSample {
  readonly token: string
  readonly scores: readonly number[]
  readonly activeExperts: readonly [number, number]
  readonly activeWeights: readonly [number, number]
  readonly idleCount: number
  readonly sharedLabel: string
}

export interface NextTokenCandidate {
  readonly token: string
  readonly prob: number
}
