export type ProvenanceKind =
  | 'computed-cpu'
  | 'derived-analytic'
  | 'simulated-policy'
  | 'measured-instrument'

export type StorageDtype = 'fp32' | 'bf16' | 'fp16' | 'int8' | 'int4'
export type AccumDtype = 'fp64' | 'fp32'
export type ExecutionMode = 'dense' | 'moe' | 'compare'
export type ViewMode = 'micro' | 'logical' | 'physical'
export type DepthLevel = 'conceptual' | 'mathematical' | 'numerical' | 'implementation'
export type LayoutPreset =
  | 'architecture'
  | 'mathematics'
  | 'execution'
  | 'hardware'
  | 'memory'
  | 'profiler'
  | 'comparison'
  | 'serving'
  | 'custom'

export type OpCategory =
  | 'activation'
  | 'weight'
  | 'attention'
  | 'norm'
  | 'ffn'
  | 'residual'
  | 'routing'
  | 'recurrent'
  | 'kv'
  | 'output'
  | 'transfer'
  | 'error'

export interface TensorData {
  readonly id: string
  readonly name: string
  readonly shape: readonly number[]
  readonly strides: readonly number[]
  readonly axes: readonly string[]
  readonly layout: 'row-major'
  readonly storageDtype: StorageDtype
  readonly accumDtype: AccumDtype
  readonly offset: number
  readonly byteLength: number
  readonly data: Float32Array
}

export interface OpCost {
  readonly flops: number
  readonly logicalBytesRead: number
  readonly logicalBytesWritten: number
  readonly physicalBytesRead: number
  readonly physicalBytesWritten: number
  readonly liveBytes: number
  readonly peakBytes: number
}

export interface OperandTrace {
  readonly label: string
  readonly tensorName: string
  readonly index: number
  readonly coords: readonly number[]
  readonly value: number
  readonly display: string
}

export interface ReductionTerm {
  readonly step: number
  readonly leftLabel: string
  readonly leftDisplay: string
  readonly rightLabel?: string
  readonly rightDisplay?: string
  readonly termValue: number
  readonly termDisplay: string
  readonly runningSum: number
  readonly runningSumDisplay: string
}

export interface ScalarTrace {
  readonly eventId: string
  readonly op: string
  readonly flatIndex: number
  readonly coords: readonly number[]
  readonly storageDtype: StorageDtype
  readonly accumDtype: AccumDtype
  readonly expression: string
  readonly operands: readonly OperandTrace[]
  readonly terms: readonly ReductionTerm[]
  readonly preRoundValue: number
  readonly preRoundDisplay: string
  readonly storedValue: number
  readonly storedDisplay: string
  readonly roundingDelta: number
  readonly note?: string
}

export interface TraceEvent {
  readonly id: string
  readonly index: number
  readonly op: string
  readonly name: string
  readonly category: OpCategory
  readonly layer: number | null
  readonly pass: number
  readonly phase: 'prefill' | 'decode'
  readonly provenance: ProvenanceKind
  readonly backend: string
  readonly inputIds: readonly string[]
  readonly inputs: readonly TensorData[]
  readonly output: TensorData
  readonly formula: string
  readonly code: string
  readonly frameworkCall: string
  readonly explanation: string
  readonly cost: OpCost
  readonly kvPayloadBytes: number
  readonly kvAllocatedBytes: number
  readonly meta?: Readonly<Record<string, number | string | boolean | readonly number[]>>
}

export interface ModelConfig {
  readonly layers: number
  readonly qHeads: number
  readonly kvHeads: number
  readonly headDim: number
  readonly ffnDim: number
  readonly moeExperts: number
  readonly moeTopK: number
  readonly moeExpertDim: number
  readonly moeSharedDim: number
  readonly ropeBase: number
  readonly rmsEps: number
  readonly vocabSize: number
}

export interface InterventionConfig {
  readonly muteHead: number | null
  readonly forceExpert: { readonly layer: number; readonly expert: number } | null
}

export interface RunRequest {
  readonly mode: 'dense' | 'moe'
  readonly tokens: readonly number[]
  readonly generate: number
  readonly seed: number
  readonly temperature: number
  readonly topK: number
  readonly useCache: boolean
  readonly config: ModelConfig
  readonly intervention: InterventionConfig
  readonly forcedPrefix?: readonly number[]
}

export interface MoeLayerSummary {
  readonly layer: number
  readonly pass: number
  readonly tokenAssignments: readonly {
    readonly position: number
    readonly token: string
    readonly experts: readonly number[]
    readonly weights: readonly number[]
  }[]
  readonly uniqueExperts: readonly number[]
  readonly idleExperts: readonly number[]
}

export interface ParameterCounts {
  readonly total: number
  readonly activePerToken: number
  readonly embedding: number
  readonly attention: number
  readonly ffnTotal: number
  readonly ffnActive: number
  readonly sharedExpert: number
  readonly lmHead: number
}

export interface RunResult {
  readonly id: string
  readonly mode: 'dense' | 'moe'
  readonly weightIdentity: string
  readonly provenance: ProvenanceKind
  readonly backend: string
  readonly config: ModelConfig
  readonly vocabulary: readonly string[]
  readonly promptTokens: readonly number[]
  readonly tokens: readonly number[]
  readonly useCache: boolean
  readonly seed: number
  readonly temperature: number
  readonly topK: number
  readonly intervention: InterventionConfig
  readonly events: readonly TraceEvent[]
  readonly moeSummaries: readonly MoeLayerSummary[]
  readonly params: ParameterCounts
  readonly finalTop5: readonly { readonly id: number; readonly token: string; readonly prob: number; readonly logit: number }[]
}

export interface CameraSnapshot {
  readonly projection: 'orthographic' | 'perspective'
  readonly position: readonly [number, number, number]
  readonly target: readonly [number, number, number]
  readonly zoom: number
}

export interface SavedExperiment {
  readonly schemaVersion: 1
  readonly savedAt: string
  readonly mode: ExecutionMode
  readonly viewMode: ViewMode
  readonly depth: DepthLevel
  readonly layout: LayoutPreset
  readonly promptTokens: readonly number[]
  readonly generate: number
  readonly seed: number
  readonly temperature: number
  readonly topK: number
  readonly useCache: boolean
  readonly lockPrefixes: boolean
  readonly config: ModelConfig
  readonly intervention: InterventionConfig
  readonly hardwareId: string
  readonly expertCacheSlots: number
  readonly activeProfileId: string | null
  readonly cursor: number
  readonly selectedTrack?: 'primary' | 'secondary'
  readonly selectedEventId: string | null
  readonly selectedCellIndex: number | null
  readonly camera: CameraSnapshot
  readonly bookmarks: readonly {
    readonly id: string
    readonly name: string
    readonly camera: CameraSnapshot
    readonly selectedEventId: string | null
    readonly cursor: number
    readonly track?: 'primary' | 'secondary'
  }[]
}
