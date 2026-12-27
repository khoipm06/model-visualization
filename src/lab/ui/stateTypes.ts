import type {
  CameraSnapshot,
  DepthLevel,
  ExecutionMode,
  InterventionConfig,
  LayoutPreset,
  ModelConfig,
  RunResult,
  StorageDtype,
} from '../core/types.ts'
import type { KvAccounting, ResidencySimulation } from '../hardware/memory.ts'
import type { ArchitectureProfile } from '../profiles/catalog.ts'
import type { ThemeMode } from '../scene/palette.ts'

export type InspectorTab = 'inspect' | 'hardware' | 'memory' | 'profiles' | 'references'
export type StepGranularity = 'operator' | 'layer' | 'token'

export interface BookmarkEntry {
  readonly id: string
  readonly name: string
  readonly camera: CameraSnapshot
  readonly selectedEventId: string | null
  readonly cursor: number
  readonly track?: 'primary' | 'secondary'
}

export interface NavHistoryEntry {
  readonly eventId: string
  readonly track: 'primary' | 'secondary'
}

export interface WorkspaceState {
  theme: ThemeMode
  mode: ExecutionMode
  viewMode: 'micro' | 'logical' | 'physical'
  depth: DepthLevel
  opDepthOverride: Record<string, DepthLevel>
  layout: LayoutPreset
  inspectorTab: InspectorTab
  focusMode: boolean
  leftCollapsed: boolean
  rightCollapsed: boolean
  bottomCollapsed: boolean
  mobileDrawer: 'none' | 'left' | 'right'
  collapsedBlocks: boolean
  followMode: boolean
  showLegend: boolean

  promptTokens: number[]
  generate: number
  seed: number
  temperature: number
  topK: number
  useCache: boolean
  lockPrefixes: boolean
  config: ModelConfig
  intervention: InterventionConfig

  hardwareId: string
  hardwareDtype: StorageDtype
  expertCacheSlots: number
  tileM: number
  tileN: number
  tileK: number

  profiles: ArchitectureProfile[]
  activeProfileId: string | null
  selectedProfileLayer: number
  profileContextLen: number
  profileBatchSize: number
  profileWeightDtype: StorageDtype
  profileKvDtype: StorageDtype

  primaryRun: RunResult
  baselineRun: RunResult | null
  compareRun: RunResult | null
  compareBaselineRun: RunResult | null
  cachedVsFullMaxDiff: number | null
  residency: ResidencySimulation | null
  kvAccounting: KvAccounting

  cursor: number
  selectedTrack: 'primary' | 'secondary'
  selectedEventId: string | null
  selectedCellIndex: number | null
  heatmapScale: 'exact' | 'log' | 'normalized'
  playing: boolean
  stepProgress: number
  reverse: boolean
  speed: number
  granularity: StepGranularity
  breakpoints: Set<string>
  timelineZoom: number
  laneFilter: Set<string>
  referenceQuery: string

  navHistory: NavHistoryEntry[]
  navIndex: number
  bookmarks: BookmarkEntry[]
  webgpuStatus: 'probing' | 'available' | 'unavailable'
  workerBusy: boolean
  statusNotice: string
}
