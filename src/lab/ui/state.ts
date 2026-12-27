import { decodeShareHash, encodeShareHash, prepareRestoredExperiment, serializeExperiment } from '../core/experiment.ts'
import { executeRunBatch } from '../core/worker.ts'
import type { BatchRunParams, BatchRunResult } from '../core/worker.ts'
import { ExecutionClient } from '../core/workerClient.ts'
import { DEFAULT_MODEL_CONFIG, DEFAULT_PROMPT_TOKENS } from '../core/weights.ts'
import type {
  CameraSnapshot,
  ExecutionMode,
  LayoutPreset,
  ModelConfig,
  RunResult,
  SavedExperiment,
  TraceEvent,
} from '../core/types.ts'
import { computeKvAccounting, simulateRunResidency } from '../hardware/memory.ts'
import { getHardwareProfile } from '../hardware/profiles.ts'
import type { HardwareProfile } from '../hardware/profiles.ts'
import { ARCHITECTURE_PROFILES } from '../profiles/catalog.ts'
import type { ArchitectureProfile } from '../profiles/catalog.ts'
import type { BookmarkEntry, InspectorTab, StepGranularity, WorkspaceState } from './stateTypes.ts'

export type { BookmarkEntry, InspectorTab, StepGranularity, WorkspaceState } from './stateTypes.ts'

type Listener = () => void

export class WorkspaceStore {
  public state: WorkspaceState
  private listeners = new Set<Listener>()
  private runCounter = 0
  private readonly workerClient: ExecutionClient

  constructor(initialMode: ExecutionMode = 'dense') {
    const hashOverrides = typeof window !== 'undefined' ? decodeShareHash(window.location.hash) : {}
    const config: ModelConfig = {
      ...DEFAULT_MODEL_CONFIG,
      layers: hashOverrides.layers ?? DEFAULT_MODEL_CONFIG.layers,
      kvHeads: hashOverrides.kvHeads ?? DEFAULT_MODEL_CONFIG.kvHeads,
    }
    const mode: ExecutionMode = hashOverrides.mode ?? initialMode
    const initParams: BatchRunParams = {
      mode,
      promptTokens: [...DEFAULT_PROMPT_TOKENS],
      generate: 2,
      seed: hashOverrides.seed ?? 42,
      temperature: 0,
      topK: 5,
      useCache: hashOverrides.useCache ?? true,
      lockPrefixes: true,
      config,
      intervention: { muteHead: null, forceExpert: null },
    }
    const initBatch = executeRunBatch(initParams)
    const hw = getHardwareProfile(hashOverrides.hardwareId ?? 'rtx4090')
    const slots = hashOverrides.expertCacheSlots ?? 2
    const firstScores = initBatch.primaryRun.events.find((e) => e.op === 'scores' && e.layer === 0) ?? initBatch.primaryRun.events[0]!
    const moeSrc = mode === 'compare' ? initBatch.compareRun : mode === 'moe' ? initBatch.primaryRun : null

    this.state = {
      theme: 'light',
      mode,
      viewMode: hashOverrides.viewMode ?? 'micro',
      depth: hashOverrides.depth ?? 'conceptual',
      opDepthOverride: {},
      layout: hashOverrides.layout ?? 'architecture',
      inspectorTab: 'inspect',
      focusMode: false,
      leftCollapsed: false,
      rightCollapsed: false,
      bottomCollapsed: true,
      mobileDrawer: 'none',
      collapsedBlocks: false,
      followMode: false,
      showLegend: false,

      promptTokens: [...DEFAULT_PROMPT_TOKENS],
      generate: 2,
      seed: hashOverrides.seed ?? 42,
      temperature: 0,
      topK: 5,
      useCache: hashOverrides.useCache ?? true,
      lockPrefixes: true,
      config,
      intervention: { muteHead: null, forceExpert: null },

      hardwareId: hw.id,
      hardwareDtype: 'fp32',
      expertCacheSlots: slots,
      tileM: 16,
      tileN: 16,
      tileK: 8,

      profiles: [...ARCHITECTURE_PROFILES],
      activeProfileId: ARCHITECTURE_PROFILES.find(p => p.id === hashOverrides.activeProfileId)?.id ??
        (hashOverrides.viewMode && hashOverrides.viewMode !== 'micro' ? ARCHITECTURE_PROFILES[0]!.id : null),
      selectedProfileLayer: 0,
      profileContextLen: 8192,
      profileBatchSize: 1,
      profileWeightDtype: 'bf16',
      profileKvDtype: 'bf16',

      primaryRun: initBatch.primaryRun,
      baselineRun: initBatch.baselineRun,
      compareRun: initBatch.compareRun,
      compareBaselineRun: initBatch.compareBaselineRun,
      cachedVsFullMaxDiff: initBatch.cachedVsFullMaxDiff,
      residency: moeSrc ? simulateRunResidency(config, moeSrc.moeSummaries, slots, hw) : null,
      kvAccounting: computeKvAccounting(config.layers, config.kvHeads, config.headDim, initParams.promptTokens.length, 1, 'fp32'),

      cursor: firstScores.index,
      selectedTrack: 'primary',
      selectedEventId: firstScores.id,
      selectedCellIndex: 0,
      heatmapScale: 'exact',
      playing: false,
      stepProgress: 1,
      reverse: false,
      speed: 1,
      granularity: 'operator',
      breakpoints: new Set<string>(),
      timelineZoom: 1,
      laneFilter: new Set(['cpu', 'gpu', 'pcie', 'sync', 'memory']),
      referenceQuery: '',

      navHistory: [{ eventId: firstScores.id, track: 'primary' }],
      navIndex: 0,
      bookmarks: [],
      webgpuStatus: 'probing',
      workerBusy: false,
      statusNotice: '',
    }

    this.workerClient = new ExecutionClient({
      onResult: (batch) => {
        this.state.workerBusy = false
        this.applyBatchResult(batch, true)
      },
      onError: (msg) => {
        this.state.workerBusy = false
        this.state.statusNotice = `Execution error: ${msg}`
        this.emit()
      },
    })
  }

  public probeWebGpu(): void {
    const nav = typeof navigator !== 'undefined' ? (navigator as unknown as { gpu?: { requestAdapter(): Promise<unknown | null> } }) : null
    if (!nav?.gpu || typeof nav.gpu.requestAdapter !== 'function') {
      this.state.webgpuStatus = 'unavailable'
      this.emit()
      return
    }
    nav.gpu.requestAdapter()
      .then((adapter) => {
        this.state.webgpuStatus = adapter ? 'available' : 'unavailable'
        this.emit()
      })
      .catch(() => {
        this.state.webgpuStatus = 'unavailable'
        this.emit()
      })
  }

  public subscribe(fn: Listener): () => void {
    this.listeners.add(fn)
    return () => this.listeners.delete(fn)
  }

  public emit(): void {
    for (const fn of this.listeners) fn()
  }

  public getActiveRun(): RunResult {
    const s = this.state
    if (s.mode === 'compare' && s.selectedTrack === 'secondary' && s.compareRun) {
      return s.compareRun
    }
    return s.primaryRun
  }

  public getActiveEvent(): TraceEvent {
    const run = this.getActiveRun()
    const found = run.events.find((e) => e.id === this.state.selectedEventId)
    return found ?? run.events[Math.min(this.state.cursor, run.events.length - 1)] ?? run.events[0]!
  }

  public getHardware(): HardwareProfile {
    return getHardwareProfile(this.state.hardwareId)
  }

  public getActiveProfile(): ArchitectureProfile | null {
    return this.state.profiles.find((p) => p.id === this.state.activeProfileId) ?? null
  }

  public isProfileScope(): boolean {
    return this.state.viewMode !== 'micro' && this.getActiveProfile() !== null
  }

  public selectProfile(profileId: string): void {
    const prof = this.state.profiles.find((p) => p.id === profileId)
    if (!prof) return
    this.state.activeProfileId = prof.id
    this.state.selectedProfileLayer = 0
    this.state.profileContextLen = Math.max(128, Math.min(this.state.profileContextLen, prof.maxPositionEmbeddings))
    this.emit()
  }

  private buildBatchParams(): BatchRunParams {
    const s = this.state
    return {
      mode: s.mode,
      promptTokens: [...s.promptTokens],
      generate: s.generate,
      seed: s.seed,
      temperature: s.temperature,
      topK: s.topK,
      useCache: s.useCache,
      lockPrefixes: s.lockPrefixes,
      config: { ...s.config },
      intervention: { ...s.intervention },
    }
  }

  private applyBatchResult(batch: BatchRunResult, notify: boolean): void {
    this.runCounter++
    const s = this.state
    s.primaryRun = batch.primaryRun
    s.baselineRun = batch.baselineRun
    s.compareRun = batch.compareRun
    s.compareBaselineRun = batch.compareBaselineRun
    s.cachedVsFullMaxDiff = batch.cachedVsFullMaxDiff
    if (s.mode !== 'compare') s.selectedTrack = 'primary'

    const moeSource = s.mode === 'compare' ? s.compareRun : s.mode === 'moe' ? s.primaryRun : null
    s.residency = moeSource
      ? simulateRunResidency(s.config, moeSource.moeSummaries, s.expertCacheSlots, this.getHardware(), 'fp32')
      : null

    const activeRun = this.getActiveRun()
    const clampedCursor = Math.max(0, Math.min(s.cursor, activeRun.events.length - 1))
    const ev = activeRun.events[clampedCursor] ?? activeRun.events[0]!
    s.statusNotice = ''
    s.cursor = ev.index
    s.selectedEventId = ev.id
    s.selectedCellIndex = Math.min(s.selectedCellIndex ?? 0, Math.max(0, ev.output.data.length - 1))
    const cachedTokens = s.useCache ? Math.min(activeRun.tokens.length, s.promptTokens.length + ev.pass) : 0
    s.kvAccounting = computeKvAccounting(s.config.layers, s.config.kvHeads, s.config.headDim, cachedTokens, 1, 'fp32')
    if (notify) this.emit()
  }

  // Guided transitions must replace any pending asynchronous run atomically.
  public recomputeRuns(notify = true, sync = false): void {
    const params = this.buildBatchParams()
    this.state.statusNotice = ''
    if (sync) {
      this.workerClient.dispose()
      this.state.workerBusy = this.state.playing = false
      this.applyBatchResult(executeRunBatch(params), notify)
      return
    }
    this.state.workerBusy = true
    this.workerClient.dispatch(params)
    if (notify && this.state.workerBusy) this.emit()
  }

  public recomputeResidencyOnly(notify = true): void {
    const s = this.state
    const moeSource = s.mode === 'compare' ? s.compareRun : s.mode === 'moe' ? s.primaryRun : null
    s.residency = moeSource
      ? simulateRunResidency(s.config, moeSource.moeSummaries, s.expertCacheSlots, this.getHardware(), 'fp32')
      : null
    if (notify) this.emit()
  }

  public selectEventByIndex(index: number, pushHistory = true): void {
    const s = this.state
    const run = this.getActiveRun()
    const clamped = Math.max(0, Math.min(index, run.events.length - 1))
    const ev = run.events[clamped]
    if (!ev) return
    s.statusNotice = ''
    s.cursor = ev.index
    s.selectedEventId = ev.id
    s.selectedCellIndex = 0
    const cachedTokens = s.useCache ? Math.min(run.tokens.length, s.promptTokens.length + ev.pass) : 0
    s.kvAccounting = computeKvAccounting(s.config.layers, s.config.kvHeads, s.config.headDim, cachedTokens, 1, 'fp32')
    const prevEntry = s.navHistory[s.navIndex]
    if (pushHistory && (prevEntry?.eventId !== ev.id || prevEntry?.track !== s.selectedTrack)) {
      s.navHistory = s.navHistory.slice(Math.max(0, s.navIndex - 30), s.navIndex + 1)
      s.navHistory.push({ eventId: ev.id, track: s.selectedTrack })
      s.navIndex = s.navHistory.length - 1
    }
    this.emit()
  }

  public selectEventById(id: string | null, pushHistory = true, track?: 'primary' | 'secondary'): void {
    if (!id) return
    if (track && this.state.mode === 'compare') {
      this.state.selectedTrack = track
    }
    const run = this.getActiveRun()
    let idx = run.events.findIndex((e) => e.id === id)
    if (idx < 0 && this.state.compareRun) {
      const altIdx = this.state.compareRun.events.findIndex((e) => e.id === id)
      if (altIdx >= 0) {
        this.state.selectedTrack = 'secondary'
        idx = altIdx
      }
    }
    if (idx >= 0) this.selectEventByIndex(idx, pushHistory)
  }

  public stepCursor(delta: 1 | -1): void {
    const s = this.state
    const dir = s.reverse ? -delta : delta
    const events = this.getActiveRun().events
    if (s.granularity === 'operator') {
      this.selectEventByIndex(s.cursor + dir)
      return
    }
    const cur = this.getActiveEvent()
    let idx = s.cursor + dir
    while (idx >= 0 && idx < events.length) {
      const candidate = events[idx]!
      if (s.granularity === 'token' && candidate.pass !== cur.pass) {
        this.selectEventByIndex(idx)
        return
      }
      if (s.granularity === 'layer' && (candidate.layer !== cur.layer || candidate.pass !== cur.pass)) {
        this.selectEventByIndex(idx)
        return
      }
      idx += dir
    }
    this.selectEventByIndex(dir > 0 ? events.length - 1 : 0)
  }

  public applyLayoutPreset(preset: LayoutPreset): void {
    const s = this.state
    s.layout = preset
    s.focusMode = false
    s.leftCollapsed = false
    s.rightCollapsed = false
    s.bottomCollapsed = false
    if (preset === 'architecture') { s.inspectorTab = 'profiles'; s.viewMode = 'micro' }
    else if (preset === 'mathematics') { s.depth = 'mathematical'; s.inspectorTab = 'inspect'; s.bottomCollapsed = true }
    else if (preset === 'execution') { s.depth = 'numerical'; s.inspectorTab = 'inspect'; s.bottomCollapsed = false }
    else if (preset === 'hardware') { s.viewMode = 'micro'; s.inspectorTab = 'hardware' }
    else if (preset === 'memory') { s.viewMode = 'micro'; s.inspectorTab = 'memory' }
    else if (preset === 'profiler') { s.bottomCollapsed = false; s.inspectorTab = 'hardware' }
    else if (preset === 'comparison') { s.mode = 'compare'; s.inspectorTab = 'memory'; this.recomputeRuns(false, true) }
    else if (preset === 'serving') { s.inspectorTab = 'profiles'; s.profileBatchSize = 8; s.profileContextLen = 32768 }
    this.emit()
  }

  public toSavedExperiment(camera: CameraSnapshot): SavedExperiment {
    const s = this.state
    return {
      schemaVersion: 1, savedAt: new Date().toISOString(),
      mode: s.mode, viewMode: s.viewMode, depth: s.depth, layout: s.layout,
      promptTokens: [...s.promptTokens], generate: s.generate, seed: s.seed,
      temperature: s.temperature, topK: s.topK, useCache: s.useCache, lockPrefixes: s.lockPrefixes,
      config: { ...s.config }, intervention: { ...s.intervention },
      hardwareId: s.hardwareId, expertCacheSlots: s.expertCacheSlots, activeProfileId: s.activeProfileId,
      cursor: s.cursor, selectedTrack: s.selectedTrack, selectedEventId: s.selectedEventId,
      selectedCellIndex: s.selectedCellIndex, camera, bookmarks: [...s.bookmarks],
    }
  }

  public restoreExperiment(rawJson: string): SavedExperiment {
    const s = this.state
    const prepared = prepareRestoredExperiment(rawJson, s.profiles.map((p) => p.id))
    const { exp, batch, track, targetEvent, selectedCellIndex, residency, kvAccounting } = prepared
    this.workerClient.dispose()
    s.workerBusy = s.playing = false
    s.stepProgress = 1
    this.runCounter++
    s.mode = exp.mode; s.viewMode = exp.viewMode; s.depth = exp.depth; s.layout = exp.layout
    s.promptTokens = [...exp.promptTokens]; s.generate = exp.generate; s.seed = exp.seed
    s.temperature = exp.temperature; s.topK = exp.topK; s.useCache = exp.useCache; s.lockPrefixes = exp.lockPrefixes
    s.config = { ...exp.config }; s.intervention = { ...exp.intervention }
    s.hardwareId = exp.hardwareId; s.expertCacheSlots = exp.expertCacheSlots; s.activeProfileId = exp.activeProfileId ?? (exp.viewMode === 'micro' ? null : s.profiles[0]!.id)
    s.primaryRun = batch.primaryRun; s.baselineRun = batch.baselineRun
    s.compareRun = batch.compareRun; s.compareBaselineRun = batch.compareBaselineRun
    s.cachedVsFullMaxDiff = batch.cachedVsFullMaxDiff; s.residency = residency; s.kvAccounting = kvAccounting
    s.selectedTrack = track; s.cursor = targetEvent.index; s.selectedEventId = targetEvent.id
    s.selectedCellIndex = selectedCellIndex
    s.bookmarks = [...exp.bookmarks]
    s.navHistory = [{ eventId: targetEvent.id, track }]; s.navIndex = 0
    s.statusNotice = `Restored experiment (${exp.mode.toUpperCase()}, seed ${exp.seed}, cursor #${s.cursor}).`
    this.emit()
    return exp
  }

  public getShareHash(camera: CameraSnapshot): string { return encodeShareHash(this.toSavedExperiment(camera)) }
  public serialize(camera: CameraSnapshot): string { return serializeExperiment(this.toSavedExperiment(camera)) }
  public getRunCounter(): number { return this.runCounter }
  public dispose(): void { this.workerClient.dispose() }
}
