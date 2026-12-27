import { computeKvAccounting, simulateRunResidency } from '../hardware/memory.ts'
import type { KvAccounting, ResidencySimulation } from '../hardware/memory.ts'
import { getHardwareProfile, HARDWARE_PROFILES } from '../hardware/profiles.ts'
import type { SavedExperiment, TraceEvent } from './types.ts'
import { validateModelConfig } from './weights.ts'
import { executeRunBatch } from './worker.ts'
import type { BatchRunResult } from './worker.ts'

const VALID_MODES = new Set(['dense', 'moe', 'compare'])
const VALID_VIEWS = new Set(['micro', 'logical', 'physical'])
const VALID_DEPTHS = new Set(['conceptual', 'mathematical', 'numerical', 'implementation'])
const VALID_LAYOUTS = new Set([
  'architecture', 'mathematics', 'execution', 'hardware',
  'memory', 'profiler', 'comparison', 'serving', 'custom',
])
const VALID_HARDWARE_IDS = new Set(HARDWARE_PROFILES.map((h) => h.id))

function validateCamera(raw: unknown, label: string): void {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new Error(`${label} missing camera snapshot`)
  }
  const cam = raw as Record<string, unknown>
  const vecOk = (v: unknown): boolean =>
    Array.isArray(v) && v.length === 3 && v.every((x) => typeof x === 'number' && Number.isFinite(x) && Math.abs(x) <= 1e5)
  if (!vecOk(cam.position) || !vecOk(cam.target)) {
    throw new Error(`${label} camera must contain finite 3D position and target vectors`)
  }
  if (typeof cam.zoom !== 'number' || !Number.isFinite(cam.zoom) || cam.zoom <= 0 || cam.zoom > 20) {
    throw new Error(`Invalid ${label} camera zoom: ${String(cam.zoom)}`)
  }
  if (cam.projection !== 'orthographic' && cam.projection !== 'perspective') {
    throw new Error(`Invalid ${label} camera projection: ${String(cam.projection)}`)
  }
}

function parseOptionalInt(params: URLSearchParams, key: string): number | null {
  if (!params.has(key)) return null
  const raw = params.get(key)
  if (raw === null || raw.trim() === '') return null
  const n = Number(raw)
  return Number.isSafeInteger(n) ? n : null
}

export function serializeExperiment(exp: SavedExperiment): string {
  return JSON.stringify(exp, null, 2)
}

export function parseExperiment(raw: string): SavedExperiment {
  let parsed: unknown
  try {
    parsed = JSON.parse(raw)
  } catch (err) {
    throw new Error(`Invalid experiment JSON: ${err instanceof Error ? err.message : String(err)}`)
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('Experiment payload must be a JSON object')
  }
  const obj = parsed as Record<string, unknown>
  if (obj.schemaVersion !== 1) {
    throw new Error(`Unsupported experiment schemaVersion: ${String(obj.schemaVersion)}`)
  }
  if (obj.savedAt !== undefined && typeof obj.savedAt !== 'string') {
    throw new Error('Experiment savedAt must be a string')
  }
  if (!obj.config || typeof obj.config !== 'object' || Array.isArray(obj.config)) {
    throw new Error('Experiment missing model config')
  }
  const cfg = obj.config as SavedExperiment['config']
  validateModelConfig(cfg)
  if (typeof obj.mode !== 'string' || !VALID_MODES.has(obj.mode)) {
    throw new Error(`Invalid experiment mode: ${String(obj.mode)}`)
  }
  if (typeof obj.viewMode !== 'string' || !VALID_VIEWS.has(obj.viewMode)) {
    throw new Error(`Invalid experiment viewMode: ${String(obj.viewMode)}`)
  }
  if (typeof obj.depth !== 'string' || !VALID_DEPTHS.has(obj.depth)) {
    throw new Error(`Invalid experiment depth: ${String(obj.depth)}`)
  }
  if (typeof obj.layout !== 'string' || !VALID_LAYOUTS.has(obj.layout)) {
    throw new Error(`Invalid experiment layout: ${String(obj.layout)}`)
  }
  if (!Array.isArray(obj.promptTokens) || obj.promptTokens.length === 0 || obj.promptTokens.length > 16 ||
      obj.promptTokens.some((id) => typeof id !== 'number' || !Number.isInteger(id) || id < 0 || id >= cfg.vocabSize)) {
    throw new Error('Experiment promptTokens must contain 1–16 valid integer token IDs within vocabulary range')
  }
  if (typeof obj.generate !== 'number' || !Number.isSafeInteger(obj.generate) || obj.generate < 0 || obj.generate > 12) {
    throw new Error(`Invalid experiment generate count: ${String(obj.generate)}`)
  }
  if (typeof obj.seed !== 'number' || !Number.isSafeInteger(obj.seed)) {
    throw new Error(`Invalid experiment seed: ${String(obj.seed)}`)
  }
  if (typeof obj.temperature !== 'number' || !Number.isFinite(obj.temperature) || obj.temperature < 0 || obj.temperature > 10) {
    throw new Error(`Invalid experiment temperature: ${String(obj.temperature)}`)
  }
  if (typeof obj.topK !== 'number' || !Number.isInteger(obj.topK) || obj.topK < 1 || obj.topK > cfg.vocabSize) {
    throw new Error(`Invalid experiment topK: ${String(obj.topK)}`)
  }
  if (typeof obj.useCache !== 'boolean') {
    throw new Error(`Invalid experiment useCache flag: ${String(obj.useCache)}`)
  }
  if (typeof obj.lockPrefixes !== 'boolean') {
    throw new Error(`Invalid experiment lockPrefixes flag: ${String(obj.lockPrefixes)}`)
  }
  if (typeof obj.hardwareId !== 'string' || !VALID_HARDWARE_IDS.has(obj.hardwareId)) {
    throw new Error(`Invalid experiment hardwareId: ${String(obj.hardwareId)}`)
  }
  if (typeof obj.expertCacheSlots !== 'number' || !Number.isInteger(obj.expertCacheSlots) || obj.expertCacheSlots < 0 || obj.expertCacheSlots > 16) {
    throw new Error(`Invalid experiment expertCacheSlots: ${String(obj.expertCacheSlots)}`)
  }
  if (obj.activeProfileId !== null && (typeof obj.activeProfileId !== 'string' || obj.activeProfileId.trim() === '')) {
    throw new Error(`Invalid experiment activeProfileId: ${String(obj.activeProfileId)}`)
  }
  if (typeof obj.cursor !== 'number' || !Number.isSafeInteger(obj.cursor) || obj.cursor < 0) {
    throw new Error(`Invalid experiment cursor: ${String(obj.cursor)}`)
  }
  if (obj.selectedTrack !== undefined && obj.selectedTrack !== 'primary' && obj.selectedTrack !== 'secondary') {
    throw new Error(`Invalid experiment selectedTrack: ${String(obj.selectedTrack)}`)
  }
  if (obj.selectedEventId !== null && (typeof obj.selectedEventId !== 'string' || obj.selectedEventId.trim() === '')) {
    throw new Error(`Invalid experiment selectedEventId: ${String(obj.selectedEventId)}`)
  }
  if (obj.selectedCellIndex !== null && (typeof obj.selectedCellIndex !== 'number' || !Number.isSafeInteger(obj.selectedCellIndex) || obj.selectedCellIndex < 0)) {
    throw new Error(`Invalid experiment selectedCellIndex: ${String(obj.selectedCellIndex)}`)
  }
  if (!obj.intervention || typeof obj.intervention !== 'object' || Array.isArray(obj.intervention)) {
    throw new Error('Experiment missing intervention object')
  }
  const iv = obj.intervention as Record<string, unknown>
  if (iv.muteHead !== null && (typeof iv.muteHead !== 'number' || !Number.isInteger(iv.muteHead) || iv.muteHead < 0 || iv.muteHead >= cfg.qHeads)) {
    throw new Error(`Invalid experiment intervention.muteHead: ${String(iv.muteHead)}`)
  }
  if (iv.forceExpert !== null) {
    if (!iv.forceExpert || typeof iv.forceExpert !== 'object' || Array.isArray(iv.forceExpert)) {
      throw new Error('Invalid experiment intervention.forceExpert')
    }
    const fe = iv.forceExpert as Record<string, unknown>
    if (typeof fe.layer !== 'number' || !Number.isInteger(fe.layer) || fe.layer < 0 || fe.layer >= cfg.layers) {
      throw new Error(`Invalid experiment intervention.forceExpert.layer: ${String(fe.layer)}`)
    }
    if (typeof fe.expert !== 'number' || !Number.isInteger(fe.expert) || fe.expert < 0 || fe.expert >= cfg.moeExperts) {
      throw new Error(`Invalid experiment intervention.forceExpert.expert: ${String(fe.expert)}`)
    }
  }
  validateCamera(obj.camera, 'Experiment')
  if (!Array.isArray(obj.bookmarks) || obj.bookmarks.length > 64) {
    throw new Error('Experiment bookmarks must be an array of at most 64 entries')
  }
  for (let i = 0; i < obj.bookmarks.length; i++) {
    const bm = obj.bookmarks[i] as Record<string, unknown> | null
    if (!bm || typeof bm !== 'object' || Array.isArray(bm)) {
      throw new Error(`Invalid bookmark[${i}]`)
    }
    if (typeof bm.id !== 'string' || bm.id.trim() === '' || typeof bm.name !== 'string' || bm.name.trim() === '') {
      throw new Error(`Invalid bookmark[${i}] id or name`)
    }
    if (bm.selectedEventId !== null && (typeof bm.selectedEventId !== 'string' || bm.selectedEventId.trim() === '')) {
      throw new Error(`Invalid bookmark[${i}] selectedEventId`)
    }
    if (typeof bm.cursor !== 'number' || !Number.isSafeInteger(bm.cursor) || bm.cursor < 0) {
      throw new Error(`Invalid bookmark[${i}] cursor`)
    }
    if (bm.track !== undefined && bm.track !== 'primary' && bm.track !== 'secondary') {
      throw new Error(`Invalid bookmark[${i}] track`)
    }
    validateCamera(bm.camera, `Bookmark[${i}]`)
  }
  return obj as unknown as SavedExperiment
}

/**
 * Encode a privacy-safe share link hash that omits private user prompts,
 * external weights, and raw trace payloads by default.
 */
export function encodeShareHash(exp: SavedExperiment): string {
  const params = new URLSearchParams()
  params.set('mode', exp.mode)
  params.set('view', exp.viewMode)
  params.set('depth', exp.depth)
  params.set('layout', exp.layout)
  params.set('layers', String(exp.config.layers))
  params.set('kv', String(exp.config.kvHeads))
  params.set('slots', String(exp.expertCacheSlots))
  params.set('hw', exp.hardwareId)
  params.set('cache', exp.useCache ? '1' : '0')
  params.set('seed', String(exp.seed))
  if (exp.activeProfileId) params.set('profile', exp.activeProfileId)
  return '#' + params.toString()
}

export interface ShareHashOverrides {
  readonly mode?: SavedExperiment['mode']
  readonly viewMode?: SavedExperiment['viewMode']
  readonly depth?: SavedExperiment['depth']
  readonly layout?: SavedExperiment['layout']
  readonly layers?: number
  readonly kvHeads?: number
  readonly expertCacheSlots?: number
  readonly hardwareId?: string
  readonly useCache?: boolean
  readonly seed?: number
  readonly activeProfileId?: string | null
}

export interface PreparedRestore {
  readonly exp: SavedExperiment
  readonly batch: BatchRunResult
  readonly track: 'primary' | 'secondary'
  readonly targetEvent: TraceEvent
  readonly selectedCellIndex: number
  readonly residency: ResidencySimulation | null
  readonly kvAccounting: KvAccounting
}

/**
 * Parse, validate, and execute a saved experiment against current loaded profiles
 * before mutating any workspace state. Throws on any schema or runtime mismatch.
 */
export function prepareRestoredExperiment(rawJson: string, availableProfileIds: readonly string[]): PreparedRestore {
  const exp = parseExperiment(rawJson)
  if (exp.activeProfileId !== null && !availableProfileIds.includes(exp.activeProfileId)) {
    throw new Error(`Unknown activeProfileId "${exp.activeProfileId}" (not in loaded profiles)`)
  }
  const batch = executeRunBatch({
    mode: exp.mode, promptTokens: [...exp.promptTokens], generate: exp.generate, seed: exp.seed,
    temperature: exp.temperature, topK: exp.topK, useCache: exp.useCache, lockPrefixes: exp.lockPrefixes,
    config: { ...exp.config }, intervention: { ...exp.intervention },
  })
  let track: 'primary' | 'secondary' =
    exp.mode === 'compare' && exp.selectedTrack === 'secondary' && batch.compareRun ? 'secondary' : 'primary'
  let activeRun = track === 'secondary' && batch.compareRun ? batch.compareRun : batch.primaryRun
  let targetEvent = exp.selectedEventId ? activeRun.events.find((e) => e.id === exp.selectedEventId) : undefined
  if (exp.selectedEventId && !targetEvent && exp.mode === 'compare' && !exp.selectedTrack && batch.compareRun) {
    targetEvent = batch.compareRun.events.find((e) => e.id === exp.selectedEventId)
    if (targetEvent) { track = 'secondary'; activeRun = batch.compareRun }
  }
  if (exp.selectedEventId && !targetEvent) {
    throw new Error(`Saved selectedEventId "${exp.selectedEventId}" does not match restored trace`)
  }
  if (!targetEvent) {
    if (exp.cursor >= activeRun.events.length) {
      throw new Error(`Saved cursor ${exp.cursor} exceeds restored trace length (${activeRun.events.length})`)
    }
    targetEvent = activeRun.events[exp.cursor]!
  }
  if (exp.selectedCellIndex !== null && exp.selectedCellIndex >= targetEvent.output.data.length) {
    throw new Error(`Saved selectedCellIndex ${exp.selectedCellIndex} exceeds tensor size (${targetEvent.output.data.length})`)
  }
  const hw = getHardwareProfile(exp.hardwareId)
  const moeSource = exp.mode === 'compare' ? batch.compareRun : exp.mode === 'moe' ? batch.primaryRun : null
  const residency = moeSource ? simulateRunResidency(exp.config, moeSource.moeSummaries, exp.expertCacheSlots, hw, 'fp32') : null
  const cachedTokens = exp.useCache ? Math.min(activeRun.tokens.length, exp.promptTokens.length + targetEvent.pass) : 0
  const kvAccounting = computeKvAccounting(exp.config.layers, exp.config.kvHeads, exp.config.headDim, cachedTokens, 1, 'fp32')
  return {
    exp, batch, track, targetEvent, selectedCellIndex: exp.selectedCellIndex ?? 0, residency, kvAccounting,
  }
}

export function decodeShareHash(hash: string): ShareHashOverrides {
  const clean = hash.startsWith('#') ? hash.slice(1) : hash
  if (!clean) return {}
  const params = new URLSearchParams(clean)
  const out: Record<string, unknown> = {}
  const mode = params.get('mode')
  if (mode && VALID_MODES.has(mode)) out.mode = mode
  const view = params.get('view')
  if (view && VALID_VIEWS.has(view)) out.viewMode = view
  const depth = params.get('depth')
  if (depth && VALID_DEPTHS.has(depth)) out.depth = depth
  const layout = params.get('layout')
  if (layout && VALID_LAYOUTS.has(layout)) out.layout = layout
  const layers = parseOptionalInt(params, 'layers')
  if (layers !== null && layers >= 1 && layers <= 8) out.layers = layers
  const kv = parseOptionalInt(params, 'kv')
  if (kv !== null && [1, 2, 4, 8].includes(kv)) out.kvHeads = kv
  const slots = parseOptionalInt(params, 'slots')
  if (slots !== null && slots >= 0 && slots <= 16) out.expertCacheSlots = slots
  const hw = params.get('hw')
  if (hw && VALID_HARDWARE_IDS.has(hw)) out.hardwareId = hw
  const cache = params.get('cache')
  if (cache === '0' || cache === '1') out.useCache = cache === '1'
  const seed = parseOptionalInt(params, 'seed')
  if (seed !== null) out.seed = seed
  const profile = params.get('profile')
  if (profile && profile.trim() !== '') out.activeProfileId = profile
  return out as ShareHashOverrides
}
