import * as THREE from 'three'
import type { OpCategory, RunResult, TraceEvent, ViewMode } from '../core/types.ts'
import type { ArchitectureProfile } from '../profiles/catalog.ts'
import type { ProfileMemoryEstimate } from '../profiles/estimator.ts'
import { getSceneThemePalette, SEMANTIC_PALETTE } from './palette.ts'
import type { ThemeMode } from './palette.ts'
import type { BuiltGraph, SceneLabelAnchor, SceneNodeBinding } from './graphBuilder.ts'

export interface PassTokenWindow {
  readonly activeTokenIds: readonly number[]
  readonly startPos: number
  readonly activeQueryCount: number
  readonly kvSeqLen: number
}

export function resolvePassTokenWindow(run: RunResult, activePass: number): PassTokenWindow {
  const embedEv = run.events.find((e) => e.pass === activePass && e.op === 'embed')
  const fallbackCount = Math.min(run.tokens.length, run.promptTokens.length + activePass)
  const rawIds = embedEv?.meta?.tokenIds
  const activeTokenIds = Array.isArray(rawIds) && rawIds.length > 0
    ? (rawIds as readonly number[])
    : run.tokens.slice(0, fallbackCount)
  const startPos = typeof embedEv?.meta?.startPos === 'number' ? embedEv.meta.startPos : 0
  const activeQueryCount = Math.max(1, embedEv?.output.shape[0] ?? activeTokenIds.length)
  const kvSeqLen = startPos + activeQueryCount
  return { activeTokenIds, startPos, activeQueryCount, kvSeqLen }
}

export function findMatchingBinding(
  bindings: readonly SceneNodeBinding[],
  event: TraceEvent | null,
  selectedTrack: 'primary' | 'secondary',
): SceneNodeBinding | undefined {
  if (!event) return undefined
  return bindings.find(
    (b) =>
      b.track === selectedTrack &&
      ((b.eventId && b.eventId === event.id) || (b.ops.includes(event.op) && b.layer === event.layer)),
  )
}

export function addBoxNode(
  parent: THREE.Group,
  pos: THREE.Vector3,
  size: readonly [number, number, number],
  category: OpCategory,
  edgeInk: number,
  opacity = 0.94,
): THREE.Mesh {
  const geo = new THREE.BoxGeometry(size[0], size[1], size[2])
  const color = SEMANTIC_PALETTE[category].color
  const mat = new THREE.MeshStandardMaterial({
    color,
    roughness: 0.36,
    metalness: 0.08,
    transparent: opacity < 0.99,
    opacity,
  })
  const mesh = new THREE.Mesh(geo, mat)
  mesh.position.copy(pos)
  const edges = new THREE.LineSegments(
    new THREE.EdgesGeometry(geo),
    new THREE.LineBasicMaterial({ color: edgeInk, transparent: true, opacity: Math.min(0.6, opacity) }),
  )
  mesh.add(edges)
  parent.add(mesh)
  return mesh
}

export function addArc(
  parent: THREE.Group,
  points: readonly THREE.Vector3[],
  color: number,
  radius = 0.055,
  opacity = 0.88,
): THREE.CatmullRomCurve3 {
  const curve = new THREE.CatmullRomCurve3([...points])
  const geo = new THREE.TubeGeometry(curve, 24, radius, 8, false)
  const mat = new THREE.MeshStandardMaterial({
    color,
    roughness: 0.35,
    metalness: 0.12,
    transparent: opacity < 0.99,
    opacity,
  })
  parent.add(new THREE.Mesh(geo, mat))
  return curve
}

export function getCausalEdgeWeight(
  attnEv: TraceEvent | undefined,
  qRow: number,
  kPos: number,
): number {
  if (!attnEv) return 0.4
  const [tCount, qHeads, seqLen] = attnEv.output.shape
  if (!tCount || !qHeads || !seqLen || qRow < 0 || qRow >= tCount || kPos < 0 || kPos >= seqLen) return 0.18
  let sum = 0
  for (let h = 0; h < qHeads; h++) {
    sum += attnEv.output.data[(qRow * qHeads + h) * seqLen + kPos] ?? 0
  }
  return sum / qHeads
}

function fmtCompactBytes(b: number): string {
  if (b >= 1e9) return `${(b / 1e9).toFixed(2)} GB`
  if (b >= 1e6) return `${(b / 1e6).toFixed(1)} MB`
  if (b >= 1e3) return `${(b / 1e3).toFixed(0)} KB`
  return `${b} B`
}

export function buildProfileArchitectureGraph(
  profile: ArchitectureProfile,
  theme: ThemeMode,
  viewMode: ViewMode = 'logical',
  selectedProfileLayer = 0,
  est?: ProfileMemoryEstimate | null,
): BuiltGraph {
  const pal = getSceneThemePalette(theme)
  const group = new THREE.Group()
  const bindings: SceneNodeBinding[] = []
  const anchors: SceneLabelAnchor[] = []
  const cols = Math.min(10, profile.layers)
  const rows = Math.ceil(profile.layers / cols)
  const spacingX = 2.6
  const spacingZ = 3.2
  const isPhysical = viewMode === 'physical'
  const selLayer = Math.max(0, Math.min(selectedProfileLayer, profile.layers - 1))

  const kvPerAttnLayer = est && est.attentionLayers > 0 ? est.retainedKvBytes / est.attentionLayers : 0
  const statePerDeltaLayer = est && est.deltaNetLayers > 0
    ? (est.recurrentMatrixStateBytes + est.convStateBytes) / est.deltaNetLayers
    : 0
  const weightPerLayer = est ? est.weightStorageBytes / Math.max(1, profile.layers) : 0
  const maxStateLayer = Math.max(1, kvPerAttnLayer, statePerDeltaLayer)

  for (let l = 0; l < profile.layers; l++) {
    const r = Math.floor(l / cols)
    const c = l % cols
    const x = (c - (cols - 1) / 2) * spacingX
    const z = (r - (rows - 1) / 2) * spacingZ
    const isDelta = profile.layerTypes[l] === 'linear_attention'
    const layerStateBytes = isDelta ? statePerDeltaLayer : kvPerAttnLayer
    const stateRatio = Math.max(0.2, Math.min(1, layerStateBytes / maxStateLayer))
    const cat: OpCategory = isPhysical ? (isDelta ? 'recurrent' : 'kv') : (isDelta ? 'recurrent' : 'attention')
    const boxH = isPhysical ? 0.9 + stateRatio * 2.1 : (isDelta ? 1.45 : 2.15)
    const boxW = isPhysical ? 1.55 : 1.75
    const mesh = addBoxNode(group, new THREE.Vector3(x, boxH / 2, z), [boxW, boxH, 1.6], cat, pal.edgeInk, 0.94)
    if (isPhysical) {
      // Base slab representing static per-layer weight storage separately from dynamic state height
      addBoxNode(group, new THREE.Vector3(x, -0.18, z), [1.9, 0.28, 1.9], 'weight', pal.edgeInk, 0.85)
    }
    const opName = isDelta ? 'deltanet_layer' : 'full_attn_layer'
    mesh.userData = { eventId: null, op: opName, layer: l, track: 'primary' }
    bindings.push({
      eventId: null, op: opName, ops: [opName], layer: l, track: 'primary',
      mesh, baseColor: SEMANTIC_PALETTE[cat].color, baseOpacity: 0.94, focusPoint: new THREE.Vector3(x, boxH / 2, z),
    })
    if (l === 0 || l === 3 || l === profile.layers - 1) {
      anchors.push({
        id: `prof-l-${l}`,
        title: `L${l} ${isDelta ? 'DeltaNet' : profile.indexerBudget ? 'Sparse attention' : 'Full GQA'}`,
        subtitle: isPhysical
          ? `State ${fmtCompactBytes(layerStateBytes)} · W ${fmtCompactBytes(weightPerLayer)}`
          : (isDelta ? 'FP32 matrix + conv4' : `${profile.qHeads}Q:${profile.kvHeads}KV`),
        accentHex: SEMANTIC_PALETTE[cat].hex,
        worldPos: new THREE.Vector3(x, boxH + 0.55, z),
        tier: 'primary',
        layer: l,
      })
    }
  }
  const selBinding = bindings.find((b) => b.layer === selLayer)
  if (selBinding) {
    const isDelta = profile.layerTypes[selLayer] === 'linear_attention'
    const layerState = isDelta ? statePerDeltaLayer : kvPerAttnLayer
    anchors.push({
      id: 'active-callout',
      title: `ACTIVE: L${selLayer} ${isDelta ? 'Gated DeltaNet' : profile.indexerBudget ? 'Sparse attention' : 'Full GQA'} (${isPhysical ? 'Physical' : 'Logical'})`,
      subtitle: isPhysical
        ? `State ${fmtCompactBytes(layerState)} · Weights ${fmtCompactBytes(weightPerLayer)}/L`
        : `${profile.hiddenSize}d · ${isDelta ? `${profile.linearValueHeads ?? 32}V/${profile.linearKeyHeads ?? 16}K linear` : `${profile.qHeads}Q:${profile.kvHeads}KV`}`,
      accentHex: SEMANTIC_PALETTE[isPhysical ? (isDelta ? 'recurrent' : 'kv') : (isDelta ? 'recurrent' : 'attention')].hex,
      worldPos: selBinding.focusPoint.clone().add(new THREE.Vector3(0, 2.5, 0)),
      tier: 'active',
      layer: selLayer,
    })
  }
  anchors.push({
    id: 'prof-banner',
    title: `${profile.name} · ${isPhysical ? 'PHYSICAL STORAGE' : 'LOGICAL TOPOLOGY'}`,
    subtitle: isPhysical && est
      ? `Weights ${fmtCompactBytes(est.weightStorageBytes)} + State ${fmtCompactBytes(est.totalStateBytes)} (Ctx ${est.contextLength.toLocaleString()} · B${est.batchSize})`
      : `${profile.patternSummary} · Shapes & Routing (Metadata-Only)`,
    accentHex: SEMANTIC_PALETTE[isPhysical ? 'kv' : 'weight'].hex,
    worldPos: new THREE.Vector3(0, 3.8, -((rows * spacingZ) / 2) - 0.8),
    tier: 'banner',
    layer: null,
  })
  return { group, bindings, anchors, computeFlows: [], transferFlows: [], boundingCenter: new THREE.Vector3(0, 1.1, 0) }
}
