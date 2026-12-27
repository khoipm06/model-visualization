import * as THREE from 'three'
import { addPipe, type Flow } from './flow.ts'
import type { OpCategory, RunResult, TraceEvent, ViewMode } from '../core/types.ts'
import type { ResidencySimulation } from '../hardware/memory.ts'
import type { ArchitectureProfile } from '../profiles/catalog.ts'
import type { ProfileMemoryEstimate } from '../profiles/estimator.ts'
import {
  addArc, addBoxNode, buildProfileArchitectureGraph,
  findMatchingBinding, getCausalEdgeWeight, resolvePassTokenWindow,
} from './graphHelpers.ts'
import { getSceneThemePalette, SEMANTIC_PALETTE, TOKEN_COLUMN_COLORS } from './palette.ts'
import type { ThemeMode } from './palette.ts'

export { findMatchingBinding, getCausalEdgeWeight, resolvePassTokenWindow } from './graphHelpers.ts'

export interface SceneNodeBinding {
  readonly eventId: string | null
  readonly op: string
  readonly ops: readonly string[]
  readonly layer: number | null
  readonly track: 'primary' | 'secondary'
  readonly mesh: THREE.Mesh
  readonly baseColor: number
  readonly baseOpacity: number
  readonly focusPoint: THREE.Vector3
}

export interface SceneLabelAnchor {
  readonly id: string
  readonly title: string
  readonly subtitle: string
  readonly accentHex: string
  readonly worldPos: THREE.Vector3
  readonly tier: 'primary' | 'detail' | 'active' | 'banner'
  readonly layer: number | null
}

export interface BuiltGraph {
  readonly group: THREE.Group
  readonly bindings: readonly SceneNodeBinding[]
  readonly anchors: readonly SceneLabelAnchor[]
  readonly computeFlows: readonly Flow[]
  readonly transferFlows: readonly Flow[]
  readonly boundingCenter: THREE.Vector3
}

interface BuildTrackArgs {
  readonly run: RunResult
  readonly activeEvent: TraceEvent | null
  readonly isSelectedTrack: boolean
  readonly zOffset: number
  readonly track: 'primary' | 'secondary'
  readonly residency: ResidencySimulation | null
  readonly collapsedBlocks: boolean
  readonly theme: ThemeMode
  readonly bindings: SceneNodeBinding[]
  readonly anchors: SceneLabelAnchor[]
  readonly computeCurves: Flow[]
  readonly transferCurves: Flow[]
}

function findEvent(run: RunResult, pass: number, op: string, layer: number | null): TraceEvent | undefined {
  return run.events.find((e) => e.pass === pass && e.op === op && e.layer === layer)
}

function buildExecutableTrack(args: BuildTrackArgs): THREE.Group {
  const { run, activeEvent, isSelectedTrack, zOffset, track, residency, collapsedBlocks, theme, bindings, anchors } = args
  const computeCurves = isSelectedTrack ? args.computeCurves : []
  const transferCurves = isSelectedTrack ? args.transferCurves : []
  const pal = getSceneThemePalette(theme)
  const root = new THREE.Group()
  root.position.set(0, 0, zOffset)
  const activePass = activeEvent?.pass ?? 0
  const trackActive = isSelectedTrack ? activeEvent : null

  const worldOf = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z + zOffset)
  const bind = (mesh: THREE.Mesh, ops: readonly string[], layer: number | null, cat: OpCategory, opacity = 0.94) => {
    const primaryOp = ops[0]!
    const ev = findEvent(run, activePass, primaryOp, layer) ?? run.events.find((e) => e.op === primaryOp && e.layer === layer)
    const worldPos = mesh.position.clone().add(new THREE.Vector3(0, 0, zOffset))
    mesh.userData = { eventId: ev?.id ?? null, op: primaryOp, layer, track }
    bindings.push({
      eventId: ev?.id ?? null, op: primaryOp, ops, layer, track, mesh,
      baseColor: SEMANTIC_PALETTE[cat].color, baseOpacity: opacity, focusPoint: worldPos,
    })
  }

  if (zOffset !== 0) {
    anchors.push({
      id: `banner-${track}`,
      title: run.mode === 'moe' ? 'MoE' : 'Dense', subtitle: '',
      accentHex: run.mode === 'moe' ? SEMANTIC_PALETTE.routing.hex : SEMANTIC_PALETTE.ffn.hex,
      worldPos: worldOf(-16.5, 3.2, 0), tier: 'banner', layer: null,
    })
  }

  // 1. Entry embedding columns: strictly render actual active query tokens from embed event
  const { activeTokenIds, startPos, activeQueryCount, kvSeqLen } = resolvePassTokenWindow(run, activePass)
  const entryX = -15.5
  for (let t = 0; t < activeQueryCount; t++) {
    const absPos = startPos + t
    const z = (t - (activeQueryCount - 1) / 2) * 1.15
    const colGeo = new THREE.BoxGeometry(0.85, 2.6, 0.74)
    const colColor = TOKEN_COLUMN_COLORS[absPos % TOKEN_COLUMN_COLORS.length]!
    const col = new THREE.Mesh(colGeo, new THREE.MeshStandardMaterial({ color: colColor, roughness: 0.35, metalness: 0.1 }))
    col.position.set(entryX, 1.3, z)
    col.add(new THREE.LineSegments(new THREE.EdgesGeometry(colGeo), new THREE.LineBasicMaterial({ color: pal.edgeInk, opacity: 0.6, transparent: true })))
    root.add(col)
    bind(col, ['embed'], null, 'activation')

    const word = run.vocabulary[activeTokenIds[t] ?? 0] ?? '?'
    anchors.push({
      id: `tok-${track}-${absPos}`, title: `"${word}"`, subtitle: `pos ${absPos}`,
      accentHex: `#${colColor.toString(16).padStart(6, '0')}`,
      worldPos: worldOf(entryX, 3.05, z), tier: 'detail', layer: null,
    })
  }
  const wordsPreview = activeTokenIds.slice(0, activeQueryCount).map((id) => run.vocabulary[id] ?? '?').join(' · ')
  anchors.push({
    id: `embed-${track}`,
    title: startPos > 0 ? `Decode Input (${activeQueryCount})` : `Input (${activeQueryCount})`,
    subtitle: startPos > 0 ? `"${wordsPreview}" (pos ${startPos}) · ${kvSeqLen} KV` : wordsPreview,
    accentHex: SEMANTIC_PALETTE.activation.hex,
    worldPos: worldOf(entryX, -0.35, 3.1), tier: 'primary', layer: null,
  })

  // 2. Pre-normalized decoder blocks along X axis
  const blockCount = collapsedBlocks ? 1 : run.config.layers
  const blockSpacing = 7.4
  const startX = -11.2

  for (let b = 0; b < blockCount; b++) {
    const bx = startX + b * blockSpacing
    const padGeo = new THREE.BoxGeometry(6.7, 0.14, 5.5)
    const pad = new THREE.Mesh(padGeo, new THREE.MeshStandardMaterial({ color: pal.padFill, roughness: 0.85 }))
    pad.position.set(bx + 2.75, -0.07, 0)
    pad.add(new THREE.LineSegments(new THREE.EdgesGeometry(padGeo), new THREE.LineBasicMaterial({ color: pal.padEdge })))
    root.add(pad)

    anchors.push({
      id: `blk-${track}-${b}`,
      title: collapsedBlocks ? `Blocks ×${run.config.layers}` : `Block ${b}`,
      subtitle: run.mode === 'moe' ? 'MoE 16+1' : `${run.config.qHeads}Q:${run.config.kvHeads}KV`,
      accentHex: trackActive?.layer === b ? SEMANTIC_PALETTE.attention.hex : '#64748b',
      worldPos: worldOf(bx + 2.75, -0.35, 3.1), tier: 'primary', layer: b,
    })

    bind(addBoxNode(root, new THREE.Vector3(bx, 1.15, 0), [0.55, 2.2, 2.4], 'norm', pal.edgeInk), ['attn_norm'], b, 'norm')

    const qX = bx + 1.15
    const qOps = ['scores', 'q_proj', 'rope_q', 'mask', 'attention', 'context', 'mute_head'] as const
    for (let h = 0; h < run.config.qHeads; h++) {
      const hz = (h - (run.config.qHeads - 1) / 2) * 0.44
      const isMuted = run.intervention.muteHead === h
      const op = isMuted ? 0.42 : 0.95
      bind(addBoxNode(root, new THREE.Vector3(qX, 1.7, hz), [0.44, 0.76, 0.3], isMuted ? 'error' : 'attention', pal.edgeInk, op), qOps, b, isMuted ? 'error' : 'attention', op)
    }
    const kvLenScale = Math.min(2.6, 0.75 + kvSeqLen * 0.34)
    const kvOps = ['cache_k', 'cache_v', 'k_proj', 'v_proj', 'rope_k'] as const
    for (let kv = 0; kv < run.config.kvHeads; kv++) {
      const kz = (kv - (run.config.kvHeads - 1) / 2) * 1.7
      bind(addBoxNode(root, new THREE.Vector3(qX + 0.58, 0.55, kz), [0.58, 0.92, kvLenScale], 'kv', pal.edgeInk, 0.94), kvOps, b, 'kv')
      const groupSize = run.config.qHeads / run.config.kvHeads
      for (let g = 0; g < groupSize; g++) {
        const hz = (kv * groupSize + g - (run.config.qHeads - 1) / 2) * 0.44
        const gqaCurve = addArc(root, [new THREE.Vector3(qX + 0.15, 1.4, hz), new THREE.Vector3(qX + 0.36, 1.02, (hz + kz) / 2), new THREE.Vector3(qX + 0.58, 0.85, kz)], SEMANTIC_PALETTE.kv.color, 0.028, 0.65)
        if (g === 0) computeCurves.push({ curve: gqaCurve, layer: b, ops: ['scores', 'mask', 'attention', 'cache_k', 'cache_v', 'context'], offset: zOffset })
      }
    }

    // Causal attention edges: active query row(s) at absolute position (startPos + qRow) attend all KV 0..absQ
    const attnEv = findEvent(run, activePass, 'attention', b)
    const shownQ = Math.min(activeQueryCount, 6)
    const shownK = Math.min(kvSeqLen, 6)
    for (let qRow = 0; qRow < shownQ; qRow++) {
      const absQ = startPos + qRow
      const maxK = Math.min(absQ, shownK - 1)
      for (let kPos = 0; kPos <= maxK; kPos++) {
        const weight = getCausalEdgeWeight(attnEv, qRow, kPos)
        const z1 = (qRow - (shownQ - 1) / 2) * 0.56
        const z2 = (kPos - (shownK - 1) / 2) * 0.56
        const peakY = absQ === kPos ? 2.75 : 2.38 + (absQ - kPos) * 0.18
        const cCurve = addArc(
          root,
          [new THREE.Vector3(qX, 2.1, z1), new THREE.Vector3(qX + 0.38, peakY, (z1 + z2) / 2), new THREE.Vector3(qX + 0.7, 2.1, z2)],
          SEMANTIC_PALETTE.attention.color, 0.02 + Math.min(0.035, weight * 0.045), 0.45 + Math.min(0.5, weight * 0.6),
        )
        if (qRow === shownQ - 1) computeCurves.push({ curve: cCurve, layer: b, ops: ['scores', 'mask', 'attention'], offset: zOffset })
      }
    }

    anchors.push({
      id: `gqa-${track}-${b}`,
      title: `GQA ${run.config.qHeads}Q → ${run.config.kvHeads}KV`,
      subtitle: startPos > 0 ? `1Q → ${kvSeqLen} cached KV` : 'Causal + diagonal',
      accentHex: SEMANTIC_PALETTE.attention.hex,
      worldPos: worldOf(qX + 0.35, 3.0, 0), tier: 'detail', layer: b,
    })

    bind(addBoxNode(root, new THREE.Vector3(bx + 2.48, 1.15, 0), [0.48, 2.0, 2.0], 'attention', pal.edgeInk), ['o_proj'], b, 'attention')
    bind(addBoxNode(root, new THREE.Vector3(bx + 3.12, 1.15, 0), [0.38, 1.6, 1.6], 'residual', pal.edgeInk), ['attn_add'], b, 'residual')

    const inlet = new THREE.CylinderGeometry(0.07, 0.07, 0.55, 10)
    inlet.rotateZ(Math.PI / 2)
    const branch = new THREE.Mesh(inlet, new THREE.MeshStandardMaterial({ color: SEMANTIC_PALETTE.residual.color }))
    branch.position.set(bx - 0.275, 1.15, 0)
    root.add(branch)
    const resCurve1 = addPipe(root, [bx - 0.55, 1.15, 0], [bx + 3.12, 1.95, 0], 3.45, SEMANTIC_PALETTE.residual.color, 0.068)
    computeCurves.push({ curve: resCurve1, layer: b, ops: ['attn_norm', 'attn_add', 'o_proj', 'q_proj', 'k_proj', 'v_proj', 'rope_q', 'rope_k'], offset: zOffset })

    bind(addBoxNode(root, new THREE.Vector3(bx + 3.78, 1.15, 0), [0.48, 2.1, 2.1], 'norm', pal.edgeInk), ['ffn_norm'], b, 'norm')

    const ffnX = bx + 4.88
    if (run.mode === 'dense') {
      bind(addBoxNode(root, new THREE.Vector3(ffnX - 0.25, 1.45, -0.58), [0.5, 1.75, 1.1], 'ffn', pal.edgeInk), ['gate_proj', 'silu'], b, 'ffn')
      bind(addBoxNode(root, new THREE.Vector3(ffnX - 0.25, 1.45, 0.62), [0.5, 1.75, 1.1], 'ffn', pal.edgeInk), ['up_proj', 'swiglu'], b, 'ffn')
      bind(addBoxNode(root, new THREE.Vector3(ffnX + 0.45, 1.15, 0), [0.48, 2.1, 2.0], 'ffn', pal.edgeInk), ['down_proj'], b, 'ffn')
      anchors.push({
        id: `ffn-${track}-${b}`, title: 'Dense SwiGLU', subtitle: `width ${run.config.ffnDim}`,
        accentHex: SEMANTIC_PALETTE.ffn.hex, worldPos: worldOf(ffnX, 2.8, 0), tier: 'detail', layer: b,
      })
    } else {
      const summary = run.moeSummaries.find((s) => s.pass === activePass && s.layer === b)
      const activeSet = new Set(summary?.uniqueExperts ?? [])
      bind(addBoxNode(root, new THREE.Vector3(ffnX - 0.48, 1.5, 0), [0.35, 1.45, 1.9], 'routing', pal.edgeInk), ['router_logits', 'moe_topk', 'moe_permute'], b, 'routing')

      for (let e = 0; e < run.config.moeExperts; e++) {
        const row = Math.floor(e / 4)
        const col = e % 4
        const isActive = activeSet.has(e)
        const ex = ffnX + 0.12 + (col - 1.5) * 0.28
        const ez = (row - 1.5) * 0.56
        const op = isActive ? 0.98 : 0.2
        const box = addBoxNode(root, new THREE.Vector3(ex, isActive ? 1.4 : 0.72, ez), [0.22, isActive ? 1.5 : 0.58, 0.42], isActive ? 'routing' : 'ffn', pal.edgeInk, op)
        bind(box, ['moe_experts', 'moe_unpermute'], b, isActive ? 'routing' : 'ffn', op)
        box.userData.idleExpert = !isActive
      }
      bind(addBoxNode(root, new THREE.Vector3(ffnX + 0.2, 0.48, 1.95), [0.78, 0.88, 0.74], 'recurrent', pal.edgeInk, 0.96), ['moe_shared', 'moe_combine'], b, 'recurrent')

      const layerTransfers = residency?.events.filter((ev) => ev.pass === activePass && ev.layer === b && ev.transferBytes > 0) ?? []
      if (layerTransfers.length > 0) {
        const xferCurve = addArc(
          root,
          [new THREE.Vector3(ffnX + 0.2, -0.35, -2.7), new THREE.Vector3(ffnX + 0.2, 0.8, -1.7), new THREE.Vector3(ffnX + 0.2, 1.35, -0.6)],
          SEMANTIC_PALETTE.transfer.color, 0.08, 0.98,
        )
        transferCurves.push({ curve: xferCurve, layer: b, ops: ['moe_experts'], offset: zOffset })
      }
      anchors.push({
        id: `moe-${track}-${b}`, title: `MoE ${activeSet.size}/${run.config.moeExperts} Active`,
        subtitle: layerTransfers.length > 0 ? `${layerTransfers.length} PCIe miss · +Shared` : 'All resident · +Shared',
        accentHex: layerTransfers.length > 0 ? SEMANTIC_PALETTE.transfer.hex : SEMANTIC_PALETTE.routing.hex,
        worldPos: worldOf(ffnX + 0.1, 2.85, 0), tier: 'detail', layer: b,
      })
    }

    bind(addBoxNode(root, new THREE.Vector3(bx + 5.98, 1.15, 0), [0.38, 1.6, 1.6], 'residual', pal.edgeInk), ['ffn_add'], b, 'residual')

    const resCurve2 = addPipe(root, [bx + 3.12, 1.95, 0], [bx + 5.98, 1.95, 0], 3.45, SEMANTIC_PALETTE.residual.color, 0.068)
    computeCurves.push({ curve: resCurve2, layer: b, ops: ['ffn_norm', 'gate_proj', 'up_proj', 'silu', 'swiglu', 'down_proj', 'ffn_add', 'router_logits', 'moe_topk', 'moe_permute', 'moe_experts', 'moe_unpermute', 'moe_shared', 'moe_combine'], offset: zOffset })
  }

  // 3. Exit: Final RMSNorm -> LM Head -> Top-5 probabilities -> Autoregressive Feedback
  const exitX = startX + blockCount * blockSpacing + 0.65
  bind(addBoxNode(root, new THREE.Vector3(exitX, 1.15, 0), [0.5, 2.2, 2.2], 'norm', pal.edgeInk), ['final_norm'], null, 'norm')
  bind(addBoxNode(root, new THREE.Vector3(exitX + 1.25, 1.25, 0), [0.65, 2.4, 2.5], 'weight', pal.edgeInk), ['logits'], null, 'weight')

  const probsEv = findEvent(run, activePass, 'probabilities', null)
  const top5 = probsEv
    ? Array.from(probsEv.output.data, (p, id) => ({ id, p })).sort((a, b) => b.p - a.p).slice(0, 5)
    : run.finalTop5.map((x) => ({ id: x.id, p: x.prob }))
  const chosen = findEvent(run, activePass, 'greedy', null)?.output.data[0] ?? top5[0]!.id
  top5.forEach((item, idx) => {
    const h = Math.max(0.32, item.p * 3.8)
    const pz = (idx - 2) * 0.72
    const op = item.id === chosen ? 0.98 : 0.72
    bind(addBoxNode(root, new THREE.Vector3(exitX + 2.55, h / 2, pz), [0.44, h, 0.48], 'output', pal.edgeInk, op), item.id === chosen ? ['probabilities', 'greedy'] : ['probabilities'], null, 'output', op)
  })
  const rank = top5.findIndex(item => item.id === chosen)
  const probability = probsEv?.output.data[chosen] ?? 0
  const outputZ = ((rank < 0 ? 5 : rank) - 2) * 0.72
  const outputHeight = Math.max(0.32, probability * 3.8)
  if (rank < 0) {
    bind(addBoxNode(root, new THREE.Vector3(exitX + 2.55, outputHeight / 2, outputZ), [0.44, outputHeight, 0.48], 'output', pal.edgeInk), ['greedy'], null, 'output')
  }
  anchors.push({
    id: `out-${track}`, title: `Sample: "${run.vocabulary[chosen]}"`,
    subtitle: `${(probability * 100).toFixed(1)}% · pos ${kvSeqLen - 1}`,
    accentHex: SEMANTIC_PALETTE.output.hex,
    worldPos: worldOf(exitX + 2.2, 4.0, 0), tier: 'primary', layer: null,
  })

  const feedback = addPipe(root, [exitX + 2.55, outputHeight, outputZ],
    [entryX, 2.6, (activeQueryCount - 1) * 0.575], 5.4, SEMANTIC_PALETTE.output.color, 0.055)
  computeCurves.push({ curve: feedback, layer: null, ops: ['greedy'], offset: zOffset })
  return root
}

export interface BuildSceneGraphArgs {
  readonly primaryRun: RunResult
  readonly compareRun: RunResult | null
  readonly activeEvent: TraceEvent | null
  readonly selectedTrack: 'primary' | 'secondary'
  readonly viewMode: ViewMode
  readonly activeProfile: ArchitectureProfile | null
  readonly selectedProfileLayer?: number
  readonly profileEstimate?: ProfileMemoryEstimate | null
  readonly residency: ResidencySimulation | null
  readonly collapsedBlocks: boolean
  readonly theme: ThemeMode
}

export function buildSceneGraph(args: BuildSceneGraphArgs): BuiltGraph {
  const { primaryRun, compareRun, activeEvent, selectedTrack, viewMode, activeProfile, selectedProfileLayer, profileEstimate, residency, collapsedBlocks, theme } = args
  if (activeProfile && viewMode !== 'micro') {
    return buildProfileArchitectureGraph(activeProfile, theme, viewMode, selectedProfileLayer ?? 0, profileEstimate)
  }

  const group = new THREE.Group()
  const bindings: SceneNodeBinding[] = []
  const anchors: SceneLabelAnchor[] = []
  const computeCurves: Flow[] = []
  const transferCurves: Flow[] = []

  if (compareRun) {
    group.add(
      buildExecutableTrack({
        run: primaryRun, activeEvent, isSelectedTrack: selectedTrack === 'primary', zOffset: -5.4, track: 'primary',
        residency: null, collapsedBlocks, theme, bindings, anchors, computeCurves, transferCurves,
      }),
      buildExecutableTrack({
        run: compareRun, activeEvent, isSelectedTrack: selectedTrack === 'secondary', zOffset: 5.4, track: 'secondary',
        residency, collapsedBlocks, theme, bindings, anchors, computeCurves, transferCurves,
      }),
    )
  } else {
    group.add(
      buildExecutableTrack({
        run: primaryRun, activeEvent, isSelectedTrack: true, zOffset: 0, track: 'primary',
        residency: primaryRun.mode === 'moe' ? residency : null,
        collapsedBlocks, theme, bindings, anchors, computeCurves, transferCurves,
      }),
    )
  }

  const activeBinding = findMatchingBinding(bindings, activeEvent, compareRun ? selectedTrack : 'primary')
  if (activeEvent && activeBinding) {
    anchors.push({
      id: 'active-callout',
      title: `ACTIVE: ${activeEvent.layer !== null ? `L${activeEvent.layer} ` : ''}${activeEvent.name}`,
      subtitle: `[${activeEvent.output.shape.join('×')}] · ${activeEvent.cost.flops.toLocaleString()} FLOPs`,
      accentHex: SEMANTIC_PALETTE[activeEvent.category].hex,
      worldPos: activeBinding.focusPoint.clone().add(new THREE.Vector3(0, 3.6, 0)),
      tier: 'active', layer: activeEvent.layer,
    })
  }

  return { group, bindings, anchors, computeFlows: computeCurves, transferFlows: transferCurves, boundingCenter: new THREE.Vector3(1.8, 1.3, 0) }
}
