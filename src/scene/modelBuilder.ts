import { addConduit } from './pipe.ts'
import * as THREE from 'three'
import {
  ARCH_CONSTANTS,
  getCausalAttentionGrid,
  getGqaGroups,
  getMoeRouting,
  getOutputDistribution,
  getPassContext,
} from '../model/illustrative.ts'
import { STAGE_X } from '../model/steps.ts'
import type { AccentRole, ArchMode, PassMode, StepId } from '../model/types.ts'
import type { DraftingLabelAnchor } from './labels.ts'
import { ACCENT_SWATCHES, PAPER_PALETTE } from './palette.ts'
import { createCausalMatrixTexture, createTensorGridTexture } from './textures.ts'

export interface ModelNodeBinding {
  readonly stepId: StepId
  readonly track: 'dense' | 'moe'
  readonly mesh: THREE.Mesh
  readonly edges: THREE.LineSegments
  readonly baseOpacity: number
}

export interface BuiltTransformerModel {
  readonly group: THREE.Group
  readonly bindings: readonly ModelNodeBinding[]
  readonly labels: readonly DraftingLabelAnchor[]
  readonly stepCurves: ReadonlyMap<StepId, readonly THREE.CurvePath<THREE.Vector3>[]>
}

interface SlabOptions {
  readonly parent: THREE.Group
  readonly pos: readonly [number, number, number]
  readonly size: readonly [number, number, number]
  readonly accent: AccentRole
  readonly stepId: StepId
  readonly track: 'dense' | 'moe'
  readonly rows?: number
  readonly cols?: number
  readonly seed?: number
  readonly opacity?: number
  readonly customTexture?: THREE.CanvasTexture | null
  readonly idle?: boolean
  readonly bindings: ModelNodeBinding[]
}

function addGriddedSlab(opts: SlabOptions): THREE.Mesh {
  const {
    parent, pos, size, accent, stepId, track,
    rows = 4, cols = 6, seed = 1, opacity = 0.96, customTexture, idle = false, bindings,
  } = opts
  const geo = new THREE.BoxGeometry(size[0], size[1], size[2])
  const swatch = ACCENT_SWATCHES[accent]
  const tex = customTexture !== undefined
    ? customTexture
    : idle
      ? null
      : createTensorGridTexture(rows, cols, accent, seed)

  const baseColor = idle ? PAPER_PALETTE.idleFill : tex ? 0xffffff : swatch.color
  const mat = new THREE.MeshStandardMaterial({
    color: baseColor,
    map: tex ?? null,
    roughness: 0.72,
    metalness: 0.02,
    transparent: true,
    opacity,
  })
  const mesh = new THREE.Mesh(geo, mat)
  mesh.position.set(pos[0], pos[1], pos[2])
  mesh.userData = { stepId, track }

  const edges = new THREE.LineSegments(
    new THREE.EdgesGeometry(geo),
    new THREE.LineBasicMaterial({
      color: idle ? 0xa8a093 : PAPER_PALETTE.edgeInk,
      transparent: true,
      opacity: idle ? 0.45 : 0.65,
    }),
  )
  mesh.add(edges)
  parent.add(mesh)

  bindings.push({
    stepId,
    track,
    mesh,
    edges,
    baseOpacity: opacity,
  })
  return mesh
}


function addFloorPlate(
  parent: THREE.Group,
  x: number,
  width: number,
  depth: number,
  tint: number,
): void {
  const geo = new THREE.BoxGeometry(width, 0.08, depth)
  const plate = new THREE.Mesh(
    geo,
    new THREE.MeshStandardMaterial({ color: tint, roughness: 0.92, metalness: 0 }),
  )
  plate.position.set(x, 0.04, 0)
  plate.add(
    new THREE.LineSegments(
      new THREE.EdgesGeometry(geo),
      new THREE.LineBasicMaterial({ color: 0xcbc3b4, transparent: true, opacity: 0.8 }),
    ),
  )
  parent.add(plate)
}

function buildTrack(args: {
  readonly track: 'dense' | 'moe'
  readonly pass: PassMode
  readonly zOffset: number
  readonly showTrackBanner: boolean
  readonly bindings: ModelNodeBinding[]
  readonly labels: DraftingLabelAnchor[]
  readonly stepCurves: Map<StepId, THREE.CurvePath<THREE.Vector3>[]>
}): THREE.Group {
  const { track, pass, zOffset, showTrackBanner, bindings, labels, stepCurves } = args
  const root = new THREE.Group()
  root.position.set(0, 0, zOffset)

  const ctx = getPassContext(pass)
  const causalRows = getCausalAttentionGrid(pass)
  const gqaGroups = getGqaGroups()
  const moe = getMoeRouting(pass)
  const probs = getOutputDistribution(pass, track)
  const world = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z + zOffset)
  const pushLabel = (id: string, stepId: StepId | null, title: string, detail: string, x: number, y: number, z: number, priority: DraftingLabelAnchor['priority'] = 'stage') => {
    labels.push({ id: `${track}-${id}`, stepId, title, detail, worldPos: world(x, y, z), priority })
  }

  // Architectural drafting plates framing Attention and Feed-Forward bays
  addFloorPlate(root, -4.6, 17.6, 5.8, 0xefeae0)
  addFloorPlate(root, 10.2, 9.6, 5.8, 0xeee8dc)

  if (showTrackBanner) {
    pushLabel(
      'banner', null,
      track === 'dense' ? 'Dense SwiGLU Track' : 'MoE Track (Top-2 + Shared)',
      track === 'dense' ? 'Full MLP width active' : '2 of 16 routed + 1 shared active',
      STAGE_X.embedding, 4.9, 0, 'banner',
    )
  }

  for (let i = 0; i < ctx.queryCount; i++) {
    const z = (i - (ctx.queryCount - 1) / 2) * 1.25
    addGriddedSlab({
      parent: root, pos: [STAGE_X.embedding, 1.55, z], size: [0.85, 2.9, 0.85],
      accent: 'slate', stepId: 'embedding', track,
      rows: 6, cols: 3, seed: 10 + i * 3, bindings,
    })
  }
  pushLabel(
    'embed', 'embedding',
    pass === 'decode' ? `Input: "${ctx.activeTokens[0]}"` : 'Input Tokens',
    pass === 'decode' ? `pos ${ctx.startPos} · 1 active row` : ctx.activeTokens.join(' · '),
    STAGE_X.embedding, 3.6, 0,
  )

  addGriddedSlab({
    parent: root, pos: [STAGE_X.attn_norm, 1.5, 0], size: [0.68, 2.8, 2.5],
    accent: 'slate', stepId: 'attn_norm', track, rows: 6, cols: 2, seed: 21, bindings,
  })
  addConduit(root, [[STAGE_X.embedding + 0.42, 1.5, 0], [STAGE_X.attn_norm - 0.34, 1.5, 0]], PAPER_PALETTE.wireRest, 0.055, zOffset, 'attn_norm', stepCurves)

  addGriddedSlab({
    parent: root, pos: [STAGE_X.qkv_rope, 2.15, -1.25], size: [0.95, 1.7, 1.45],
    accent: 'blue', stepId: 'qkv_rope', track, rows: 4, cols: 4, seed: 31, bindings,
  })
  addGriddedSlab({
    parent: root, pos: [STAGE_X.qkv_rope, 1.25, 0.3], size: [0.95, 1.35, 1.15],
    accent: 'teal', stepId: 'qkv_rope', track, rows: 3, cols: 4, seed: 35, bindings,
  })
  addGriddedSlab({
    parent: root, pos: [STAGE_X.qkv_rope, 1.25, 1.65], size: [0.95, 1.35, 1.15],
    accent: 'teal', stepId: 'qkv_rope', track, rows: 3, cols: 4, seed: 39, bindings,
  })
  addConduit(root, [[STAGE_X.attn_norm + 0.34, 1.65, 0], [STAGE_X.qkv_rope - 0.47, 2.15, -1.25]], ACCENT_SWATCHES.blue.color, 0.055, zOffset, 'qkv_rope', stepCurves)
  addConduit(root, [[STAGE_X.attn_norm + 0.34, 1.4, 0], [STAGE_X.qkv_rope - 0.47, 1.25, 0.3]], ACCENT_SWATCHES.teal.color, 0.055, zOffset, 'qkv_rope', stepCurves)
  addConduit(root, [[STAGE_X.attn_norm + 0.34, 1.25, 0.8], [STAGE_X.qkv_rope - 0.47, 1.25, 1.65]], ACCENT_SWATCHES.teal.color, 0.055, zOffset, 'qkv_rope', stepCurves)
  pushLabel('qkv', 'qkv_rope', 'Q / K / V + RoPE', `${ARCH_CONSTANTS.qHeads}Q · ${ARCH_CONSTANTS.kvHeads}KV`, STAGE_X.qkv_rope, 3.6, -0.4)

  const kvDepth = 1.0 + ctx.kvLength * 0.34
  for (let kv = 0; kv < ARCH_CONSTANTS.kvHeads; kv++) {
    const kz = (kv - 0.5) * 2.4
    addGriddedSlab({
      parent: root, pos: [STAGE_X.gqa_kv, 0.85, kz], size: [1.15, 1.45, kvDepth],
      accent: 'teal', stepId: 'gqa_kv', track,
      rows: ctx.kvLength, cols: 4, seed: 44 + kv * 7, bindings,
    })
    for (const h of gqaGroups[kv]!) {
      const hz = (h - 3.5) * 0.62
      addGriddedSlab({
        parent: root, pos: [STAGE_X.gqa_kv - 0.25, 2.55, hz], size: [0.55, 0.72, 0.42],
        accent: 'blue', stepId: 'gqa_kv', track, rows: 2, cols: 2, seed: 50 + h, bindings,
      })
      addConduit(
        root,
        [[STAGE_X.gqa_kv - 0.1, 2.19, hz], [STAGE_X.gqa_kv, 1.5, kz]],
        PAPER_PALETTE.kvWire, 0.032, zOffset, 'gqa_kv', stepCurves,
      )
    }
  }
  addConduit(root, [[STAGE_X.qkv_rope + 0.47, 2.15, -1.25], [STAGE_X.gqa_kv - 0.55, 2.55, -0.8]], ACCENT_SWATCHES.blue.color, 0.05, zOffset, 'gqa_kv', stepCurves)
  addConduit(root, [[STAGE_X.qkv_rope + 0.47, 1.25, 0.3], [STAGE_X.gqa_kv - 0.57, 0.9, -1.2]], ACCENT_SWATCHES.teal.color, 0.055, zOffset, 'gqa_kv', stepCurves)
  addConduit(root, [[STAGE_X.qkv_rope + 0.47, 1.25, 1.65], [STAGE_X.gqa_kv - 0.57, 0.9, 1.2]], ACCENT_SWATCHES.teal.color, 0.055, zOffset, 'gqa_kv', stepCurves)
  pushLabel('kv', 'gqa_kv', 'GQA & KV Cache', `8Q → 2KV · ${ctx.kvLength} cached`, STAGE_X.gqa_kv, 3.6, 0)

  const causalTex = createCausalMatrixTexture(causalRows)
  const matH = pass === 'decode' ? 1.25 : 2.35
  const matW = pass === 'decode' ? 2.55 : 2.35
  addGriddedSlab({
    parent: root, pos: [STAGE_X.causal_attn, 1.7, 0], size: [matW, matH, 0.45],
    accent: 'blue', stepId: 'causal_attn', track,
    customTexture: causalTex, bindings,
  })
  addConduit(root, [[STAGE_X.gqa_kv + 0.57, 1.35, 0.4], [STAGE_X.causal_attn - matW / 2, 1.7, 0]], ACCENT_SWATCHES.blue.color, 0.06, zOffset, 'causal_attn', stepCurves)
  pushLabel('causal', 'causal_attn', 'Causal Attention', pass === 'decode' ? '1 query → 4 KV' : '3×3 masked + diag', STAGE_X.causal_attn, 3.5, 0)

  addGriddedSlab({
    parent: root, pos: [STAGE_X.context_out, 1.55, 0], size: [0.95, 2.8, 2.35],
    accent: 'blue', stepId: 'context_out', track, rows: 6, cols: 4, seed: 62, bindings,
  })
  addConduit(root, [[STAGE_X.causal_attn + matW / 2, 1.7, 0], [STAGE_X.context_out - 0.47, 1.55, 0]], ACCENT_SWATCHES.blue.color, 0.06, zOffset, 'context_out', stepCurves)

  addGriddedSlab({
    parent: root, pos: [STAGE_X.residual_1, 1.55, 0], size: [0.75, 2.2, 1.9],
    accent: 'ochre', stepId: 'residual_1', track, rows: 4, cols: 2, seed: 71, bindings,
  })
  addConduit(root, [[STAGE_X.context_out + 0.47, 1.55, 0], [STAGE_X.residual_1 - 0.37, 1.55, 0]], ACCENT_SWATCHES.blue.color, 0.055, zOffset, 'residual_1', stepCurves)
  addConduit(
    root,
    [[STAGE_X.embedding + 0.22, 3, 0], [STAGE_X.residual_1 - 0.2, 2.65, 0]],
    PAPER_PALETTE.residualWire, 0.075, zOffset, 'residual_1', stepCurves, 4.65,
  )

  addGriddedSlab({
    parent: root, pos: [STAGE_X.ffn_norm, 1.5, 0], size: [0.68, 2.8, 2.4],
    accent: 'slate', stepId: 'ffn_norm', track, rows: 6, cols: 2, seed: 81, bindings,
  })
  addConduit(root, [[STAGE_X.residual_1 + 0.37, 1.55, 0], [STAGE_X.ffn_norm - 0.34, 1.5, 0]], PAPER_PALETTE.wireRest, 0.055, zOffset, 'ffn_norm', stepCurves)

  if (track === 'dense') {
    addGriddedSlab({
      parent: root, pos: [STAGE_X.ffn_block - 0.7, 1.7, -1.05], size: [0.95, 2.9, 1.6],
      accent: 'ochre', stepId: 'ffn_block', track, rows: 6, cols: 4, seed: 91, bindings,
    })
    addGriddedSlab({
      parent: root, pos: [STAGE_X.ffn_block - 0.7, 1.7, 1.05], size: [0.95, 2.9, 1.6],
      accent: 'ochre', stepId: 'ffn_block', track, rows: 6, cols: 4, seed: 95, bindings,
    })
    addGriddedSlab({
      parent: root, pos: [STAGE_X.ffn_block + 1.05, 1.55, 0], size: [0.95, 2.8, 2.5],
      accent: 'ochre', stepId: 'ffn_block', track, rows: 6, cols: 4, seed: 99, bindings,
    })
    addConduit(root, [[STAGE_X.ffn_norm + 0.34, 1.5, 0], [STAGE_X.ffn_block - 1.17, 1.7, -1.05]], ACCENT_SWATCHES.ochre.color, 0.055, zOffset, 'ffn_block', stepCurves)
    addConduit(root, [[STAGE_X.ffn_norm + 0.34, 1.5, 0], [STAGE_X.ffn_block - 1.17, 1.7, 1.05]], ACCENT_SWATCHES.ochre.color, 0.055, zOffset, 'ffn_block', stepCurves)
    for (const z of [-1.05, 1.05]) {
      addConduit(root, [[STAGE_X.ffn_block - 0.23, 1.7, z], [STAGE_X.ffn_block + 0.58, 1.55, z * 0.45]], ACCENT_SWATCHES.ochre.color, 0.05, zOffset, 'ffn_block', stepCurves)
    }
    pushLabel('ffn', 'ffn_block', 'Dense SwiGLU', 'Gate ⊙ Up → Down', STAGE_X.ffn_block + 0.1, 3.8, 0)
  } else {
    const activeSet = new Set<number>(moe.activeExperts)
    addGriddedSlab({
      parent: root, pos: [STAGE_X.ffn_block - 1.55, 1.55, 0], size: [0.55, 2.3, 2.2],
      accent: 'ochre', stepId: 'ffn_block', track, rows: 4, cols: 2, seed: 102, bindings,
    })
    for (let e = 0; e < ARCH_CONSTANTS.moeExperts; e++) {
      const r = Math.floor(e / 4)
      const c = e % 4
      const isAct = activeSet.has(e)
      const ex = STAGE_X.ffn_block - 0.35 + c * 0.66
      const ez = (r - 1.5) * 0.92 - 0.45
      if (isAct) {
        addConduit(root, [[STAGE_X.ffn_block - 1.28, 1.85, ez / 2], [ex - 0.22, 1.95, ez]], ACCENT_SWATCHES.ochre.color, 0.045, zOffset, 'ffn_block', stepCurves)
        addConduit(root, [[ex + 0.22, 1.95, ez], [STAGE_X.residual_2 - 0.37, 1.55, ez / 2]], ACCENT_SWATCHES.ochre.color, 0.045, zOffset, 'residual_2', stepCurves)
      }
      const h = isAct ? 2.85 : 0.72
      addGriddedSlab({
        parent: root, pos: [ex, h / 2 + 0.08, ez], size: [0.46, h, 0.62],
        accent: 'ochre', stepId: 'ffn_block', track,
        rows: 4, cols: 2, seed: 110 + e, idle: !isAct, opacity: isAct ? 0.98 : 0.62, bindings,
      })
    }
    // Always-active Shared Expert in Drafting Teal
    addGriddedSlab({
      parent: root, pos: [STAGE_X.ffn_block + 0.65, 1.2, 2.25], size: [1.9, 2.1, 0.85],
      accent: 'teal', stepId: 'ffn_block', track, rows: 4, cols: 4, seed: 140, bindings,
    })
    addConduit(root, [[STAGE_X.ffn_norm + 0.34, 1.5, 0], [STAGE_X.ffn_block - 1.82, 1.55, 0]], ACCENT_SWATCHES.ochre.color, 0.055, zOffset, 'ffn_block', stepCurves)
    addConduit(root, [[STAGE_X.ffn_norm + 0.34, 1.4, 1.05], [STAGE_X.ffn_block - 0.3, 1.2, 2.25]], PAPER_PALETTE.kvWire, 0.05, zOffset, 'ffn_block', stepCurves)
    addConduit(root, [[STAGE_X.ffn_block + 1.6, 1.2, 2.25], [STAGE_X.residual_2 - 0.37, 1.2, 0.85]], PAPER_PALETTE.kvWire, 0.05, zOffset, 'residual_2', stepCurves)
    pushLabel('ffn', 'ffn_block', `MoE Top-2 (E${moe.activeExperts[0]}, E${moe.activeExperts[1]})`, '14 idle + 1 shared active', STAGE_X.ffn_block + 0.4, 3.8, 0)
  }

  addGriddedSlab({
    parent: root, pos: [STAGE_X.residual_2, 1.55, 0], size: [0.75, 2.2, 1.9],
    accent: 'ochre', stepId: 'residual_2', track, rows: 4, cols: 2, seed: 151, bindings,
  })
  if (track === 'dense') addConduit(root, [[STAGE_X.ffn_block + 1.52, 1.55, 0], [STAGE_X.residual_2 - 0.37, 1.55, 0]], ACCENT_SWATCHES.ochre.color, 0.055, zOffset, 'residual_2', stepCurves)
  addConduit(
    root,
    [[STAGE_X.residual_1 + 0.2, 2.65, 0], [STAGE_X.residual_2, 2.65, 0]],
    PAPER_PALETTE.residualWire, 0.075, zOffset, 'residual_2', stepCurves, 4.65,
  )
  // Visual architectural stack representing repeated Layers 1..3
  for (let l = 1; l < ARCH_CONSTANTS.layers; l++) {
    addGriddedSlab({
      parent: root, pos: [STAGE_X.residual_2 + 0.55 + l * 0.62, 1.45, -l * 0.22], size: [0.44, 2.55, 2.2],
      accent: 'slate', stepId: 'residual_2', track,
      rows: 5, cols: 2, seed: 160 + l * 5, opacity: 0.78 - l * 0.08, bindings,
    })
  }
  pushLabel('stack', 'residual_2', 'Blocks 1 – 3', 'Repeated pre-norm layers', STAGE_X.residual_2 + 1.3, 3.5, 0)

  addGriddedSlab({
    parent: root, pos: [STAGE_X.lm_head, 1.65, 0], size: [1.05, 3.1, 2.6],
    accent: 'slate', stepId: 'lm_head', track, rows: 6, cols: 4, seed: 180, bindings,
  })
  addConduit(root, [[STAGE_X.residual_2 + 2.62, 1.55, 0], [STAGE_X.lm_head - 0.52, 1.65, 0]], PAPER_PALETTE.wireRest, 0.055, zOffset, 'lm_head', stepCurves)

  probs.forEach((cand, idx) => {
    const h = 0.5 + cand.prob * 3.8
    const pz = (idx - 2) * 0.85
    addGriddedSlab({
      parent: root, pos: [STAGE_X.probabilities, h / 2 + 0.08, pz], size: [0.68, h, 0.58],
      accent: 'blue', stepId: 'probabilities', track,
      rows: Math.max(2, Math.round(h * 2)), cols: 2, seed: 190 + idx,
      idle: idx > 0, opacity: idx === 0 ? 0.98 : 0.76, bindings,
    })
  })
  addConduit(root, [[STAGE_X.lm_head + 0.52, 1.65, 0], [STAGE_X.probabilities - 0.34, 1.85, -1.7]], ACCENT_SWATCHES.blue.color, 0.06, zOffset, 'probabilities', stepCurves)
  addConduit(
    root,
    [[STAGE_X.probabilities, 0.58 + probs[0]!.prob * 3.8, -1.7], [STAGE_X.embedding - 0.22, 3, 0]],
    ACCENT_SWATCHES.blue.color, 0.065, zOffset, 'probabilities', stepCurves, 6.3,
  )
  pushLabel('out', 'probabilities', `Next: "${probs[0]?.token ?? '?'}"`, `${(probs[0]!.prob * 100).toFixed(1)}% · default model`, STAGE_X.probabilities, 4.6, 0)

  pushLabel('attention-norm', 'attn_norm', 'Attention pre-norm', 'Rescale before attention', STAGE_X.attn_norm, 3.5, 0)
  pushLabel('context', 'context_out', 'Mix values', 'Combine all 8 heads', STAGE_X.context_out, 3.5, 0)
  pushLabel('attention-add', 'residual_1', 'Residual add', 'Input + attention', STAGE_X.residual_1, 3.5, 0)
  pushLabel('ffn-norm', 'ffn_norm', 'FFN pre-norm', 'Rescale before gating', STAGE_X.ffn_norm, 3.5, 0)
  pushLabel('logits', 'lm_head', 'Output head', 'Score 16 tokens', STAGE_X.lm_head, 3.5, 0)
  return root
}

export function buildTransformerModel(mode: ArchMode, pass: PassMode): BuiltTransformerModel {
  const group = new THREE.Group()
  const bindings: ModelNodeBinding[] = []
  const labels: DraftingLabelAnchor[] = []
  const stepCurves = new Map<StepId, THREE.CurvePath<THREE.Vector3>[]>()

  if (mode === 'compare') {
    group.add(
      buildTrack({ track: 'dense', pass, zOffset: -4.2, showTrackBanner: true, bindings, labels, stepCurves }),
      buildTrack({ track: 'moe', pass, zOffset: 4.2, showTrackBanner: true, bindings, labels, stepCurves }),
    )
  } else {
    group.add(
      buildTrack({ track: mode, pass, zOffset: 0, showTrackBanner: false, bindings, labels, stepCurves }),
    )
  }

  return { group, bindings, labels, stepCurves }
}
