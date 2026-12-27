import * as THREE from 'three'
import type { OpCategory } from '../core/types.ts'

export type ThemeMode = 'dark' | 'light'

export interface SemanticStyle {
  readonly hex: string
  readonly color: number
  readonly label: string
  readonly pattern: string
}

export const SEMANTIC_PALETTE: Readonly<Record<OpCategory, SemanticStyle>> = Object.freeze({
  activation: { hex: '#06b6d4', color: 0x06b6d4, label: 'Activations', pattern: 'diagonal' },
  weight: { hex: '#6366f1', color: 0x6366f1, label: 'Weights', pattern: 'grid' },
  attention: { hex: '#3b82f6', color: 0x3b82f6, label: 'Attention', pattern: 'cross' },
  norm: { hex: '#14b8a6', color: 0x14b8a6, label: 'Norms', pattern: 'h-stripe' },
  ffn: { hex: '#8b5cf6', color: 0x8b5cf6, label: 'FFNs', pattern: 'v-stripe' },
  residual: { hex: '#f59e0b', color: 0xf59e0b, label: 'Residuals', pattern: 'dashed' },
  routing: { hex: '#f97316', color: 0xf97316, label: 'Routing', pattern: 'dots' },
  recurrent: { hex: '#10b981', color: 0x10b981, label: 'Recurrent state', pattern: 'wave' },
  kv: { hex: '#22d3ee', color: 0x22d3ee, label: 'KV cache', pattern: 'stacked' },
  output: { hex: '#f43f5e', color: 0xf43f5e, label: 'Output', pattern: 'diamond' },
  transfer: { hex: '#eab308', color: 0xeab308, label: 'Transfers', pattern: 'chevron' },
  error: { hex: '#ef4444', color: 0xef4444, label: 'Interventions / Errors', pattern: 'hatch' },
})

export const TOKEN_COLUMN_COLORS = [0x06b6d4, 0x3b82f6, 0x8b5cf6, 0xf43f5e, 0x14b8a6, 0xf59e0b, 0x6366f1]

export type CameraPresetId = 'overview' | 'block0' | 'attention' | 'ffn' | 'output' | 'side'

export const CAMERA_PRESETS: Readonly<Record<CameraPresetId, { readonly pos: readonly [number, number, number]; readonly target: readonly [number, number, number]; readonly zoom: number }>> = Object.freeze({
  overview: { pos: [1.5, 16.5, 26], target: [1.5, 1.3, 0], zoom: 0.94 },
  block0: { pos: [-7, 9.5, 13], target: [-8.5, 1.2, 0], zoom: 1.95 },
  attention: { pos: [-9.5, 8.5, 11], target: [-9.8, 1.4, 0], zoom: 2.35 },
  ffn: { pos: [-5.5, 8.5, 11], target: [-6.4, 1.2, 0], zoom: 2.25 },
  output: { pos: [21, 9, 13], target: [19.5, 1.4, 0], zoom: 1.9 },
  side: { pos: [1.5, 4.5, 28], target: [1.5, 1.5, 0], zoom: 1.05 },
})

export interface SceneThemePalette {
  readonly bg: number
  readonly gridMain: number
  readonly gridSub: number
  readonly padFill: number
  readonly padEdge: number
  readonly edgeInk: number
  readonly halo: number
}

export function getSceneThemePalette(theme: ThemeMode): SceneThemePalette {
  return theme === 'dark'
    ? {
        bg: 0x121620,
        gridMain: 0x2b3448,
        gridSub: 0x1d2434,
        padFill: 0x1e2536,
        padEdge: 0x475569,
        edgeInk: 0x94a3b8,
        halo: 0x38bdf8,
      }
    : {
        bg: 0xf6f3ec,
        gridMain: 0xdcd4c5,
        gridSub: 0xefeae0,
        padFill: 0xefeae0,
        padEdge: 0x94a3b8,
        edgeInk: 0x334155,
        halo: 0x1d4ed8,
      }
}

export function disposeObject3D(root: THREE.Object3D): void {
  const disposedGeo = new Set<THREE.BufferGeometry>()
  const disposedMat = new Set<THREE.Material>()
  const disposedTex = new Set<THREE.Texture>()

  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh
    if (mesh.geometry && !disposedGeo.has(mesh.geometry)) {
      disposedGeo.add(mesh.geometry)
      mesh.geometry.dispose()
    }
    const mats = Array.isArray(mesh.material) ? mesh.material : mesh.material ? [mesh.material] : []
    for (const mat of mats) {
      if (disposedMat.has(mat)) continue
      disposedMat.add(mat)
      const withMap = mat as THREE.SpriteMaterial
      if (withMap.map && !disposedTex.has(withMap.map)) {
        disposedTex.add(withMap.map)
        withMap.map.dispose()
      }
      mat.dispose()
    }
  })
}
