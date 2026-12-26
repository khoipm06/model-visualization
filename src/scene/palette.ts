import * as THREE from 'three'
import type { AccentRole } from '../model/types.ts'

export interface AccentSwatch {
  readonly hex: string
  readonly color: number
  readonly tintHex: string
  readonly deepHex: string
}

export const PAPER_PALETTE = Object.freeze({
  bgColor: 0xf6f3ec,
  gridMajor: 0xd9d1c2,
  gridMinor: 0xe9e3d7,
  edgeInk: 0x3b3732,
  activeInk: 0x1c1917,
  idleFill: 0xded8cb,
  wireRest: 0xb7afa0,
  residualWire: 0xb46a1c,
  kvWire: 0x1f6f6d,
})

export const ACCENT_SWATCHES: Readonly<Record<AccentRole, AccentSwatch>> = Object.freeze({
  blue: { hex: '#25548a', color: 0x25548a, tintHex: '#e3ecf5', deepHex: '#1b3f69' },
  teal: { hex: '#1f6f6d', color: 0x1f6f6d, tintHex: '#dff0ee', deepHex: '#155250' },
  ochre: { hex: '#b46a1c', color: 0xb46a1c, tintHex: '#f6eadb', deepHex: '#8a4e11' },
  slate: { hex: '#57534e', color: 0x57534e, tintHex: '#ece7dd', deepHex: '#3c3834' },
})

export function disposeObject3D(root: THREE.Object3D): void {
  const geometries = new Set<THREE.BufferGeometry>()
  const materials = new Set<THREE.Material>()
  const textures = new Set<THREE.Texture>()

  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh
    if (mesh.geometry && !geometries.has(mesh.geometry)) {
      geometries.add(mesh.geometry)
      mesh.geometry.dispose()
    }
    const mats = Array.isArray(mesh.material) ? mesh.material : mesh.material ? [mesh.material] : []
    for (const mat of mats) {
      if (materials.has(mat)) continue
      materials.add(mat)
      const std = mat as THREE.MeshStandardMaterial
      if (std.map && !textures.has(std.map)) {
        textures.add(std.map)
        std.map.dispose()
      }
      mat.dispose()
    }
  })
}
