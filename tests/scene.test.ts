import { Vector3 } from 'three'
import assert from 'node:assert/strict'
import test from 'node:test'
import { buildSteps } from '../src/model/steps.ts'
import { buildTransformerModel } from '../src/scene/modelBuilder.ts'

test('every architectural step binds clickable 3D meshes across Dense, MoE, and Compare modes', () => {
  for (const mode of ['dense', 'moe', 'compare'] as const) {
    for (const pass of ['prefill', 'decode'] as const) {
      const steps = buildSteps(mode, pass)
      const built = buildTransformerModel(mode, pass)
      for (const step of steps) {
        assert.equal(built.labels.filter(l => l.stepId === step.id).length, mode === 'compare' ? 2 : 1, step.id)
        const matched = built.bindings.filter((b) => b.stepId === step.id)
        assert.ok(matched.length > 0, `Missing 3D mesh binding for step ${step.id} in ${mode}/${pass}`)
      }
      const embedMeshes = built.bindings.filter((b) => b.stepId === 'embedding')
      const expectedPerTrack = pass === 'prefill' ? 3 : 1
      const expectedTracks = mode === 'compare' ? 2 : 1
      assert.equal(
        embedMeshes.length,
        expectedPerTrack * expectedTracks,
        `Expected ${expectedPerTrack * expectedTracks} embedding slabs in ${mode}/${pass}, got ${embedMeshes.length}`,
      )
    }
  }
})

test('Compare mode separates Dense and MoE tracks cleanly along Z with distinct track banners', () => {
  const built = buildTransformerModel('compare', 'prefill')
  const denseMeshes = built.bindings.filter((b) => b.track === 'dense')
  const moeMeshes = built.bindings.filter((b) => b.track === 'moe')
  assert.ok(denseMeshes.length > 0 && moeMeshes.length > 0)
  assert.ok(denseMeshes.every((b) => b.mesh.getWorldPosition(new Vector3()).z < 0), 'Dense track should sit at negative Z')
  assert.ok(moeMeshes.every((b) => b.mesh.getWorldPosition(new Vector3()).z > 0), 'MoE track should sit at positive Z')
  const banners = built.labels.filter((l) => l.priority === 'banner')
  assert.equal(banners.length, 2)
})
