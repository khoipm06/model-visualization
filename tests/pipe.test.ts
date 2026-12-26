import assert from 'node:assert/strict'
import test from 'node:test'
import { Group, Mesh, TubeGeometry, Vector3 } from 'three'
import { addConduit, pipePath } from '../src/scene/pipe.ts'
import type { PipeMap } from '../src/scene/pipe.ts'

test('return pipe has a level span and smooth bends into both ports', () => {
  const path = pipePath([21, 3, -1.7], [-16, 3, 0], 6)
  assert.deepEqual(path.getPoint(0).toArray(), [21, 3, -1.7])
  assert.deepEqual(path.getPoint(1).toArray(), [-16, 3, 0])
  for (const t of [0.25, 0.5, 0.75]) assert.equal(path.getPointAt(t).y, 6)
  const points = path.getSpacedPoints(600)
  const directions = points.slice(1).map((p, i) => p.clone().sub(points[i]!).normalize())
  assert.ok(directions[0]!.y > 0.999 && directions.at(-1)!.y < -0.999)
  assert.ok(directions.slice(1).every((d, i) => d.dot(directions[i]!) > 0.99))
})

test('both comparison tracks carry markers along the center of the rendered pipe', () => {
  const paths: PipeMap = new Map()
  for (const offset of [-4.2, 4.2]) {
    const parent = new Group()
    parent.position.z = offset
    addConduit(parent, [[0, 1, 0], [3, 2, 1]], 0x336699, 0.06, offset, 'ffn_block', paths)
    const path = paths.get('ffn_block')!.at(-1)!
    const tube = parent.children[0]!
    assert.ok(tube instanceof Mesh && tube.geometry instanceof TubeGeometry)
    const vertices = tube.geometry.getAttribute('position')
    for (const t of [0, 0.5, 1]) {
      const mid = new Vector3()
      const radialSegments: number = tube.geometry.parameters.radialSegments
      const tubularSegments: number = tube.geometry.parameters.tubularSegments
      const start = Math.round(t * tubularSegments) * (radialSegments + 1)
      for (let j = 0; j < radialSegments; j++) mid.add(new Vector3().fromBufferAttribute(vertices, start + j))
      assert.ok(tube.localToWorld(mid.divideScalar(radialSegments)).distanceTo(path.getPointAt(t)) < 1e-5)
    }
  }
  assert.equal(paths.get('ffn_block')!.length, 2)
})
