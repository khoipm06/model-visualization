import assert from 'node:assert/strict'
import test from 'node:test'
import { Box3, PerspectiveCamera, Vector3 } from 'three'
import { buildSteps } from '../src/model/steps.ts'
import { buildTransformerModel } from '../src/scene/modelBuilder.ts'
import { fitCamera } from '../src/scene/renderer.ts'

for (const mode of ['compare', 'dense', 'moe'] as const) {
  for (const pass of ['decode', 'prefill'] as const) {
    test(`${mode} ${pass} keeps stage frames and nearby pipes above the playback controls`, () => {
      const model = buildTransformerModel(mode, pass)
      const steps = buildSteps(mode, pass)
      for (const step of [...steps, null]) {
        const points: Vector3[] = []
        const frames = new Map<string, Box3>()
        for (const { mesh, stepId, track } of model.bindings) {
          mesh.scale.setScalar(stepId === step?.id ? 1.04 : 1)
          if (step && stepId !== step.id) continue
          const frame = frames.get(track) ?? new Box3()
          frames.set(track, frame.expandByObject(mesh))
        }
        for (const frame of frames.values()) {
          const { min, max } = frame.expandByScalar(0.16)
          for (const x of [min.x, max.x]) for (const y of [min.y, max.y]) {
            for (const z of [min.z, max.z]) points.push(new Vector3(x, y, z))
          }
        }
        for (const paths of model.stepCurves.values()) {
          for (const path of paths) {
            for (const point of path.getPoints(12)) {
              if (!step || Math.abs(point.x - step.camera.lookAt[0]) <= 5) points.push(point)
            }
          }
        }
        for (const [width, height, bottom, fov] of [[320, 980, 190, 46], [390, 550, 90, 46], [820, 700, 70, 40], [1440, 420, 130, 34]] as const) {
          const camera = new PerspectiveCamera(fov, width / height, 0.2, 220)
          const top = 60
          const pose = fitCamera(camera, model.group, mode, step, width, height, bottom, top)
          camera.position.set(...pose.pos)
          camera.lookAt(...pose.lookAt)
          camera.updateMatrixWorld()
          for (const p of points) {
            const { x, y, z } = p.clone().project(camera)
            assert.ok(Math.abs(x) < 1 && y < 1 - 2 * top / height && y > 2 * bottom / height - 1 && Math.abs(z) < 1,
              `${step?.id ?? 'overview'} at ${width}×${height} clipped ${p.toArray()}`)
          }
        }
      }
    })
  }
}
