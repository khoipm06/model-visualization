import { CubicBezierCurve3, CurvePath, LineCurve3, Mesh, MeshStandardMaterial, TubeGeometry, Vector3 } from 'three'
import type { Group } from 'three'
import type { StepId } from '../model/types.ts'

type Port = readonly [number, number, number]
export type PipeMap = Map<StepId, CurvePath<Vector3>[]>

// Cubic approximation of a quarter circle, tangent to both straight runs.
const elbow = 4 * (Math.SQRT2 - 1) / 3

export function pipePath(from: Port, to: Port, lift?: number): CurvePath<Vector3> {
  const a = new Vector3(...from)
  const b = new Vector3(...to)
  const path = new CurvePath<Vector3>()
  if (lift === undefined) {
    const delta = b.clone().sub(a)
    const axis = Math.abs(delta.x) >= Math.abs(delta.y) ? 'x' : 'y'
    const handle = new Vector3()
    handle[axis] = delta[axis] * 0.48
    path.add(new CubicBezierCurve3(a, a.clone().add(handle), b.clone().sub(handle), b))
    return path
  }

  const along = b.clone().sub(a).setY(0)
  const radius = Math.min(1.35, along.length() / 3, (lift - Math.max(a.y, b.y)) * 0.78)
  along.normalize()
  const up = new Vector3(0, 1, 0)
  const entry = a.clone().setY(lift - radius)
  const exit = b.clone().setY(lift - radius)
  const left = a.clone().setY(lift).addScaledVector(along, radius)
  const right = b.clone().setY(lift).addScaledVector(along, -radius)
  const h = radius * elbow
  path.add(new LineCurve3(a, entry))
  path.add(new CubicBezierCurve3(entry, entry.clone().addScaledVector(up, h), left.clone().addScaledVector(along, -h), left))
  path.add(new LineCurve3(left, right))
  path.add(new CubicBezierCurve3(right, right.clone().addScaledVector(along, h), exit.clone().addScaledVector(up, h), exit))
  path.add(new LineCurve3(exit, b))
  return path
}

export function addConduit(
  parent: Group, ports: readonly [Port, Port], color: number, radius: number,
  zOffset: number, step: StepId, paths: PipeMap, lift?: number,
): void {
  const [a, b] = ports
  const world = ([x, y, z]: Port): Port => [x, y, z + zOffset]
  const path = pipePath(world(a), world(b), lift)
  const material = new MeshStandardMaterial({ color, roughness: 0.42, metalness: 0.1 })
  const r = radius * 1.45
  const addTube = (geometry: TubeGeometry) => {
    const mesh = new Mesh(geometry, material)
    mesh.position.z = -zOffset
    parent.add(mesh)
  }
  addTube(new TubeGeometry(path, Math.max(24, Math.ceil(path.getLength() * 8)), r, 12))
  if (lift !== undefined) {
    for (const end of [0, 1]) {
      const port = path.getPoint(end)
      const inner = port.clone().setY(port.y + 2 * r)
      addTube(new TubeGeometry(new LineCurve3(port, inner), 1, r * 1.45, 16))
    }
  }
  const curves = paths.get(step) ?? []
  curves.push(path)
  paths.set(step, curves)
}
