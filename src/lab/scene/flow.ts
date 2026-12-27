import { Mesh, MeshStandardMaterial, TubeGeometry } from 'three'
import type { Curve, Group, Vector3 } from 'three'
import { pipePath } from '../../scene/pipe.ts'
import type { TraceEvent } from '../core/types.ts'

export interface Flow {
  readonly curve: Curve<Vector3>
  readonly layer: number | null
  readonly ops: readonly string[]
  readonly offset: number
}

export function matchingFlows(flows: readonly Flow[], event: TraceEvent | null): Flow[] {
  return event ? flows.filter(f => f.layer === event.layer && f.ops.includes(event.op)) : []
}

export function addPipe(
  parent: Group, from: [number, number, number], to: [number, number, number],
  lift: number, color: number, radius: number,
): Curve<Vector3> {
  const curve = pipePath(from, to, lift)
  const geometry = new TubeGeometry(curve, Math.ceil(curve.getLength() * 10), radius, 10)
  parent.add(new Mesh(geometry, new MeshStandardMaterial({ color, roughness: 0.4 })))
  return curve
}
