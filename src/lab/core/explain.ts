import { flatToCoords, formatExactF32, formatF64 } from './tensor.ts'
import type { OperandTrace, ReductionTerm, ScalarTrace, TensorData, TraceEvent } from './types.ts'

function opTrace(label: string, t: TensorData, index: number): OperandTrace {
  const val = t.data[index] ?? 0
  return { label, tensorName: t.name, index, coords: flatToCoords(index, t.shape), value: val, display: formatExactF32(val) }
}

function explainSwiGLUCell(
  event: TraceEvent,
  flatIndex: number,
  coords: readonly number[],
  stored: number,
  src: TensorData,
  gateW: TensorData,
  upW: TensorData,
  downW: TensorData,
  expertTag: string,
): ScalarTrace {
  const dim = src.shape[src.shape.length - 1] ?? 1
  const width = gateW.shape[1] ?? 1
  const row = Math.floor(flatIndex / dim)
  const col = flatIndex % dim
  const rowBase = row * dim

  const operands: OperandTrace[] = []
  for (let j = 0; j < dim; j++) {
    operands.push(opTrace(`x[${j}]`, src, rowBase + j))
  }

  let acc = 0
  const terms: ReductionTerm[] = []
  const exprParts: string[] = []
  const hiddenDetails: string[] = []

  for (let c = 0; c < width; c++) {
    let gSum = 0
    let uSum = 0
    for (let j = 0; j < dim; j++) {
      const xv = src.data[rowBase + j] ?? 0
      gSum += xv * (gateW.data[j * width + c] ?? 0)
      uSum += xv * (upW.data[j * width + c] ?? 0)
    }
    const gF = Math.fround(gSum)
    const uF = Math.fround(uSum)
    const silu = Math.fround(gF / (1 + Math.exp(-gF)))
    const hVal = Math.fround(silu * uF)
    const dIdx = c * dim + col
    const dVal = downW.data[dIdx] ?? 0
    const prod = hVal * dVal
    acc += prod

    const hDisp = formatExactF32(hVal)
    const dDisp = formatExactF32(dVal)
    operands.push(opTrace(`${downW.name}[${c},${col}]`, downW, dIdx))
    terms.push({
      step: c,
      leftLabel: `h[${c}]=SiLU(${formatExactF32(gF)})*${formatExactF32(uF)}`,
      leftDisplay: hDisp,
      rightLabel: `${downW.name}[${c},${col}]`,
      rightDisplay: dDisp,
      termValue: prod,
      termDisplay: formatF64(prod),
      runningSum: acc,
      runningSumDisplay: formatF64(acc),
    })
    exprParts.push(`(${hDisp} * ${dDisp})`)
    if (c < 4) {
      hiddenDetails.push(`h[${c}]: gate=${formatExactF32(gF)}, up=${formatExactF32(uF)}, silu*up=${hDisp}`)
    }
  }

  return {
    eventId: event.id, op: event.op, flatIndex, coords,
    storageDtype: event.output.storageDtype, accumDtype: event.output.accumDtype,
    expression: `${expertTag} down[${col}] = ${exprParts.join(' + ')}`,
    operands,
    terms,
    preRoundValue: acc,
    preRoundDisplay: formatF64(acc),
    storedValue: stored,
    storedDisplay: formatExactF32(stored),
    roundingDelta: stored - acc,
    note: `Recomputed ${expertTag} via ${gateW.name}, ${upW.name}, SiLU, Hadamard product, and ${downW.name} (${width} channels). Sample channels: ${hiddenDetails.join('; ')}.`,
  }
}

export function explainCompositeOp(
  event: TraceEvent,
  flatIndex: number,
  coords: readonly number[],
  stored: number,
): ScalarTrace {
  const m = event.meta ?? {}
  if (event.op === 'greedy' && typeof m.temperature === 'number' && m.temperature > 0) {
    const candIds = Array.isArray(m.candidateIds) ? m.candidateIds : []
    const candProbs = Array.isArray(m.candidateProbs) ? m.candidateProbs : []
    const draw = typeof m.rngDraw === 'number' ? m.rngDraw : 0
    const logits = event.inputs[0]
    let cum = 0
    const terms: ReductionTerm[] = candIds.map((cid, k) => {
      const p = candProbs[k] ?? 0
      cum += p
      return {
        step: k, leftLabel: `cand token[${cid}]`, leftDisplay: formatExactF32(logits?.data[cid] ?? 0),
        termValue: p, termDisplay: formatF64(p), runningSum: cum, runningSumDisplay: formatF64(cum),
      }
    })
    return {
      eventId: event.id, op: event.op, flatIndex, coords,
      storageDtype: event.output.storageDtype, accumDtype: event.output.accumDtype,
      expression: `Seeded top-${String(m.topK ?? candIds.length)} sample (T=${m.temperature}, RNG draw u=${formatF64(draw)}) -> token ${stored}`,
      operands: logits ? candIds.map((cid, k) => opTrace(`cand[${k}]:id=${cid}`, logits, cid)) : [],
      terms, preRoundValue: stored, preRoundDisplay: formatF64(stored),
      storedValue: stored, storedDisplay: formatExactF32(stored), roundingDelta: 0,
      note: `Selected first candidate whose cumulative top-K softmax mass >= RNG draw u=${formatF64(draw)}.`,
    }
  }
  if (event.op === 'moe_topk') {
    const rLogits = event.inputs[0]!
    const numExperts = event.output.shape[1] ?? 1
    const t = Math.floor(flatIndex / numExperts)
    const e = flatIndex % numExperts
    const topK = typeof m.topK === 'number' ? m.topK : 2
    const topIdx = Array.isArray(m.topIndices) ? m.topIndices.slice(t * topK, (t + 1) * topK) : []
    const operands = topIdx.map((ex, k) => opTrace(`top${k}:E${ex}`, rLogits, t * numExperts + ex))
    let maxV = -Infinity
    for (const op of operands) if (op.value > maxV) maxV = op.value
    let denom = 0
    let selfExp = 0
    const terms: ReductionTerm[] = operands.map((op, k) => {
      const ex = topIdx[k] ?? 0
      const ev = Number.isFinite(maxV) && op.value !== -Infinity ? Math.exp(op.value - maxV) : 0
      denom += ev
      if (ex === e) selfExp = ev
      return {
        step: k,
        leftLabel: `exp(r[t=${t},E${ex}] - ${formatExactF32(maxV)})`,
        leftDisplay: op.display,
        termValue: ev,
        termDisplay: formatF64(ev),
        runningSum: denom,
        runningSumDisplay: formatF64(denom),
      }
    })
    const selected = topIdx.includes(e)
    const preRound = selected && denom > 0 ? selfExp / denom : 0
    return {
      eventId: event.id, op: event.op, flatIndex, coords,
      storageDtype: event.output.storageDtype, accumDtype: event.output.accumDtype,
      expression: selected
        ? `exp(${formatExactF32(rLogits.data[t * numExperts + e] ?? 0)} - ${formatExactF32(maxV)}) / (${terms.map((x) => x.termDisplay).join(' + ')})`
        : `E${e} not in top-${topK} [${topIdx.join(', ')}] (max=${formatExactF32(maxV)}, denom=${formatF64(denom)}) -> 0`,
      operands, terms, preRoundValue: preRound, preRoundDisplay: formatF64(preRound),
      storedValue: stored, storedDisplay: formatExactF32(stored), roundingDelta: stored - preRound,
      note: `Top-${topK} softmax normalization over experts [${topIdx.join(', ')}] (ties broken by ascending index).`,
    }
  }
  if (event.op === 'moe_permute') {
    const ffnNorm = event.inputs[0]!
    const dim = event.output.shape[1] ?? 1
    const slot = Math.floor(flatIndex / dim)
    const col = flatIndex % dim
    const dTok = Array.isArray(m.dispatchTokens) ? (m.dispatchTokens[slot] ?? 0) : 0
    const dExp = Array.isArray(m.dispatchExperts) ? (m.dispatchExperts[slot] ?? 0) : 0
    return {
      eventId: event.id, op: event.op, flatIndex, coords,
      storageDtype: event.output.storageDtype, accumDtype: event.output.accumDtype,
      expression: `Dispatch slot ${slot} (Expert E${dExp}) copies ${ffnNorm.name}[pos=${dTok}, col=${col}] = ${formatExactF32(stored)}`,
      operands: [opTrace(`z[pos=${dTok},col=${col}]`, ffnNorm, dTok * dim + col)],
      terms: [], preRoundValue: stored, preRoundDisplay: formatF64(stored),
      storedValue: stored, storedDisplay: formatExactF32(stored), roundingDelta: 0,
    }
  }
  if (event.op === 'moe_unpermute') {
    const grouped = event.inputs[0]!
    const sparseW = event.inputs[1]!
    const dim = event.output.shape[1] ?? 1
    const numExperts = sparseW.shape[1] ?? 1
    const tok = Math.floor(flatIndex / dim)
    const col = flatIndex % dim
    const dTok = Array.isArray(m.dispatchTokens) ? m.dispatchTokens : []
    const dExp = Array.isArray(m.dispatchExperts) ? m.dispatchExperts : []
    let acc = 0
    const operands: OperandTrace[] = []
    const terms: ReductionTerm[] = []
    const expr: string[] = []
    for (let s = 0; s < dTok.length; s++) {
      if (dTok[s] !== tok) continue
      const ex = dExp[s] ?? 0
      const wIdx = tok * numExperts + ex
      const gIdx = s * dim + col
      const wv = sparseW.data[wIdx] ?? 0
      const gv = grouped.data[gIdx] ?? 0
      const prod = wv * gv
      acc += prod
      operands.push(opTrace(`w[E${ex}]`, sparseW, wIdx), opTrace(`E${ex}[col=${col}]`, grouped, gIdx))
      terms.push({
        step: terms.length, leftLabel: `w[t=${tok},E${ex}]`, leftDisplay: formatExactF32(wv),
        rightLabel: `E${ex}[slot=${s},col=${col}]`, rightDisplay: formatExactF32(gv),
        termValue: prod, termDisplay: formatF64(prod), runningSum: acc, runningSumDisplay: formatF64(acc),
      })
      expr.push(`(${formatExactF32(wv)} * ${formatExactF32(gv)})`)
    }
    return {
      eventId: event.id, op: event.op, flatIndex, coords,
      storageDtype: event.output.storageDtype, accumDtype: event.output.accumDtype,
      expression: expr.join(' + '), operands, terms,
      preRoundValue: acc, preRoundDisplay: formatF64(acc),
      storedValue: stored, storedDisplay: formatExactF32(stored), roundingDelta: stored - acc,
    }
  }
  if (event.op === 'moe_experts') {
    const permuted = event.inputs[0]!
    const dim = permuted.shape[1] ?? 1
    const row = Math.floor(flatIndex / dim)
    const dExp = Array.isArray(m.dispatchExperts) ? (m.dispatchExperts[row] ?? 0) : 0
    const uniq = Array.isArray(m.uniqueExperts) ? m.uniqueExperts : []
    const uPos = uniq.indexOf(dExp)
    const gateW = event.inputs[1 + uPos * 3]
    const upW = event.inputs[1 + uPos * 3 + 1]
    const downW = event.inputs[1 + uPos * 3 + 2]
    if (gateW && upW && downW) {
      return explainSwiGLUCell(event, flatIndex, coords, stored, permuted, gateW, upW, downW, `Expert E${dExp}`)
    }
  }
  if (event.op === 'moe_shared') {
    const ffnNorm = event.inputs[0]!
    const gateW = event.inputs[1]
    const upW = event.inputs[2]
    const downW = event.inputs[3]
    if (gateW && upW && downW) {
      return explainSwiGLUCell(event, flatIndex, coords, stored, ffnNorm, gateW, upW, downW, 'Shared Expert')
    }
  }
  return {
    eventId: event.id, op: event.op, flatIndex, coords,
    storageDtype: event.output.storageDtype, accumDtype: event.output.accumDtype,
    expression: `${event.name}[${coords.join(', ')}] = ${formatExactF32(stored)}`,
    operands: [], terms: [], preRoundValue: stored, preRoundDisplay: formatF64(stored),
    storedValue: stored, storedDisplay: formatExactF32(stored), roundingDelta: 0,
  }
}
