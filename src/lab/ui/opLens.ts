import { escapeHtml } from '../core/escape.ts'
import { explainEventCell, formatShortF32 } from '../core/math.ts'
import { VOCABULARY } from '../core/weights.ts'
import { getResidencyAtEvent } from '../hardware/memory.ts'
import { estimateProfileMemory } from '../profiles/estimator.ts'
import type { WorkspaceStore } from './state.ts'

function renderReductionStrip(store: WorkspaceStore): string {
  const s = store.state
  const ev = store.getActiveEvent()
  if ((s.opDepthOverride[ev.op] ?? s.depth) !== 'numerical') return ''
  const cellIdx = Math.min(s.selectedCellIndex ?? 0, Math.max(0, ev.output.data.length - 1))
  const trace = explainEventCell(ev, cellIdx, { ropeBase: s.config.ropeBase, rmsEps: s.config.rmsEps })
  if (trace.terms.length === 0) return ''

  const stepIdx = s.playing
    ? Math.min(trace.terms.length - 1, Math.floor(s.stepProgress * trace.terms.length))
    : trace.terms.length - 1
  const term = trace.terms[stepIdx]!
  const pct = (((stepIdx + 1) / trace.terms.length) * 100).toFixed(0)
  return `
    <div style="margin-top:5px;padding-top:5px;border-top:1px solid var(--border);font-size:10px">
      <div style="display:flex;justify-content:space-between;gap:4px">
        <span>Cell [${trace.coords.join(',')}] accum ${stepIdx + 1}/${trace.terms.length}</span>
        <span class="mono">Σ=${formatShortF32(term.runningSum)} → ${formatShortF32(trace.storedValue)}</span>
      </div>
      <div style="height:4px;background:var(--bg-subtle);border-radius:3px;overflow:hidden;margin:3px 0">
        <div style="height:100%;width:${pct}%;background:var(--sem-activation)"></div>
      </div>
      <div class="muted mono" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">
        k=${term.step}: ${escapeHtml(term.leftLabel)}${term.rightDisplay ? ` × ${formatShortF32(Number(term.rightDisplay))}` : ''}
      </div>
    </div>
  `
}

/**
 * Renders a compact contextual operation detail lens in the corner of the 3D stage.
 * Uses cursor-accurate residency (residentAfter at cursor, distinguishing pending vs loaded transfers)
 * and live operand reduction progress driven strictly by playback.
 */
export function renderOpLens(container: HTMLElement, store: WorkspaceStore): void {
  const s = store.state
  const prof = store.getActiveProfile()

  if (store.isProfileScope() && prof) {
    const est = estimateProfileMemory(prof, s.profileContextLen, s.profileBatchSize, s.profileWeightDtype, s.profileKvDtype)
    const selLayer = Math.max(0, Math.min(s.selectedProfileLayer, prof.layers - 1))
    const selKind = prof.layerTypes[selLayer] === 'linear_attention' ? 'Gated DeltaNet' : prof.indexerBudget ? 'Sparse attention' : 'Full GQA'
    const fmtGB = (b: number) => (b >= 1e9 ? `${(b / 1e9).toFixed(2)} GB` : `${(b / 1e6).toFixed(1)} MB`)
    container.innerHTML = `
      <div class="op-lens-title">
        <span>${escapeHtml(prof.name)} · L${selLayer} (${selKind})</span>
        <span class="badge badge-analytic">${s.viewMode === 'physical' ? 'Physical Storage' : 'Logical Topology'}</span>
      </div>
      <div class="muted" style="font-size:10.5px;margin-bottom:4px">
        ${s.viewMode === 'physical' ? `Weights ${fmtGB(est.weightStorageBytes)} + State ${fmtGB(est.totalStateBytes)} (no checkpoint weights loaded).` : `${prof.hiddenSize}d · ${prof.qHeads}Q:${prof.kvHeads}KV · ${prof.numExperts ? `${prof.numExperts}E MoE` : 'Dense SwiGLU'} (no miniature values).`}
      </div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px;font-size:10.5px">
        <div>Retained KV: <strong class="mono">${fmtGB(est.retainedKvBytes)}</strong></div>
        <div>Selected read: <strong class="mono">${fmtGB(est.selectedKvReadBytesPerStep)}</strong></div>
        <div>DeltaNet FP32: <strong class="mono">${fmtGB(est.recurrentMatrixStateBytes)}</strong></div>
        <div>Conv BF16: <strong class="mono">${fmtGB(est.convStateBytes)}</strong></div>
      </div>
    `
    return
  }

  const ev = store.getActiveEvent()
  const moeSource = s.mode === 'compare' && s.selectedTrack === 'secondary' ? s.compareRun : s.mode === 'moe' ? s.primaryRun : null

  if (moeSource && ev.layer !== null && (ev.op.startsWith('moe_') || ev.op === 'router_logits' || ev.op === 'ffn_add')) {
    const summary = moeSource.moeSummaries.find((m) => m.pass === ev.pass && m.layer === ev.layer)
    const activeSet = new Set(summary?.uniqueExperts ?? [])
    const snap = getResidencyAtEvent(s.residency, ev.pass, ev.layer, ev.op)
    const residentSet = new Set(snap.residentAtCursor)
    const pendingSet = new Set(snap.pendingTransfers)
    const doneSet = new Set(snap.completedTransfers)

    const cells = Array.from({ length: s.config.moeExperts }, (_, e) => {
      const act = activeSet.has(e)
      const pend = pendingSet.has(e)
      const done = doneSet.has(e)
      const res = residentSet.has(e)
      const bg = done ? 'rgba(234,179,8,0.36)' : act ? 'rgba(249,115,22,0.32)' : 'transparent'
      const bd = done || pend ? '#eab308' : act ? '#f97316' : res ? '#22d3ee' : 'var(--border)'
      const bs = pend ? 'dashed' : 'solid'
      const color = act || done || pend ? 'var(--ink)' : 'var(--ink-faint)'
      const title = `E${e}: ${act ? 'active' : 'idle'}${pend ? ', pending PCIe load' : done ? ', PCIe transferred' : res ? ', resident in VRAM' : ''}`
      return `<span class="lens-cell" style="background:${bg};border:1.5px ${bs} ${bd};color:${color}" title="${escapeHtml(title)}">E${e}</span>`
    }).join('')

    const xferLabel = snap.stage === 'before-dispatch'
      ? `Pending PCIe (${snap.pendingTransfers.length})`
      : `Transferred (${snap.completedTransfers.length})`

    container.innerHTML = `
      <div class="op-lens-title">
        <span>L${ev.layer} MoE (P${ev.pass} · ${snap.stage === 'before-dispatch' ? 'Pre-dispatch' : 'Post-dispatch'})</span>
        <span class="badge badge-simulated">${activeSet.size}/${s.config.moeExperts} active</span>
      </div>
      <div class="lens-grid">${cells}</div>
      <div class="muted" style="font-size:10px;margin-top:4px">
        ${xferLabel} · Resident at cursor: [${snap.residentAtCursor.join(',') || 'cold'}] · Shared pinned
      </div>
      ${renderReductionStrip(store)}
    `
    return
  }

  if (ev.op === 'logits' || ev.op === 'probabilities' || ev.op === 'greedy') {
    const probs = store.getActiveRun().events.find((e) => e.pass === ev.pass && e.op === 'probabilities')?.output.data
    const top5 = probs
      ? Array.from(probs, (p, id) => ({ id, p })).sort((a, b) => b.p - a.p).slice(0, 5)
      : store.getActiveRun().finalTop5.map((x) => ({ id: x.id, p: x.prob }))
    container.innerHTML = `
      <div class="op-lens-title">
        <span>Top-5 Distribution (Pass ${ev.pass})</span>
        <span class="badge badge-computed">Full ${s.config.vocabSize}-vocab</span>
      </div>
      ${top5
        .map(
          (t) => `<div style="display:grid;grid-template-columns:46px 1fr 42px;align-items:center;gap:5px;font-size:10.5px;margin-bottom:2px">
            <span class="mono">"${escapeHtml(VOCABULARY[t.id] ?? '?')}"</span>
            <div style="height:7px;background:var(--bg-subtle);border-radius:3px;overflow:hidden"><div style="height:100%;width:${(t.p * 100).toFixed(1)}%;background:var(--sem-output)"></div></div>
            <span class="mono" style="text-align:right">${(t.p * 100).toFixed(1)}%</span>
          </div>`,
        )
        .join('')}
      ${renderReductionStrip(store)}
    `
    return
  }

  const groupSize = Math.max(1, Math.floor(s.config.qHeads / s.config.kvHeads))
  const qCells = Array.from({ length: s.config.qHeads }, (_, h) => {
    const kv = Math.floor((h * s.config.kvHeads) / s.config.qHeads)
    const muted = s.intervention.muteHead === h
    const bg = muted ? 'rgba(239,68,68,0.35)' : kv % 2 === 0 ? 'rgba(59,130,246,0.28)' : 'rgba(6,182,212,0.28)'
    const bd = muted ? '#ef4444' : kv % 2 === 0 ? '#3b82f6' : '#06b6d4'
    return `<span class="lens-cell" style="background:${bg};border-color:${bd}">Q${h}</span>`
  }).join('')
  const groupSummary = Array.from({ length: Math.min(s.config.kvHeads, 4) }, (_, kv) =>
    `Q${kv * groupSize}–${(kv + 1) * groupSize - 1}→KV${kv}`,
  ).join(' · ')
  const kvLine = s.useCache
    ? `KV ${ev.kvPayloadBytes} B (alloc ${ev.kvAllocatedBytes} B)`
    : 'KV Cache Off (transient K/V)'

  container.innerHTML = `
    <div class="op-lens-title">
      <span>${ev.layer !== null ? `L${ev.layer} ` : ''}${escapeHtml(ev.name)}</span>
      <span class="badge badge-computed">GQA ${s.config.qHeads}:${s.config.kvHeads}</span>
    </div>
    <div class="lens-grid">${qCells}</div>
    <div class="muted" style="font-size:10px;margin-top:4px">
      ${groupSummary}${s.config.kvHeads > 4 ? '…' : ''} · ${kvLine}
    </div>
    ${renderReductionStrip(store)}
  `
}
