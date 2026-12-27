import katex from 'katex'
import { escapeHtml } from '../core/escape.ts'
import { explainEventCell, formatExactF32, formatShortF32 } from '../core/math.ts'
import { VOCABULARY } from '../core/weights.ts'
import type { DepthLevel } from '../core/types.ts'
import { estimateProfileMemory } from '../profiles/estimator.ts'
import { renderTensorHeatmap } from './heatmapCanvas.ts'
import type { WorkspaceStore } from './state.ts'

function renderTex(tex: string): string {
  try {
    return katex.renderToString(tex, { displayMode: true, throwOnError: false })
  } catch {
    return `<code>${escapeHtml(tex)}</code>`
  }
}

export function renderInspectTab(panel: HTMLElement, store: WorkspaceStore): void {
  const s = store.state
  const prof = store.getActiveProfile()

  // Strictly isolate full-scale metadata-only profile view from miniature synthetic activations
  if (store.isProfileScope() && prof) {
    const lIdx = Math.max(0, Math.min(s.selectedProfileLayer, prof.layers - 1))
    const lKind = prof.layerTypes[lIdx] ?? 'full_attention'
    const est = estimateProfileMemory(prof, s.profileContextLen, s.profileBatchSize, s.profileWeightDtype, s.profileKvDtype)
    panel.innerHTML = `
      <div class="card">
        <h2>
          <span>${escapeHtml(prof.name)} · Layer ${lIdx}</span>
          <span class="badge badge-analytic">Metadata-Only</span>
        </h2>
        <div class="muted" style="font-size:12px">
          No checkpoint weights loaded. Miniature synthetic CPU activations are intentionally hidden while exploring full-scale profile metadata. Switch View to <strong>Micro</strong> to inspect live miniature CPU tensors.
        </div>
        <div class="kv-grid">
          <div class="stat-cell"><span class="stat-label">Layer Type</span><span class="stat-value">${lKind === 'linear_attention' ? 'Gated DeltaNet' : prof.indexerBudget ? 'Sparse attention' : 'Full GQA Attention'}</span></div>
          <div class="stat-cell"><span class="stat-label">GQA / Head Dim</span><span class="stat-value">${prof.qHeads}:${prof.kvHeads} · d_h=${prof.headDim}</span></div>
          <div class="stat-cell"><span class="stat-label">FFN / MoE</span><span class="stat-value">${prof.numExperts ? `${prof.numExperts}E top-${prof.expertsPerToken}` : `Dense ${prof.intermediateSize}`}</span></div>
          <div class="stat-cell"><span class="stat-label">Selected KV Read</span><span class="stat-value">${est.selectedKvPositionsPerStep.toLocaleString()} / ${est.contextLength.toLocaleString()}</span></div>
        </div>
        <div class="muted" style="font-size:11.5px">${escapeHtml(est.paramEstimateScopeNote)}</div>
        <button type="button" id="btn-open-prof-tab">Open Full Profile Estimator →</button>
      </div>
    `
    panel.querySelector('#btn-open-prof-tab')?.addEventListener('click', () => {
      s.inspectorTab = 'profiles'
      store.emit()
    })
    return
  }

  const activeRun = store.getActiveRun()
  const ev = store.getActiveEvent()
  const effDepth: DepthLevel = s.opDepthOverride[ev.op] ?? s.depth
  const cellIdx = Math.min(s.selectedCellIndex ?? 0, Math.max(0, ev.output.data.length - 1))
  const trace = explainEventCell(ev, cellIdx, { ropeBase: s.config.ropeBase, rmsEps: s.config.rmsEps })

  let exactVerified = ''
  if (trace.terms.length > 0 && trace.terms[0]?.rightDisplay !== undefined) {
    let acc = 0
    for (const term of trace.terms) acc += Number(term.leftDisplay) * Number(term.rightDisplay!)
    const divisor = ev.op === 'scores' ? s.config.headDim : 1
    const pre = divisor === 1 ? acc : acc / Math.sqrt(divisor)
    if (Math.fround(pre) === trace.storedValue) exactVerified = 'Exact operand reproduction: 0 ULP ✓'
  }

  // Track-aware baseline intervention delta (MoE forced expert compares against MoE baseline!)
  const relevantBaseline =
    s.mode === 'compare' && s.selectedTrack === 'secondary' ? s.compareBaselineRun : s.baselineRun
  let deltaHtml = ''
  if (relevantBaseline) {
    const baseLogits = relevantBaseline.events.find((e) => e.pass === ev.pass && e.op === 'logits')?.output.data
    const intLogits = activeRun.events.find((e) => e.pass === ev.pass && e.op === 'logits')?.output.data
    const baseProbs = relevantBaseline.events.find((e) => e.pass === ev.pass && e.op === 'probabilities')?.output.data
    const intProbs = activeRun.events.find((e) => e.pass === ev.pass && e.op === 'probabilities')?.output.data
    if (baseLogits && intLogits && baseProbs && intProbs) {
      const rows = Array.from({ length: s.config.vocabSize }, (_, i) => ({
        tok: VOCABULARY[i] ?? `#${i}`,
        dLogit: (intLogits[i] ?? 0) - (baseLogits[i] ?? 0),
        dProb: (intProbs[i] ?? 0) - (baseProbs[i] ?? 0),
      })).sort((a, b) => Math.abs(b.dProb) - Math.abs(a.dProb)).slice(0, 5)
      deltaHtml = `
        <div class="muted" style="font-size:11.5px">Measured intervention effect vs preserved ${activeRun.mode.toUpperCase()} baseline (pass ${ev.pass}):</div>
        <table class="data-table">
          <thead><tr><th scope="col">Token</th><th scope="col">Δ Logit</th><th scope="col">Δ Prob</th></tr></thead>
          <tbody>
            ${rows.map((r) => `<tr><td>${escapeHtml(r.tok)}</td><td class="mono">${r.dLogit >= 0 ? '+' : ''}${formatShortF32(r.dLogit)}</td><td class="mono">${r.dProb >= 0 ? '+' : ''}${(r.dProb * 100).toFixed(2)}%</td></tr>`).join('')}
          </tbody>
        </table>
      `
    }
  }

  // Dense vs MoE logit/probability delta table when in Compare mode
  let compareDeltaHtml = ''
  if (s.mode === 'compare' && s.compareRun) {
    const dLogits = s.primaryRun.events.find((e) => e.pass === ev.pass && e.op === 'logits')?.output.data
    const mLogits = s.compareRun.events.find((e) => e.pass === ev.pass && e.op === 'logits')?.output.data
    const dProbs = s.primaryRun.events.find((e) => e.pass === ev.pass && e.op === 'probabilities')?.output.data
    const mProbs = s.compareRun.events.find((e) => e.pass === ev.pass && e.op === 'probabilities')?.output.data
    if (dLogits && mLogits && dProbs && mProbs) {
      const rows = Array.from({ length: s.config.vocabSize }, (_, i) => ({
        tok: VOCABULARY[i] ?? `#${i}`,
        dP: dProbs[i] ?? 0,
        mP: mProbs[i] ?? 0,
        dL: (mLogits[i] ?? 0) - (dLogits[i] ?? 0),
      })).sort((a, b) => Math.max(b.dP, b.mP) - Math.max(a.dP, a.mP)).slice(0, 5)
      compareDeltaHtml = `
        <div class="card">
          <h2>
            <span>Dense vs MoE Outputs (Pass ${ev.pass})</span>
            <span class="badge badge-computed">Track: ${s.selectedTrack === 'secondary' ? 'MoE' : 'Dense'}</span>
          </h2>
          <table class="data-table">
            <thead><tr><th scope="col">Token</th><th scope="col">Dense %</th><th scope="col">MoE %</th><th scope="col">Δ Logit</th></tr></thead>
            <tbody>
              ${rows.map((r) => `<tr><td>${escapeHtml(r.tok)}</td><td class="mono">${(r.dP * 100).toFixed(1)}%</td><td class="mono">${(r.mP * 100).toFixed(1)}%</td><td class="mono">${r.dL >= 0 ? '+' : ''}${formatShortF32(r.dL)}</td></tr>`).join('')}
            </tbody>
          </table>
        </div>
      `
    }
  }

  const renderTermsTable = (count: number) =>
    trace.terms.slice(0, count).map(
      (t) => `<tr><td class="mono">${t.step}</td><td class="mono">${escapeHtml(t.leftLabel)} = ${t.leftDisplay}${t.rightDisplay ? ` × ${t.rightDisplay}` : ''}</td><td class="mono">${t.runningSumDisplay}</td></tr>`,
    ).join('')

  const depthBody = (() => {
    if (effDepth === 'conceptual') {
      return `<p style="margin:0">${escapeHtml(ev.explanation)}</p>
        <div class="muted" style="font-size:11.5px">Dependencies: ${ev.inputs.map((t) => `${escapeHtml(t.name)} [${t.shape.join('×')}]`).join(', ')} → ${escapeHtml(ev.output.name)} [${ev.output.shape.join('×')}]</div>`
    }
    if (effDepth === 'mathematical') {
      return `<div class="math-box">${renderTex(ev.formula)}</div><p style="margin:0;font-size:12px">${escapeHtml(ev.explanation)}</p>`
    }
    if (effDepth === 'implementation') {
      return `
        <div class="muted" style="font-size:11px">Reference kernel (${ev.output.storageDtype.toUpperCase()} storage, ${ev.output.accumDtype.toUpperCase()} accum):</div>
        <pre class="code-box">${escapeHtml(ev.code)}</pre>
        <div class="muted" style="font-size:11px">Framework equivalent:</div>
        <pre class="code-box">${escapeHtml(ev.frameworkCall)}</pre>
      `
    }
    const shortExpr = trace.expression.length > 260
      ? `<details><summary class="mono" style="cursor:pointer;font-size:11px">${escapeHtml(trace.expression.slice(0, 260))}… (expand full expression)</summary><div class="mono" style="font-size:11px;word-break:break-all;margin-top:4px">${escapeHtml(trace.expression)}</div></details>`
      : `<div class="muted mono" style="font-size:11px;word-break:break-all">${escapeHtml(trace.expression)}</div>`
    const termBlock = trace.terms.length > 0
      ? `<table class="data-table">
          <caption>Intermediate FP64 sums (${trace.terms.length} total)</caption>
          <thead><tr><th scope="col">k</th><th scope="col">Exact FP32 operand(s)</th><th scope="col">Running FP64 sum</th></tr></thead>
          <tbody>${renderTermsTable(Math.min(8, trace.terms.length))}</tbody>
        </table>
        ${trace.terms.length > 8 ? `<details><summary style="cursor:pointer;font-size:11.5px">Show all ${trace.terms.length} terms</summary><table class="data-table"><tbody>${renderTermsTable(trace.terms.length)}</tbody></table></details>` : ''}`
      : ''
    return `
      <div class="math-box">${renderTex(ev.formula)}</div>
      <div style="font-size:11.5px">
        <strong>Cell [${trace.coords.join(', ')}]</strong> · Storage <span class="mono">${trace.storageDtype.toUpperCase()}</span> · Accum <span class="mono">${trace.accumDtype.toUpperCase()}</span>
        ${exactVerified ? `<span class="badge badge-computed" style="margin-left:4px">${exactVerified}</span>` : ''}
      </div>
      <div class="kv-grid">
        <div class="stat-cell"><span class="stat-label">Pre-round (FP64)</span><span class="stat-value">${trace.preRoundDisplay}</span></div>
        <div class="stat-cell"><span class="stat-label">Stored (FP32)</span><span class="stat-value">${trace.storedDisplay}</span></div>
      </div>
      ${shortExpr}
      ${trace.note ? `<div class="badge badge-simulated" style="white-space:normal">${escapeHtml(trace.note)}</div>` : ''}
      ${termBlock}
    `
  })()

  panel.innerHTML = `
    <div class="card">
      <h2>
        <span>${ev.layer !== null ? `L${ev.layer} · ` : ''}${escapeHtml(ev.name)}</span>
        <span class="badge badge-computed">Computed CPU</span>
      </h2>
      <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;font-size:11px">
        <span class="badge badge-analytic">Shape [${ev.output.shape.join(' × ')}]</span>
        <span class="badge badge-analytic">${ev.output.axes.join(' · ')}</span>
        <span class="badge badge-simulated">Synthetic structured weights</span>
      </div>
      <div class="form-row">
        <label for="op-depth-override">Depth for this operation</label>
        <select id="op-depth-override">
          <option value="global" ${!s.opDepthOverride[ev.op] ? 'selected' : ''}>Global (${s.depth})</option>
          <option value="conceptual" ${s.opDepthOverride[ev.op] === 'conceptual' ? 'selected' : ''}>Conceptual</option>
          <option value="mathematical" ${s.opDepthOverride[ev.op] === 'mathematical' ? 'selected' : ''}>Mathematical</option>
          <option value="numerical" ${s.opDepthOverride[ev.op] === 'numerical' ? 'selected' : ''}>Numerical</option>
          <option value="implementation" ${s.opDepthOverride[ev.op] === 'implementation' ? 'selected' : ''}>Implementation</option>
        </select>
      </div>
      ${depthBody}
    </div>

    ${compareDeltaHtml}

    <div class="card" ${effDepth === 'conceptual' ? 'hidden' : ''}>
      <h2>
        <span>Tensor Heatmap</span>
        <select id="heatmap-scale-select" aria-label="Heatmap color scale">
          <option value="exact" ${s.heatmapScale === 'exact' ? 'selected' : ''}>Exact</option>
          <option value="log" ${s.heatmapScale === 'log' ? 'selected' : ''}>Log</option>
          <option value="normalized" ${s.heatmapScale === 'normalized' ? 'selected' : ''}>Normalized</option>
        </select>
      </h2>
      <div class="heatmap-wrap">
        <canvas id="tensor-heatmap" class="heatmap-canvas" aria-label="Interactive tensor values matrix"></canvas>
        <div class="heatmap-scale">
          <span id="hm-min">0</span>
          <span class="heatmap-gradient" aria-hidden="true"></span>
          <span id="hm-max">0</span>
        </div>
        <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;font-size:11.5px">
          <label for="cell-index-input">Cell [${trace.coords.join(',')}]</label>
          <input id="cell-index-input" type="number" min="0" max="${Math.max(0, ev.output.data.length - 1)}" value="${cellIdx}" style="width:76px;padding:2px 5px" />
          <span class="mono">${formatShortF32(trace.storedValue)}</span>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>
        <span>Interventions</span>
        ${relevantBaseline ? '<button type="button" id="btn-reset-intervention">Reset</button>' : ''}
      </h2>
      <div class="form-row">
        <label for="mute-head-select">Mute query head (all layers)</label>
        <select id="mute-head-select">
          <option value="-1" ${s.intervention.muteHead === null ? 'selected' : ''}>None (Baseline)</option>
          ${Array.from({ length: s.config.qHeads }, (_, h) => `<option value="${h}" ${s.intervention.muteHead === h ? 'selected' : ''}>Mute Q-Head ${h} (KV group ${Math.floor((h * s.config.kvHeads) / s.config.qHeads)})</option>`).join('')}
        </select>
      </div>
      ${
        s.mode !== 'dense'
          ? `<div class="form-row">
              <label for="force-expert-select">Force MoE expert in Layer 0</label>
              <select id="force-expert-select">
                <option value="-1" ${!s.intervention.forceExpert ? 'selected' : ''}>Router default</option>
                ${Array.from({ length: s.config.moeExperts }, (_, e) => `<option value="${e}" ${s.intervention.forceExpert?.expert === e ? 'selected' : ''}>Force Expert ${e}</option>`).join('')}
              </select>
            </div>`
          : ''
      }
      ${deltaHtml || '<div class="muted" style="font-size:11.5px">No active intervention. Muting a head or forcing an expert preserves the baseline run to isolate measured logit deltas.</div>'}
    </div>
  `

  const canvas = panel.querySelector<HTMLCanvasElement>('#tensor-heatmap')
  if (canvas) {
    const stats = renderTensorHeatmap(canvas, ev.output, cellIdx, s.heatmapScale, (idx) => {
      s.selectedCellIndex = idx
      if (s.depth === 'conceptual') s.depth = 'numerical'
      store.emit()
    })
    const minEl = panel.querySelector('#hm-min')
    const maxEl = panel.querySelector('#hm-max')
    if (minEl) minEl.textContent = formatShortF32(stats.min)
    if (maxEl) maxEl.textContent = formatShortF32(stats.max)
  }

  panel.querySelector('#op-depth-override')?.addEventListener('change', (e) => {
    const val = (e.target as HTMLSelectElement).value
    if (val === 'global') delete s.opDepthOverride[ev.op]
    else s.opDepthOverride[ev.op] = val as DepthLevel
    store.emit()
  })
  panel.querySelector('#heatmap-scale-select')?.addEventListener('change', (e) => {
    s.heatmapScale = (e.target as HTMLSelectElement).value as 'exact' | 'log' | 'normalized'
    store.emit()
  })
  panel.querySelector('#cell-index-input')?.addEventListener('change', (e) => {
    const idx = Math.max(0, Math.min(ev.output.data.length - 1, Number((e.target as HTMLInputElement).value) || 0))
    s.selectedCellIndex = idx
    store.emit()
  })
  panel.querySelector('#mute-head-select')?.addEventListener('change', (e) => {
    const v = Number((e.target as HTMLSelectElement).value)
    s.intervention = { ...s.intervention, muteHead: v >= 0 ? v : null }
    store.recomputeRuns()
  })
  panel.querySelector('#force-expert-select')?.addEventListener('change', (e) => {
    const v = Number((e.target as HTMLSelectElement).value)
    s.intervention = { ...s.intervention, forceExpert: v >= 0 ? { layer: 0, expert: v } : null }
    store.recomputeRuns()
  })
  panel.querySelector('#btn-reset-intervention')?.addEventListener('click', () => {
    s.intervention = { muteHead: null, forceExpert: null }
    store.recomputeRuns()
  })
}
