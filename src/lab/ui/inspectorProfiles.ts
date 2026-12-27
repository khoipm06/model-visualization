import katex from 'katex'
import { escapeHtml } from '../core/escape.ts'
import type { StorageDtype } from '../core/types.ts'
import { estimateProfileMemory, mapSelectionToProfile } from '../profiles/estimator.ts'
import { searchReferences } from '../references/catalog.ts'
import type { WorkspaceStore } from './state.ts'

function fmtBytes(b: number): string {
  if (b >= 1e9) return `${(b / 1e9).toFixed(2)} GB`
  if (b >= 1e6) return `${(b / 1e6).toFixed(2)} MB`
  if (b >= 1e3) return `${(b / 1e3).toFixed(1)} KB`
  return `${b} B`
}

function fmtParams(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`
  return n.toLocaleString()
}

// Log-spaced context slider [128 .. maxPos] supporting full 1,048,576 context for Qwen4
function ctxToSlider(ctx: number, maxPos: number): number {
  const lo = Math.log2(128)
  const hi = Math.log2(Math.max(256, maxPos))
  const cur = Math.log2(Math.max(128, Math.min(ctx, maxPos)))
  return Math.round(((cur - lo) / (hi - lo)) * 1000)
}

function sliderToCtx(pos: number, maxPos: number): number {
  const lo = Math.log2(128)
  const hi = Math.log2(Math.max(256, maxPos))
  const raw = Math.round(2 ** (lo + (pos / 1000) * (hi - lo)))
  return pos >= 1000 ? maxPos : Math.max(128, Math.min(maxPos, Math.round(raw / 64) * 64))
}

function renderProfileDynamicBody(store: WorkspaceStore): string {
  const s = store.state
  const profile = store.getActiveProfile() ?? s.profiles[0]!
  const est = estimateProfileMemory(
    profile,
    s.profileContextLen,
    s.profileBatchSize,
    s.profileWeightDtype,
    s.profileKvDtype,
  )
  const ev = store.getActiveEvent()
  const mapping = mapSelectionToProfile(ev.op, ev.layer, profile)

  return `
    <div style="display:flex;gap:5px;flex-wrap:wrap">
      <span class="badge badge-analytic">Metadata-only (No checkpoint weights)</span>
      <span class="badge badge-computed">${profile.revisionVerified ? 'Verified Rev' : 'Local Import'}</span>
    </div>
    <div class="muted mono" style="font-size:10.5px;word-break:break-all">Rev: ${escapeHtml(profile.revision)}</div>
    <div class="${mapping.matched ? 'badge badge-computed' : 'badge badge-error'}" style="white-space:normal;border-radius:6px;padding:5px 7px">
      ${escapeHtml(mapping.reason)}
    </div>

    <div class="card">
      <h2>Layer Order (${escapeHtml(profile.patternSummary)})</h2>
      <div class="layer-strip" aria-label="Layer types sequence">
        ${profile.layerTypes
          .map((t, i) => {
            const sel = i === s.selectedProfileLayer ? 'outline:2px solid var(--ink);' : ''
            return `<button type="button" class="layer-chip ${t === 'linear_attention' ? 'is-delta' : 'is-attn'}" data-prof-layer="${i}" aria-label="Layer ${i} ${t}" title="Layer ${i}: ${t}" style="border:0;min-block-size:18px;min-inline-size:15px;padding:0;${sel}">${t === 'linear_attention' ? 'D' : 'A'}</button>`
          })
          .join('')}
      </div>
      <div class="kv-grid">
        <div class="stat-cell"><span class="stat-label">Hidden / Head Dim</span><span class="stat-value">${profile.hiddenSize} / ${profile.headDim}</span></div>
        <div class="stat-cell"><span class="stat-label">GQA (Q : KV)</span><span class="stat-value">${profile.qHeads} : ${profile.kvHeads} (${profile.qHeads / profile.kvHeads}×)</span></div>
        <div class="stat-cell"><span class="stat-label">RoPE & Pairing</span><span class="stat-value">${escapeHtml(profile.ropeScalingLabel)}</span></div>
        <div class="stat-cell"><span class="stat-label">QK-Norm / Gate</span><span class="stat-value">${profile.qkNorm ? 'Yes' : 'No'} / ${escapeHtml(profile.attnOutputGate ?? 'None')}</span></div>
      </div>
      ${profile.routingContract ? `<div class="muted" style="font-size:11.5px"><strong>Routing contract:</strong> ${escapeHtml(profile.routingContract)}</div>` : ''}
    </div>

    <div class="card">
      <h2>
        <span>Analytical State & Memory</span>
        <span class="badge badge-analytic">Derived Analytic</span>
      </h2>
      <div class="kv-grid">
        <div class="stat-cell"><span class="stat-label">Total / Active Params</span><span class="stat-value">${fmtParams(est.totalParams)} / ${fmtParams(est.activeParamsPerToken)}</span></div>
        <div class="stat-cell"><span class="stat-label">Weight Storage (${s.profileWeightDtype.toUpperCase()})</span><span class="stat-value">${fmtBytes(est.weightStorageBytes)}</span></div>
        <div class="stat-cell"><span class="stat-label">Retained KV (${est.attentionLayers}L)</span><span class="stat-value">${fmtBytes(est.retainedKvBytes)}</span></div>
        <div class="stat-cell"><span class="stat-label">Selected KV Read/Step</span><span class="stat-value">${fmtBytes(est.selectedKvReadBytesPerStep)}</span></div>
        <div class="stat-cell"><span class="stat-label">DeltaNet Matrix (FP32)</span><span class="stat-value">${fmtBytes(est.recurrentMatrixStateBytes)}</span></div>
        <div class="stat-cell"><span class="stat-label">DeltaNet Conv (BF16)</span><span class="stat-value">${fmtBytes(est.convStateBytes)}</span></div>
        <div class="stat-cell"><span class="stat-label">Sparse Indexer State</span><span class="stat-value">${fmtBytes(est.sparseIndexStateBytes)}</span></div>
        <div class="stat-cell"><span class="stat-label">Activation Workspace</span><span class="stat-value">${fmtBytes(est.workspaceBytes)}</span></div>
      </div>
      <div class="muted" style="font-size:11px">${escapeHtml(est.paramEstimateScopeNote)}</div>
      ${est.sparseEvictionNote ? `<div class="badge badge-simulated" style="white-space:normal;border-radius:6px;padding:5px 7px">${escapeHtml(est.sparseEvictionNote)}</div>` : ''}
      <div style="display:flex;gap:8px;flex-wrap:wrap;font-size:11.5px">
        ${Object.entries(profile.sourceLinks).map(([k, url]) => `<a href="${escapeHtml(url)}" target="_blank" rel="noreferrer">${escapeHtml(k)} ↗</a>`).join('')}
      </div>
    </div>
  `
}

export function renderProfilesTab(
  panel: HTMLElement,
  store: WorkspaceStore,
  onOpenImport: () => void,
): void {
  const s = store.state
  const profile = store.getActiveProfile() ?? s.profiles[0]!
  const clampedCtx = Math.max(128, Math.min(s.profileContextLen, profile.maxPositionEmbeddings))

  let selectEl = panel.querySelector<HTMLSelectElement>('#arch-profile-select')
  let ctxSlider = panel.querySelector<HTMLInputElement>('#prof-ctx-range')
  let ctxLabel = panel.querySelector<HTMLElement>('#prof-ctx-val')
  let dynamicBox = panel.querySelector<HTMLElement>('#profile-dynamic-box')

  if (!selectEl || !ctxSlider || !ctxLabel || !dynamicBox) {
    panel.innerHTML = `
      <div class="card">
        <h2>
          <span>Llama & Qwen Explorer</span>
          <button type="button" id="btn-import-cfg">Import config.json</button>
        </h2>
        <div class="form-row">
          <label for="arch-profile-select">Revision-pinned profile</label>
          <select id="arch-profile-select"></select>
        </div>
        <div class="form-row">
          <label for="prof-ctx-range">Context length: <strong id="prof-ctx-val"></strong></label>
          <input id="prof-ctx-range" type="range" min="0" max="1000" step="1" />
        </div>
        <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:6px">
          <div class="form-row">
            <label for="prof-batch-input">Batch</label>
            <input id="prof-batch-input" type="number" min="1" max="128" value="${s.profileBatchSize}" />
          </div>
          <div class="form-row">
            <label for="prof-wdtype-sel">Weights</label>
            <select id="prof-wdtype-sel">
              ${(['bf16', 'fp16', 'int8', 'int4', 'fp32'] as StorageDtype[]).map((d) => `<option value="${d}">${d.toUpperCase()}</option>`).join('')}
            </select>
          </div>
          <div class="form-row">
            <label for="prof-kvdtype-sel">KV Cache</label>
            <select id="prof-kvdtype-sel">
              ${(['bf16', 'fp16', 'fp32', 'int8'] as StorageDtype[]).map((d) => `<option value="${d}">${d.toUpperCase()}</option>`).join('')}
            </select>
          </div>
        </div>
      </div>
      <div id="profile-dynamic-box" style="display:flex;flex-direction:column;gap:10px"></div>
    `
    selectEl = panel.querySelector<HTMLSelectElement>('#arch-profile-select')!
    ctxSlider = panel.querySelector<HTMLInputElement>('#prof-ctx-range')!
    ctxLabel = panel.querySelector<HTMLElement>('#prof-ctx-val')!
    dynamicBox = panel.querySelector<HTMLElement>('#profile-dynamic-box')!

    panel.querySelector('#btn-import-cfg')?.addEventListener('click', onOpenImport)
    selectEl.addEventListener('change', () => {
      store.selectProfile(selectEl!.value)
    })
    ctxSlider.addEventListener('input', () => {
      const curProf = store.getActiveProfile() ?? s.profiles[0]!
      s.profileContextLen = sliderToCtx(Number(ctxSlider!.value), curProf.maxPositionEmbeddings)
      ctxLabel!.textContent = `${s.profileContextLen.toLocaleString()} / ${curProf.maxPositionEmbeddings.toLocaleString()}`
      store.emit()
    })
    panel.querySelector<HTMLInputElement>('#prof-batch-input')?.addEventListener('change', (e) => {
      s.profileBatchSize = Math.max(1, Number((e.target as HTMLInputElement).value) || 1)
      store.emit()
    })
    panel.querySelector<HTMLSelectElement>('#prof-wdtype-sel')?.addEventListener('change', (e) => {
      s.profileWeightDtype = (e.target as HTMLSelectElement).value as StorageDtype
      store.emit()
    })
    panel.querySelector<HTMLSelectElement>('#prof-kvdtype-sel')?.addEventListener('change', (e) => {
      s.profileKvDtype = (e.target as HTMLSelectElement).value as StorageDtype
      store.emit()
    })
  }

  // Sync select options without destroying mounted controls
  const optSig = s.profiles.map((p) => p.id).join('|')
  if (selectEl.dataset.sig !== optSig) {
    selectEl.dataset.sig = optSig
    selectEl.innerHTML = s.profiles
      .map((p) => `<option value="${escapeHtml(p.id)}">${escapeHtml(p.name)} (${p.layers}L)</option>`)
      .join('')
  }
  selectEl.value = profile.id
  if (document.activeElement !== ctxSlider) {
    ctxSlider.value = String(ctxToSlider(clampedCtx, profile.maxPositionEmbeddings))
  }
  ctxLabel.textContent = `${clampedCtx.toLocaleString()} / ${profile.maxPositionEmbeddings.toLocaleString()}`
  ;(panel.querySelector('#prof-wdtype-sel') as HTMLSelectElement).value = s.profileWeightDtype
  ;(panel.querySelector('#prof-kvdtype-sel') as HTMLSelectElement).value = s.profileKvDtype

  dynamicBox.innerHTML = renderProfileDynamicBody(store)
  dynamicBox.querySelectorAll<HTMLButtonElement>('[data-prof-layer]').forEach((btn) => {
    btn.addEventListener('click', () => {
      s.selectedProfileLayer = Number(btn.dataset.profLayer) || 0
      store.emit()
    })
  })
}

export function renderReferencesTab(panel: HTMLElement, store: WorkspaceStore): void {
  const s = store.state
  // Keep #ref-search-input permanently mounted so typing NEVER loses focus or fires global shortcuts!
  let searchInput = panel.querySelector<HTMLInputElement>('#ref-search-input')
  let resultsBox = panel.querySelector<HTMLElement>('#ref-results')

  if (!searchInput || !resultsBox) {
    panel.innerHTML = `
      <div class="card">
        <h2>Search Technical References</h2>
        <div class="form-row">
          <label for="ref-search-input">Filter derivations, complexity, stability</label>
          <input id="ref-search-input" type="search" placeholder="e.g. RoPE, DeltaNet, MoE, Roofline" />
        </div>
      </div>
      <div id="ref-results" style="display:flex;flex-direction:column;gap:10px"></div>
    `
    searchInput = panel.querySelector<HTMLInputElement>('#ref-search-input')!
    resultsBox = panel.querySelector<HTMLElement>('#ref-results')!
    searchInput.value = s.referenceQuery
    searchInput.addEventListener('input', () => {
      s.referenceQuery = searchInput!.value
      renderRefItems(resultsBox!, s.referenceQuery)
    })
  } else if (document.activeElement !== searchInput) {
    searchInput.value = s.referenceQuery
  }

  renderRefItems(resultsBox, s.referenceQuery)
}

function renderRefItems(resultsBox: HTMLElement, query: string): void {
  const items = searchReferences(query)
  resultsBox.innerHTML = items.length
    ? items
        .map(
          (ref) => `
      <div class="card">
        <h3>${escapeHtml(ref.title)}</h3>
        <p style="margin:0;font-size:12px">${escapeHtml(ref.summary)}</p>
        <div class="math-box">${katex.renderToString(ref.derivationTex, { displayMode: true, throwOnError: false })}</div>
        <div style="font-size:11.5px"><strong>Complexity:</strong> ${escapeHtml(ref.complexity)}</div>
        <div style="font-size:11.5px"><strong>Stability:</strong> ${escapeHtml(ref.stability)}</div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;font-size:11.5px">
          ${ref.links.map((l) => `<a href="${escapeHtml(l.url)}" target="_blank" rel="noreferrer">${escapeHtml(l.label)} ↗</a>`).join('')}
        </div>
      </div>`,
        )
        .join('')
    : `<div class="card"><div class="muted">No matching references for "${escapeHtml(query)}".</div></div>`
}
