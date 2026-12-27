import { escapeHtml } from '../core/escape.ts'
import { VOCABULARY } from '../core/weights.ts'
import { SEMANTIC_PALETTE } from '../scene/palette.ts'
import type { WorkspaceStore } from './state.ts'

export function renderTreePanel(
  container: HTMLElement,
  store: WorkspaceStore,
  callbacks: {
    readonly onRestoreBookmark: (id: string) => void
    readonly onOpenEditor: () => void
  },
): void {
  const s = store.state
  const prof = store.getActiveProfile()
  if (store.isProfileScope() && prof) {
    const selLayer = Math.max(0, Math.min(s.selectedProfileLayer, prof.layers - 1))
    container.innerHTML = `
      <div class="panel-scroll">
        <div class="card">
          <h2><span>Profile Scope (${s.viewMode.toUpperCase()})</span><span class="badge badge-analytic">Metadata-Only</span></h2>
          <div style="font-size:12px"><strong>${escapeHtml(prof.name)}</strong></div>
          <div class="muted" style="font-size:11.5px">${escapeHtml(prof.patternSummary)} · Ctx ${s.profileContextLen.toLocaleString()} · Batch ${s.profileBatchSize}. Miniature CPU prompt and trace controls are isolated to Micro view.</div>
          <div style="display:flex;gap:6px;flex-wrap:wrap">
            <button type="button" id="btn-tree-micro">Return to Micro Model</button>
            <button type="button" id="btn-tree-toggle-lp">${s.viewMode === 'logical' ? 'Switch to Physical Storage' : 'Switch to Logical Topology'}</button>
          </div>
        </div>
        <div class="card">
          <h2>Layer Hierarchy (${prof.layers} Layers)</h2>
          <ul class="tree-list" role="tree" aria-label="Profile layer hierarchy">
            ${prof.layerTypes
              .map((kind, i) => {
                const isDelta = kind === 'linear_attention'
                const color = SEMANTIC_PALETTE[isDelta ? 'recurrent' : 'attention'].hex
                const isSel = i === selLayer
                return `<li role="treeitem" aria-selected="${isSel}">
                  <button type="button" class="tree-btn ${isSel ? 'is-active' : ''}" data-tree-prof-layer="${i}">
                    <span class="dot" style="background:${color}"></span>
                    <span>Layer ${i} · ${isDelta ? 'Gated DeltaNet' : prof.indexerBudget ? "Sparse attention" : `Full GQA (${prof.qHeads}Q:${prof.kvHeads}KV)`}</span>
                  </button>
                </li>`
              })
              .join('')}
          </ul>
        </div>
      </div>
    `
    container.querySelector('#btn-tree-micro')?.addEventListener('click', () => { s.viewMode = 'micro'; store.emit() })
    container.querySelector('#btn-tree-toggle-lp')?.addEventListener('click', () => {
      s.viewMode = s.viewMode === 'logical' ? 'physical' : 'logical'
      store.emit()
    })
    container.querySelectorAll<HTMLButtonElement>('[data-tree-prof-layer]').forEach((btn) => {
      btn.addEventListener('click', () => { s.selectedProfileLayer = Number(btn.dataset.treeProfLayer) || 0; store.emit() })
    })
    return
  }

  const activeRun = store.getActiveRun()
  const active = store.getActiveEvent()
  const activePass = active.pass
  const passEvents = activeRun.events.filter((e) => e.pass === activePass)

  const promptPresets: { label: string; tokens: number[] }[] = [
    { label: 'The cat sat', tokens: [1, 2, 3] },
    { label: 'The dog ran', tokens: [1, 8, 9] },
    { label: 'A cat slept', tokens: [0, 2, 11] },
  ]

  const guidedSteps = [
    {
      id: 'inv-1',
      title: '1. Inspect the “sat” query',
      mode: 'dense',
      desc: 'Use “The cat sat” to inspect the attention score and its inputs.',
      run: () => {
        s.promptTokens = [1, 2, 3]
        s.generate = 2; s.useCache = true; s.depth = 'numerical'; s.inspectorTab = 'inspect'
        store.recomputeRuns(false, true)
        const scores = s.primaryRun.events.find((e) => e.pass === 0 && e.layer === 0 && e.op === 'scores')
        if (scores) store.selectEventById(scores.id)
        s.selectedCellIndex = Math.min(49, (scores?.output.data.length ?? 1) - 1)
        s.statusNotice = 'Investigation 1: Inspecting "sat" query into shared KV head 0 (causal score & exact operands).'
        store.emit()
      },
    },
    {
      id: 'inv-2',
      title: '2. Decode with the KV cache',
      mode: 'dense',
      desc: (() => {
        const bytesPerTok = s.config.layers * 2 * s.config.kvHeads * s.config.headDim * 4
        const p0 = s.promptTokens.length * bytesPerTok
        const p1 = (s.promptTokens.length + 1) * bytesPerTok
        return `Add one token and watch the cache grow from ${p0.toLocaleString()} to ${p1.toLocaleString()} bytes.`
      })(),
      run: () => {
        s.useCache = true; s.generate = Math.max(2, s.generate); s.inspectorTab = 'memory'
        store.recomputeRuns(false, true)
        const decodeFullKv =
          s.primaryRun.events.find((e) => e.pass === 1 && e.op === 'logits') ??
          s.primaryRun.events.find((e) => e.pass === 1 && e.layer === s.config.layers - 1 && e.op === 'cache_v')
        if (decodeFullKv) store.selectEventById(decodeFullKv.id)
        const decodeWord = VOCABULARY[s.primaryRun.tokens[s.promptTokens.length] ?? 0] ?? '?'
        const kvLen = s.promptTokens.length + 1
        const kvBytes = decodeFullKv?.kvPayloadBytes ?? kvLen * s.config.layers * 2 * s.config.kvHeads * s.config.headDim * 4
        s.statusNotice = `Investigation 2: Decode pass processes 1 token ("${decodeWord}") yet attends ${kvLen} cached KV positions (${kvBytes.toLocaleString()} B across all ${s.config.layers} layers).`
        store.emit()
      },
    },
    {
      id: 'inv-3',
      title: '3. Compare Dense and MoE',
      mode: 'compare',
      desc: 'Compare feed-forward layers with the same token sequence.',
      run: () => {
        s.bottomCollapsed = false
        s.lockPrefixes = true; s.inspectorTab = 'memory'
        store.recomputeRuns(false, true)
        const moeEv = s.primaryRun.events.find((e) => e.pass === 0 && e.layer === 0 && e.op === 'gate_proj')
        if (moeEv) store.selectEventById(moeEv.id)
        s.statusNotice = 'Investigation 3: Synchronized Dense vs MoE (16 routed + 1 shared) sharing attention and prefix.'
        store.emit()
      },
    },
    {
      id: 'inv-4',
      title: '4. Simulate expert loading delays',
      mode: 'moe',
      desc: 'Limit each layer to one resident expert and inspect PCIe transfers.',
      run: () => {
        s.expertCacheSlots = 1; s.generate = Math.max(2, s.generate)
        s.inspectorTab = 'memory'; s.bottomCollapsed = false
        store.recomputeRuns(false, true)
        const expEv = s.primaryRun.events.find((e) => e.pass === 1 && e.layer === 0 && e.op === 'moe_experts')
        if (expEv) store.selectEventById(expEv.id)
        s.statusNotice = 'Investigation 4: 1 slot/layer causes cold/reload PCIe transfers without changing a single logit.'
        store.emit()
      },
    },
  ] as const
  const modeNames = { dense: 'Dense', moe: 'MoE', compare: 'Compare' }

  const tokenChips = activeRun.tokens
    .map((id, pos) => {
      const isPrompt = pos < s.promptTokens.length
      return `<span class="badge ${isPrompt ? 'badge-computed' : 'badge-analytic'}">${pos}: ${escapeHtml(VOCABULARY[id] ?? String(id))}</span>`
    })
    .join(' ')

  container.innerHTML = `
    <div class="panel-scroll">
      <div class="card">
        <h2>Guided investigations</h2>
        <span class="muted">The Guide follows the default run. Change the settings here to try a different run.</span>
        <div class="tree-list" role="group" aria-label="Guided investigation steps">
          ${guidedSteps
            .map(
              (st) =>
                `<button type="button" class="tree-btn" data-inv="${st.id}">
                  <span><strong>${escapeHtml(st.title)}</strong><br><span class="muted">${st.mode === s.mode ? 'Uses' : 'Switches to'} ${modeNames[st.mode]} mode. ${escapeHtml(st.desc)}</span></span>
                </button>`,
            )
            .join('')}
        </div>
      </div>

      <div class="card">
        <h2>
          <span>Request & Sequence</span>
          <button type="button" id="btn-open-editor" aria-label="Open constrained architecture editor">Edit</button>
        </h2>
        <div class="form-row">
          <label for="prompt-preset-select">Prompt preset</label>
          <select id="prompt-preset-select">
            ${promptPresets
              .map(
                (p, i) =>
                  `<option value="${i}" ${JSON.stringify(p.tokens) === JSON.stringify(s.promptTokens) ? 'selected' : ''}>${escapeHtml(p.label)}</option>`,
              )
              .join('')}
          </select>
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:4px">${tokenChips}</div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
          <label style="display:inline-flex;align-items:center;gap:4px;font-size:12px">
            <input type="checkbox" id="chk-kv-cache" ${s.useCache ? 'checked' : ''} />
            KV Cache
          </label>
          <label style="display:inline-flex;align-items:center;gap:4px;font-size:12px">
            <input type="checkbox" id="chk-lock-prefix" ${s.lockPrefixes ? 'checked' : ''} />
            Lock prefix
          </label>
        </div>
        <div class="form-row">
          <label for="pass-select">Active pass (${activeRun.events.length} ops · ${activeRun.mode.toUpperCase()})</label>
          <select id="pass-select">
            ${Array.from({ length: Math.max(1, s.generate) }, (_, p) => {
              const tok = p === 0 ? `Prefill (${s.promptTokens.length} tok)` : `Decode #${p} ("${VOCABULARY[activeRun.tokens[s.promptTokens.length + p - 1] ?? 0]}")`
              return `<option value="${p}" ${p === activePass ? 'selected' : ''}>Pass ${p}: ${escapeHtml(tok)}</option>`
            }).join('')}
          </select>
        </div>
      </div>

      <div class="card">
        <h2>Graph Hierarchy (${s.mode === 'compare' ? (s.selectedTrack === 'secondary' ? 'MoE Track' : 'Dense Track') : activeRun.mode.toUpperCase()})</h2>
        <ul class="tree-list" role="tree" aria-label="Model operator tree">
          ${passEvents
            .map((ev) => {
              const color = SEMANTIC_PALETTE[ev.category].hex
              const prefix = ev.layer !== null ? `L${ev.layer} · ` : ''
              const isSel = ev.id === active.id
              const hasBp = s.breakpoints.has(ev.id)
              return `<li role="treeitem" aria-selected="${isSel}">
                <button type="button" class="tree-btn ${isSel ? 'is-active' : ''}" data-event-id="${ev.id}">
                  <span class="dot" style="background:${color}"></span>
                  <span>${prefix}${escapeHtml(ev.name)}${hasBp ? ' ●' : ''}</span>
                </button>
              </li>`
            })
            .join('')}
        </ul>
      </div>

      ${
        s.bookmarks.length
          ? `<div class="card">
              <h2>Bookmarks (${s.bookmarks.length})</h2>
              <ul class="tree-list">
                ${s.bookmarks
                  .map(
                    (b) =>
                      `<li><button type="button" class="tree-btn" data-bookmark="${escapeHtml(b.id)}">${escapeHtml(b.name)} (step #${b.cursor})</button></li>`,
                  )
                  .join('')}
              </ul>
            </div>`
          : ''
      }
    </div>
  `

  for (const st of guidedSteps) {
    container.querySelector(`[data-inv="${st.id}"]`)?.addEventListener('click', () => {
      s.mode = st.mode
      s.viewMode = 'micro'
      s.selectedTrack = 'primary'
      s.mobileDrawer = 'none'
      st.run()
      container.querySelector<HTMLButtonElement>(`[data-inv="${st.id}"]`)?.focus()
    })
  }
  container.querySelector('#btn-open-editor')?.addEventListener('click', callbacks.onOpenEditor)
  container.querySelector('#prompt-preset-select')?.addEventListener('change', (e) => {
    const idx = Number((e.target as HTMLSelectElement).value)
    const preset = promptPresets[idx]
    if (preset) {
      s.promptTokens = [...preset.tokens]
      store.recomputeRuns()
    }
  })
  container.querySelector('#chk-kv-cache')?.addEventListener('change', (e) => {
    s.useCache = (e.target as HTMLInputElement).checked
    store.recomputeRuns()
  })
  container.querySelector('#chk-lock-prefix')?.addEventListener('change', (e) => {
    s.lockPrefixes = (e.target as HTMLInputElement).checked
    store.recomputeRuns()
  })
  container.querySelector('#pass-select')?.addEventListener('change', (e) => {
    const pass = Number((e.target as HTMLSelectElement).value)
    const first = activeRun.events.find((ev) => ev.pass === pass)
    if (first) store.selectEventById(first.id)
  })
  container.querySelectorAll<HTMLButtonElement>('[data-event-id]').forEach((btn) => {
    btn.addEventListener('click', () => store.selectEventById(btn.dataset.eventId ?? null))
  })
  container.querySelectorAll<HTMLButtonElement>('[data-bookmark]').forEach((btn) => {
    btn.addEventListener('click', () => callbacks.onRestoreBookmark(btn.dataset.bookmark ?? ''))
  })
}
