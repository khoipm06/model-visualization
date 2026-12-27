import { escapeHtml } from '../core/escape.ts'
import { buildProfilerSchedule } from '../hardware/roofline.ts'
import { SEMANTIC_PALETTE } from '../scene/palette.ts'
import type { StepGranularity, WorkspaceStore } from './state.ts'

const LANES = [
  { id: 'cpu', label: 'CPU Op Sequence' },
  { id: 'gpu', label: 'Device Compute (Sim)' },
  { id: 'pcie', label: 'PCIe Transfers (Sim)' },
  { id: 'sync', label: 'Sync / Barriers' },
  { id: 'memory', label: 'Memory / KV' },
] as const

export function renderProfilerPanel(
  container: HTMLElement,
  store: WorkspaceStore,
  onToggleCollapse: () => void,
): void {
  const s = store.state

  // Mount persistent transport controls ONCE so dragging #scrub-range or #tl-zoom NEVER detaches the control!
  if (!container.querySelector('#transport-mounted')) {
    container.innerHTML = `
      <div class="transport-bar" id="transport-mounted">
        <button type="button" id="btn-play-toggle" aria-label="Play inference">Play</button>
        <button type="button" id="btn-step-back" aria-label="Step backward">◀</button>
        <button type="button" id="btn-step-fwd" aria-label="Step forward">▶</button>
        <button type="button" id="btn-reverse" aria-pressed="false" aria-label="Toggle reverse direction">Fwd</button>
        <label for="scrub-range" class="sr-only">Execution cursor</label>
        <input id="scrub-range" type="range" min="0" max="1" value="0" />
        <span class="mono" id="scrub-counter" style="font-size:11.5px"></span>
        <label for="granularity-select" class="sr-only">Step granularity</label>
        <select id="granularity-select" aria-label="Step granularity">
          <option value="operator">Op</option>
          <option value="layer">Layer</option>
          <option value="token">Token</option>
        </select>
        <label for="speed-select" class="sr-only">Playback speed</label>
        <select id="speed-select" aria-label="Playback speed">
          ${[0.25, 0.5, 1, 2, 4].map((sp) => `<option value="${sp}">${sp}×</option>`).join('')}
        </select>
        <button type="button" id="btn-bp" aria-pressed="false" aria-label="Toggle breakpoint on current op">○ BP</button>
        <button type="button" id="btn-run-to" aria-label="Run from start to selected operation">Run→Sel</button>
        <button type="button" id="btn-collapse-prof" aria-expanded="true" aria-label="Toggle profiler timeline">▼</button>
      </div>
      <div class="timeline-scroll" id="timeline-scroll-box">
        <div id="timeline-toolbar" style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;font-size:11px;margin-bottom:2px">
          <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center">
            <div class="seg-group" id="tl-track-switcher" role="group" aria-label="Compare profiler track" hidden>
              <button type="button" data-tl-track="primary" aria-pressed="true">Dense Track</button>
              <button type="button" data-tl-track="secondary" aria-pressed="false">MoE Track</button>
            </div>
            <span class="muted">Lanes (Derived/Simulated):</span>
            ${LANES.map(
              (l) => `<label style="display:inline-flex;align-items:center;gap:3px">
                <input type="checkbox" data-lane-toggle="${l.id}" checked />
                ${l.label}
              </label>`,
            ).join('')}
          </div>
          <div style="display:flex;align-items:center;gap:6px">
            <label for="tl-zoom">Zoom <span id="tl-zoom-val">1.0×</span></label>
            <input id="tl-zoom" type="range" min="1" max="4" step="0.5" value="1" style="width:76px" />
          </div>
        </div>
        <div id="timeline-lanes-body"></div>
      </div>
    `
    container.querySelector('#btn-play-toggle')?.addEventListener('click', () => {
      s.playing = !s.playing
      store.emit()
    })
    container.querySelector('#btn-step-back')?.addEventListener('click', () => {
      s.playing = false
      const prof = store.getActiveProfile()
      if (store.isProfileScope() && prof) {
        s.selectedProfileLayer = Math.max(0, s.selectedProfileLayer - 1)
        store.emit()
      } else {
        store.stepCursor(-1)
      }
    })
    container.querySelector('#btn-step-fwd')?.addEventListener('click', () => {
      s.playing = false
      const prof = store.getActiveProfile()
      if (store.isProfileScope() && prof) {
        s.selectedProfileLayer = Math.min(prof.layers - 1, s.selectedProfileLayer + 1)
        store.emit()
      } else {
        store.stepCursor(1)
      }
    })
    container.querySelector('#btn-reverse')?.addEventListener('click', () => {
      s.reverse = !s.reverse
      store.emit()
    })
    const scrub = container.querySelector<HTMLInputElement>('#scrub-range')!
    scrub.addEventListener('input', () => {
      s.playing = false
      if (store.isProfileScope()) {
        s.selectedProfileLayer = Math.max(0, Number(scrub.value) || 0)
        store.emit()
      } else {
        store.selectEventByIndex(Number(scrub.value))
      }
    })
    container.querySelector<HTMLSelectElement>('#granularity-select')?.addEventListener('change', (e) => {
      s.granularity = (e.target as HTMLSelectElement).value as StepGranularity
      store.emit()
    })
    container.querySelector<HTMLSelectElement>('#speed-select')?.addEventListener('change', (e) => {
      s.speed = Number((e.target as HTMLSelectElement).value) || 1
      store.emit()
    })
    container.querySelector('#btn-bp')?.addEventListener('click', () => {
      const id = store.getActiveEvent().id
      if (s.breakpoints.has(id)) s.breakpoints.delete(id)
      else s.breakpoints.add(id)
      store.emit()
    })
    container.querySelector('#btn-run-to')?.addEventListener('click', () => {
      const active = store.getActiveEvent()
      s.cursor = 0
      s.playing = false
      store.selectEventByIndex(active.index)
      s.statusNotice = `Ran deterministically to selection #${active.index + 1} (${active.name}).`
      store.emit()
    })
    container.querySelector('#btn-collapse-prof')?.addEventListener('click', onToggleCollapse)
    const tlZoom = container.querySelector<HTMLInputElement>('#tl-zoom')!
    tlZoom.addEventListener('input', () => {
      s.timelineZoom = Number(tlZoom.value) || 1
      container.querySelector('#tl-zoom-val')!.textContent = `${s.timelineZoom.toFixed(1)}×`
      renderTimelineBody(container.querySelector('#timeline-lanes-body')!, store)
    })
    container.querySelectorAll<HTMLButtonElement>('[data-tl-track]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const nextTrack = btn.dataset.tlTrack === 'secondary' ? 'secondary' : 'primary'
        if (s.mode !== 'compare' || s.selectedTrack === nextTrack) return
        const curEv = store.getActiveEvent()
        s.selectedTrack = nextTrack
        const targetRun = store.getActiveRun()
        const matched =
          targetRun.events.find((e) => e.pass === curEv.pass && e.layer === curEv.layer && e.op === curEv.op) ??
          targetRun.events.find((e) => e.pass === curEv.pass && e.layer === curEv.layer) ??
          targetRun.events[Math.min(s.cursor, targetRun.events.length - 1)]
        if (matched) store.selectEventById(matched.id, true, nextTrack)
        else store.emit()
      })
    })
    container.querySelectorAll<HTMLInputElement>('[data-lane-toggle]').forEach((chk) => {
      chk.addEventListener('change', () => {
        const id = chk.dataset.laneToggle!
        if (chk.checked) s.laneFilter.add(id)
        else s.laneFilter.delete(id)
        renderTimelineBody(container.querySelector('#timeline-lanes-body')!, store)
      })
    })
  }

  // Update mounted control states in place (strictly isolate Profile scope from miniature trace controls)
  const profScope = store.isProfileScope()
  const prof = store.getActiveProfile()
  const activeRun = store.getActiveRun()
  const events = activeRun.events
  const active = store.getActiveEvent()
  const playBtn = container.querySelector<HTMLButtonElement>('#btn-play-toggle')!
  playBtn.disabled = profScope
  playBtn.textContent = s.playing && !profScope ? 'Pause' : 'Play'
  playBtn.setAttribute('aria-label', profScope ? 'Playback unavailable in metadata-only profile view' : s.playing ? 'Pause playback' : 'Play inference')
  const revBtn = container.querySelector<HTMLButtonElement>('#btn-reverse')!
  revBtn.disabled = profScope
  revBtn.textContent = s.reverse ? 'Rev' : 'Fwd'
  revBtn.setAttribute('aria-pressed', String(s.reverse))
  const scrub = container.querySelector<HTMLInputElement>('#scrub-range')!
  scrub.max = String(profScope && prof ? Math.max(0, prof.layers - 1) : Math.max(0, events.length - 1))
  if (document.activeElement !== scrub) {
    scrub.value = String(profScope ? s.selectedProfileLayer : s.cursor)
  }
  container.querySelector('#scrub-counter')!.textContent = profScope && prof
    ? `L${s.selectedProfileLayer + 1}/${prof.layers}`
    : `#${s.cursor + 1}/${events.length}`
  const granSel = container.querySelector<HTMLSelectElement>('#granularity-select')!
  granSel.disabled = profScope; granSel.value = s.granularity
  const spdSel = container.querySelector<HTMLSelectElement>('#speed-select')!
  spdSel.disabled = profScope; spdSel.value = String(s.speed)
  const bpBtn = container.querySelector<HTMLButtonElement>('#btn-bp')!
  const hasBp = !profScope && s.breakpoints.has(active.id)
  bpBtn.disabled = profScope
  bpBtn.textContent = hasBp ? '● BP' : '○ BP'
  bpBtn.setAttribute('aria-pressed', String(hasBp))
  const runToBtn = container.querySelector<HTMLButtonElement>('#btn-run-to')!
  runToBtn.disabled = profScope
  const colBtn = container.querySelector<HTMLButtonElement>('#btn-collapse-prof')!
  colBtn.textContent = s.bottomCollapsed ? '▲' : '▼'
  colBtn.setAttribute('aria-expanded', String(!s.bottomCollapsed))

  const scrollBox = container.querySelector<HTMLElement>('#timeline-scroll-box')!
  scrollBox.hidden = s.bottomCollapsed
  if (!s.bottomCollapsed) {
    const tlToolbar = container.querySelector<HTMLElement>('#timeline-toolbar')!
    tlToolbar.hidden = store.isProfileScope()
    const trackSwitcher = container.querySelector<HTMLElement>('#tl-track-switcher')
    if (trackSwitcher) {
      trackSwitcher.hidden = s.mode !== 'compare' || store.isProfileScope()
      trackSwitcher.querySelectorAll<HTMLButtonElement>('[data-tl-track]').forEach((b) => {
        b.setAttribute('aria-pressed', String(b.dataset.tlTrack === s.selectedTrack))
      })
    }
    renderTimelineBody(container.querySelector('#timeline-lanes-body')!, store)
  }
}

function renderTimelineBody(target: HTMLElement, store: WorkspaceStore): void {
  const s = store.state
  const prof = store.getActiveProfile()

  // Strictly scope timeline to profile metadata when exploring a full-scale profile
  if (store.isProfileScope() && prof) {
    target.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;font-size:11.5px">
        <span><strong>${escapeHtml(prof.name)}</strong> · ${escapeHtml(prof.patternSummary)}</span>
        <span class="badge badge-analytic">Metadata-only profile — executable trace shown in Micro view</span>
      </div>
      <div class="layer-strip">
        ${prof.layerTypes
          .map((t, i) => {
            const sel = i === s.selectedProfileLayer ? 'outline:2px solid var(--ink);' : ''
            return `<button type="button" class="layer-chip ${t === 'linear_attention' ? 'is-delta' : 'is-attn'}" data-tl-prof-layer="${i}" aria-label="Select profile layer ${i} (${t})" style="border:0;min-block-size:20px;min-inline-size:18px;padding:0;${sel}">${i}</button>`
          })
          .join('')}
      </div>
    `
    target.querySelectorAll<HTMLButtonElement>('[data-tl-prof-layer]').forEach((btn) => {
      btn.addEventListener('click', () => {
        s.selectedProfileLayer = Number(btn.dataset.tlProfLayer) || 0
        store.emit()
      })
    })
    return
  }

  const activeRun = store.getActiveRun()
  const active = store.getActiveEvent()
  const hw = store.getHardware()
  const trackResidency = activeRun.mode === 'moe' ? s.residency : null
  const { items, totalUs } = buildProfilerSchedule(activeRun, hw, s.hardwareDtype, trackResidency)

  const fmtUs = (u: number) => (u >= 10 ? `${u.toFixed(1)} µs` : `${u.toFixed(2)} µs`)
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => fmtUs(totalUs * f))
  const emptyPcieMsg = s.mode === 'compare' && activeRun.mode === 'dense'
    ? 'Dense track has no MoE PCIe transfers — switch to MoE Track above to inspect expert misses.'
    : 'No PCIe transfers (Dense / all-resident)'

  target.innerHTML = `
    <div style="min-width:${Math.round(s.timelineZoom * 100)}%">
      <div class="time-axis" aria-label="Derived and simulated schedule axis in microseconds">
        ${ticks.map((t) => `<span>${t}</span>`).join('')}
      </div>
      ${LANES.filter((l) => s.laneFilter.has(l.id))
        .map((lane) => {
          const blocks = items
            .filter((it) => {
              if (lane.id === 'cpu') return true
              if (lane.id === 'gpu') return it.ev.cost.flops > 0
              if (lane.id === 'pcie') return it.misses.length > 0
              if (lane.id === 'sync') return it.isSync
              return it.isMem
            })
            .map((it) => {
              const isPcie = lane.id === 'pcie'
              const startUs = isPcie ? it.xferStartUs : it.opStartUs
              const dur = isPcie ? it.xferUs : it.opDurUs
              const leftPct = (startUs / totalUs) * 100
              const widthPct = Math.max(0.55, (dur / totalUs) * 100)
              const color = isPcie ? SEMANTIC_PALETTE.transfer.hex : SEMANTIC_PALETTE[it.ev.category].hex
              const isSel = it.ev.id === active.id
              const title = isPcie
                ? `PCIe (${it.misses.length} misses, L${it.ev.layer} P${it.ev.pass}, ${fmtUs(startUs)}→${fmtUs(startUs + dur)}): E[${it.misses.map((m) => m.expert).join(',')}] · ${it.xferBytes} B`
                : `#${it.ev.index + 1} ${it.ev.name} (${fmtUs(startUs)}→${fmtUs(startUs + dur)}) · ${it.ev.cost.flops} FLOPs · ${it.roof.regime}`
              return `<button type="button" class="lane-block ${isSel ? 'is-selected' : ''}" data-tl-event="${it.ev.id}" aria-label="${escapeHtml(title)}" title="${escapeHtml(title)}" style="left:${leftPct.toFixed(3)}%;width:${widthPct.toFixed(3)}%;background:${color}"></button>`
            })
            .join('')
          return `<div class="timeline-lane">
            <span class="lane-label">${lane.label}</span>
            <div class="lane-track">${blocks || (lane.id === 'pcie' ? `<span class="muted" style="font-size:10px;padding-left:6px">${emptyPcieMsg}</span>` : '')}</div>
          </div>`
        })
        .join('')}
    </div>
  `
  target.querySelectorAll<HTMLButtonElement>('[data-tl-event]').forEach((btn) => {
    btn.addEventListener('click', () => {
      s.playing = false
      store.selectEventById(btn.dataset.tlEvent ?? null)
    })
  })
}
