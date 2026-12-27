import '@fontsource-variable/dm-sans'
import '@fontsource-variable/newsreader'
import 'katex/dist/katex.min.css'
import './styles/tokens.css'
import './styles/layout.css'
import './styles/components.css'
import './styles/panels.css'
import './styles/mobile.css'
import iconUrl from '../../assets/icon.svg'
import { guideLink, guideStep, selectionFrom, operationFor } from '../navigation.ts'

import { escapeHtml } from './core/escape.ts'
import type { DepthLevel, ExecutionMode, LayoutPreset, ViewMode } from './core/types.ts'
import { VOCABULARY } from './core/weights.ts'
import { estimateProfileMemory } from './profiles/estimator.ts'
import { SEMANTIC_PALETTE } from './scene/palette.ts'
import { InferenceSceneRenderer } from './scene/renderer.ts'
import type { CameraPresetId } from './scene/renderer.ts'
import { createDialogs } from './ui/dialogs.ts'
import { renderInspectorPanel } from './ui/inspectorPanel.ts'
import { renderOpLens } from './ui/opLens.ts'
import { renderProfilerPanel } from './ui/profilerPanel.ts'
import { mountAppShell } from './ui/shell.ts'
import { bindGlobalShortcuts, bindSplitters } from './ui/shortcuts.ts'
import { WorkspaceStore } from './ui/state.ts'
import { renderTreePanel } from './ui/treePanel.ts'

const app = document.getElementById('app')!
const query = new URLSearchParams(location.search)
const selection = selectionFrom(query)
const store = new WorkspaceStore(selection.mode)
if (query.has('step') && !location.hash) {
  const op = operationFor(selection)
  const initial = store.getActiveRun().events.find(e => e.phase === selection.pass && e.op === op)
  if (initial) {
    store.selectEventByIndex(initial.index, false)
    store.state.navHistory = [{ eventId: initial.id, track: 'primary' }]
  }
}
document.documentElement.dataset.theme = store.state.theme
mountAppShell(app, iconUrl)
const guide = document.querySelector<HTMLAnchorElement>('#back-guide')!
const entry = location.hash ? new URLSearchParams() : query

const workspaceBody = document.getElementById('workspace-body')!
const drawerBackdrop = document.getElementById('drawer-backdrop')!
const leftPanel = document.getElementById('left-panel')!
const rightPanel = document.getElementById('right-panel')!
const profilerDock = document.getElementById('profiler-dock')!
const sceneHost = document.getElementById('scene-host')!
const opLensEl = document.getElementById('op-lens')!
const breadcrumbsEl = document.getElementById('breadcrumbs')!
const legendEl = document.getElementById('stage-legend')!
const captionEl = document.getElementById('step-caption')!
const gpuBadge = document.getElementById('gpu-badge')!
const narrow = window.matchMedia('(max-width: 1023px)')
const skipLink = document.querySelector<HTMLAnchorElement>('.skip-link')!
const header = app.querySelector('header')!
const options = document.getElementById('lab-options')!
options.addEventListener('click', () => {
  options.setAttribute('aria-expanded', String(options.getAttribute('aria-expanded') !== 'true'))
})
const stage = app.querySelector('main')!
let previousDrawer: 'none' | 'left' | 'right' = 'none'
narrow.addEventListener('change', () => {
  store.state.mobileDrawer = 'none'
  store.emit()
})

let currentProjection: 'orthographic' | 'perspective' = 'orthographic'
const renderer = new InferenceSceneRenderer(
  sceneHost,
  {
    onSelectNode: (eventId, op, layer, track) => {
      if (store.isProfileScope()) {
        if (layer !== null) {
          store.state.selectedProfileLayer = layer
          store.emit()
        }
        return
      }
      if (eventId) {
        store.selectEventById(eventId, true, track)
      } else if (layer !== null) {
        if (store.state.mode === 'compare') store.state.selectedTrack = track
        const ev = store.getActiveRun().events.find((e) => e.layer === layer && e.op === op)
        if (ev) store.selectEventById(ev.id, true, track)
      }
    },
    onManualCamera: () => {
      if (store.state.followMode) {
        store.state.followMode = false
        syncTopbarAndHud()
      }
    },
  },
  store.state.theme,
)

const dialogs = createDialogs(document.body, store, {
  getCamera: () => renderer.getCameraSnapshot(),
  applyCamera: (snap) => {
    currentProjection = snap.projection
    renderer.applyCameraSnapshot(snap)
    syncTopbarAndHud()
  },
})

legendEl.innerHTML = Object.values(SEMANTIC_PALETTE)
  .map((st) => `<span class="legend-item"><span class="legend-swatch" style="background:${st.hex}"></span>${st.label}</span>`)
  .join('')

let lastGraphKey = ''
function syncScene(): void {
  const s = store.state
  const active = store.getActiveEvent()
  const prof = store.getActiveProfile()
  const profScope = store.isProfileScope()
  const key = `${s.primaryRun.id}|${s.compareRun?.id ?? ''}|${active.pass}|${s.selectedTrack}|${s.viewMode}|${s.activeProfileId ?? ''}|${s.selectedProfileLayer}|${s.profileContextLen}|${s.profileBatchSize}|${s.profileWeightDtype}|${s.profileKvDtype}|${s.expertCacheSlots}|${s.collapsedBlocks}|${s.theme}|${store.getRunCounter()}`
  if (key !== lastGraphKey) {
    lastGraphKey = key
    const profEst = profScope && prof
      ? estimateProfileMemory(prof, s.profileContextLen, s.profileBatchSize, s.profileWeightDtype, s.profileKvDtype)
      : null
    renderer.updateGraph({
      primaryRun: s.primaryRun, compareRun: s.compareRun,
      activeEvent: profScope ? null : active, selectedTrack: s.selectedTrack,
      viewMode: s.viewMode, activeProfile: prof, selectedProfileLayer: s.selectedProfileLayer,
      profileEstimate: profEst, residency: s.residency, collapsedBlocks: s.collapsedBlocks,
      followMode: s.followMode, theme: s.theme,
    })
  } else if (profScope) {
    renderer.highlightProfileLayer(s.selectedProfileLayer, s.followMode)
  } else {
    renderer.highlightEvent(active, s.followMode, s.compareRun ? s.selectedTrack : 'primary')
  }
}

function syncTopbarAndHud(): void {
  const s = store.state
  const active = store.getActiveEvent()
  const activeRun = store.getActiveRun()
  const back = guideLink(entry, { mode: s.mode, pass: active.phase, step: guideStep(active.op) })
  guide.href = back.href
  guide.textContent = back.label
  const status = document.getElementById('run-status')!
  status.textContent = s.workerBusy ? 'Computing…' : s.statusNotice
  status.hidden = !status.textContent
  document.documentElement.dataset.theme = s.theme

  app.querySelectorAll<HTMLButtonElement>('[data-mode]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.mode === s.mode)))
  app.querySelectorAll<HTMLButtonElement>('[data-view]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.view === s.viewMode)))
  ;(document.getElementById('depth-select') as HTMLSelectElement).value = s.depth
  ;(document.getElementById('layout-preset-select') as HTMLSelectElement).value = s.layout
  document.getElementById('btn-theme')!.textContent = s.theme === 'dark' ? 'Light' : 'Dark'
  const focusButton = document.getElementById('btn-focus-mode')!
  focusButton.setAttribute('aria-pressed', String(s.focusMode))
  focusButton.textContent = s.focusMode ? 'Exit focus' : 'Focus'
  document.getElementById('btn-follow')?.setAttribute('aria-pressed', String(s.followMode))
  const repBtn = document.getElementById('btn-rep-blocks')!
  repBtn.textContent = `×${s.config.layers}`
  repBtn.setAttribute('aria-pressed', String(s.collapsedBlocks))
  document.getElementById('btn-legend')?.setAttribute('aria-pressed', String(s.showLegend))
  document.getElementById('btn-proj')!.textContent = currentProjection === 'orthographic' ? 'Ortho' : 'Persp'
  if (s.mobileDrawer !== 'none' || s.focusMode) options.setAttribute('aria-expanded', 'false')
  if (s.focusMode) s.mobileDrawer = 'none'
  document.getElementById('btn-mob-tree')?.setAttribute('aria-expanded', String(s.mobileDrawer === 'left'))
  document.getElementById('btn-mob-insp')?.setAttribute('aria-expanded', String(s.mobileDrawer === 'right'))

  gpuBadge.textContent =
    s.webgpuStatus === 'available'
      ? 'WebGL2 · CPU Compute · WebGPU Adapter'
      : 'WebGL2 · CPU Compute'

  skipLink.inert = header.inert = stage.inert = profilerDock.inert = s.mobileDrawer !== 'none'
  workspaceBody.classList.toggle('focus-mode', s.focusMode)
  workspaceBody.classList.toggle('left-collapsed', !narrow.matches && s.leftCollapsed)
  workspaceBody.classList.toggle('right-collapsed', !narrow.matches && s.rightCollapsed)
  leftPanel.classList.toggle('drawer-open', s.mobileDrawer === 'left')
  rightPanel.classList.toggle('drawer-open', s.mobileDrawer === 'right')
  drawerBackdrop.hidden = s.mobileDrawer === 'none'
  profilerDock.classList.toggle('is-collapsed', s.bottomCollapsed)
  legendEl.hidden = !s.showLegend

  const prof = store.getActiveProfile()
  if (store.isProfileScope() && prof) {
    const lIdx = Math.max(0, Math.min(s.selectedProfileLayer, prof.layers - 1))
    const lKind = prof.layerTypes[lIdx] === 'linear_attention' ? 'Gated DeltaNet' : prof.indexerBudget ? 'Sparse attention' : 'Full GQA'
    breadcrumbsEl.innerHTML = `<strong>${escapeHtml(prof.name)}</strong><span>›</span><span>Layer ${lIdx}</span><span>›</span><span>${lKind}</span>`
    captionEl.innerHTML = `
      <span class="step-caption-text"><strong>${escapeHtml(prof.name)} · Layer ${lIdx} (${lKind})</strong> — Metadata-only architecture profile (no checkpoint weights; miniature values hidden).</span>
      <span class="mono" style="flex-shrink:0">Ctx ${s.profileContextLen.toLocaleString()} · Batch ${s.profileBatchSize}</span>
    `
  } else {
    const trackLabel = s.mode === 'compare' ? (s.selectedTrack === 'secondary' ? 'MoE' : 'Dense') : s.mode.toUpperCase()
    const crumbs = [
      `Mini-${trackLabel} (${s.config.layers}L · ${s.config.qHeads}Q/${s.config.kvHeads}KV)`,
      `Pass ${active.pass} (${active.phase})`,
      active.layer !== null ? `Block ${active.layer}` : 'IO',
      active.name,
    ]
    breadcrumbsEl.innerHTML = crumbs.map((c, i) => (i ? `<span>›</span><span>${escapeHtml(c)}</span>` : `<strong>${escapeHtml(c)}</strong>`)).join('')
    const seqText = activeRun.tokens.map((id) => VOCABULARY[id]).join(' ')
    const kvBadge = s.useCache ? `KV ${active.kvPayloadBytes} B` : 'KV Cache Off'
    captionEl.innerHTML = `
      <span class="step-caption-text"><strong>${active.layer !== null ? `L${active.layer} ` : ''}${escapeHtml(active.name)}</strong> — ${escapeHtml(active.explanation)}</span>
      <span class="mono" style="flex-shrink:0;opacity:0.9">${escapeHtml(seqText)} · ${kvBadge}</span>
    `
  }
}

function renderAll(): void {
  syncTopbarAndHud()
  renderTreePanel(leftPanel, store, {
    onRestoreBookmark: (id) => {
      const bm = store.state.bookmarks.find((b) => b.id === id)
      if (!bm) return
      currentProjection = bm.camera.projection
      renderer.applyCameraSnapshot(bm.camera)
      if (bm.selectedEventId) store.selectEventById(bm.selectedEventId, true, bm.track)
      syncTopbarAndHud()
    },
    onOpenEditor: dialogs.openEditorDialog,
  })
  renderInspectorPanel(rightPanel, store, { onOpenImport: dialogs.openImportConfigDialog })
  renderProfilerPanel(profilerDock, store, () => {
    store.state.bottomCollapsed = !store.state.bottomCollapsed
    store.emit()
  })
  renderOpLens(opLensEl, store)
  for (const [panel, label] of [[leftPanel, 'Model Tree'], [rightPanel, 'Inspector']] as const) {
    if (!panel.querySelector('.drawer-close-bar')) {
      const bar = document.createElement('div')
      bar.className = 'drawer-close-bar'
      bar.innerHTML = `<strong>${label}</strong><button type="button" aria-label="Close ${label} drawer">✕ Close</button>`
      bar.querySelector('button')!.addEventListener('click', () => { store.state.mobileDrawer = 'none'; store.emit() })
      panel.prepend(bar)
    }
  }
  const drawer = store.state.mobileDrawer
  if (drawer !== previousDrawer) {
    if (drawer !== 'none') {
      const panel = drawer === 'left' ? leftPanel : rightPanel
      panel.querySelector<HTMLButtonElement>('.drawer-close-bar button')?.focus()
    } else if (store.state.focusMode) {
      document.getElementById('btn-focus-mode')?.focus()
    } else if (narrow.matches) {
      document.getElementById(previousDrawer === 'left' ? 'btn-mob-tree' : 'btn-mob-insp')?.focus({ preventScroll: true })
      window.scrollTo(0, 0)
    }
    previousDrawer = drawer
  }
  renderer.setExecutionMotion(store.state.playing, store.state.stepProgress, store.state.reverse)
  syncScene()
  requestAnimationFrame(() => renderer.handleResize())
}

store.subscribe(renderAll)
renderAll()
store.probeWebGpu()

const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
window.setInterval(() => {
  const s = store.state
  if (!s.playing) {
    renderer.setExecutionMotion(false, 1, s.reverse)
    return
  }
  // Advance intra-operation reduction/transfer progress strictly in lockstep with speed & reduced-motion
  const stepInc = reducedMotion ? 1 : 0.16 * s.speed
  s.stepProgress += stepInc
  if (s.stepProgress < 1) {
    renderer.setExecutionMotion(true, s.stepProgress, s.reverse)
    renderOpLens(opLensEl, store)
    return
  }
  s.stepProgress = 0
  const events = store.getActiveRun().events
  const nextIdx = s.cursor + (s.reverse ? -1 : 1)
  if (nextIdx < 0 || nextIdx >= events.length) {
    s.playing = false
    s.stepProgress = 1
    renderer.setExecutionMotion(false, 1, s.reverse)
    store.emit()
    return
  }
  const nextEv = events[nextIdx]!
  store.selectEventByIndex(nextIdx, false)
  if (s.breakpoints.has(nextEv.id)) {
    s.playing = false
    s.stepProgress = 1
    renderer.setExecutionMotion(false, 1, s.reverse)
    s.statusNotice = `Paused at breakpoint: ${nextEv.name}`
    store.emit()
  }
}, 60)

app.querySelectorAll<HTMLButtonElement>('[data-mode]').forEach((b) => {
  b.addEventListener('click', () => {
    store.state.mode = b.dataset.mode as ExecutionMode
    store.state.viewMode = 'micro'
    store.recomputeRuns()
  })
})
app.querySelectorAll<HTMLButtonElement>('[data-view]').forEach((b) => {
  b.addEventListener('click', () => {
    const nextView = b.dataset.view as ViewMode
    store.state.viewMode = nextView
    if (nextView !== 'micro') {
      store.state.playing = false
      const targetId = store.state.activeProfileId ?? store.state.profiles[0]?.id ?? null
      if (targetId) { store.selectProfile(targetId); return }
    }
    store.emit()
  })
})
const on = (id: string, ev: string, fn: (e: Event) => void) => document.getElementById(id)?.addEventListener(ev, fn)
on('depth-select', 'change', (e) => { store.state.depth = (e.target as HTMLSelectElement).value as DepthLevel; store.emit() })
on('layout-preset-select', 'change', (e) => { store.applyLayoutPreset((e.target as HTMLSelectElement).value as LayoutPreset) })
on('btn-theme', 'click', () => { store.state.theme = store.state.theme === 'dark' ? 'light' : 'dark'; store.emit() })
on('btn-focus-mode', 'click', () => { store.state.focusMode = !store.state.focusMode; store.emit() })
on('btn-mob-tree', 'click', () => { store.state.mobileDrawer = store.state.mobileDrawer === 'left' ? 'none' : 'left'; store.emit() })
on('btn-mob-insp', 'click', () => { store.state.mobileDrawer = store.state.mobileDrawer === 'right' ? 'none' : 'right'; store.emit() })
drawerBackdrop.addEventListener('click', () => { store.state.mobileDrawer = 'none'; store.emit() })
on('btn-exp-dlg', 'click', dialogs.openExperimentDialog)
on('btn-imp-dlg', 'click', dialogs.openImportConfigDialog)
on('btn-key-dlg', 'click', dialogs.openShortcutsDialog)
on('cam-preset-sel', 'change', (e) => { renderer.applyPreset((e.target as HTMLSelectElement).value as CameraPresetId) })
on('btn-proj', 'click', () => {
  currentProjection = currentProjection === 'orthographic' ? 'perspective' : 'orthographic'
  renderer.setProjection(currentProjection)
  syncTopbarAndHud()
})
on('btn-follow', 'click', () => { store.state.followMode = !store.state.followMode; store.emit() })
on('btn-rep-blocks', 'click', () => { store.state.collapsedBlocks = !store.state.collapsedBlocks; store.emit() })
on('btn-legend', 'click', () => { store.state.showLegend = !store.state.showLegend; store.emit() })
on('btn-bookmark', 'click', () => {
  const s = store.state
  const active = store.getActiveEvent()
  const trackTag = s.mode === 'compare' ? (s.selectedTrack === 'secondary' ? '[MoE] ' : '[Dense] ') : ''
  s.bookmarks.push({
    id: `bm-${Date.now()}`,
    name: `${trackTag}${active.layer !== null ? `L${active.layer} ` : ''}${active.name}`,
    camera: renderer.getCameraSnapshot(),
    selectedEventId: active.id,
    cursor: s.cursor,
    track: s.selectedTrack,
  })
  store.emit()
})
on('btn-nav-back', 'click', () => {
  const s = store.state
  if (s.navIndex > 0) {
    s.navIndex--
    const entry = s.navHistory[s.navIndex]
    if (entry) store.selectEventById(entry.eventId, false, entry.track)
  }
})
on('btn-nav-fwd', 'click', () => {
  const s = store.state
  if (s.navIndex < s.navHistory.length - 1) {
    s.navIndex++
    const entry = s.navHistory[s.navIndex]
    if (entry) store.selectEventById(entry.eventId, false, entry.track)
  }
})

bindSplitters(document.getElementById('split-left')!, document.getElementById('split-right')!, renderer)
bindGlobalShortcuts(store, renderer, dialogs)
