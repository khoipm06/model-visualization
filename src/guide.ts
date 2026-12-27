import '@fontsource-variable/dm-sans'
import '@fontsource-variable/newsreader'
import './styles/tokens.css'
import './styles/layout.css'
import './styles/components.css'
import iconUrl from '../assets/icon.svg'

import { labLink, selectionFrom } from './navigation.ts'
import { getPassContext } from './model/illustrative.ts'
import type { ArchMode, PassMode } from './model/types.ts'
import { TransformerSceneRenderer } from './scene/renderer.ts'
import { ICONS } from './ui/icons.ts'
import { AtlasStore } from './ui/state.ts'
import { renderWalkthrough } from './ui/walkthrough.ts'

const app = document.getElementById('app')!
const store = new AtlasStore()
const initial = selectionFrom(new URLSearchParams(location.search))
store.setMode(initial.mode)
store.setPass(initial.pass)
store.selectStepId(initial.step)

app.innerHTML = `
  <header class="app-header">
    <div class="header-group">
      <h1 class="brand-title">
        <img src="${iconUrl}" alt="" width="20" height="20" />
        Model Lab
      </h1>
      <div class="seg-control" role="group" aria-label="Model architecture">
        <button type="button" data-mode="dense">Dense</button>
        <button type="button" data-mode="moe" title="Mixture of experts">MoE</button>
        <button type="button" data-mode="compare">Compare</button>
      </div>
      <div class="seg-control" role="group" aria-label="Inference pass">
        <button type="button" data-pass="prefill">Prefill</button>
        <button type="button" data-pass="decode">Decode</button>
      </div>
    </div>

    <div class="header-group">
      <a id="open-lab" href="?view=lab" aria-describedby="example-note"><span>Inference </span>Lab →</a>
      <button type="button" id="btn-guide" class="mobile-only" aria-controls="guide-pane" aria-expanded="false">${ICONS.guide}<span>Guide</span></button>
      <button type="button" id="btn-reset" aria-label="Reset view" title="Reset view">${ICONS.reset}<span>Reset view</span></button>
      <button type="button" id="btn-focus" aria-label="Focus" title="Focus" aria-pressed="false">${ICONS.focus}<span>Focus</span></button>
    </div>
  </header>

  <div class="drawer-backdrop" id="drawer-backdrop" hidden></div>

  <div class="workspace" id="workspace">
    <main class="stage-area" id="stage-main" tabindex="-1">
      <div class="stage-stamp">
        <span class="stage-stamp-title" id="stamp-title"></span>
        <span class="stage-stamp-sub" id="stamp-sub"></span>
        <span class="stage-stamp-sub" id="example-note">Explore this example in the Lab with synthetic weights.</span>
      </div>
      <div class="scene-host" id="scene-host"></div>
      <div class="stage-bottom-stack">
        <div class="focus-caption" id="focus-caption" aria-live="polite" hidden>
          <strong class="focus-caption-title" id="focus-caption-title"></strong>
          <span class="focus-caption-text" id="focus-caption-text"></span>
        </div>
        <div class="transport-dock" role="toolbar" aria-label="Step playback">
          <button type="button" id="btn-prev" aria-label="Previous step">${ICONS.prev}<span>Previous</span></button>
          <button type="button" id="btn-play">${ICONS.play}<span>Play</span></button>
          <button type="button" id="btn-next" aria-label="Next step"><span>Next</span>${ICONS.next}</button>
          <span class="transport-status" id="transport-status"></span>
          <button type="button" id="btn-exit-focus" hidden>${ICONS.exitFocus}<span>Exit focus</span></button>
        </div>
      </div>
    </main>

    <aside class="guide-pane" id="guide-pane" aria-label="Transformer architecture walkthrough"></aside>
  </div>
`

const sceneHost = document.getElementById('scene-host')!
const guidePane = document.getElementById('guide-pane')!
const backdropEl = document.getElementById('drawer-backdrop')!
const stampTitle = document.getElementById('stamp-title')!
const stampSub = document.getElementById('stamp-sub')!
const focusCaption = document.getElementById('focus-caption')!
const focusCaptionTitle = document.getElementById('focus-caption-title')!
const focusCaptionText = document.getElementById('focus-caption-text')!
const transportStatus = document.getElementById('transport-status')!
const btnPlay = document.getElementById('btn-play') as HTMLButtonElement
const btnFocus = document.getElementById('btn-focus') as HTMLButtonElement
const btnExitFocus = document.getElementById('btn-exit-focus') as HTMLButtonElement
const btnGuide = document.getElementById('btn-guide') as HTMLButtonElement

const narrow = window.matchMedia('(max-width: 959px)')
const skipLink = document.querySelector<HTMLAnchorElement>('.skip-link')!
const header = app.querySelector('header')!
const stage = app.querySelector('main')!
narrow.addEventListener('change', () => {
  if (store.state.mobileGuideOpen) store.setMobileGuideOpen(false)
  else focusCaption.hidden = !store.state.focusMode && !narrow.matches
})

const renderer = new TransformerSceneRenderer(sceneHost, {
  onSelectStep: (stepId) => {
    store.setPlaying(false)
    store.selectStepId(stepId)
    if (!store.state.focusMode && narrow.matches) store.setMobileGuideOpen(true)
  },
})

function syncUi(reason: 'full' | 'step' | 'focus' | 'motion'): void {
  const s = store.state
  const steps = store.getSteps()
  const active = store.getActiveStep()
  const passCtx = getPassContext(s.pass)

  app.classList.toggle('is-focus', s.focusMode)
  guidePane.classList.toggle('is-open', s.mobileGuideOpen && !s.focusMode)
  backdropEl.hidden = !s.mobileGuideOpen || s.focusMode

  app.querySelectorAll<HTMLButtonElement>('[data-mode]').forEach((b) => {
    b.setAttribute('aria-pressed', String(b.dataset.mode === s.mode))
  })
  app.querySelectorAll<HTMLButtonElement>('[data-pass]').forEach((b) => {
    b.setAttribute('aria-pressed', String(b.dataset.pass === s.pass))
  })
  btnFocus.setAttribute('aria-pressed', String(s.focusMode))
  btnGuide.setAttribute('aria-expanded', String(s.mobileGuideOpen))
  btnExitFocus.hidden = !s.focusMode
  focusCaption.hidden = !s.focusMode && !narrow.matches
  focusCaptionTitle.hidden = !s.focusMode
  focusCaptionTitle.textContent = `${active.title} — ${active.shapeSummary}`
  focusCaptionText.textContent = active.summary

  btnPlay.innerHTML = s.playing ? `${ICONS.pause}<span>Pause</span>` : `${ICONS.play}<span>Play</span>`
  transportStatus.textContent = `${active.index + 1} / ${steps.length} · ${active.shortLabel}`

  const archLabel = s.mode === 'dense' ? 'Dense Pre-Norm Transformer' : s.mode === 'moe' ? 'MoE Pre-Norm Transformer' : 'Dense vs MoE Comparison'
  stampTitle.textContent = archLabel
  stampSub.textContent = s.pass === 'decode'
    ? `Cached decode ("${passCtx.activeTokens[0]}" → ${passCtx.kvLength} KV)`
    : `Prefill (${passCtx.activeTokens.join(' · ')})`

  if (reason !== 'motion') {
    document.querySelector<HTMLAnchorElement>('#open-lab')!.href = labLink({ mode: s.mode, pass: s.pass, step: active.id })
    if (reason === 'step' || (reason === 'full' && (s.mode !== 'dense' || s.pass !== 'prefill' || location.search))) {
      history.replaceState(null, '', '?' + new URLSearchParams({ mode: s.mode, pass: s.pass, step: active.id }))
    }
    renderWalkthrough(guidePane, store)
    if (reason === 'focus') {
      const wasOpen = stage.inert
      skipLink.inert = header.inert = stage.inert = s.mobileGuideOpen
      if (s.mobileGuideOpen) guidePane.querySelector('button')?.focus()
      else if (s.focusMode) btnExitFocus.focus()
      else if (wasOpen && narrow.matches) btnGuide.focus()
      else btnFocus.focus()
    }
  }

  renderer.setPlayback(s.playing, s.pulseProgress)
  if (reason === 'full') {
    const overview = active.id === 'embedding' && !narrow.matches
    renderer.rebuildModel(s.mode, s.pass, active, !overview)
    if (overview) renderer.resetView(s.mode, active)
  } else if (reason === 'step') {
    renderer.highlightStep(active, true)
  } else if (reason === 'focus') {
    requestAnimationFrame(() => renderer.handleResize())
  }
}

store.subscribe(syncUi)
syncUi('full')

// Consistent step cadence under reduced motion (renderer suppresses spatial pulse motion)
window.setInterval(() => {
  const s = store.state
  if (!s.playing) return
  s.pulseProgress += 0.045
  if (s.pulseProgress >= 1) {
    s.pulseProgress = 0
    store.stepBy(1)
  } else {
    renderer.setPlayback(true, s.pulseProgress)
  }
}, 50)

app.querySelectorAll<HTMLButtonElement>('[data-mode]').forEach((b) => {
  b.addEventListener('click', () => store.setMode(b.dataset.mode as ArchMode))
})
app.querySelectorAll<HTMLButtonElement>('[data-pass]').forEach((b) => {
  b.addEventListener('click', () => store.setPass(b.dataset.pass as PassMode))
})

document.getElementById('btn-prev')!.addEventListener('click', () => { store.setPlaying(false); store.stepBy(-1) })
document.getElementById('btn-next')!.addEventListener('click', () => { store.setPlaying(false); store.stepBy(1) })
btnPlay.addEventListener('click', () => store.setPlaying(!store.state.playing))
document.getElementById('btn-reset')!.addEventListener('click', () => renderer.resetView(store.state.mode, store.getActiveStep()))
btnFocus.addEventListener('click', () => store.setFocusMode(!store.state.focusMode))
btnExitFocus.addEventListener('click', () => store.setFocusMode(false))
btnGuide.addEventListener('click', () => store.setMobileGuideOpen(!store.state.mobileGuideOpen))
backdropEl.addEventListener('click', () => store.setMobileGuideOpen(false))

window.addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return
  if (e.key === 'Escape' && store.state.mobileGuideOpen) {
    store.setMobileGuideOpen(false)
    return
  }
  const tag = (e.target as HTMLElement | null)?.tagName
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return
  if (e.key === 'Escape') {
    if (store.state.focusMode) store.setFocusMode(false)
  } else if (e.key === 'f' || e.key === 'F') {
    store.setFocusMode(!store.state.focusMode)
  } else if (e.key === 'r' || e.key === 'R') {
    renderer.resetView(store.state.mode, store.getActiveStep())
  } else if (e.key === ' ') {
    if (tag === 'BUTTON' || tag === 'A') return
    e.preventDefault()
    store.setPlaying(!store.state.playing)
  } else if (e.key === 'ArrowRight' || e.key === ']') {
    store.setPlaying(false)
    store.stepBy(1)
  } else if (e.key === 'ArrowLeft' || e.key === '[') {
    store.setPlaying(false)
    store.stepBy(-1)
  }
})
