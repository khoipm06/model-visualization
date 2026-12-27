import katex from 'katex'
import 'katex/dist/katex.min.css'
import { escapeHtml } from '../model/illustrative.ts'
import { ICONS } from './icons.ts'
import { renderMechanismHtml } from './mechanism.ts'
import type { AtlasStore } from './state.ts'

export function renderWalkthrough(container: HTMLElement, store: AtlasStore): void {
  const { mode, pass } = store.state
  const steps = store.getSteps()
  const active = store.getActiveStep()

  // Keep the stage picker mounted so changing stages preserves keyboard focus.
  if (!container.querySelector('#guide-scroll-inner')) {
    container.innerHTML = `
      <div class="guide-drawer-bar">
        <strong>Architecture Guide</strong>
        <button type="button" id="btn-close-guide" aria-label="Close architecture guide">${ICONS.close}<span>Close</span></button>
      </div>
      <nav class="guide-stages" aria-label="Forward pass">
        <button type="button" aria-label="Previous stage">${ICONS.prev}</button>
        <select id="guide-step-list" aria-label="Forward pass stage"></select>
        <button type="button" aria-label="Next stage">${ICONS.next}</button>
      </nav>
      <div class="guide-scroll" id="guide-scroll-inner" tabindex="0" role="region" aria-labelledby="guide-title">
        <section class="guide-section" id="guide-active-detail" aria-live="polite"></section>
        <section class="guide-section" id="guide-mechanism"></section>
      </div>
    `
    container.querySelector('#btn-close-guide')?.addEventListener('click', () => {
      store.setMobileGuideOpen(false)
    })
    const picker = container.querySelector<HTMLSelectElement>('#guide-step-list')!
    let group: HTMLOptGroupElement | undefined
    for (const step of steps) {
      if (group?.label !== step.stageGroup) {
        group = document.createElement('optgroup')
        group.label = step.stageGroup
        picker.append(group)
      }
      group.append(new Option('', step.id))
    }
    picker.addEventListener('change', () => {
      store.setPlaying(false)
      store.selectStepIndex(picker.selectedIndex)
    })
    container.querySelectorAll('.guide-stages button').forEach((button, index) => {
      button.addEventListener('click', () => {
        store.setPlaying(false)
        store.stepBy(index === 0 ? -1 : 1)
      })
    })
  }

  const picker = container.querySelector<HTMLSelectElement>('#guide-step-list')!
  const scroll = container.querySelector<HTMLElement>('#guide-scroll-inner')!
  const selection = `${mode}/${pass}/${active.id}`
  if (scroll.dataset.selection === selection) return
  scroll.dataset.selection = selection
  steps.forEach((step, index) => {
    picker.options[index]!.text = `${index + 1}. ${step.shortLabel}`
  })
  picker.value = active.id
  scroll.scrollTop = 0

  const detailEl = container.querySelector<HTMLElement>('#guide-active-detail')!
  detailEl.innerHTML = `
    <div class="stage-progress">${active.stageGroup} · Stage ${active.index + 1} of ${steps.length}</div>
    <h2 class="step-heading" id="guide-title">${escapeHtml(active.title)}</h2>
    <p class="step-summary">${escapeHtml(active.summary)}</p>
    <div class="formula-strip">${active.equations.map(({ tex, note }) =>
      katex.renderToString(tex, { displayMode: true }) +
      `<p class="formula-note">${escapeHtml(note)}</p>`
    ).join('')}</div>
    <div class="shape-note">${escapeHtml(active.shapeSummary)}</div>
  `

  const mechEl = container.querySelector<HTMLElement>('#guide-mechanism')!
  mechEl.innerHTML = `
    <h2 class="section-heading">${active.id === 'embedding' ? 'Your prompt' : 'Worked example'}</h2>
    ${renderMechanismHtml(active.id, mode, pass)}
  `
}
