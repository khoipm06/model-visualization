import { escapeHtml } from '../model/illustrative.ts'
import { ICONS } from './icons.ts'
import { renderMechanismHtml } from './mechanism.ts'
import type { AtlasStore } from './state.ts'

export function renderWalkthrough(container: HTMLElement, store: AtlasStore): void {
  const s = store.state
  const steps = store.getSteps()
  const active = store.getActiveStep()

  // Keep buttons mounted to preserve keyboard focus and scroll position.
  if (!container.querySelector('#guide-scroll-inner')) {
    container.innerHTML = `
      <div class="guide-drawer-bar">
        <strong>Architecture Guide</strong>
        <button type="button" id="btn-close-guide" aria-label="Close architecture guide">${ICONS.close}<span>Close</span></button>
      </div>
      <div class="guide-scroll" id="guide-scroll-inner">
        <section class="guide-section" id="guide-active-detail" aria-live="polite"></section>
        <section class="guide-section" id="guide-mechanism"></section>
        <section class="guide-section">
          <h2 class="section-heading">Forward Pass Stages</h2>
          <ol class="step-list" id="guide-step-list"></ol>
        </section>
      </div>
    `
    container.querySelector('#btn-close-guide')?.addEventListener('click', () => {
      store.setMobileGuideOpen(false)
    })

    const listEl = container.querySelector<HTMLElement>('#guide-step-list')!
    steps.forEach((st, idx) => {
      const li = document.createElement('li')
      const btn = document.createElement('button')
      btn.type = 'button'
      btn.className = 'step-row'
      btn.dataset.stepIdx = String(idx)
      btn.innerHTML = `
        <span><span class="step-row-index">${String(idx + 1).padStart(2, '0')}</span><span class="step-row-label"></span></span>
        <span class="step-row-group"></span>
      `
      btn.addEventListener('click', () => {
        store.setPlaying(false)
        store.selectStepIndex(idx)
      })
      li.appendChild(btn)
      listEl.appendChild(li)
    })
  }

  const detailEl = container.querySelector<HTMLElement>('#guide-active-detail')!
  detailEl.innerHTML = `
    <h2 class="step-heading">${escapeHtml(active.title)}</h2>
    <p class="step-summary">${escapeHtml(active.summary)}</p>
    <div class="formula-strip">${escapeHtml(active.formulaText)}</div>
    <div class="shape-note">${escapeHtml(active.shapeSummary)}</div>
  `

  const mechEl = container.querySelector<HTMLElement>('#guide-mechanism')!
  mechEl.innerHTML = `
    <h2 class="section-heading">Illustrative Mechanism</h2>
    ${renderMechanismHtml(active.id, s.mode, s.pass)}
  `

  const rows = container.querySelectorAll<HTMLButtonElement>('#guide-step-list .step-row')
  steps.forEach((st, idx) => {
    const btn = rows[idx]
    if (!btn) return
    const sel = st.id === active.id
    btn.classList.toggle('is-selected', sel)
    btn.setAttribute('aria-current', sel ? 'step' : 'false')
    const labelEl = btn.querySelector('.step-row-label')
    const groupEl = btn.querySelector('.step-row-group')
    if (labelEl) labelEl.textContent = st.shortLabel
    if (groupEl) groupEl.textContent = st.stageGroup
  })
}
