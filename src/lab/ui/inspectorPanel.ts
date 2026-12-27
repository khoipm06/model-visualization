import type { InspectorTab, WorkspaceStore } from './state.ts'
import { renderHardwareTab, renderMemoryTab } from './inspectorHardware.ts'
import { renderInspectTab } from './inspectorInspect.ts'
import { renderProfilesTab, renderReferencesTab } from './inspectorProfiles.ts'

const TABS: readonly { readonly id: InspectorTab; readonly label: string; readonly aria: string }[] = [
  { id: 'inspect', label: 'Inspect', aria: 'Operator inspection' },
  { id: 'hardware', label: 'HW', aria: 'Hardware roofline and tiled kernel' },
  { id: 'memory', label: 'Memory', aria: 'Memory, KV cache, and MoE residency' },
  { id: 'profiles', label: 'Profiles', aria: 'Llama and Qwen architecture profiles' },
  { id: 'references', label: 'Refs', aria: 'Searchable technical references' },
]

let mountedTab: InspectorTab | null = null

export function renderInspectorPanel(
  container: HTMLElement,
  store: WorkspaceStore,
  callbacks: { readonly onOpenImport: () => void },
): void {
  const s = store.state
  let tablist = container.querySelector<HTMLElement>('.tablist')
  let body = container.querySelector<HTMLElement>('#inspector-tabpanel')

  if (!tablist || !body) {
    container.innerHTML = `
      <div class="tablist" role="tablist" aria-label="Inspector sections">
        ${TABS.map(
          (t) =>
            `<button type="button" role="tab" id="tab-${t.id}" aria-label="${t.aria}" aria-selected="${s.inspectorTab === t.id}" tabindex="${s.inspectorTab === t.id ? 0 : -1}" data-tab="${t.id}">${t.label}</button>`,
        ).join('')}
      </div>
      <div class="panel-scroll" role="tabpanel" aria-labelledby="tab-${s.inspectorTab}" id="inspector-tabpanel"></div>
    `
    tablist = container.querySelector<HTMLElement>('.tablist')!
    body = container.querySelector<HTMLElement>('#inspector-tabpanel')!
    mountedTab = null

    const tabButtons = Array.from(tablist.querySelectorAll<HTMLButtonElement>('[role="tab"]'))
    tabButtons.forEach((btn, idx) => {
      btn.addEventListener('click', () => {
        s.inspectorTab = btn.dataset.tab as InspectorTab
        store.emit()
      })
      btn.addEventListener('keydown', (e: KeyboardEvent) => {
        let nextIdx = -1
        if (e.key === 'ArrowRight') nextIdx = (idx + 1) % tabButtons.length
        else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + tabButtons.length) % tabButtons.length
        else if (e.key === 'Home') nextIdx = 0
        else if (e.key === 'End') nextIdx = tabButtons.length - 1
        if (nextIdx >= 0) {
          e.preventDefault()
          const target = tabButtons[nextIdx]!
          s.inspectorTab = target.dataset.tab as InspectorTab
          store.emit()
          document.getElementById(target.id)?.focus()
        }
      })
    })
  }

  tablist.querySelectorAll<HTMLButtonElement>('[role="tab"]').forEach((btn) => {
    const active = btn.dataset.tab === s.inspectorTab
    btn.setAttribute('aria-selected', String(active))
    btn.tabIndex = active ? 0 : -1
  })
  body.setAttribute('aria-labelledby', `tab-${s.inspectorTab}`)

  const tabChanged = mountedTab !== s.inspectorTab
  if (tabChanged) {
    body.innerHTML = ''
    mountedTab = s.inspectorTab
  }

  if (s.inspectorTab === 'inspect') renderInspectTab(body, store)
  else if (s.inspectorTab === 'hardware') renderHardwareTab(body, store)
  else if (s.inspectorTab === 'memory') renderMemoryTab(body, store)
  else if (s.inspectorTab === 'profiles') renderProfilesTab(body, store, callbacks.onOpenImport)
  else renderReferencesTab(body, store)
}
