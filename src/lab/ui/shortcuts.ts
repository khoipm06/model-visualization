import type { InferenceSceneRenderer } from '../scene/renderer.ts'
import type { DialogController } from './dialogs.ts'
import type { WorkspaceStore } from './state.ts'

export function bindSplitters(
  leftEl: HTMLElement,
  rightEl: HTMLElement,
  renderer: InferenceSceneRenderer,
): void {
  const bind = (el: HTMLElement, side: 'left' | 'right') => {
    el.addEventListener('pointerdown', (startEv) => {
      startEv.preventDefault()
      const onMove = (ev: PointerEvent) => {
        if (side === 'left') {
          document.documentElement.style.setProperty('--left-w', `${Math.max(190, Math.min(420, ev.clientX))}px`)
        } else {
          document.documentElement.style.setProperty('--right-w', `${Math.max(260, Math.min(540, window.innerWidth - ev.clientX))}px`)
        }
        renderer.handleResize()
      }
      const onUp = () => {
        window.removeEventListener('pointermove', onMove)
        window.removeEventListener('pointerup', onUp)
      }
      window.addEventListener('pointermove', onMove)
      window.addEventListener('pointerup', onUp)
    })
  }
  bind(leftEl, 'left')
  bind(rightEl, 'right')
}

export function bindGlobalShortcuts(
  store: WorkspaceStore,
  renderer: InferenceSceneRenderer,
  dialogs: DialogController,
): void {
  window.addEventListener('keydown', (e) => {
    if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey || document.querySelector('dialog[open]')) return
    const tag = (e.target as HTMLElement | null)?.tagName
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return
    if (e.key === ' ' && (tag === 'BUTTON' || tag === 'A')) return
    if (store.isProfileScope() && [' ', '[', ']', 'b', 'B'].includes(e.key)) return
    if (e.key === ' ') { e.preventDefault(); store.state.playing = !store.state.playing; store.emit() }
    else if (e.key === '[') { store.state.playing = false; store.stepCursor(-1) }
    else if (e.key === ']') { store.state.playing = false; store.stepCursor(1) }
    else if (e.key === '1') { store.state.depth = 'conceptual'; store.emit() }
    else if (e.key === '2') { store.state.depth = 'mathematical'; store.emit() }
    else if (e.key === '3') { store.state.depth = 'numerical'; store.emit() }
    else if (e.key === '4') { store.state.depth = 'implementation'; store.emit() }
    else if (e.key === 'Escape' && store.state.mobileDrawer !== 'none') {
      store.state.mobileDrawer = 'none'
      store.emit()
    }
    else if (e.key === 'Escape' && store.state.focusMode) {
      store.state.focusMode = false
      store.emit()
    }
    else if (e.key === 'f' || e.key === 'F') { store.state.focusMode = !store.state.focusMode; store.emit() }
    else if (e.key === 'r' || e.key === 'R') {
      renderer.applyPreset('overview')
      const sel = document.getElementById('cam-preset-sel') as HTMLSelectElement | null
      if (sel) sel.value = 'overview'
    }
    else if (e.key === 'b' || e.key === 'B') {
      const id = store.getActiveEvent().id
      if (store.state.breakpoints.has(id)) store.state.breakpoints.delete(id)
      else store.state.breakpoints.add(id)
      store.emit()
    }
    else if (e.key === '?') { dialogs.openShortcutsDialog() }
  })
}
