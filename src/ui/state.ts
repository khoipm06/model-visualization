import { buildSteps } from '../model/steps.ts'
import type { ArchMode, PassMode, StepId, StepSpec } from '../model/types.ts'

export interface AtlasState {
  mode: ArchMode
  pass: PassMode
  stepIndex: number
  focusMode: boolean
  mobileGuideOpen: boolean
  playing: boolean
  pulseProgress: number
}

type Listener = (reason: 'full' | 'step' | 'focus' | 'motion') => void

export class AtlasStore {
  public state: AtlasState = {
    mode: 'dense',
    pass: 'prefill',
    stepIndex: 0,
    focusMode: false,
    mobileGuideOpen: false,
    playing: false,
    pulseProgress: 0,
  }

  private listeners = new Set<Listener>()

  public subscribe(fn: Listener): () => void {
    this.listeners.add(fn)
    return () => this.listeners.delete(fn)
  }

  public getSteps(): readonly StepSpec[] {
    return buildSteps(this.state.mode, this.state.pass)
  }

  public getActiveStep(): StepSpec {
    const steps = this.getSteps()
    const idx = Math.max(0, Math.min(this.state.stepIndex, steps.length - 1))
    return steps[idx]!
  }

  public setMode(mode: ArchMode): void {
    if (this.state.mode === mode) return
    this.state.mode = mode
    this.emit('full')
  }

  public setPass(pass: PassMode): void {
    if (this.state.pass === pass) return
    this.state.pass = pass
    this.emit('full')
  }

  public selectStepIndex(index: number): void {
    const steps = this.getSteps()
    const clamped = Math.max(0, Math.min(index, steps.length - 1))
    this.state.stepIndex = clamped
    this.state.pulseProgress = 0
    this.emit('step')
  }

  public selectStepId(id: StepId): void {
    const idx = this.getSteps().findIndex((s) => s.id === id)
    if (idx >= 0) this.selectStepIndex(idx)
  }

  public stepBy(delta: 1 | -1): void {
    const count = this.getSteps().length
    const next = (this.state.stepIndex + delta + count) % count
    this.selectStepIndex(next)
  }

  public setFocusMode(enabled: boolean): void {
    if (this.state.focusMode === enabled) return
    this.state.focusMode = enabled
    if (enabled) this.state.mobileGuideOpen = false
    this.emit('focus')
  }

  public setMobileGuideOpen(open: boolean): void {
    if (this.state.mobileGuideOpen === open) return
    this.state.mobileGuideOpen = open
    this.emit('focus')
  }

  public setPlaying(playing: boolean): void {
    if (this.state.playing === playing) return
    this.state.playing = playing
    this.emit('motion')
  }

  public emit(reason: 'full' | 'step' | 'focus' | 'motion'): void {
    for (const fn of this.listeners) fn(reason)
  }
}
