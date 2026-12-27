import type { CameraSnapshot } from '../core/types.ts'
import { importConfigJson } from '../profiles/importer.ts'
import type { WorkspaceStore } from './state.ts'

export interface DialogController {
  readonly openExperimentDialog: () => void
  readonly openImportConfigDialog: () => void
  readonly openEditorDialog: () => void
  readonly openShortcutsDialog: () => void
}

export function createDialogs(
  host: HTMLElement,
  store: WorkspaceStore,
  cameraApi: {
    readonly getCamera: () => CameraSnapshot
    readonly applyCamera: (snap: CameraSnapshot) => void
  },
): DialogController {
  const wrapper = document.createElement('div')
  wrapper.innerHTML = `
    <dialog id="dlg-experiment" aria-labelledby="dlg-exp-title">
      <div class="dialog-header">
        <h1 id="dlg-exp-title">Save / Restore Experiment</h1>
        <form method="dialog"><button type="submit" aria-label="Close experiment dialog">✕</button></form>
      </div>
      <div class="dialog-body">
        <div class="muted" style="font-size:12px">
          Portable JSON records model & weight identity, tokens, seed, precision, hardware, residency, interventions, selection, cursor, and camera. Share links omit private prompts and traces by default.
        </div>
        <div class="form-row">
          <label for="exp-share-url">Share configuration</label>
          <input id="exp-share-url" type="text" readonly />
        </div>
        <div class="form-row">
          <label for="exp-json-text">Experiment JSON</label>
          <textarea id="exp-json-text" rows="10" class="mono"></textarea>
        </div>
        <div id="exp-error" class="error-banner" hidden></div>
      </div>
      <div class="dialog-footer">
        <button type="button" id="btn-exp-download">Download JSON</button>
        <button type="button" id="btn-exp-restore">Restore JSON</button>
        <form method="dialog"><button type="submit">Close</button></form>
      </div>
    </dialog>

    <dialog id="dlg-import" aria-labelledby="dlg-imp-title">
      <div class="dialog-header">
        <h1 id="dlg-imp-title">Import Local config.json</h1>
        <form method="dialog"><button type="submit" aria-label="Close config import dialog">✕</button></form>
      </div>
      <div class="dialog-body">
        <div class="muted" style="font-size:12px">
          Import Hugging Face Llama or Qwen <code>config.json</code> independently of weights. Imported profiles run as validated metadata-only analytical models.
        </div>
        <div class="form-row">
          <label for="imp-file">Choose local JSON file</label>
          <input id="imp-file" type="file" accept=".json,application/json" />
        </div>
        <div class="form-row">
          <label for="imp-text">Or paste config.json</label>
          <textarea id="imp-text" rows="9" class="mono" placeholder='{"model_type":"qwen3","num_hidden_layers":36,...}'></textarea>
        </div>
        <div id="imp-error" class="error-banner" hidden></div>
      </div>
      <div class="dialog-footer">
        <button type="button" id="btn-imp-apply">Validate & Import</button>
        <form method="dialog"><button type="submit">Cancel</button></form>
      </div>
    </dialog>

    <dialog id="dlg-editor" aria-labelledby="dlg-ed-title">
      <div class="dialog-header">
        <h1 id="dlg-ed-title">Constrained Architecture Editor</h1>
        <form method="dialog"><button type="submit" aria-label="Close editor dialog">✕</button></form>
      </div>
      <div class="dialog-body">
        <div class="badge badge-simulated" style="white-space:normal;border-radius:6px;padding:6px 8px">
          Changing layer count, KV heads, or seed switches explicitly to compatible regenerated synthetic structured weights.
        </div>
        <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:8px">
          <div class="form-row">
            <label for="ed-layers">Decoder layers (1–4)</label>
            <select id="ed-layers">
              <option value="1">1</option><option value="2">2</option><option value="3">3</option><option value="4">4</option>
            </select>
          </div>
          <div class="form-row">
            <label for="ed-kv">Shared KV heads (for 8 Q heads)</label>
            <select id="ed-kv">
              <option value="1">1 (MQA 8:1)</option><option value="2">2 (GQA 8:2)</option><option value="4">4 (GQA 8:4)</option><option value="8">8 (MHA 8:8)</option>
            </select>
          </div>
          <div class="form-row">
            <label for="ed-gen">Generated tokens (1–6)</label>
            <input id="ed-gen" type="number" min="1" max="6" />
          </div>
          <div class="form-row">
            <label for="ed-seed">Deterministic seed</label>
            <input id="ed-seed" type="number" step="1" />
          </div>
          <div class="form-row">
            <label for="ed-temp">Temperature (0 = greedy)</label>
            <input id="ed-temp" type="number" min="0" max="2" step="0.1" />
          </div>
          <div class="form-row">
            <label for="ed-topk">Top-K sampling</label>
            <input id="ed-topk" type="number" min="1" max="16" step="1" />
          </div>
        </div>
      </div>
      <div class="dialog-footer">
        <button type="button" id="btn-ed-apply">Apply & Switch Synthetic Weights</button>
        <form method="dialog"><button type="submit">Cancel</button></form>
      </div>
    </dialog>

    <dialog id="dlg-shortcuts" aria-labelledby="dlg-key-title">
      <div class="dialog-header">
        <h1 id="dlg-key-title">Keyboard Shortcuts</h1>
        <form method="dialog"><button type="submit" aria-label="Close shortcuts dialog">✕</button></form>
      </div>
      <div class="dialog-body">
        <table class="data-table">
          <thead><tr><th scope="col">Key</th><th scope="col">Action</th></tr></thead>
          <tbody>
            <tr><td class="mono">Space</td><td>Play / Pause inference</td></tr>
            <tr><td class="mono">[ / ]</td><td>Step backward / forward</td></tr>
            <tr><td class="mono">1 – 4</td><td>Depth: Conceptual / Mathematical / Numerical / Implementation</td></tr>
            <tr><td class="mono">F</td><td>Toggle Focus Mode (maximize 3D viewport)</td></tr>
            <tr><td class="mono">R</td><td>Reset camera to Overview preset</td></tr>
            <tr><td class="mono">B</td><td>Toggle breakpoint on selected operation</td></tr>
            <tr><td class="mono">?</td><td>Open keyboard shortcuts</td></tr>
          </tbody>
        </table>
      </div>
      <div class="dialog-footer">
        <form method="dialog"><button type="submit" autofocus>Close</button></form>
      </div>
    </dialog>
  `
  host.appendChild(wrapper)

  const dlgExp = wrapper.querySelector<HTMLDialogElement>('#dlg-experiment')!
  const dlgImp = wrapper.querySelector<HTMLDialogElement>('#dlg-import')!
  const dlgEd = wrapper.querySelector<HTMLDialogElement>('#dlg-editor')!
  const dlgKey = wrapper.querySelector<HTMLDialogElement>('#dlg-shortcuts')!

  for (const dlg of [dlgExp, dlgImp, dlgEd, dlgKey]) {
    dlg.addEventListener('close', () => { dlg.returnValue = '' })
  }

  // Experiment Save / Restore
  const expText = wrapper.querySelector<HTMLTextAreaElement>('#exp-json-text')!
  const expShare = wrapper.querySelector<HTMLInputElement>('#exp-share-url')!
  const expErr = wrapper.querySelector<HTMLElement>('#exp-error')!

  wrapper.querySelector('#btn-exp-download')?.addEventListener('click', () => {
    const blob = new Blob([expText.value], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'model-lab-experiment.json'
    a.click()
    URL.revokeObjectURL(url)
  })

  wrapper.querySelector('#btn-exp-restore')?.addEventListener('click', () => {
    try {
      const restored = store.restoreExperiment(expText.value)
      cameraApi.applyCamera(restored.camera)
      expErr.hidden = true
      dlgExp.close('restored')
    } catch (err) {
      expErr.textContent = err instanceof Error ? err.message : String(err)
      expErr.hidden = false
    }
  })

  // Config.json import
  const impFile = wrapper.querySelector<HTMLInputElement>('#imp-file')!
  const impText = wrapper.querySelector<HTMLTextAreaElement>('#imp-text')!
  const impErr = wrapper.querySelector<HTMLElement>('#imp-error')!
  let impFileName = 'Local config.json'

  impFile.addEventListener('change', async () => {
    const file = impFile.files?.[0]
    if (!file) return
    impFileName = file.name
    impText.value = await file.text()
  })

  wrapper.querySelector('#btn-imp-apply')?.addEventListener('click', () => {
    try {
      const profile = importConfigJson(impText.value, impFileName)
      store.state.profiles = [profile, ...store.state.profiles.filter((p) => p.id !== profile.id)]
      store.state.inspectorTab = 'profiles'
      store.state.statusNotice = `Imported validated metadata-only profile: ${profile.name}.`
      impErr.hidden = true
      store.selectProfile(profile.id)
      dlgImp.close('imported')
    } catch (err) {
      impErr.textContent = err instanceof Error ? err.message : String(err)
      impErr.hidden = false
    }
  })

  // Constrained Editor
  const edLayers = wrapper.querySelector<HTMLSelectElement>('#ed-layers')!
  const edKv = wrapper.querySelector<HTMLSelectElement>('#ed-kv')!
  const edGen = wrapper.querySelector<HTMLInputElement>('#ed-gen')!
  const edSeed = wrapper.querySelector<HTMLInputElement>('#ed-seed')!
  const edTemp = wrapper.querySelector<HTMLInputElement>('#ed-temp')!
  const edTopK = wrapper.querySelector<HTMLInputElement>('#ed-topk')!

  wrapper.querySelector('#btn-ed-apply')?.addEventListener('click', () => {
    const s = store.state
    const nextLayers = Number.parseInt(edLayers.value, 10)
    const nextKv = Number.parseInt(edKv.value, 10)
    const nextGen = Number.parseInt(edGen.value, 10)
    const nextSeed = Number.parseInt(edSeed.value, 10)
    const nextTemp = Number.parseFloat(edTemp.value)
    const nextTopK = Number.parseInt(edTopK.value, 10)
    const nextConfig = {
      ...s.config,
      layers: Number.isInteger(nextLayers) && nextLayers >= 1 && nextLayers <= 4 ? nextLayers : s.config.layers,
      kvHeads: [1, 2, 4, 8].includes(nextKv) ? nextKv : s.config.kvHeads,
    }
    const clearedNotes: string[] = []
    let muteHead = s.intervention.muteHead
    if (muteHead !== null && (muteHead < 0 || muteHead >= nextConfig.qHeads)) {
      muteHead = null
      clearedNotes.push('cleared out-of-range muted head')
    }
    let forceExpert = s.intervention.forceExpert
    if (forceExpert !== null && (forceExpert.layer >= nextConfig.layers || forceExpert.expert >= nextConfig.moeExperts)) {
      forceExpert = null
      clearedNotes.push(`cleared out-of-range forced expert (L${s.intervention.forceExpert!.layer})`)
    }
    s.config = nextConfig
    s.intervention = { muteHead, forceExpert }
    s.generate = Number.isInteger(nextGen) ? Math.max(1, Math.min(6, nextGen)) : s.generate
    s.seed = Number.isSafeInteger(nextSeed) ? nextSeed : s.seed
    s.temperature = Number.isFinite(nextTemp) ? Math.max(0, Math.min(2, nextTemp)) : s.temperature
    s.topK = Number.isInteger(nextTopK) ? Math.max(1, Math.min(nextConfig.vocabSize, nextTopK)) : s.topK
    const suffix = clearedNotes.length ? ` (${clearedNotes.join('; ')})` : ''
    s.statusNotice = `Switched to compatible synthetic weights (${s.config.layers}L, ${s.config.qHeads}Q/${s.config.kvHeads}KV, seed ${s.seed})${suffix}.`
    store.recomputeRuns()
    dlgEd.close('applied')
  })

  return {
    openExperimentDialog: () => {
      const cam = cameraApi.getCamera()
      expText.value = store.serialize(cam)
      expShare.value = window.location.origin + window.location.pathname + '?view=lab' + store.getShareHash(cam)
      expErr.hidden = true
      dlgExp.showModal()
    },
    openImportConfigDialog: () => {
      impErr.hidden = true
      dlgImp.showModal()
    },
    openEditorDialog: () => {
      const s = store.state
      edLayers.value = String(s.config.layers)
      edKv.value = String(s.config.kvHeads)
      edGen.value = String(s.generate)
      edSeed.value = String(s.seed)
      edTemp.value = String(s.temperature)
      edTopK.value = String(s.topK)
      dlgEd.showModal()
    },
    openShortcutsDialog: () => {
      dlgKey.showModal()
    },
  }
}
