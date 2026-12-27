import { escapeHtml } from '../core/escape.ts'
import { HARDWARE_PROFILES } from '../hardware/profiles.ts'
import { analyzeOpRoofline, simulateTiledKernel } from '../hardware/roofline.ts'
import { estimateProfileMemory } from '../profiles/estimator.ts'
import type { StorageDtype } from '../core/types.ts'
import type { WorkspaceStore } from './state.ts'

function fmtBytes(b: number): string {
  if (b >= 1e9) return `${(b / 1e9).toFixed(2)} GB`
  if (b >= 1e6) return `${(b / 1e6).toFixed(2)} MB`
  if (b >= 1e3) return `${(b / 1e3).toFixed(2)} KB`
  return `${b} B`
}

/**
 * Shared log10-log10 coordinate mapping so the roofline ridge polyline and
 * the active operation marker always align mathematically on the exact bound.
 */
export function buildRooflineSvgCoords(
  intensity: number,
  ridgePoint: number,
  peakGflops: number,
  bandwidthGBs: number,
): {
  readonly xMin: number
  readonly xMax: number
  readonly yMin: number
  readonly yMax: number
  readonly polyPoints: string
  readonly opX: number
  readonly opY: number
} {
  const xMin = 24
  const xMax = 248
  const yTop = 14
  const yBot = 94
  const minLogI = -2 // 0.01 FLOP/B
  const maxLogI = Math.max(3, Math.ceil(Math.log10(Math.max(ridgePoint, intensity, 10))) + 0.5)
  const minLogP = Math.log10(Math.max(1e-2, bandwidthGBs * 10 ** minLogI))
  const maxLogP = Math.log10(Math.max(10, peakGflops)) + 0.2

  const mapX = (val: number) => {
    const lv = Math.max(minLogI, Math.min(maxLogI, Math.log10(Math.max(10 ** minLogI, val))))
    return xMin + ((lv - minLogI) / (maxLogI - minLogI)) * (xMax - xMin)
  }
  const mapY = (gflops: number) => {
    const lv = Math.max(minLogP, Math.min(maxLogP, Math.log10(Math.max(10 ** minLogP, gflops))))
    return yBot - ((lv - minLogP) / (maxLogP - minLogP)) * (yBot - yTop)
  }

  const startY = mapY(bandwidthGBs * 10 ** minLogI)
  const ridgeX = mapX(ridgePoint)
  const peakY = mapY(peakGflops)
  const clampedI = Math.max(10 ** minLogI, intensity)
  const boundP = Math.min(peakGflops, bandwidthGBs * clampedI)
  return {
    xMin, xMax, yMin: yTop, yMax: yBot,
    polyPoints: `${xMin.toFixed(1)},${startY.toFixed(1)} ${ridgeX.toFixed(1)},${peakY.toFixed(1)} ${xMax.toFixed(1)},${peakY.toFixed(1)}`,
    opX: mapX(clampedI),
    opY: mapY(boundP),
  }
}

export function renderHardwareTab(panel: HTMLElement, store: WorkspaceStore): void {
  const s = store.state
  const hw = store.getHardware()
  const prof = store.getActiveProfile()
  if (store.isProfileScope() && prof) {
    panel.dataset.scope = 'profile'
    const est = estimateProfileMemory(prof, s.profileContextLen, s.profileBatchSize, s.profileWeightDtype, s.profileKvDtype)
    const totalReqBytes = est.weightStorageBytes + est.totalStateBytes + est.workspaceBytes
    const vramBytes = hw.vramGB * 1e9
    const fitsVram = totalReqBytes <= vramBytes
    const bytesPerStep = est.activeWeightReadBytesPerToken + est.selectedKvReadBytesPerStep
    const decodeMsPerTok = (bytesPerStep / (hw.memoryBandwidthGBs * 1e9)) * 1000
    const decodeTokPerSec = decodeMsPerTok > 0 ? 1000 / decodeMsPerTok : 0
    panel.innerHTML = `
      <div class="card">
        <h2><span>Hardware Profile (Profile Scope)</span><span class="badge badge-simulated">Simulated Policy</span></h2>
        <div class="form-row">
          <label for="hw-profile-select">Target device assumptions</label>
          <select id="hw-profile-select">
            ${HARDWARE_PROFILES.map((p) => `<option value="${p.id}" ${p.id === hw.id ? 'selected' : ''}>${escapeHtml(p.name)}</option>`).join('')}
          </select>
        </div>
        <div class="muted" style="font-size:11.5px">${escapeHtml(hw.assumptions)}</div>
      </div>
      <div class="card">
        <h2><span>${escapeHtml(prof.name)} · Bandwidth Bound</span><span class="badge badge-analytic">Derived Analytic</span></h2>
        <div class="muted" style="font-size:11.5px">Metadata-only full-scale estimate (${s.viewMode} view). Miniature CPU roofline and tiled GEMM are isolated to Micro view.</div>
        <div class="kv-grid">
          <div class="stat-cell"><span class="stat-label">Total Footprint</span><span class="stat-value">${fmtBytes(totalReqBytes)}</span></div>
          <div class="stat-cell"><span class="stat-label">Device Capacity</span><span class="stat-value">${hw.vramGB} GB (${fitsVram ? 'Fits ✓' : 'Exceeds VRAM'})</span></div>
          <div class="stat-cell"><span class="stat-label">Active Read / Step</span><span class="stat-value">${fmtBytes(bytesPerStep)}</span></div>
          <div class="stat-cell"><span class="stat-label">BW Ceiling (Decode)</span><span class="stat-value">${decodeTokPerSec.toFixed(1)} tok/s</span></div>
        </div>
        <button type="button" id="btn-hw-micro">Return to Micro Executable Model</button>
      </div>
    `
    panel.querySelector('#hw-profile-select')?.addEventListener('change', (e) => { s.hardwareId = (e.target as HTMLSelectElement).value; store.recomputeResidencyOnly() })
    panel.querySelector('#btn-hw-micro')?.addEventListener('click', () => { s.viewMode = 'micro'; store.emit() })
    return
  }
  panel.dataset.scope = 'micro'
  const ev = store.getActiveEvent()
  const roof = analyzeOpRoofline(ev, hw, s.hardwareDtype)
  const tiled = simulateTiledKernel(ev, hw, s.tileM, s.tileN, s.tileK, s.hardwareDtype)
  const coords = buildRooflineSvgCoords(roof.arithmeticIntensity, roof.ridgePoint, roof.peakComputeGflops, hw.memoryBandwidthGBs)

  const stageTable = tiled.stages.length > 1
    ? `<table class="data-table">
        <caption>Grouped SwiGLU GEMM stages (total ${tiled.totalFlops.toLocaleString()} GEMM FLOPs)</caption>
        <thead><tr><th scope="col">Stage</th><th scope="col">M×N×K</th><th scope="col">CTAs</th><th scope="col">FLOPs</th></tr></thead>
        <tbody>
          ${tiled.stages.map((st) => `<tr><td class="mono">${st.stage}</td><td class="mono">${st.m}×${st.n}×${st.k}</td><td class="mono">${st.totalBlocks}</td><td class="mono">${st.flops.toLocaleString()}</td></tr>`).join('')}
        </tbody>
      </table>`
    : ''

  const tiledBody = tiled.applicable
    ? `
      <div class="muted" style="font-size:11px">Parent op preserved: <strong>${escapeHtml(tiled.parentOpName)}</strong> · ${escapeHtml(tiled.scopeNote)}</div>
      <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:6px">
        <div class="form-row"><label for="tile-m">Tile M</label><input id="tile-m" type="number" min="1" max="64" value="${s.tileM}" /></div>
        <div class="form-row"><label for="tile-n">Tile N</label><input id="tile-n" type="number" min="1" max="64" value="${s.tileN}" /></div>
        <div class="form-row"><label for="tile-k">Tile K</label><input id="tile-k" type="number" min="1" max="64" value="${s.tileK}" /></div>
      </div>
      <div class="kv-grid">
        <div class="stat-cell"><span class="stat-label">Total CTAs / Stages</span><span class="stat-value">${tiled.totalBlocks} (${tiled.stages.length})</span></div>
        <div class="stat-cell"><span class="stat-label">Warps / Threads</span><span class="stat-value">${tiled.warpsPerBlock}W / ${tiled.threadsPerBlock}T</span></div>
        <div class="stat-cell"><span class="stat-label">Shared Mem / CTA</span><span class="stat-value">${fmtBytes(tiled.sharedMemBytesPerBlock)}</span></div>
        <div class="stat-cell"><span class="stat-label">GEMM FLOPs · Syncs</span><span class="stat-value">${tiled.totalFlops.toLocaleString()} · ${tiled.totalSyncBarriers}</span></div>
      </div>
      ${stageTable}
      <table class="data-table">
        <caption>${tiled.stages.length > 1 ? 'gate_proj / up_proj K-loop steps' : 'K-loop steps'}</caption>
        <thead><tr><th scope="col">K-Step</th><th scope="col">K Slice</th><th scope="col">SMEM Load</th><th scope="col">FMA/T</th></tr></thead>
        <tbody>
          ${tiled.kSteps.slice(0, 8).map((st) => `<tr><td class="mono">${st.kStep}</td><td class="mono">[${st.kStart}..${st.kEnd})</td><td class="mono">${st.loadTileABytes + st.loadTileBBytes} B</td><td class="mono">${st.fmaPerThread}</td></tr>`).join('')}
        </tbody>
      </table>
    `
    : `<div class="muted" style="font-size:12px">${escapeHtml(tiled.inapplicableReason ?? 'Not applicable to this operation.')}</div>`

  panel.innerHTML = `
    <div class="card">
      <h2>
        <span>Hardware Profile</span>
        <span class="badge badge-simulated">Simulated Policy</span>
      </h2>
      <div class="form-row">
        <label for="hw-profile-select">Target device assumptions</label>
        <select id="hw-profile-select">
          ${HARDWARE_PROFILES.map((p) => `<option value="${p.id}" ${p.id === hw.id ? 'selected' : ''}>${escapeHtml(p.name)}</option>`).join('')}
        </select>
      </div>
      <div class="form-row">
        <label for="hw-dtype-select">Modeled throughput & traffic dtype</label>
        <select id="hw-dtype-select">
          ${(['fp32', 'bf16', 'fp16', 'int8', 'int4'] as StorageDtype[]).map((d) => `<option value="${d}" ${d === s.hardwareDtype ? 'selected' : ''}>${d.toUpperCase()} (${hw.peakTflops[d]} TFLOP/s)</option>`).join('')}
        </select>
      </div>
      <div class="muted" style="font-size:11.5px">${escapeHtml(hw.assumptions)}</div>
    </div>

    <div class="card">
      <h2>
        <span>Roofline (Log-Log) · ${escapeHtml(ev.name)}</span>
        <span class="badge badge-analytic">Derived Analytic</span>
      </h2>
      <svg viewBox="0 0 260 112" role="img" aria-label="Log-log roofline bound diagram for ${escapeHtml(ev.name)}" style="width:100%;height:112px;background:var(--math-bg);border:1px solid var(--border);border-radius:4px">
        <line x1="24" y1="94" x2="248" y2="94" stroke="var(--border-strong)" stroke-width="1"/>
        <line x1="24" y1="12" x2="24" y2="94" stroke="var(--border-strong)" stroke-width="1"/>
        <polyline points="${coords.polyPoints}" fill="none" stroke="var(--sem-attention)" stroke-width="2.5"/>
        <circle cx="${coords.opX.toFixed(1)}" cy="${coords.opY.toFixed(1)}" r="5" fill="var(--sem-output)" stroke="#ffffff" stroke-width="1.2"/>
        <text x="28" y="20" font-size="9" fill="var(--ink)">Peak ${(roof.peakComputeGflops / 1000).toFixed(1)} TF/s (${s.hardwareDtype.toUpperCase()})</text>
        <text x="28" y="106" font-size="8.5" fill="var(--ink-muted)">I = ${roof.arithmeticIntensity.toFixed(2)} FLOP/B · Ridge ${roof.ridgePoint.toFixed(1)} · ${roof.regime}</text>
      </svg>
      <div class="kv-grid">
        <div class="stat-cell"><span class="stat-label">FLOPs (FMA = 2)</span><span class="stat-value">${roof.flops.toLocaleString()}</span></div>
        <div class="stat-cell"><span class="stat-label">Boundary</span><span class="stat-value">${roof.boundaryName}</span></div>
        <div class="stat-cell"><span class="stat-label">CPU Logical / Phys</span><span class="stat-value">${fmtBytes(roof.logicalBytes)} / ${fmtBytes(roof.physicalBytes)}</span></div>
        <div class="stat-cell"><span class="stat-label">Modeled (${s.hardwareDtype.toUpperCase()})</span><span class="stat-value">${fmtBytes(roof.modeledTrafficBytes)}</span></div>
        <div class="stat-cell"><span class="stat-label">Live / Peak Alloc</span><span class="stat-value">${fmtBytes(ev.cost.liveBytes)} / ${fmtBytes(ev.cost.peakBytes)}</span></div>
        <div class="stat-cell"><span class="stat-label">Roofline Bound</span><span class="stat-value">${roof.rooflineBoundGflops.toFixed(1)} GF/s</span></div>
      </div>
    </div>

    <div class="card">
      <h2>
        <span>Tiled Kernel Drill-Down</span>
        <span class="badge badge-simulated">${tiled.applicable ? 'Simulated' : 'N/A'}</span>
      </h2>
      ${tiledBody}
    </div>
  `

  panel.querySelector('#hw-profile-select')?.addEventListener('change', (e) => {
    s.hardwareId = (e.target as HTMLSelectElement).value
    store.recomputeResidencyOnly()
  })
  panel.querySelector('#hw-dtype-select')?.addEventListener('change', (e) => {
    s.hardwareDtype = (e.target as HTMLSelectElement).value as StorageDtype
    store.emit()
  })
  panel.querySelector('#tile-m')?.addEventListener('change', (e) => { s.tileM = Math.max(1, Number((e.target as HTMLInputElement).value) || 16); store.emit() })
  panel.querySelector('#tile-n')?.addEventListener('change', (e) => { s.tileN = Math.max(1, Number((e.target as HTMLInputElement).value) || 16); store.emit() })
  panel.querySelector('#tile-k')?.addEventListener('change', (e) => { s.tileK = Math.max(1, Number((e.target as HTMLInputElement).value) || 8); store.emit() })
}

function buildMemoryMetricsHtml(store: WorkspaceStore): string {
  const s = store.state
  const ev = store.getActiveEvent()
  const res = s.residency
  const moeRun = s.mode === 'compare' ? s.compareRun : s.mode === 'moe' ? s.primaryRun : null
  const transientKvBytes = !s.useCache
    ? s.primaryRun.events
        .filter((e) => e.pass === ev.pass && (e.op === 'cache_k' || e.op === 'cache_v'))
        .reduce((sum, e) => sum + (typeof e.meta?.transientKvBytes === 'number' ? e.meta.transientKvBytes : 0), 0)
    : 0
  const kvPerTok = s.config.layers * 2 * s.config.kvHeads * s.config.headDim * 4
  const parityDisplay = s.cachedVsFullMaxDiff !== null
    ? `<strong class="mono">${s.cachedVsFullMaxDiff.toExponential(2)}</strong> ${s.cachedVsFullMaxDiff <= 1e-5 ? '<span class="badge badge-computed">Parity Verified ✓</span>' : ''}`
    : '<strong>Unavailable</strong>'

  return `
    <div class="card">
      <h2>
        <span>${s.useCache ? 'Persistent KV Cache (At Selected Op)' : 'Transient K/V (KV Cache Disabled)'}</span>
        <span class="badge badge-computed">Computed CPU</span>
      </h2>
      <div class="kv-grid">
        <div class="stat-cell"><span class="stat-label">KV Rate / Token</span><span class="stat-value">${kvPerTok} B</span></div>
        <div class="stat-cell"><span class="stat-label">Persistent Payload</span><span class="stat-value">${ev.kvPayloadBytes.toLocaleString()} B</span></div>
        <div class="stat-cell"><span class="stat-label">Allocator Overhead</span><span class="stat-value">+${Math.max(0, ev.kvAllocatedBytes - ev.kvPayloadBytes).toLocaleString()} B</span></div>
        <div class="stat-cell"><span class="stat-label">Physical Allocated</span><span class="stat-value">${ev.kvAllocatedBytes.toLocaleString()} B</span></div>
      </div>
      ${!s.useCache ? `<div class="badge badge-simulated" style="white-space:normal">KV cache disabled: 0 B persisted across passes. Pass ${ev.pass} recomputed ${transientKvBytes.toLocaleString()} B of transient K/V.</div>` : ''}
      <div style="font-size:11.5px" class="muted">
        Cached vs Full-Prefix max logit diff (same intervention & prefix): ${parityDisplay}
      </div>
    </div>

    <div class="card">
      <h2>
        <span>Parameter Accounting</span>
        <span class="badge badge-analytic">Exact Count</span>
      </h2>
      <div class="kv-grid">
        <div class="stat-cell"><span class="stat-label">Total (${s.primaryRun.mode.toUpperCase()})</span><span class="stat-value">${s.primaryRun.params.total.toLocaleString()}</span></div>
        <div class="stat-cell"><span class="stat-label">Active / Token</span><span class="stat-value">${s.primaryRun.params.activePerToken.toLocaleString()}</span></div>
        ${
          s.compareRun
            ? `<div class="stat-cell"><span class="stat-label">MoE Total</span><span class="stat-value">${s.compareRun.params.total.toLocaleString()}</span></div>
               <div class="stat-cell"><span class="stat-label">MoE Active / Tok</span><span class="stat-value">${s.compareRun.params.activePerToken.toLocaleString()}</span></div>`
            : ''
        }
      </div>
    </div>

    <div id="residency-details">
      ${
        res
          ? `
            <div class="muted" style="font-size:11.5px;margin-bottom:6px">Policy: <strong>${res.policyLabel}</strong> · Shared expert pinned separately (${fmtBytes(res.pinnedSharedBytes)}). Changing residency never changes logits.</div>
            <div class="kv-grid">
              <div class="stat-cell"><span class="stat-label">Hits / Lookups</span><span class="stat-value">${res.hitRateDisplay}</span></div>
              <div class="stat-cell"><span class="stat-label">Cold / Reloads / Evict</span><span class="stat-value">${res.coldLoads} / ${res.reloads} / ${res.evictions}</span></div>
              <div class="stat-cell"><span class="stat-label">PCIe Transfer Bytes</span><span class="stat-value">${fmtBytes(res.transferBytes)}</span></div>
              <div class="stat-cell"><span class="stat-label">Staging Capacity</span><span class="stat-value">${fmtBytes(res.stagingCapacityBytes)}</span></div>
            </div>
            <div class="stat-cell" style="margin-top:6px">
              <span class="stat-label">Relative time / token (Simulated)</span>
              <span class="stat-value">${res.relativeTimeLabel}</span>
            </div>
          `
          : `<div class="muted" style="font-size:11.5px">Switch mode to <strong>MoE</strong> or <strong>Compare</strong> to simulate routed expert VRAM residency and PCIe transfers.</div>`
      }
      ${
        moeRun
          ? (() => {
              const summaries = moeRun.moeSummaries.filter((m) => m.pass === ev.pass)
              return `<table class="data-table" style="margin-top:6px">
                <caption>Pass ${ev.pass} token → expert assignments</caption>
                <thead><tr><th scope="col">Layer</th><th scope="col">Unique Active</th><th scope="col">Idle</th></tr></thead>
                <tbody>
                  ${summaries.map((m) => `<tr><td class="mono">L${m.layer}</td><td class="mono">[${m.uniqueExperts.join(', ')}]</td><td class="mono">${m.idleExperts.length}/${s.config.moeExperts}</td></tr>`).join('')}
                </tbody>
              </table>`
            })()
          : ''
      }
    </div>
  `
}

export function renderMemoryTab(panel: HTMLElement, store: WorkspaceStore): void {
  const s = store.state
  const prof = store.getActiveProfile()
  if (store.isProfileScope() && prof) {
    panel.dataset.scope = 'profile'
    const hw = store.getHardware()
    const est = estimateProfileMemory(prof, s.profileContextLen, s.profileBatchSize, s.profileWeightDtype, s.profileKvDtype)
    const totalFootprint = est.weightStorageBytes + est.totalStateBytes + est.workspaceBytes
    panel.innerHTML = `
      <div class="card">
        <h2><span>${escapeHtml(prof.name)} · Memory (${s.viewMode.toUpperCase()})</span><span class="badge badge-analytic">Derived Analytic</span></h2>
        <div class="muted" style="font-size:11.5px">Profile-scoped memory accounting (Ctx ${est.contextLength.toLocaleString()} · Batch ${est.batchSize}). Miniature CPU KV and 0–16 slot controls are hidden in Logical/Physical profile views.</div>
        <div class="kv-grid">
          <div class="stat-cell"><span class="stat-label">Weights (${s.profileWeightDtype.toUpperCase()})</span><span class="stat-value">${fmtBytes(est.weightStorageBytes)}</span></div>
          <div class="stat-cell"><span class="stat-label">Retained KV (${est.attentionLayers}L)</span><span class="stat-value">${fmtBytes(est.retainedKvBytes)}</span></div>
          <div class="stat-cell"><span class="stat-label">Selected KV Read</span><span class="stat-value">${fmtBytes(est.selectedKvReadBytesPerStep)}</span></div>
          <div class="stat-cell"><span class="stat-label">DeltaNet Matrix (FP32)</span><span class="stat-value">${fmtBytes(est.recurrentMatrixStateBytes)}</span></div>
          <div class="stat-cell"><span class="stat-label">DeltaNet Conv (BF16)</span><span class="stat-value">${fmtBytes(est.convStateBytes)}</span></div>
          <div class="stat-cell"><span class="stat-label">Sparse Indexer</span><span class="stat-value">${fmtBytes(est.sparseIndexStateBytes)}</span></div>
          <div class="stat-cell"><span class="stat-label">Workspace</span><span class="stat-value">${fmtBytes(est.workspaceBytes)}</span></div>
          <div class="stat-cell"><span class="stat-label">Total vs ${escapeHtml(hw.name.split(' ')[1] ?? hw.id)}</span><span class="stat-value">${fmtBytes(totalFootprint)} / ${hw.vramGB} GB</span></div>
        </div>
        ${est.sparseEvictionNote ? `<div class="badge badge-simulated" style="white-space:normal">${escapeHtml(est.sparseEvictionNote)}</div>` : ''}
        <button type="button" id="btn-mem-micro">Return to Micro Executable Model</button>
      </div>
    `
    panel.querySelector('#btn-mem-micro')?.addEventListener('click', () => { s.viewMode = 'micro'; store.emit() })
    return
  }

  if (panel.dataset.scope !== 'micro') {
    panel.innerHTML = ''
    panel.dataset.scope = 'micro'
  }
  // Mount slider shell ONCE so continuous pointer drags never detach the range input!
  let slider = panel.querySelector<HTMLInputElement>('#expert-slots-range')
  let labelVal = panel.querySelector<HTMLElement>('#expert-slots-val')
  let metricsBox = panel.querySelector<HTMLElement>('#memory-metrics-box')

  if (!slider || !labelVal || !metricsBox) {
    panel.innerHTML = `
      <div class="card">
        <h2>
          <span>MoE Expert Residency (VRAM / PCIe)</span>
          <span class="badge badge-simulated">Simulated Policy</span>
        </h2>
        <div class="form-row">
          <label for="expert-slots-range">Routed LRU cache slots / layer: <strong id="expert-slots-val">${s.expertCacheSlots}</strong> / 16</label>
          <input id="expert-slots-range" type="range" min="0" max="16" value="${s.expertCacheSlots}" />
        </div>
      </div>
      <div id="memory-metrics-box" style="display:flex;flex-direction:column;gap:10px"></div>
    `
    slider = panel.querySelector<HTMLInputElement>('#expert-slots-range')!
    labelVal = panel.querySelector<HTMLElement>('#expert-slots-val')!
    metricsBox = panel.querySelector<HTMLElement>('#memory-metrics-box')!
    slider.addEventListener('input', () => {
      s.expertCacheSlots = Number(slider!.value)
      labelVal!.textContent = String(s.expertCacheSlots)
      store.recomputeResidencyOnly()
    })
  } else {
    if (document.activeElement !== slider) slider.value = String(s.expertCacheSlots)
    labelVal.textContent = String(s.expertCacheSlots)
  }

  metricsBox.innerHTML = buildMemoryMetricsHtml(store)
}
