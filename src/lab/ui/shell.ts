export function mountAppShell(app: HTMLElement, iconUrl: string): void {
  app.innerHTML = `
  <header class="topbar">
    <div class="topbar-group">
      <h1 class="brand-heading">
        <img src="${iconUrl}" alt="" width="20" height="20" />
        Model Lab
      </h1>
      <a id="back-guide" href="./">Open Guide</a>
      <button type="button" id="lab-options" aria-expanded="false" aria-controls="lab-settings camera-settings">Settings</button>
      <div class="mobile-drawer-bar">
        <button type="button" id="btn-mob-tree" aria-controls="left-panel" aria-expanded="false" aria-label="Toggle graph tree drawer">Tree</button>
        <button type="button" id="btn-mob-insp" aria-controls="right-panel" aria-expanded="false" aria-label="Toggle inspector drawer">Inspector</button>
      </div>
      <div class="seg-group" role="group" aria-label="Architecture execution mode">
        <button type="button" data-mode="dense">Dense</button>
        <button type="button" data-mode="moe">MoE</button>
        <button type="button" data-mode="compare">Compare</button>
      </div>
      <div class="seg-group" role="group" aria-label="Abstraction view">
        <button type="button" data-view="micro">Micro</button>
        <button type="button" data-view="logical">Logical</button>
        <button type="button" data-view="physical">Physical</button>
      </div>
    </div>

    <div class="topbar-group" id="lab-settings">
      <label for="depth-select" class="sr-only">Mathematical depth</label>
      <select id="depth-select" aria-label="Mathematical depth">
        <option value="conceptual">Depth: Concept</option><option value="mathematical">Depth: Math</option>
        <option value="numerical">Depth: Numeric</option><option value="implementation">Depth: Impl</option>
      </select>
      <label for="layout-preset-select" class="sr-only">Workspace layout preset</label>
      <select id="layout-preset-select" aria-label="Workspace layout preset">
        <option value="architecture">Layout: Architecture</option><option value="mathematics">Layout: Math</option>
        <option value="execution">Layout: Execution</option><option value="hardware">Layout: Hardware</option>
        <option value="memory">Layout: Memory</option><option value="profiler">Layout: Profiler</option>
        <option value="comparison">Layout: Comparison</option><option value="serving">Layout: Serving</option>
      </select>
      <button type="button" id="btn-theme" aria-label="Toggle dark or light graphite theme">Light</button>
      <button type="button" id="btn-focus-mode" aria-label="Toggle focus mode">Focus</button>
      <button type="button" id="btn-exp-dlg" aria-label="Save or restore experiment">Save/Load</button>
      <button type="button" id="btn-imp-dlg" aria-label="Import local config.json">Import</button>
      <button type="button" id="btn-key-dlg" aria-label="Keyboard shortcuts">?</button>
    </div>
  </header>

  <div class="drawer-backdrop" id="drawer-backdrop" hidden></div>
  <div class="workspace-body" id="workspace-body">
    <aside class="side-panel left-panel" id="left-panel" aria-label="Model hierarchy and investigations"></aside>
    <div class="splitter" id="split-left" role="separator" aria-orientation="vertical" aria-label="Resize left panel"></div>

    <main class="stage-panel" id="workspace-stage" tabindex="-1">
      <div class="stage-hud-top">
        <nav class="breadcrumbs" id="breadcrumbs" aria-label="Selection breadcrumbs"></nav>
        <div class="topbar-group" id="camera-settings">
          <button type="button" id="btn-nav-back" aria-label="Previous selection in history">←</button>
          <button type="button" id="btn-nav-fwd" aria-label="Next selection in history">→</button>
          <label for="cam-preset-sel" class="sr-only">Camera preset</label>
          <select id="cam-preset-sel" aria-label="Camera preset">
            <option value="overview">Overview</option>
            <option value="block0">Block 0</option>
            <option value="attention">Attention GQA</option>
            <option value="ffn">FFN / MoE</option>
            <option value="output">Output Head</option>
            <option value="side">Side Profile</option>
          </select>
          <button type="button" id="btn-proj" aria-label="Toggle orthographic or perspective camera">Ortho</button>
          <button type="button" id="btn-follow" aria-label="Toggle camera follow mode">Follow</button>
          <button type="button" id="btn-rep-blocks" aria-label="Expand or collapse repeated blocks">×4</button>
          <button type="button" id="btn-bookmark" aria-label="Save camera and selection bookmark">Pin</button>
          <button type="button" id="btn-legend" aria-label="Toggle semantic legend">Legend</button>
          <span class="badge badge-analytic" id="gpu-badge"></span>
        </div>
      </div>
      <div class="scene-host" id="scene-host">
        <div class="op-lens" id="op-lens" aria-label="Active operation live detail"></div>
      </div>
      <div id="run-status" role="status" hidden></div>
      <div class="stage-legend" id="stage-legend"></div>
      <div class="step-caption" aria-live="polite" id="step-caption"></div>
    </main>

    <div class="splitter" id="split-right" role="separator" aria-orientation="vertical" aria-label="Resize right panel"></div>
    <aside class="side-panel right-panel" id="right-panel" aria-label="Operator, hardware, memory, and profile inspector"></aside>
  </div>

  <footer class="profiler-dock" id="profiler-dock" aria-label="Playback transport and timeline profiler"></footer>
`
}
