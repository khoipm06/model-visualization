const wrap = (inner: string) =>
  `<svg class="icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${inner}</svg>`

export const ICONS = Object.freeze({
  prev: wrap('<path d="M10.5 3.5 6 8l4.5 4.5"/>'),
  next: wrap('<path d="M5.5 3.5 10 8l-4.5 4.5"/>'),
  play: wrap('<path d="M5 3.2 12.5 8 5 12.8V3.2Z"/>'),
  pause: wrap('<path d="M5.5 3.5v9M10.5 3.5v9"/>'),
  reset: wrap('<path d="M3.5 8a4.5 4.5 0 1 0 1.3-3.2L3 6.5"/><path d="M3 3.5v3h3"/>'),
  focus: wrap('<path d="M2.5 6V2.5H6M10 2.5h3.5V6M13.5 10v3.5H10M6 13.5H2.5V10"/>'),
  exitFocus: wrap('<path d="M6 2.5V6H2.5M13.5 6H10V2.5M10 13.5V10h3.5M2.5 10H6v3.5"/>'),
  guide: wrap('<path d="M3 3.5h10v9H3zM9.5 3.5v9"/>'),
  close: wrap('<path d="M4 4l8 8M12 4l-8 8"/>'),
})
