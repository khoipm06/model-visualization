const query = new URLSearchParams(location.search)
const shared = new URLSearchParams(location.hash.slice(1))

if (query.get('view') === 'lab' || shared.has('mode')) {
  document.title = 'Model Lab — Inference workspace'
  const skip = document.querySelector<HTMLAnchorElement>('.skip-link')!
  skip.href = '#workspace-stage'
  skip.addEventListener('click', event => {
    event.preventDefault()
    document.getElementById('workspace-stage')?.focus()
  })
  await import('./lab/main.ts')
} else {
  await import('./guide.ts')
}

export {}
