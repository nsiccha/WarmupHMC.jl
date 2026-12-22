// DocsFits' VitePress boundary: fenced JSON -> AlgebraOfVega's shared runtime.
// Install AoV >= 0.2.104, its aov-runtime.js + aov.css, and the Vega trio from
// vega_cdn_urls()/vega_sri_hashes(). Call setupVegaFigures in enhanceApp.
//
// Read textContent: Shiki splits JSON across spans; Markdown and Vue leave
// fenced content untouched. If either runtime is unavailable, keep the fence
// readable. AoV owns theming, serialized redraws, errors and view disposal.
declare const vegaEmbed: any
declare const AoV: { embed(id: string, spec: any, options: any): Promise<any> }

let nextFigure = 0

function renderOne(wrapper: HTMLElement) {
  const code = wrapper.querySelector('code')
  if (!code) return

  let spec: any
  try {
    spec = JSON.parse(code.textContent || '')
  } catch {
    if (!wrapper.previousElementSibling?.classList.contains('vega-figure-error')) {
      const note = document.createElement('p')
      note.className = 'vega-figure-error'
      note.setAttribute('role', 'alert')
      note.textContent = 'Figure unavailable: the embedded Vega-Lite specification did not parse.'
      wrapper.parentElement?.insertBefore(note, wrapper)
    }
    return
  }

  const host = document.createElement('div')
  host.className = 'vega-figure'
  // A plot wider than the page column scrolls in AoV's frame. AoV adds controls
  // beside that frame. Keep those siblings inside one host so Vue hydration
  // retains the surrounding Markdown nodes.
  const frame = document.createElement('div')
  frame.className = 'aov-plot-area'
  const plot = document.createElement('div')
  do { plot.id = `docsfits-figure-${++nextFigure}` } while (document.getElementById(plot.id))
  frame.appendChild(plot)
  host.appendChild(frame)
  wrapper.replaceWith(host)
  void AoV.embed(plot.id, spec, {
    actions: false,
    renderer: 'svg',
    // Neutral boxplot strokes follow the host; authored spec colors still win.
    config: { boxplot: {
      median: { color: 'currentColor' },
      rule: { color: 'currentColor' },
      ticks: { fill: 'currentColor' },
    } },
  })
}

function waitForRuntime(attempt = 0) {
  if (typeof AoV !== 'undefined' && typeof vegaEmbed !== 'undefined') {
    document.querySelectorAll<HTMLElement>('div[class*="language-vega-lite"]').forEach(renderOne)
    return
  }
  if (attempt > 50) return // About five seconds; keep the specs if loading fails.
  setTimeout(() => waitForRuntime(attempt + 1), 100)
}

export function setupVegaFigures(router: any) {
  if (typeof window === 'undefined') return
  const schedule = () => requestAnimationFrame(() => waitForRuntime())
  schedule()
  const onAfterRouteChange = router.onAfterRouteChange
  router.onAfterRouteChange = (to: string) => {
    onAfterRouteChange?.(to)
    schedule()
  }
}
