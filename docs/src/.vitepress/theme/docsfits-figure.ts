// DocsFits' VitePress boundary: fenced JSON -> AlgebraOfVega's shared runtime.
// AlgebraOfVega's write_vitepress_head supplies the scripts and styles it needs.
// Call setupVegaFigures in enhanceApp.
//
// Read textContent: Shiki splits JSON across spans; Markdown and Vue leave
// fenced content untouched. If either runtime is unavailable, keep the fence
// readable. AoV owns theming, serialized redraws, errors and view disposal.
declare const vegaEmbed: any
declare const AoV: { embed(id: string, spec: any, options: any): Promise<any> }

let nextFigure = 0

// A figure is on the page in one of two forms. VitePress turns a Markdown fence
// into its own div. An `@example` result arrives as the HTML Julia's Markdown
// writes, a bare pre, because DocumenterVitepress prefers HTML to Markdown there.
const FIGURES = 'div[class*="language-vega-lite"], pre:has(> code.language-vega-lite)'

// The caption is the paragraph right after the fence if it is all italic, which
// is how vega_figure writes one.
function captionAfter(wrapper: HTMLElement): HTMLElement | undefined {
  const next = wrapper.nextElementSibling as HTMLElement | null
  const italic = next?.tagName === 'P' && next.childNodes.length === 1 &&
    (next.childNodes[0] as HTMLElement).tagName === 'EM'
  return italic ? next : undefined
}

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

  const host = document.createElement('figure')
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
  const caption = captionAfter(wrapper)
  if (caption) {
    // AoV makes this the chart's accessible name, unless the specification has a
    // `description`. Without either, a screen reader announces only "AoV plot".
    host.setAttribute('data-aov-description', (caption.textContent || '').trim())
    const figcaption = document.createElement('figcaption')
    figcaption.appendChild(caption.cloneNode(true))
    host.appendChild(figcaption)
    // Hidden, not removed: Vue counts the page's nodes, and with one missing it
    // leaves this page's text behind when the reader opens another page.
    caption.hidden = true
  }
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
    document.querySelectorAll<HTMLElement>(FIGURES).forEach(renderOne)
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
