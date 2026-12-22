// Run with Node >= 22.13: node --test docs/test/vega-figures.mjs
// Carrier checks use the installed DocsFits adapter; AoV owns the lifecycle.
// The generated two-page browser fixture verifies theme/navigation/error behavior
// against the actual installed runtime, including delayed and rejected embeds.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { stripTypeScriptTypes } from 'node:module'
import { createContext, runInContext } from 'node:vm'
import test from 'node:test'

const source = stripTypeScriptTypes(readFileSync(
  new URL('../src/.vitepress/theme/docsfits-figure.ts', import.meta.url), 'utf8',
)).replace('export function setupVegaFigures', 'function setupVegaFigures')

function fixture({ aov = true, vega = true, controls = false, json = '{"mark":"point"}' } = {}) {
  const nodes = [], frames = [], timers = [], embeds = [], routes = []
  const page = { children: nodes, insertBefore(note, wrapper) {
    note.classList.node = note
    wrapper.previousElementSibling = note
    nodes.splice(nodes.indexOf(wrapper), 0, note)
  } }
  function element(className = '') {
    return {
      className, textContent: '', isConnected: false, attributes: {}, children: [],
      classList: { contains(name) { return this.node.className.split(' ').includes(name) } },
      setAttribute(key, value) { this.attributes[key] = value },
      appendChild(child) { child.parentElement = this; this.children.push(child) },
      insertAdjacentElement(position, sibling) {
        assert.equal(position, 'afterend')
        sibling.parentElement = this.parentElement
        const siblings = this.parentElement.children
        siblings.splice(siblings.indexOf(this) + 1, 0, sibling)
      },
    }
  }
  function addFence(text = json) {
    const wrapper = element('language-vega-lite extra')
    wrapper.classList.node = wrapper
    wrapper.isConnected = true
    // innerHTML is deliberately not the JSON: Shiki supplies styled spans.
    wrapper.querySelector = () => ({ textContent: text, innerHTML: '<span>wrong</span>' })
    wrapper.parentElement = page
    wrapper.replaceWith = host => {
      wrapper.isConnected = false
      host.isConnected = true
      host.parentElement = page
      nodes.splice(nodes.indexOf(wrapper), 1, host)
    }
    nodes.push(wrapper)
    return wrapper
  }
  const wrapper = addFence()
  const receipt = element('receipt-table')
  if (controls) nodes.push(receipt)
  const descendants = node => [node, ...(node.children || []).flatMap(descendants)]
  const document = {
    createElement: () => element(),
    getElementById: id => nodes.flatMap(descendants).find(node => node.id === id),
    querySelectorAll: () => nodes.filter(node => node.isConnected && node.className.includes('language-vega-lite')),
  }
  const runtime = { embed(id, spec, options) {
    embeds.push({ id, spec, options })
    // AoV may insert interval/ribbon controls beside its plot, or beside the
    // plot's scrolling frame when its parent is one.
    if (controls) {
      const plot = document.getElementById(id)
      const framed = plot.parentElement?.className === 'aov-plot-area'
      ;(framed ? plot.parentElement : plot).insertAdjacentElement('afterend', element('aov-intervals'))
    }
    return Promise.resolve()
  } }
  const context = createContext({
    document, window: {},
    requestAnimationFrame: callback => frames.push(callback),
    setTimeout: callback => timers.push(callback),
  })
  if (aov) context.AoV = runtime
  if (vega) context.vegaEmbed = () => { throw Error('adapter must delegate to AoV') }
  runInContext(source, context)
  const router = { onAfterRouteChange(to) { routes.push(to) } }
  context.setupVegaFigures(router)
  const frame = () => { for (const callback of frames.splice(0)) callback() }
  frame()
  return { wrapper, receipt, nodes, embeds, timers, context, runtime, addFence, routes,
    navigate(to = '/next') { router.onAfterRouteChange(to); frame() },
  }
}
const plain = value => JSON.parse(JSON.stringify(value))

test('raw fenced JSON reaches AoV unchanged with SVG and neutral boxplot options', () => {
  const spec = { mark: 'point', data: { values: [{ x: 1.23456789012345, label: '<$schema_>' }] },
    config: { style: { 'aov-ink': { color: '#333', opacity: 0.5 } }, boxplot: { median: { color: 'red' } } } }
  const f = fixture({ json: JSON.stringify(spec) })
  assert.deepEqual(plain(f.embeds[0].spec), spec)
  assert.deepEqual(plain(f.embeds[0].options), { renderer: 'svg', actions: false,
    config: { boxplot: { median: { color: 'currentColor' }, rule: { color: 'currentColor' }, ticks: { fill: 'currentColor' } } } })
  assert.equal(f.wrapper.isConnected, false)
  assert.equal(f.nodes[0].className, 'vega-figure')
})

test("a plot sits in AoV's scrolling frame, so a wide figure cannot widen the page", () => {
  const f = fixture()
  const [frame, ...rest] = f.nodes[0].children
  assert.equal(frame.className, 'aov-plot-area')
  assert.equal(frame.children[0].id, f.embeds[0].id)
  assert.equal(rest.length, 0)
})

test('AoV sibling controls stay inside the figure without shifting page content', () => {
  const f = fixture({ controls: true })
  assert.equal(f.nodes.length, 2)
  assert.equal(f.nodes[1], f.receipt)
  assert.deepEqual(f.nodes[0].children.map(child => child.className), ['aov-plot-area', 'aov-intervals'])
})

test('later routes retain existing hooks and embed each new fence once with unique ids', () => {
  const f = fixture()
  const caption = { textContent: 'A caption outside the fence' }
  f.nodes.push(caption, { id: 'docsfits-figure-2' })
  f.addFence()
  f.navigate('/second')
  f.navigate('/second')
  assert.deepEqual(f.routes, ['/second', '/second'])
  assert.equal(f.embeds.length, 2)
  assert.equal(new Set([...f.embeds.map(e => e.id), 'docsfits-figure-2']).size, 3)
  assert.ok(f.nodes.includes(caption))
})

test('malformed JSON stays readable with one accessible error across route callbacks', () => {
  const f = fixture({ json: 'not JSON' })
  f.navigate()
  assert.equal(f.embeds.length, 0)
  assert.equal(f.wrapper.isConnected, true)
  assert.equal(f.nodes.length, 2)
  assert.equal(f.nodes[0].attributes.role, 'alert')
  assert.match(f.nodes[0].textContent, /specification did not parse/)
})

for (const missing of ['aov', 'vega']) {
  test(`missing ${missing} keeps the fence readable after the bounded wait`, () => {
    const f = fixture({ [missing]: false })
    let polls = 0
    while (f.timers.length) { f.timers.shift()(); assert.ok(++polls < 60) }
    assert.equal(f.embeds.length, 0)
    assert.equal(f.wrapper.isConnected, true)
  })
}

test('late AoV script renders on retry without replacing the spec early', () => {
  const f = fixture({ aov: false })
  assert.equal(f.wrapper.isConnected, true)
  f.context.AoV = f.runtime
  f.timers.shift()()
  assert.equal(f.embeds.length, 1)
})

test('setup is inert during server rendering', () => {
  const context = createContext({})
  runInContext(source, context)
  assert.doesNotThrow(() => context.setupVegaFigures({}))
})

test('existing theme entry point delegates to the installed adapter', () => {
  const bridge = readFileSync(new URL('../src/.vitepress/theme/vega-figure.ts', import.meta.url), 'utf8')
  assert.match(bridge, /export \{ setupVegaFigures \} from '\.\/docsfits-figure'/)
})
