// Run with the docs Node version: node --test docs/test/vega-figures.mjs
// Lifecycle cases adapted from DocsFits.jl test/figures.mjs at d2ca5504.
// Execute the shipped renderer with controlled DOM and Vega boundaries. Pending
// embeds let these tests reproduce navigation/theme races without a docs build.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { stripTypeScriptTypes } from 'node:module'
import { createContext, runInContext } from 'node:vm'
import test from 'node:test'

const source = stripTypeScriptTypes(readFileSync(
  new URL('../src/.vitepress/theme/vega-figure.ts', import.meta.url), 'utf8',
)).replace('export function setupVegaFigures', 'function setupVegaFigures')

function fixture({ runtime = true, json = '{"mark":"point"}' } = {}) {
  const nodes = [], frames = [], timers = [], embeds = [], observers = []
  let dark = false, previousRoutes = 0
  function element(className = '') {
    return {
      className, textContent: '', isConnected: false,
      classList: { contains(name) { return className.split(' ').includes(name) } },
    }
  }
  const wrapper = element('language-vega-lite')
  wrapper.isConnected = true
  wrapper.querySelector = () => ({ textContent: json })
  wrapper.parentElement = { insertBefore(note) {
    wrapper.previousElementSibling = note
    nodes.unshift(note)
  } }
  wrapper.replaceWith = host => {
    wrapper.isConnected = false
    host.isConnected = true
    nodes.splice(nodes.indexOf(wrapper), 1, host)
  }
  nodes.push(wrapper)
  const document = {
    documentElement: { classList: { contains: () => dark } },
    createElement: () => element(),
    querySelectorAll: selector => nodes.filter(node => node.isConnected &&
      (selector === '.vega-figure' ? node.className === 'vega-figure' : node === wrapper)),
  }
  const context = createContext({
    document, window: {}, structuredClone,
    requestAnimationFrame: callback => frames.push(callback),
    setTimeout: callback => timers.push(callback),
    MutationObserver: class { constructor(callback) { observers.push(callback) } observe() {} },
  })
  if (runtime) context.vegaEmbed = (host, spec, options) => {
    let resolve, reject
    const promise = new Promise((yes, no) => { resolve = yes; reject = no })
    const call = { host, spec, options, reject, finalized: 0 }
    call.resolve = () => resolve({ finalize: () => call.finalized++ })
    embeds.push(call)
    return promise
  }
  runInContext(source, context)
  const router = { onAfterRouteChange() { previousRoutes++ } }
  context.setupVegaFigures(router)
  const frame = () => { for (const callback of frames.splice(0)) callback() }
  frame()
  return {
    wrapper, nodes, embeds, timers, context,
    theme(value) { dark = value; for (const callback of observers) callback() },
    navigate() {
      for (const node of nodes) node.isConnected = false
      router.onAfterRouteChange('/next')
      frame()
      assert.equal(previousRoutes, 1)
    },
  }
}

async function settled() { for (let i = 0; i < 5; i++) await Promise.resolve() }

test('initial render keeps SVG options, JSON and theme ink', async () => {
  const f = fixture({ json: '{"mark":"point","config":{"style":{"aov-ink":{"color":"#333","opacity":0.5}}}}' })
  const call = f.embeds[0]
  assert.equal(call.options.renderer, 'svg')
  assert.equal(call.options.actions, false)
  assert.equal(call.spec.config.style['aov-ink'].color, '#333')
  assert.equal(call.options.config.title.color, '#0b0b0b')
  assert.equal(call.options.config.boxplot.median.color, '#0b0b0b')
  assert.equal(call.spec.config.style['aov-ink'].opacity, 0.5)
  call.resolve()
  await settled()
  assert.equal(call.finalized, 0)
  f.theme(true)
  assert.equal(f.embeds[1].spec.config.style['aov-ink'].color, '#333')
  assert.equal(f.embeds[1].options.config.title.color, '#c9d1d9')
  assert.equal(f.embeds[1].options.config.boxplot.median.color, '#c9d1d9')
})

test('theme changes finalize the old view; unrelated class changes do no work', async () => {
  const f = fixture()
  f.embeds[0].resolve()
  await settled()
  f.theme(false)
  assert.equal(f.embeds.length, 1)
  f.theme(true)
  assert.equal(f.embeds[0].finalized, 1)
  assert.equal(f.embeds.length, 2)
})

test('navigation finalizes settled views and preserves the previous route hook', async () => {
  const f = fixture()
  f.embeds[0].resolve()
  await settled()
  f.navigate()
  assert.equal(f.embeds[0].finalized, 1)
})

test('a view finishing after navigation is finalized too', async () => {
  const f = fixture()
  f.navigate()
  f.embeds[0].resolve()
  await settled()
  assert.equal(f.embeds[0].finalized, 1)
  assert.equal(f.embeds.length, 1)
})

test('rapid theme changes serialize embeds and finish with the latest theme', async () => {
  const f = fixture()
  f.theme(true)
  f.theme(false)
  f.theme(true)
  assert.equal(f.embeds.length, 1, 'no concurrent writes to the same chart host')
  f.embeds[0].resolve()
  await settled()
  assert.equal(f.embeds[0].finalized, 1)
  assert.equal(f.embeds.length, 2)
  assert.equal(f.embeds[1].options.config.title.color, '#c9d1d9')
  f.embeds[1].resolve()
  await settled()
  assert.equal(f.embeds[1].finalized, 0)
})

test('a failed theme redraw reports the error and can recover', async () => {
  const f = fixture()
  f.embeds[0].resolve()
  await settled()
  f.theme(true)
  f.embeds[1].reject(new Error('redraw failed'))
  await settled()
  assert.match(f.embeds[1].host.textContent, /Figure unavailable: Error: redraw failed/)
  f.theme(false)
  assert.equal(f.embeds.length, 3)
})

test('a stale rejection gives way to the latest redraw without an error', async () => {
  const f = fixture()
  f.theme(true)
  f.embeds[0].reject(new Error('stale failure'))
  await settled()
  assert.equal(f.embeds.length, 2)
  assert.equal(f.embeds[0].host.textContent, '')
  assert.equal(f.embeds[1].options.config.title.color, '#c9d1d9')
  f.embeds[1].resolve()
  await settled()
  assert.equal(f.embeds[1].finalized, 0)
})

test('navigation drops pending redraws and finalizes a late result once', async () => {
  const f = fixture()
  f.theme(true)
  f.navigate()
  f.embeds[0].resolve()
  await settled()
  f.theme(false)
  assert.equal(f.embeds.length, 1)
  assert.equal(f.embeds[0].finalized, 1)
})

test('malformed JSON stays visible with a parse error; no runtime keeps the fence', () => {
  const bad = fixture({ json: 'not JSON' })
  assert.equal(bad.embeds.length, 0)
  assert.equal(bad.wrapper.isConnected, true)
  assert.match(bad.nodes[0].textContent, /spec did not parse/)
  const missing = fixture({ runtime: false })
  while (missing.timers.length) missing.timers.shift()()
  assert.equal(missing.wrapper.isConnected, true)
})

test('setup is inert during server rendering', () => {
  const context = createContext({})
  runInContext(source, context)
  assert.doesNotThrow(() => context.setupVegaFigures({}))
})
