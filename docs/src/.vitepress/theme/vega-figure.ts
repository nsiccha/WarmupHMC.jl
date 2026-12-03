// Keep the existing theme entry point; docs/prepare-figures.jl installs the
// versioned DocsFits adapter. AlgebraOfVega owns theme, redraw and disposal.
export { setupVegaFigures } from './docsfits-figure'
