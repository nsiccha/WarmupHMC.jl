# Manual structure

The manual has four navigation groups. This list owns its scope; `make.jl`
owns the order and `lint.jl` checks their agreement.

| Group | Page | Purpose |
| --- | --- | --- |
| Start | `index.md` | Install the package and read a complete sampling call and its result. |
| Guides | `guides/sampling.md` | Choose an initializer, run chains, and interpret returned draws. |
| Guides | `guides/checkpoints.md` | Save, stop, and resume adaptive sampling. |
| Guides | `guides/reparametrization.md` | Specify partial centering and its derivative backend. |
| Guides | `guides/changing-targets.md` | Choose fixed or continuously adapting transitions. |
| Examples | `examples/gaussian.md` | Compare a cached Gaussian run with analytic moments and inspect its diagnostics. |
| Examples | `examples/changing-target.md` | Follow a moving Gaussian target with fixed-kernel transitions and inspect the state sequence. |
| Reference | `reference/sampling.md` | Document adaptive samplers and checkpoint continuation. |
| Reference | `reference/streams.md` | Document streams and individual transitions. |
| Reference | `reference/transformations.md` | Document scales, moments, reparametrizations, and selection plans. |
| Reference | `reference/compatibility.md` | Define the public compatibility boundary. |

## Build

Run `npm run docs:test` from `docs/` for the figure carrier checks: exact JSON,
captions, SVG options, route hooks, parse errors and missing-runtime fallback.
Theme redraws, navigation disposal and render-error recovery belong to the shared
AlgebraOfVega runtime; verify those with the generated browser fixture when
changing its pin or adapter. These checks do not require sampler execution.

Install dependencies with `.github/scripts/install-docs-deps.sh`, then run
`julia --project=docs docs/make.jl`. The build treats warnings as errors, checks
all exports, lints the page structure, verifies the cached example receipt, and
generates its figure from the saved summary.

`make.jl` first runs `prepare-figures.jl`: it installs DocsFits' thin adapter and
copies the locked AlgebraOfVega runtime/CSS into ignored, content-addressed public
assets. The generated head uses that package's Vega URLs and integrity hashes
with the current deployment base. `vega-figure.ts` retains the theme's existing
entry point; do not hand-edit the copied `docsfits-figure.ts` snapshot. To prepare
only these assets, run `julia --project=docs -e 'include("docs/prepare-figures.jl");
prepare_figures()'` from the repository root.

The committed `docs/Manifest.toml` pins external maintained packages to public
Git revisions and develops only WarmupHMC from `..`. Update it with the
canonical `pin-deps.sh` tool, naming `docs` and explicit revisions for maintained
forks. Keep the matching `[sources]` declarations in `docs/Project.toml`.
The install script instantiates that lockfile and checks npm engines and peers
through `DocumenterVitepress.npm_cmd()`, using its bundled Node runtime. Julia
1.13 selects `docs/Manifest-v1.13.toml`; the unversioned lock retains the Julia
1.10 baseline. Generate each lock with its Julia version when changing pins.
The installer also checks the package source metadata used by Documenter's
source links, which loading packages alone does not validate.

The Gaussian fit runs outside the documentation build. `bench/docs/run.jl` executes
the exact displayed program in `bench/docs/gaussian.jl` and writes a small JSON
summary and receipt. It never saves draws. The build displays that program with
its recorded output; subsequent computations and plots execute during the build.
CI must not regenerate this cache. See `bench/docs/README.md`.

The changing-target example separately executes twelve fixed-kernel transitions
during the full build. A rendering-only check must use a bounded fixture instead
of running `docs/make.jl` when sampler execution is excluded from the task.

Research drivers live under `bench/`. Historical benchmark dumps, the evidence
catalogue, and dashboard recordings are excluded from the manual.
