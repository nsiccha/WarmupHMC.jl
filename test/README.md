# Running the tests

The suite runs from the `test/` environment:

```sh
julia --project=test -e 'include("test/runtests.jl")'
```

`test/Project.toml` declares every package a test file imports. Four of them
must come from a particular source. Julia 1.10 ignores `[sources]`, and on
every version a developed package's own `[sources]` does not reach the
environment that develops it. So develop them into the test environment before
the first run, as `.github/workflows/test.yml` does:

```julia
using Pkg
Pkg.activate("test")
Pkg.develop([
    PackageSpec(path="."),                                   # WarmupHMC itself
    PackageSpec(path="path/to/Treebars.jl"),                 # branch main
    PackageSpec(path="path/to/ReparametrizableDistributions.jl"),
    PackageSpec(path="path/to/Pathfinder.jl"),
])
Pkg.instantiate()
```

- **Pathfinder** must be the fork that the package's `Project.toml` pins in
  `[sources]`: `nsiccha/Pathfinder.jl` at
  `b084d1588ddcce03f71e8639cb7aa3480be102d1`. Its `save_trace=false` keeps no
  per-iteration history. The fork has the same version number as the
  registered 0.10.9, so `[compat]` cannot tell them apart.
  - `test/Project.toml` carries the same `[sources]` entry, so on Julia 1.11
    and later the test environment takes the fork without this step.
  - With a registered Pathfinder, `pathfinder_trace.jl` fails on purpose,
    because it checks that the loaded Pathfinder drops its trace, and
    `stationary_start.jl` errors on `fit_elbo_estimate`.
- **Treebars** is not registered. The package's `[sources]` follows its `main`
  branch.
- **ReparametrizableDistributions** 0.3 is not registered. Use the revision
  the package's `[sources]` pins.

The Enzyme items in `callable_accessors.jl` and `markov_chains.jl` fail with
`EnzymeRuntimeActivityError` under registered Enzyme 0.13 on Julia 1.10, on CI
as well (EnzymeAD/Enzyme.jl#4045).
