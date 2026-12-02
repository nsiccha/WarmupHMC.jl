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

```sh
julia --project=test .github/scripts/instantiate.jl
```

This setup reads the root project's source revisions, checks out dependencies
outside the repository's test scan, and restores the tracked project after
resolving. The same setup serves `web/src/test`, `bench`, `bench/research` and
`docs` by changing `--project`.

- **Pathfinder** must be the fork that the package's `Project.toml` pins in
  `[sources]`: `nsiccha/Pathfinder.jl` at
  `2bca4aa6468290fb0e542da41faccc9f3039c46f` on `dogfood`. Its `save_trace=false` keeps no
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
