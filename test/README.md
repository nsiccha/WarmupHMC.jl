# Running the tests

The suite runs from the `test/` environment:

```sh
julia --project=test -e 'include("test/runtests.jl")'
```

`test/Project.toml` declares every package a test file imports. Maintained
dependencies must come from their prescribed sources. Julia 1.10 ignores
`[sources]`; the shared setup provisions the closure on every supported version.
Run it before the first test run, as `.github/workflows/test.yml` does:

```sh
julia --project=test .github/scripts/instantiate.jl
```

This setup reads the root project's source revisions, checks out dependencies
outside the repository's test scan, and restores the tracked project after
resolving. The same setup serves `web/src/test`, `web`, `web/app`, `bench`, `bench/research` and
`docs` by changing `--project`.

- **Pathfinder** must be the fork that the package's `Project.toml` pins in
  `[sources]`: `nsiccha/Pathfinder.jl` at
  `4168a50a0a6ae5cb8ecd450e5255b22dcbf296b0` on `dogfood`. This revision
  allows FlexiChains 0.7 when a consumer installs it and keeps no per-iteration
  history with `save_trace=false`. The fork has the same version number as the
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
- **PrecompileTools** and **RecipesBase** 1.4 use the published maintained
  sources in the root project to retain Julia 1.10 support. RecipesBase is the
  `RecipesBase` subdirectory of `nsiccha/Plots.jl`. The setup develops both with
  the rest of the closure; registered releases of these versions require Julia
  1.12. These packages were already indirect runtime dependencies.
- **DocStringExtensions** 0.10.2 uses the exact upstream revision declared in
  the root project. Its existing Pathfinder closure also needs the maintained
  SciMLBase and Optimization sources and the upstream SciMLOperators and
  SparseConnectivityTracer revisions with widened compatibility bounds.
  OptimizationBase and OptimizationOptimJL come from the same maintained
  Optimization commit, in `lib/OptimizationBase` and `lib/OptimizationOptimJL`.
  The shared setup applies these sources to all nine package, test, web, docs
  and research environments, including on Julia 1.10, which ignores `[sources]`.
- **LMDB** uses the published maintained revision declared by the five Enzyme
  test and research environments. Its CEnum 1 compatibility permits current
  CompilerCaching 0.6.1 and CEnum 1 together on Julia 1.10. CompilerCaching's
  cache API itself is enabled only on Julia 1.11 and later.

The Enzyme items in `callable_accessors.jl` and `markov_chains.jl` fail with
`EnzymeRuntimeActivityError` under registered Enzyme 0.13 on Julia 1.10, on CI
as well (EnzymeAD/Enzyme.jl#4045).

The maintained dashboard and benchmark driver compare WarmupHMC and DynamicHMC.
AdvancedHMC execution and dependencies are retired under the inference-package
policy; historical comparison JSON and its renderer remain available.

## The app's test page

Prepare the test environment above and both app environments:

```sh
julia --project=web .github/scripts/instantiate.jl
julia --project=web/app .github/scripts/instantiate.jl
```

The page discovers the package's TestItems and runs selections in separate Julia
processes. Its exact keys use repository-relative paths, for example
`test/compat.jl::Compat`; repeated keys select a batch. Both the package runner
and the standalone `web/src/test` runner accept repeated `--htmxo-test=<key>`
arguments and reject unknown selections. Their shared exact-key parsing and
validation comes from SelectiveTests 0.1.1 or later, declared in both test
environments. The web runner retains its local name, tag and file filters and
`--list` catalog output; these filters intersect with exact selections.

On a recognized `Pkg.test` sandbox setup failure, HTMXObjects retries the same
selection with `--project=test`. Keep that test environment instantiated even
when running the app from `web/app`; the app itself does not import test bodies.
