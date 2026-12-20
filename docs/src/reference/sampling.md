# Adaptive sampling

The signatures below use placeholder arguments and are not standalone programs.
The [Gaussian example](../examples/gaussian.md) supplies a complete target and run.

Arguments, return fields, initialization, and checkpoint controls for the
adaptive entry points. For a worked call, see
[Gaussian calibration](../examples/gaussian.md).

## Calibrate step size with a fixed metric

From 0.3.33, `adaptation=:stepsize` keeps the initial linear factor and
nonlinear reparametrization controls fixed while calibrating step size.
Supply `init=(; position=q, scale=L)` to start at `q` with an externally
estimated factor. `L*L'` is the inverse mass matrix (the covariance the
metric approximates); the sampler applies `L` and solves with its transpose
without constructing that covariance. A scale vector, `Diagonal`, triangular
factor, or WarmupHMC matrix expression is accepted and copied into chain-owned
state. Both `q` and `L` must be expressed in the target's sampling coordinates.
For example, `scale=Diagonal([0.5, 2.0])` gives inverse mass diagonal
`[0.25, 4.0]`. This initializer skips Pathfinder.

From 0.3.35, `L` may also be a finite, nonsingular real dense matrix. Its full
action is preserved, including both triangles and the sign of its determinant.
For example, reconstruct a saved factor from its columns:

```@example portable_dense
columns = [[-1.0, 0.4, 0.6], [0.2, 2.0, 0.7], [0.3, 0.5, 3.0]]
L = hcat(columns...)
q = [0.3, -0.2, 0.4]
init = (; position=q, scale=L)
# Pass init and adaptation=:stepsize to adaptive_warmup_mcmc or
# completion_warmup_mcmc for a target with these three sampling coordinates.
```

Pass the saved factor directly: a triangular cast discards entries, and
factoring `L*L'` generally produces a different operator. WarmupHMC keeps an
owned copy of the supplied matrix for multiplication and caches a pivoted LU
factorization for solves. This explicit dense input costs O(d²) storage and
work per application, with O(d³) initialization. Structured inputs retain
their existing representations. Singular or nonfinite dense factors fail
during initialization. Checkpoints retain the owned factor and solve cache.

The same mode works with the existing `squared_scale` and Pathfinder
initializers: it freezes their initial factor. A plain `init=q` still runs
Pathfinder. If an initializer contains both `scale` and `squared_scale`, the
covariance retains its historical precedence. Under the default
`adaptation=:all`, a supplied factor may subsequently be adapted; its initial
active candidate wraps the factor with an identity diagonal correction, and
the other candidates start at identity.

Use the mode with `completion_warmup_mcmc` to retain the usual quorum and
step-size, divergence, and log-mass admission checks. A vector of
`(; position, scale)` initializers supplies one factor per RNG slot.
`nonlinear_adapt=true`, online or continuous centering, and
`scale_centering=true` conflict with step-size-only warm-up and raise before
checkpoint writes. Omit those options or use `nonlinear_adapt=false`.

Ordinary evaluation windows still bound callbacks and checkpoints, but cannot
refit the metric. Health gates can discard an epoch and recalibrate step size
with the same geometry, within their existing restart bounds. Opt-in step-size
halving also preserves the factor. Draws returned from the retained epoch use
its finalized step size. Matching `stepsize_adaptation_limit` and target
acceptance across factors gives the same calibration policy, not the same
numeric step size or total work: recovery may add epochs. Completion reports
setup, adaptation, retained sampling, and discarded-work costs.

## In-place gradients

LogDensityProblems' `logdensity_and_gradient` returns a new gradient vector on
every call, because its caller may keep each result. A target may instead write
its gradient into a vector it is given: a ReactiveKernelsPPL sampler query
(`prepare_sampler`), or any target with its own method of ReactiveKernelsPPL's
`sampler_value_and_gradient!(target, gradient, position)`, which returns the log
density and `gradient`, and answers `-Inf` with a `NaN` gradient outside the
support. BayesianRegressionModels' `rk_logdensity_problem` forwards it. With
ReactiveKernelsPPL loaded (0.3.49 and later), `adaptive_warmup_mcmc`,
`completion_warmup_mcmc`, `cooperative_warmup_mcmc` and `stream_mcmc` write each
leapfrog gradient into one of the chain's own vectors. A vector is reused once no
point of the trajectory needs it, so after its first deep trees a chain
allocates no gradient vectors. It holds at most the deepest tree's depth plus
five of them. The draws are the same as with `logdensity_and_gradient`, which
`fixed_kernel_nuts_step`, `continuous_nuts_step` and every other target still
use.

The gradient vector of a chain's current point is rewritten in a later
transition. A callback that keeps `state.position_and_gradient` beyond its call
must copy the gradient; the returned results and checkpoints already hold their
own copies or a finished chain's vector.

## Independent chains

```@docs
WarmupHMC.adaptive_warmup_mcmc
WarmupHMC.resume_warmup_mcmc
WarmupHMC.rescore_warmup_checkpoint
```

## Cooperative chains

```@docs
WarmupHMC.cooperative_warmup_mcmc
WarmupHMC.FixedCoordinates
```

## Completion policy

```@docs
WarmupHMC.completion_warmup_mcmc
```
