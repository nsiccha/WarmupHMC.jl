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

Starting with WarmupHMC 0.3.49, `adaptive_warmup_mcmc`, `completion_warmup_mcmc`,
`cooperative_warmup_mcmc` and `stream_mcmc` can reuse gradient vectors during
leapfrog steps. With ReactiveKernelsPPL loaded, this happens automatically for
targets that implement
`ReactiveKernelsPPL.sampler_value_and_gradient!(target, gradient, position)`.
The method writes into `gradient` and returns `(logdensity, gradient)`.
ReactiveKernelsPPL sampler queries from `prepare_sampler` support this call.
BayesianRegressionModels forwards it for `rk_logdensity_problem` from version
0.3.105. A wrapper must forward the call and preserve its own handling of
positions outside the support.

Each chain reuses a vector only after the trajectory has finished reading it.
The pool holds at most five vectors more than the greatest tree depth reached.
Once the pool is large enough, leapfrog steps need no new gradient vectors.
The draws are the same as with `LogDensityProblems.logdensity_and_gradient`.
Targets without the in-place method and the one-step functions
`fixed_kernel_nuts_step` and `continuous_nuts_step` keep using that owning call.

A callback that keeps a gradient must save `copy(state.position_and_gradient.∇ℓq)`
before returning. A later transition can overwrite the original vector.
Returned results and checkpoints already retain their gradients safely.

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

## Convergence summary

`sampler_diagnostics` from 0.3.56, `failed_criteria` from 0.3.59. Both are public but
not exported, so call them by their qualified names.

```@docs
WarmupHMC.sampler_diagnostics
WarmupHMC.failed_criteria
```

## Pathfinder starts

From 0.3.59, public but not exported.

```@docs
WarmupHMC.pathfinder_starts
```
