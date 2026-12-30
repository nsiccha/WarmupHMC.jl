# Sampling

Initialize independent chains and interpret retained draws.

## Installation

The [installation command](../index.md) runs in your project directory.
The script passes each repository URL, revision and optional subdirectory
from WarmupHMC's `[sources]` table to Julia's package manager, including on
Julia 1.10. It installs RecipesBase from the `RecipesBase` directory in
Plots.jl and selects two packages at the same Optimization.jl commit from
`lib/OptimizationBase` and `lib/OptimizationOptimJL`.

## Target

A target implements `LogDensityProblems.dimension`, `capabilities`, `logdensity`,
and `logdensity_and_gradient`. The last method returns a scalar log density and
its gradient in the same coordinates. Additive constants in the density cancel.
The [Gaussian example](../examples/gaussian.md) supplies an analytic gradient;
an automatic differentiation wrapper can provide the same interface.

The dimension is the length of the unconstrained parameter vector. Transform
constrained parameters before sampling and include the corresponding Jacobian
in the log density. A finite starting log density and gradient are required.

A target that writes its gradient into a given vector, such as a
ReactiveKernelsPPL sampler query, lets the samplers reuse each chain's gradient
vectors ([In-place gradients](../reference/sampling.md#In-place-gradients)). A
callback that keeps `state.position_and_gradient` must then copy its gradient.

The log density and gradient must depend on the position alone. A target that
keeps work buffers between evaluations must not let one evaluation, for example
a `NaN` at an extreme leapfrog point, change its later answers. At every warm-up
window boundary of `adaptive_warmup_mcmc`, and at every round barrier of
`cooperative_warmup_mcmc`, the sampler evaluates each chain's current point
once more. It raises an error when the target no longer answers finite there,
because every transition from that point would diverge whatever the step size.

## Initialization

[`adaptive_warmup_mcmc`](@ref) tries four random Pathfinder starts per chain. It
keeps the one whose refined fit has the highest evidence lower bound (ELBO), to
avoid log-scale tails and regions without mass. `pathfinder_paths=1` runs one path
at lower cost.

A vector `init` starts one optimization. A named tuple supplies the position
and geometry directly. Its `scale` maps standard normal vectors to displacements.

The released Pathfinder retains the trajectory, fits and draws (about 34 words
per coordinate per iteration). The pinned `nsiccha/Pathfinder.jl` fork keeps
only the selected fit, so memory stays linear in dimension regardless of
`maxiters`. The [installation script](../index.md) selects this fork.

Request retained draws with `n_draws`. Warm-up may restart and discard an earlier
sampling epoch; the returned positions belong to the retained epoch. Treat the
requested count as a floor, and inspect the actual matrix shape. Set
`progress=nothing` in batch scripts and `monitor_ess=true` when the run should
compute ESS without a progress display. The random number generator is explicit,
which allows independent seeds and avoids reliance on the process-global RNG.

With [`stepsize_adaptation_limit=2`](checkpoints.md#Step-size-history),
adaptive warm-up freezes the first proposal, which can make every draw divergent.

Adaptive and completion chains display tuning steps per transition, then
evaluations per retained draw. At each restart, **metric refit** shows the
candidate losses, winner, reflection count and one-sided limits. Axis indices
locate the smallest and largest incoming corrections and installed scale
multipliers. A change of coordinates gives absolute scales in the new frame.

During a metric update, a moving coordinate normally gets a diagonal scale of
`sqrt(std(position) / std(gradient))`. When its recorded gradients stay on one
side of zero, the fit takes the smaller of that estimate and
`sqrt(2) / abs(mean(gradient))`, the standard deviation of a Laplace
distribution with the same tail slope.
This prevents a nearly constant slope from producing a very large leapfrog
step just because the gradient has little variation.

For fixed-metric calibration, see [step-size-only warm-up](../reference/sampling.md#calibrate-step-size-with-a-fixed-metric).

## Independent chains

Pass one RNG per chain to run independent adaptive chains and receive a vector
of results. WarmupHMC copies a shared problem as needed for adaptation. If
you supply a vector of problems, give each its own mutable reparametrization
state.

[`cooperative_warmup_mcmc`](@ref) instead shares adaptation evidence across chains.
On a shared reparametrized target it checks centering before keeping draws,
even for a one-draw run. Read `results[i].accounting.centering_check` for the
outcome. Set `nonlinear_adapt=false` to keep the supplied centering fixed.

[`completion_warmup_mcmc`](@ref) adds a completion policy to independent chains.
Early completion can favor faster chains. Check whether runtime depends on
posterior location. The sampler warns and records `completion.selection_warning`
only when runtime selects the returned chains. With one generator per chain,
`min_completed` defaults to all chains, avoiding selection. With a single
generator it defaults to three quarters.
The completion sampler also leaves out chains that are stuck: a chain whose
step size collapses far below its siblings' is stopped while it is still
warming up, and a finished chain must pass its step-size, divergence and mass
checks to count. WarmupHMC does not move such a chain back; rerun it from
another start if it is needed.

### Calibrating a log-mass cutoff

Eligible finishers share the highest final score with a known error. If a
late finisher breaks quorum, unfinished chains continue from their round
boundaries. Deleting contiguous blocks of draws estimates uncertainty in mean
log density and marginal volume jointly. To replay admission, take these
fields from `outcome.completion.chains`. A chain without an error is read at
`log_mass_ceiling`.

```@example admission
function low_mass(chain, cutoff)
    # No chain is left out relative to a reference without an error.
    isnothing(chain.reference_log_mass_se) && return false
    reference, four_se = chain.reference_log_mass, 4 * chain.reference_log_mass_se
    # A drifting or barely mixing chain cannot supply eight blocks. Its ceiling
    # is the highest score any weighting of its own draws can reach.
    isnothing(chain.log_mass_se) && return reference - four_se - chain.log_mass_ceiling > cutoff
    gap = reference - chain.log_mass
    gap > cutoff && gap > 4 * hypot(chain.log_mass_se, chain.reference_log_mass_se)
end
chain = (log_mass=-120.0, log_mass_se=1.2, log_mass_ceiling=-95.0,
         reference_log_mass=-100.0, reference_log_mass_se=1.6)
for cutoff in (25, 15)
    println("cutoff = $cutoff nats, low_mass = $(low_mass(chain, cutoff))")
end
drifting = (log_mass=-8155.0, log_mass_se=nothing, log_mass_ceiling=-8100.0,
            reference_log_mass=-100.0, reference_log_mass_se=1.6)
println("no error, ceiling 8000 nats below: low_mass = $(low_mass(drifting, 25))")
```

This chain passes at 25 nats and fails at 15. Calibrate on modes with known
weights. Consider two well-separated Gaussian components of equal weight in
226 dimensions, both with unit marginal variances. One has independent
coordinates, the other correlation 0.55 within 113 independent pairs.
Their marginal volumes agree, but the correlated component's mean log density
is higher by `-113 * log(1 - 0.55^2) / 2`, about 20.35 nats. A 15-nat cutoff
can exclude half the target even with precise estimates.

Validate a tighter `max_admitted_log_mass_gap` on a fresh fit with its own
checkpoint directory. Changing admission can change which chains finish.
Report the actual quorum, maximum R-hat, minimum bulk and tail ESS, and
divergence count and percentage across retained draws.
[`WarmupHMC.sampler_diagnostics`](../reference/sampling.md#Convergence-summary)
computes all but the quorum, and `WarmupHMC.failed_criteria` compares them with the
limits you state.
`CompletionQuorumError.outcome.results` holds the passing chains.

## Cooperative draws from conditional targets

Pass one target to share adaptation across chains sampling the same posterior.
Pass an ordered vector of targets to sample a family of conditionals. For
example, if `targets[k]` conditions on upstream draw `k`, supply its start
at `starts[k]`. Calling
`out = cooperative_warmup_mcmc(rng, targets; init=starts, n_draws=1)`
requests one draw per target. Its column in `out.results[k].posterior_position`
belongs to upstream draw `k`. Check
`out.stop_reason` and the number of columns in each matrix before using the
draws in a downstream calculation. An evaluation budget can expire before
every target qualifies for its first draw. Dropping an empty matrix would also
drop its upstream draw and change the weighting of the calculation.

A target that no chain can sample, even after one cold replacement, ends with
`out.results[k].status === :recovery_failed` and no draw. The other targets
still sample, and the run then returns `stop_reason === :recovery_failed`.
Each failed result lists its attempts in `abandoned`, with the reason each one
was given up. Find them with
`findall(r -> r.status === :recovery_failed, out.results)`, fit each such
target on its own, for example with
`adaptive_warmup_mcmc(rng, targets[k]; init=starts[k], n_draws=100)`, and check
that fit before you use its draw.

With `features` (one column per target), first-wave donors take 30 pilot
transitions before seeding nearby chains. Each chain checks warm-up drift and
rescores up to eight nearby endpoints on its own target. A large discrepancy
triggers further adaptation. Unavailable peers or persistent disagreement
trigger an independently tuned check. Production begins on the next transition
after qualification. Each slot reports `metric_reviews`, `independent_probes`,
`peer_evaluations` and `probe_evaluations` in `accounting`.
Pooled geometry uses variation within each conditional, so
moving their means farther apart does not by itself increase the estimated
scale. Assess each conditional against draws or known quantities for that
conditional. The variation across upstream draws also contributes to the
spread of the combined sample.

## Returned coordinates

`posterior_position` stores coordinates in rows and draws in columns. For a
`ReparametrizedProblem`, these positions have already been transformed into the
wrapped model's coordinates. Do not transform them again. `posterior_log_density`
is the wrapped model's own log density at those positions, without the
reparametrization's log-Jacobian. `posterior_gradient`,
`halo_position`, `halo_gradient`, and the saved active position retain working
coordinates, so they cannot be paired with returned model-frame positions as
though they shared a frame. The reported `ess` belongs to the returned positions.

Use `n_divergent_samples` and effective sample size to inspect the retained
sample. `n_nonfinite_leaves` counts the run's leapfrog points where the target
answered `+Inf` or `NaN`, or a finite log density with a non-finite gradient.
The sampler treats such a point as a divergence, like a point outside the
support (`-Inf`), but it is a defect of the target, such as an underflow, so
the run also warns at the first one. Compare multiple independently initialized chains for convergence;
single-chain ESS cannot establish agreement between chains or discovery of
separated modes. `sampling_evaluation_counter` counts gradient evaluations for
retained sampling transitions. `total_evaluation_counter` also includes work
from discarded epochs and adaptation, but excludes Pathfinder and initial
step-size search. Neither counter is elapsed time.

The [Gaussian calibration example](../examples/gaussian.md) reads the matrix
shape, moments, ESS, divergence count, and evaluation counters from one run.
