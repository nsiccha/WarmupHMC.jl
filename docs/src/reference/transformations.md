# Transformations

The signatures below use placeholder arguments and are not standalone programs.
The [reparametrization guide](../guides/reparametrization.md) executes the constructors.

## Scale operators

```@docs
WarmupHMC.scale_data
WarmupHMC.scale_from_data
WarmupHMC.fit_gaussian_moments
```

## Partial centering

`PartiallyCentered` is re-exported from ReparametrizableDistributions.

### [PartiallyCentered](@id PartiallyCentered)

```@eval
using Markdown, WarmupHMC
Markdown.parse(string(@doc WarmupHMC.PartiallyCentered))
```

```@docs
WarmupHMC.ScaleCentered
WarmupHMC.Reparametrization
WarmupHMC.SharedAccessor
WarmupHMC.IndexedReparametrization
WarmupHMC.ComposedReparametrization
WarmupHMC.OrderedReparametrization
WarmupHMC.AdaptiveStage
WarmupHMC.MarkovChain
WarmupHMC.ReparametrizedProblem
```

## Fixed model maps

`ComposedReparametrization(F, A)` applies the adaptive indexed map `A` first,
then the fixed map `F`. Define `A`'s accessors in its output coordinates, before
`F`. Wrap the original model target once. Returned draws, checkpoint
back-transforms and reported densities then use the original model coordinates.

This example mixes two intermediate coordinates and adds a sampled intercept.
The mixing matrix stays fixed; its map depends on the sampled intercept.
The fixed-map protocol supplies the forward map, inverse, and a serializable
description identifying its definition on resume:

```@example composition
using WarmupHMC, LinearAlgebra, LogDensityProblems
struct MixedLevels <: WarmupHMC.AbstractReparametrization
    Q::Matrix{Float64}
    Qi::Matrix{Float64}
    logdet::Float64
    forward::Bool
end
function WarmupHMC.with_logabsdet_jacobian!(y::AbstractVector, f::MixedLevels, x::AbstractVector)
    if f.forward
        y[2:3] = f.Q * x[2:3] .+ x[1]
        return f.logdet, y
    end
    y[2:3] = f.Qi * (x[2:3] .- x[1])
    -f.logdet, y
end
WarmupHMC.InverseFunctions.inverse(f::MixedLevels) = MixedLevels(f.Q, f.Qi, f.logdet, !f.forward)
WarmupHMC.reparam_controls(f::MixedLevels) =
    (; definition=:mixed_levels_v1, Q=copy(f.Q), forward=f.forward)

struct ModelLevels end
LogDensityProblems.dimension(::ModelLevels) = 3
LogDensityProblems.capabilities(::Type{ModelLevels}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(::ModelLevels, y) = -sum(abs2, y)/2
LogDensityProblems.logdensity_and_gradient(p::ModelLevels, y) =
    (LogDensityProblems.logdensity(p, y), -y)

Q = [1.0 0.4; -0.3 1.0]
F = MixedLevels(Q, inv(Q), first(logabsdet(Q)), true)
A = IndexedReparametrization([i => Reparametrization(
    PartiallyCentered(1.0), PartiallyCentered(0.0), 0.0, log(0.5)) for i in 2:3])
R = ComposedReparametrization(F, A)
problem = ReparametrizedProblem(R, ModelLevels())
x = [0.2, -0.4, 0.7]
ljac, y = R(x)
invjac, back = WarmupHMC.InverseFunctions.inverse(R)(y)
@assert back ≈ x && isapprox(ljac + invjac, 0; atol=1e-12)
@assert LogDensityProblems.logdensity(problem, x) ≈
    LogDensityProblems.logdensity(ModelLevels(), y) + ljac
(; sampler=x, model=y, roundtrip=back)
```

Precompute fixed matrix factorizations and determinants when constructing the
map, as above. Its forward operations must support the chosen derivative backend.

For sampling, supply the derivative backend to `ReparametrizedProblem` as in
the [guide](../guides/reparametrization.md#Derivatives). No selection plan
is needed: WarmupHMC selects the indexed pairs and chains using its existing
evidence and arbitration rules. A `CandidateScoringPlan` prepares observations
from `A`; its synchronization callback receives the complete `R`.
`WindowSelectionPlan` also receives `R` and may change its indexed controls.

Keep `F`'s definition fixed throughout a run. Include its coordinate layout and
fixed parameters in `reparam_controls(F)`, and rebuild the same model and
callable semantics on resume. The checkpoint checks that description and the
indexed coordinate layout before restoring any adaptive controls. It does not
serialize or compare executable code. The default fixed-map snapshot is a deep
copy; a custom snapshot must also isolate mutable scratch storage.

An empty `A` still applies `F`. With `nonlinear_adapt=false`, both maps still
apply and the indexed controls stay fixed. Chains retain their window-schedule
restriction; eligible scalar pairs also support online and continuous centering.
`A` may also be an [`OrderedReparametrization`](#Ordered-adaptive-stages).

## Ordered adaptive stages

Within one `IndexedReparametrization`, a chain reads only coordinates that no
pair or chain transforms. When a chain's location depends on a random walk
whose pairs also adapt, put the walk and the chain in successive stages of an
`OrderedReparametrization`: a later stage reads an earlier stage's coordinates
at their model values. Here the walk `z` (coordinates 2:3) has the sampled
log-scale `x[1]`, and two paths (4:6 and 7:8) read projections of it:

```@example ordered
using WarmupHMC, LogDensityProblems
walk = [t => Reparametrization(PartiallyCentered(1.0), PartiallyCentered(0.3),
                               x -> t == 2 ? zero(eltype(x)) : x[t-1], x -> x[1]) for t in 2:3]
paths = (MarkovChain(4:6; coefficient=0.6, log_scale=log(0.5),
                     offset=x -> exp(x[1]) * (2/3 * x[2] + 1/3 * x[3]), phi=0.4, c=0.5),
         MarkovChain(7:8; coefficient=0.6, log_scale=log(0.5),
                     offset=x -> exp(x[1]) * x[2] / 2, phi=0.4, c=0.5))
A = OrderedReparametrization(IndexedReparametrization(walk),
                             IndexedReparametrization(walk[1:0]; chains=paths))
x = [-0.3, 0.4, -0.6, 0.2, -0.1, 0.5, 0.3, -0.2]
ljac, y = A(x)
invjac, back = WarmupHMC.InverseFunctions.inverse(A)(y)
@assert back ≈ x && isapprox(ljac + invjac, 0; atol=1e-12)
(; stages=length(A.stages), coordinates=A.coordinates)
```

Pass `A` to `ReparametrizedProblem`, or compose it with a fixed model map as
`ComposedReparametrization(F, A)`. Do not attach a `scoring_plan`: indexed
stages use WarmupHMC's candidate rule, and each `AdaptiveStage` carries its
own.

### Consumer-defined stages

An [`AdaptiveStage`](@ref) wraps a map that implements the protocol of
[`WindowSelectionPlan`](@ref) with the plan that selects its controls. It
declares the coordinates it writes. At each restarting window its plan's
`select!(map, positions, gradients)` receives the evidence in the stage's
source coordinates: earlier stages' coordinates hold their model values, and
the gradients are those of the log density in those coordinates. WarmupHMC
converts both. A return value other than `true` keeps the stage's previous
controls. The plan's `synchronize!(map)` runs after construction, after an
installation or rollback and after a checkpoint restore.

```@example ordered
mutable struct LocatedScale <: WarmupHMC.AbstractReparametrization
    theta::Float64
    forward::Bool
end
function WarmupHMC.with_logabsdet_jacobian!(y::AbstractVector, f::LocatedScale, x::AbstractVector)
    if f.forward
        y[9] = 0.5 * x[6] + exp(f.theta) * x[9]
        return f.theta, y
    end
    y[9] = (x[9] - 0.5 * x[6]) * exp(-f.theta)
    -f.theta, y
end
WarmupHMC.InverseFunctions.inverse(f::LocatedScale) = LocatedScale(f.theta, !f.forward)
WarmupHMC.reparam_controls(f::LocatedScale) = (; theta=f.theta)
WarmupHMC.restore_reparam_controls!(f::LocatedScale, c) = (f.theta = c.theta; f)

# Fit the scale to the spread of coordinate 9 about its location, read in the
# stage's own coordinates: coordinate 6 at its model value.
fit! = (f, Z, G) -> (f.theta = log(sqrt(sum(abs2, Z[9, :] .- 0.5 .* Z[6, :]) / size(Z, 2))); true)
stage = AdaptiveStage(LocatedScale(0.0, true); coordinates=[9],
                      selection_plan=WindowSelectionPlan(fit!))
B = OrderedReparametrization(A.stages..., stage)
x9 = [x; 0.7]
@assert last(WarmupHMC.InverseFunctions.inverse(B)(last(B(x9)))) ≈ x9
B.coordinates
```

The stage's map must leave every coordinate outside `coordinates` unchanged,
read only earlier stages' coordinates and coordinates no stage writes, and have
an inverse that reads the model point. At each window WarmupHMC checks the
first two conditions on the current point and refuses an adaptation that
violates them.

### Selection, transport and checkpoints

Each indexed stage selects its pairs and chains, with every evidence mode, as
it would alone on the evidence in its own coordinates. Block arbitration then
re-decides indexed stages' blocks against the whole map. The selected controls
of all stages are installed together: the retained pool and the current point
are transported through the complete map, and a failed transport restores every
stage. `candidate_scoring_losses` reports each indexed stage's rows on its own
coordinates, with a `stage_number`.

Adaptation runs at restarting windows. The `:online` and `:continuous`
schedules refuse ordered maps. `scale_centering = true` widens the indexed
stages' pairs.

Checkpoints record each stage's controls with the stage order, each stage's
kind and its coordinates. Restore refuses a different layout before changing
any control, and validates every stage's controls before installing them. Build
the stages exactly as the run was given them on resume.

The map's gradient is one reverse sweep over the stages. With the Enzyme
extension, an indexed stage costs its own pairs' and chains' work. A custom
stage is differentiated by the problem's backend over the whole vector, as any
custom map, so prefer a few stages of many coordinates to many small ones.

## Reading what a run selected

The adaptive components are retained and readable:

- `R.fixed` and `R.indexed` of a `ComposedReparametrization`;
- `A.stages` and `A.coordinates` of an `OrderedReparametrization`, where
  `A.coordinates[s]` lists the coordinates stage `s` writes;
- an indexed map's `pairs`, each `index => Reparametrization` whose `source`
  is the selected centering, and its `chains`, each `MarkovChain` with its
  `states` and its selected `phi`, `c` and `psi`;
- an `AdaptiveStage`'s `map`, `coordinates` and `selection_plan`.

These are the live objects the sampler adapts. A single-chain
`adaptive_warmup_mcmc(rng, problem)` adapts `problem`'s map in place, so after
the run they hold its selected controls. Several chains, `cooperative_warmup_mcmc`
and `completion_warmup_mcmc` adapt copies and leave the caller's map unchanged.
To read a chain's selection then, restore the `reparam_sources` of its
checkpoint payload into a map built as the run was given it. Here `B` stands in
for a chain's adapted copy, its custom stage fitted to some draws, and its
controls for that chain's checkpoint:

```@example ordered
Z = reshape(sin.(1:900), 9, 100)
fit!(B.stages[3].map, Z, zero(Z))
controls = WarmupHMC.reparam_controls(B)   # a checkpoint's `reparam_sources`
fresh = OrderedReparametrization(IndexedReparametrization(walk),
                                 IndexedReparametrization(walk[1:0]; chains=paths),
                                 AdaptiveStage(LocatedScale(0.0, true); coordinates=[9],
                                               selection_plan=WindowSelectionPlan(fit!)))
WarmupHMC.restore_reparam_controls!(fresh, controls)
@assert fresh.stages[3].map.theta == B.stages[3].map.theta != 0
(; walk=[i => rule.source for (i, rule) in fresh.stages[1].pairs],
   phi=fresh.stages[2].chains[1].phi, theta=fresh.stages[3].map.theta)
```

With `scale_centering = true` the run samples a widened copy of the map; its
result's `selected_centering` holds the controls it selected, in the shape
`WarmupHMC.reparam_controls` gives them: `(; ordered, layout, stages)` for an
ordered map, `(; composed, fixed, layout, indexed)` for a composed one.

Do not change the components while a sampler uses them.

## Adaptation rules

```@docs
WarmupHMC.CandidateScoringPlan
WarmupHMC.candidate_scoring_losses
WarmupHMC.WindowSelectionPlan
```

## Continuous centering and diagonal adaptation

Pass `centering_schedule=:continuous` to `completion_warmup_mcmc` or
`adaptive_warmup_mcmc`. On each adapting tree, the sampler uses the NUTS
proposal probabilities to fit a diagonal inverse mass and update eligible
scalar centering controls for the next tree. Each control can take any value
in `[0, 1]`. A plain target, or a reparametrized target with
`nonlinear_adapt=false`, goes directly through the diagonal update.
The default schedule is `:window`.

For an adjustable effect, write `x` and `g` for its candidate position and
gradient, and `a` and `b` for their estimated means. A stochastic
Gauss–Newton step fits the control, both means and the log inverse mass
`r` to minimize the weighted mean of
`((x-a)^2 * exp(-r) + (g-b)^2 * exp(r)) / 2`. The inverse mass entry is
`exp(r)`. For the direct scalar map, once the control is installed, its
candidate position and score equal the source position and gradient. The
sampler updates both means from their accumulated moments in that frame and
sets the inverse mass to the ratio of their standard deviations, regularized
by the starting scale. A custom scoring plan gets the same update for every
effect whose candidate position and score it reports as the source position
and gradient at the installed control, checked at the current point after
each tree. For an effect where the plan supplies another proxy, the sampler
keeps the joint fit to those observations. Each step is shortened along its
own direction until it changes `r` by at most 1 and rescales the effect's chart
by at most a factor `e`: with `ℓ` the log scale of the effect's rule at the
current point, a control change `Δc` rescales its source coordinate by
`exp(Δc*ℓ)`, so `|Δc*ℓ| ≤ 1`. A tree whose information on the control is at
rounding level next to the effect's accumulated information, as when the plan
cannot tell the candidates apart, leaves the effect's control and joint fit
unchanged for that tree. Dual averaging carries its count and acceptance history
across updates. Its log step size and running average shift with the geometric
mean change in the diagonal scale factor.

A `CandidateScoringPlan` scores real-valued `PartiallyCentered(c)`. The
direct scalar map has an analytic derivative. Every adapting tree discounts
earlier observations with a 20-tree half-life. Each installation transports
the current physical point and refreshes its full gradient. Shared-parent
gradients include the Jacobian term. Invariant marginals keep their discounted
moments. Changed marginals carry those moments through an affine map estimated
from paired positions and gradients. Dependent cells carry their curvature
through the corresponding old and new Cholesky factors. This transport is
approximate after the first tree. Up to 16 initializer representatives and 16
recent NUTS proposals calibrate it. All trees contribute to the running fit.

Pass `centering_initial_ensemble=(; positions, gradients, source_controls)`.
Columns of both matrices are in starting source coordinates, shared with
`init.position`. Supply full transformed log-density gradients and centeredness
in `ir.pairs` order (empty for a plain target). Before tree 1 the sampler fits
each control on all columns, profiles out both means and the diagonal scale,
and transports every column into the installed frame. Reusing gradients costs
no target calls. Each changed current point needs one fresh gradient.

With `stepsize_adaptation_limit=L`, trees 1 through `L-1` adapt and tree
`L` finalizes step size. Retained draws use the frozen kernel. Results count
`initializer_rows` and `adaptation_trees` separately. Completion counts actual
`gradient_calls`. Checkpoints restore the fit without re-consuming cached rows.

Each chain returns `h = result.centering_handoff`. Rebuild the same model with
`h.ensemble.source_controls` at `source_indices`. An initializer can use
`h.init`, its diagonal `squared_scale`, and the paired source-frame
`h.ensemble.positions` and `gradients`. Another warm-up accepts
`init=h.init, centering_initial_ensemble=h.ensemble`. The handoff also records
`stepsize` and `frozen`. Before any retained draw it contains the current
point. Custom fixed frames expose native `reparam_sources` and may lack a
portable ensemble.

## Centering between NUTS trees

Use `centering_schedule=:online` in `completion_warmup_mcmc` or
`adaptive_warmup_mcmc` for per-chain updates during step-size adaptation.
The default `:window` updates at restarting linear windows.

Each tree contributes one group with the exact NUTS proposal probabilities,
including the root. A failed doubling contributes zero. The online schedule
uses `nonlinear_evidence=:nuts_weighted`. Its `CandidateScoringPlan` reads
borrowed node positions and gradients during traversal, including speculative
nodes. `nonlinear_trajectory_weighting=:stepsize` weights groups by step size.

After three groups, a finite winner must persist for `centering_persistence`
consecutive checks (default 3). An accepted change transports the halo,
refreshes the current gradient, resets the active metric to identity and
restarts dual averaging. All candidate histories and streaks restart because
a parent's source can alter a child's score. A rejected change preserves them.

`centering_max_updates` optionally caps installations. Centering freezes at
the cap or at the start of terminal step-size tuning. The positive
`centering_terminal_buffer` reserves 16 full dual-averaging updates by
default. With a step-size adaptation limit of 96 and one uninterrupted
window, the last eligible installation is after tree 79. Trees 80 through 95
tune the final frame, and tree 96 finalizes the step size. With a limit of
17 or fewer, the default keeps the initial controls from the start. Callers
can reserve fewer updates explicitly. The buffer uses the existing budget.

Each online chain reports `centering_terminal_buffer`, the installation
transition numbers in `centering_installations` and the actual freeze boundary
in `centering_frozen_after`. An interrupted run can report `nothing` for the freeze.
Completion's `gradient_calls` includes frame refreshes.

Use the direct scorer or a `CandidateScoringPlan` with indexed constant
`PartiallyCentered` sources. Whole-window selectors, Markov-chain controls
and two-pass scale centering use `:window`. Resume with the same target,
scoring plan and sampler configuration. Omitting the schedule and its
stabilization settings restores them from the checkpoint.
