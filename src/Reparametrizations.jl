# Generic adaptive nonlinear reparametrization machinery
# Migrated from LocalScalesHMC.jl/julia/reparametrizations.jl

# A `Reparametrization` argument is a constant number or a callable applied to the
# parameter vector: a `Function` or any callable struct.
maybecall(x::Number, args...; kwargs...) = x
maybecall(f, args...; kwargs...) = f(args...; kwargs...)

# What `IndexedReparametrization` accepts as an accessor at construction. The scalar
# transform takes `Real` locations and log-scales, so a constant that is not `Real`
# (or a value that cannot be called) would only fail later, inside the centering or
# its gradient (snag built-an-indexed-3fed939c).
_is_accessor(a) = a isa Real || a isa Function || !isempty(methods(a))

struct DirectCandidateScoring end
const DIRECT_CANDIDATE_SCORING = DirectCandidateScoring()

"""
    CandidateScoringPlan(prepare, score; synchronize! = identity)

A pluggable strategy for scoring reparametrization candidates from online
evidence, attached with
`ReparametrizedProblem(ir, problem, backend; scoring_plan = plan)`.

Every `ReparametrizedProblem` has a plan — the public `nothing` default resolves
to an internal direct-scoring plan. Passing one therefore replaces a strategy
rather than enabling one. Declining a pair is not the same as having no plan:
`score` returning `nothing` restores the direct scoring formula for that pair,
but attaching any custom plan already determines the evidence source, so a plan
that declines every pair is still not equivalent to the default.

# Callbacks

`prepare(ir, position, gradient)` runs once per online evidence observation and
returns a transient frame. The frame is opaque to WarmupHMC and is passed
unchanged to every `score` call arising from that observation, so it is where
work shared across candidates belongs rather than being repeated per pair.
With a [`ComposedReparametrization`](@ref), `prepare` receives its indexed map;
`synchronize!` receives the complete composition.

`score(frame, pair_number, idx, reparametrization, candidate)` returns
`(ljac, position, gradient)` for `candidate`, where `ljac` is the log-Jacobian
term in `logdensity(rp, x) == ljac + logdensity(problem, y)`. `pair_number` is
the pair's one-based position in `ir.pairs`; `idx` is that pair's source-vector
coordinate selector. Returning `nothing` instead delegates that one pair to
direct scoring; the choice is per pair, so a plan may score only the pairs it
has an opinion about.

`synchronize!(ir)` runs DURING construction — inside `ReparametrizedProblem`'s
inner constructor, ahead of `new`, so the problem does not exist yet and `ir` is
all a plan can reach — then after every winner commit, and when a checkpoint
source is restored. Those are the points at which `ir` may have changed
underneath a plan holding derived state. The default `identity` is correct for
a stateless plan.

# Scale-dependent candidates

With `scale_centering = true` ([`adaptive_warmup_mcmc`](@ref),
[`completion_warmup_mcmc`](@ref)), the call samples a copy of the problem that
shares this plan. In that copy, every pair whose log-scale is read from a
callable can take a [`ScaleCentered`](@ref) source. A plan then receives:

* `ScaleCentered` candidates in `score`. The first window scores the eleven
  constants. At each restarting window, WarmupHMC places eleven midpoints for
  the next window on the log-scales of the pool it retained, and the pair
  scores those midpoints. A pair whose log-scale did not vary over that pool
  scores the constants again. When pass 1 reaches `n_draws`, WarmupHMC selects
  once more on the evidence of the last window, as a restarting window would,
  and that frame is the one pass 2 keeps.
* `ScaleCentered` values of `reparametrization.source` in `score`, and in the
  pairs `synchronize!` sees. `synchronize!` runs on the copy when it is built
  and after each winner commit. When the call ends, it runs once more on the
  caller's problem, whose pairs the call did not change.

[`centering_at`](@ref)`(c, ℓ)` evaluates a candidate or a source at the
observation's log-scale `ℓ`, with the same formula the map uses. Returning
`nothing` for a `ScaleCentered` candidate hands it to WarmupHMC's own score, as
for any other candidate. A pair built with a `ScaleCentered` source gets
midpoints at restarting windows in the same way, without `scale_centering`.

# Evidence source

A custom plan interprets `nonlinear_evidence=:linear_pool` as online
all-good-leaf evidence; it never replays the retained linear pool.
With `centering_schedule=:online` the evidence is `:nuts_weighted`.
Callbacks consume borrowed node vectors during tree construction and may
score speculative nodes. The sampler discards a failed doubling and clears
all accumulated scores after a successful control installation.

# Checkpoints

Checkpoint payloads are `Serialization`-based and deliberately exclude the
log-density and the scoring plan, so a plan does not survive a checkpoint. The
marker is compared on restore and a mismatch is an error in either direction:
restoring a plan-recorded run without attaching one, and restoring a
default-recorded run with a plan attached, both fail loudly rather than falling
back. A silent fallback would resume a different problem than the one recorded
while looking like a successful restore.

See [`ReparametrizedProblem`](@ref) for the wrapper this attaches to, and
[`candidate_scoring_losses`](@ref) for the criterion and the supported ways to
inspect its loss curve.
"""
struct CandidateScoringPlan{P,S,Y}
    prepare::P
    score::S
    synchronize!::Y
end
CandidateScoringPlan(prepare, score; synchronize! = identity) =
    CandidateScoringPlan(prepare, score, synchronize!)

# The default rule has no state of its own; an `OrderedReparametrization`'s
# custom stages synchronize their own plans at the same points.
_synchronize_scoring!(::DirectCandidateScoring, ir) = _synchronize_stage_plans!(ir)
_synchronize_scoring!(plan::CandidateScoringPlan, ir) =
    (plan.synchronize!(ir); ir)
_synchronize_stage_plans!(ir) = ir
_has_ordered_stages(ir) = _indexed_map(ir) isa OrderedReparametrization

"""
    WindowSelectionPlan(select!; synchronize! = identity)

A pluggable rule that CHOOSES a reparametrizer's controls at every restarting
warm-up window, attached with
`ReparametrizedProblem(ir, problem, backend; scoring_plan = plan)`.

It replaces the candidate grid and its position-gradient criterion entirely.
WarmupHMC keeps the rest of the window lifecycle: collecting evidence,
transporting the retained pool and the active point into the newly selected
coordinates, the metric update that follows, and checkpointing. Unlike a
[`CandidateScoringPlan`](@ref), a selection plan also works with reparametrizers
that are not an [`IndexedReparametrization`](@ref) (see *Custom
reparametrizers* below).

# Callbacks

`select!(ir, positions, gradients)` runs at a restarting window boundary. The
columns of `positions` and `gradients` are equally weighted sampler states in
the CURRENT source coordinates of `ir` (read-only; see *Evidence*). It may
update `ir`'s controls in place and returns `true` if it did, in which case the
evidence and the active point are transported into the new coordinates, or
`false` to keep the current ones.

`synchronize!(ir)` has the same role and call points as for a
[`CandidateScoringPlan`](@ref).

# Evidence

With `nonlinear_evidence = :linear_pool` (the default) the evidence is the
retained pool itself (at most `recording_target` states). With
`:all_good_leaves` or `:nuts_weighted` it is `recording_target` states drawn
with replacement from every NUTS leaf of the window, each leaf with probability
proportional to the weight WarmupHMC's own scoring gives it
(`nonlinear_trajectory_weighting` included), so repeated columns are expected.
Unlike a scoring plan, a selection plan never remaps `:linear_pool`.

# Custom reparametrizers

Besides `IndexedReparametrization`, any `WarmupHMC.AbstractReparametrization`
can be adapted by a selection plan if it implements:

* `WarmupHMC.with_logabsdet_jacobian!(y, ir, x) -> (ljac, y)`, the source-to-target
  map and its log-Jacobian (this runs under AD on every gradient evaluation);
* `InverseFunctions.inverse(ir)`, an `AbstractReparametrization` computing the
  target-to-source map in the same way;
* `WarmupHMC.reparam_controls(ir)`, a serializable COPY of the current controls,
  and `WarmupHMC.restore_reparam_controls!(ir, controls)`, which writes such a
  value back and throws if it cannot belong to `ir`;
* optionally `WarmupHMC.snapshot_reparametrization(ir)`, an independent copy
  with the same controls (default `deepcopy`).

# Checkpoints

The plan itself is not serialized; re-attach it on resume, as for a scoring
plan. The controls are written under the payload's `reparam_sources` key.
"""
struct WindowSelectionPlan{S,Y}
    select!::S
    synchronize!::Y
end
WindowSelectionPlan(select!; synchronize! = identity) =
    WindowSelectionPlan(select!, synchronize!)

_synchronize_scoring!(plan::WindowSelectionPlan, ir) =
    (plan.synchronize!(ir); ir)

# An ordered map selects every stage itself: its indexed stages by the default
# rule, each `AdaptiveStage` by the plan it carries.
_check_scoring_target(plan, ir) = nothing
_check_scoring_target(plan::Union{CandidateScoringPlan,WindowSelectionPlan}, ir) =
    _has_ordered_stages(ir) && throw(ArgumentError(
        "an OrderedReparametrization selects its indexed stages with WarmupHMC's candidate " *
        "rule and each AdaptiveStage with its own WindowSelectionPlan; attach no " *
        "scoring_plan to its ReparametrizedProblem (got a $(nameof(typeof(plan))))"))

"""
    ReparametrizedProblem(reparametrizer, problem, ad_backend=nothing; scoring_plan=nothing)

Wrap a LogDensityProblems target with a coordinate map from sampler coordinates
(source) to the model's coordinates (target). The transformed density includes
the map's log-Jacobian. Supply an [`IndexedReparametrization`](@ref), an
[`OrderedReparametrization`](@ref) of adaptive stages, either one composed with a
fixed model map ([`ComposedReparametrization`](@ref)), or a custom reparametrizer
controlled by a [`WindowSelectionPlan`](@ref).

The inner target supplies its own gradient. `ad_backend` differentiates the map
and Jacobian through DifferentiationInterface; load the implementing AD package
as well. For Enzyme, load Enzyme and pass `AutoEnzyme()`. The gradient is taken
at a `Vector`: a position of another vector type, such as a column view of a
matrix of draws, is copied into one first, and its gradient is a `Vector`. The
two-argument constructor supports log-density evaluation but does not provide a
sampling gradient. An empty indexed map is the identity and has no controls to
adapt.

`scoring_plan` accepts a [`CandidateScoringPlan`](@ref) or
[`WindowSelectionPlan`](@ref). The default uses WarmupHMC's candidate rule. An
`OrderedReparametrization` takes none: its stages carry their own selection.
A custom plan is not serialized; reconstruct the same strategy when resuming a
checkpoint. Its presence is checked during restoration.

Adaptive and cooperative sampling return `posterior_position` in the inner
model's coordinates, including when `nonlinear_adapt=false`. Do not transform
those returned positions again. Other working arrays retain sampler coordinates.
See [Reparametrization](@ref) for construction and coordinate conventions.
"""
struct ReparametrizedProblem{R,P,B,S}
    reparametrizer::R
    problem::P
    ad_backend::B
    scoring_plan::S
    function ReparametrizedProblem(r::R, p::P, b::B, scoring::S) where {R,P,B,S}
        _check_scoring_target(scoring, r)
        _refuse_unsafe_scale_dependent_chains(r, b)
        _synchronize_scoring!(scoring, r)
        new{R,P,B,S}(r, p, b, scoring)
    end
end
_resolve_candidate_scoring(::Nothing) = DIRECT_CANDIDATE_SCORING
_resolve_candidate_scoring(plan::CandidateScoringPlan) = plan
_resolve_candidate_scoring(plan::WindowSelectionPlan) = plan
ReparametrizedProblem(r, p, b; scoring_plan=nothing) =
    ReparametrizedProblem(r, p, b, _resolve_candidate_scoring(scoring_plan))
ReparametrizedProblem(r, p; scoring_plan=nothing) =
    ReparametrizedProblem(r, p, nothing; scoring_plan)
reparametrizer(p::ReparametrizedProblem) = p.reparametrizer
reparametrizer(p::WrappedLogDensityProblem) = reparametrizer(parent(p))
reparametrizer(::Any) = IndexedReparametrization([])
candidate_scoring_plan(p::ReparametrizedProblem) = p.scoring_plan
candidate_scoring_plan(p::WrappedLogDensityProblem) = candidate_scoring_plan(parent(p))
candidate_scoring_plan(::Any) = DIRECT_CANDIDATE_SCORING
_has_custom_candidate_scoring(p) = !(candidate_scoring_plan(p) isa DirectCandidateScoring)
_synchronize_scoring!(p) = _synchronize_scoring!(candidate_scoring_plan(p), reparametrizer(p))
LogDensityProblems.capabilities(::Type{<:ReparametrizedProblem{R,P}}) where {R,P} = LogDensityProblems.capabilities(P)
LogDensityProblems.dimension(p::ReparametrizedProblem) = LogDensityProblems.dimension(p.problem)
LogDensityProblems.logdensity(p::ReparametrizedProblem, x::AbstractVector) = begin
    ljac, y = p.reparametrizer(x)
    ljac + LogDensityProblems.logdensity(p.problem, y)
end
LogDensityProblems.logdensity_and_gradient(p::ReparametrizedProblem, x::AbstractVector) = begin
    # Differentiate only through the reparametrization, not through the inner problem.
    # The inner problem (e.g. BridgeStan) provides its own gradients via FFI.
    _logdensity_and_gradient_reparam(p, _gradient_point(x))
end
# Differentiate at a plain `Vector`, as the halo transport does. At a view, such as
# a column of a pool or of a matrix of draws, the AD pass would differentiate the
# view itself: Enzyme's shadow of a `SubArray` is a view into a zeroed copy of its
# whole parent, so every gradient cost time and memory in the size of the parent
# and returned that copy (snag `reparametrized-g-af31aa45`); the Enzyme extension's
# pairwise pass takes only a `Vector`. The objective reads only the position's
# entries, so the gradient at the copy is the gradient at the view. The samplers
# pass `Vector`s, which are not copied.
_gradient_point(x::Vector) = x
_gradient_point(x::AbstractVector) = collect(x)
"""
    WarmupHMC._logdensity_and_gradient_reparam(p::ReparametrizedProblem, x)

The gradient of a [`ReparametrizedProblem`](@ref); see that docstring for the
user-facing contract.

Differentiate ONLY through the reparametrization transform (pure Julia) and reuse
the inner problem's own `logdensity_and_gradient` — which may be an FFI call
(BridgeStan) that no Julia AD backend could differentiate through anyway.

    L(x)   = ljac(x) + ld(y(x))
    ∂L/∂x  = ∂ljac/∂x + (∂y/∂x)' ∂ld/∂y

`∂ld/∂y` comes from the inner problem; the rest comes from AD over the transform.
The trick is that the whole right-hand side is the gradient of the SCALAR
`x -> ljac(x) + dot(g_y, y(x))` with `g_y` frozen at its value at the current `y`
— one reverse pass, not a full Jacobian. Freezing `g_y` is exactly what makes
that identity hold: it is a constant of the differentiation, not a function of
`x_`.

Because the objective is built by applying the block's own `args` closures to the
AD-traced `x_` (see [`Reparametrization`](@ref) and `reparam_rargs`), a location
or log-scale that depends on other parameters is differentiated through as well —
the chain-rule term through `∂args/∂x` is picked up automatically, and no
accessor has to be told about it. A closure that captures a value instead of
reading it from `x_` is a genuine constant and contributes nothing, which is the
intended meaning of a fixed centering.

Cost per gradient evaluation: one inner `logdensity_and_gradient`, one extra
forward evaluation of the transform, and one AD pass over it. This is the
gradient hot path, so the accessor closures inside each `Reparametrization` have
to be AD-friendly.

The AD pass is [`_reparam_gradient`](@ref), which an extension may specialize.
"""
function _logdensity_and_gradient_reparam(p::ReparametrizedProblem, x::AbstractVector)
    ljac, y = p.reparametrizer(x)
    ld, g_y = LogDensityProblems.logdensity_and_gradient(p.problem, y)
    ljac + ld, _reparam_gradient(p.ad_backend, p.reparametrizer, x, y, g_y)
end

"""
    WarmupHMC._reparam_gradient(backend, reparametrizer, x, y, g_y)

The gradient in `x` of `_reparam_objective(x, reparametrizer, g_y)`, i.e. of
`ljac(x) + dot(g_y, y(x))`. `y` is `reparametrizer`'s image of `x`, which the
caller has already computed; it is read, never written.

This method differentiates the whole transform in one pass and ignores `y`.
With a reverse-mode `AutoEnzyme` backend and an
[`IndexedReparametrization`](@ref), the Enzyme extension differentiates it pair
by pair instead, in reverse pair order, and a run of pairs that share accessor
work (see [`SharedAccessor`](@ref)) in one call. Pairs whose source and target
centerings are equal take no call. The result agrees to rounding: a coordinate
that several pairs read may sum their contributions in a different order. The
pair loop before runs allocated for every accessor call in one pass (about 770
bytes per pair on a correlated random-effect block, snag
`find-reparametri-e2a5b2a7`); the run-wise map allocates a few working vectors in
one pass on that block, and pair by pair Enzyme allocates only the result and
two working vectors, plus the derivative of each run's shared values.
"""
_reparam_gradient(backend, reparametrizer, x, y, g_y) =
    last(value_and_gradient(_reparam_objective, backend, x,
                            Constant(reparametrizer), Constant(g_y)))

# The objective is a TOP-LEVEL function taking its non-differentiated operands as
# `Constant` contexts, not a closure capturing them. Enzyme differentiates the
# callable itself, so a closure over the freshly allocated `g_y` is a callable
# holding mutable data and Enzyme cannot prove it read-only:
#
#     EnzymeMutabilityException: Function argument passed to autodiff cannot be
#     proven readonly.
#
# `AutoEnzyme(; function_annotation = Enzyme.Const)` silences that by marking the
# callable inactive, and that is how callers had to spell the backend. But
# `function_annotation` is a property of the WHOLE backend, so the workaround for
# this one site taxed every gradient. Passing the operands as `Constant` contexts
# instead leaves nothing mutable on the callable, so a bare `AutoEnzyme()` works.
# What the three spellings cost is measured in
# `bench/research/results/annotation_sweep.json` (5 rounds, backend order
# rotated); figures are deliberately not copied here. A single funnel
# measurement once put `Const` at ~1.7x bare; the rotated sweep did not
# replicate it. `Const` stays accepted and is still correct.
#
# Deliberately NOT `prepare_gradient`d. A cached preparation was measured under
# Enzyme and is a wash (1.14x either way, sign flipping with dimension) while
# costing +160 B/gradient just to reach the cache, so the cache buys nothing and
# adds a lifetime to reason about.
_reparam_objective(x_, reparametrizer, g_y) = begin
    ljac_, y_ = reparametrizer(x_)
    ljac_ + dot(g_y, y_)
end

# --- Abstract reparametrization interface ---

abstract type AbstractReparametrization end
(t::AbstractReparametrization)(x) = with_logabsdet_jacobian!(copy(x), t, x)
with_logabsdet_jacobian!(Y::AbstractMatrix, t, X::AbstractMatrix) = begin
    map(eachcol(Y), eachcol(X)) do y, x
        with_logabsdet_jacobian!(y, t, x)[1]
    end, Y
end

"""
    Reparametrization(target, source, args...)

One coordinate's rule: map that coordinate's value from `source` coordinates into
`target` coordinates. Both are [`PartiallyCentered`](@ref).

* `target` is the parametrization the wrapped problem is written in. It is FIXED
  — warm-up never touches it.
* `source` is the parametrization the sampler works in. Warm-up REPLACES it at
  every restarting window (see [`PartiallyCentered`](@ref)).

Construct both with the same centering to start the sampler in the model's own
parametrization and let warm-up move it from there.

`args` are the extra arguments the centerings need — for [`PartiallyCentered`](@ref)
exactly two, the location and the log-scale, in that order. Each is either a
constant number or a callable (a `Function` or a callable struct) applied to the
whole parameter vector, so `x -> x[9]` reads the location off coordinate 9 and
`0.` pins it to zero. A log-scale may combine several coordinates, as in a scale
mixture `beta = s(θ) * z` whose `log(s(θ))` the callable computes.

A callable struct need not subtype `Function` (from WarmupHMC 0.2.15; before it,
one that did not was silently used as a constant). A constant must be `Real`:
[`IndexedReparametrization`](@ref) rejects an argument that is neither a `Real`
nor callable at construction. Mixing constants and callables within ONE rule is
fine; across the pairs of one `IndexedReparametrization`, see its concrete-type
requirement.

Within an [`IndexedReparametrization`](@ref), the callables read a coordinate
that an EARLIER pair transforms at its model (`target`) value, and every other
coordinate at the sampler's value; see that docstring for the order rule. So a
nested block's location such as `x -> x[mu] + exp(x[log_tau]) * x[parent]` is
centred on the parent's model value, whatever centering the parent's own pair
currently has. They also run under AD on every gradient evaluation (see
[`ReparametrizedProblem`](@ref)), so keep them cheap and type-generic — index,
arithmetic, `exp`/`log`, not `Float64`-annotated code or anything that mutates.

`InverseFunctions.inverse` returns the same rule with `target` and `source`
swapped.

`PartiallyCentered` and the scalar transform come from
ReparametrizableDistributions. This constructor converts real-valued centering
controls to floating point, preserving an existing floating-point type, so
adaptation can write fitted values back into the same pairs vector. The scalar
`PartiallyCentered` constructor itself keeps its supplied type. By default,
each restarting warm-up window scores 11 candidates from zero to one in the
source control's floating-point type and updates the source centering; the target
remains fixed. See [`CandidateScoringPlan`](@ref) and [`WindowSelectionPlan`](@ref)
for custom scoring and selection.

See [Reparametrization](@ref) for an executed construction example.
"""
struct Reparametrization{T,S,A}
    target::T
    source::S
    args::A
    function Reparametrization(target, source, args...)
        target, source = _adaptable_centering(target), _adaptable_centering(source)
        new{typeof(target),typeof(source),typeof(args)}(target, source, args)
    end
    # A rule whose `source` field admits more than its current value's type, as
    # in an `IndexedReparametrization` whose pairs can take a `ScaleCentered`
    # source (`_widen_sources`).
    Reparametrization{T,S,A}(target, source, args::A) where {T,S,A} = new{T,S,A}(target, source, args)
end
# Writing a rule into a vector of rules whose `source` field is wider converts it.
Base.convert(::Type{Reparametrization{T,S,A}}, r::Reparametrization) where {T,S,A} =
    Reparametrization{T,S,A}(r.target, r.source, r.args)
InverseFunctions.inverse((;target, source, args)::Reparametrization) = Reparametrization(source, target, args...)
# The rule's arguments at `x`: an accessor computation that the location and the
# log-scale share is evaluated once (`_pair_frames`, below).
reparam_rargs(r::Reparametrization, xi, x) = _framed_rargs(r, xi, _pair_frames(r, x))
reparam_rargs(r::Reparametrization, xi, gi, x) = _framed_rargs(r, xi, gi, _pair_frames(r, x))
reparam(r::Reparametrization, xi, x) = reparam(r.target, reparam_rargs(r, xi, x)...)
reparam(r::Reparametrization, xi, gi, x) = reparam(r.target, reparam_rargs(r, xi, gi, x)...)

"""
    ScaleCentered(midpoint)

A partial centering whose degree follows the coordinate's own scale. Where the
pair's log-scale is `ℓ`, it is [`PartiallyCentered`](@ref)`(c(ℓ))` with

    c(ℓ) = 1 / (1 + exp(-2 (ℓ - midpoint))) = τ² / (τ² + exp(2 midpoint)),   τ = exp(ℓ),

so the coordinate is centred where its scale is large compared with
`exp(midpoint)` and non-centred where it is small. For a normal–normal level
whose coordinate the data inform with variance s², `c(ℓ)` is the optimal partial
centering at EVERY scale when `exp(midpoint) = s` (Papaspiliopoulos, Roberts and
Sköld, 2007); a constant `PartiallyCentered(c)` is optimal at one scale only, so
a scale whose posterior spans orders of magnitude keeps a funnel at one end.

Given the location and the log-scale, the map is affine in the coordinate, so an
[`IndexedReparametrization`](@ref) stays triangular: the log-Jacobian is
`ℓ (target.c - c(ℓ))`, and the gradient differentiates through `c(ℓ)`.

[`adaptive_warmup_mcmc`](@ref)`(rng, lpdf; scale_centering = true)` selects it
for every pair whose log-scale is read from a callable; default warm-up selects
it only for a pair built with a `ScaleCentered` source. At a restarting window,
such a pair, if its log-scale varies over the retained pool, scores eleven
midpoints spanning the pool's log-scales, `range(m - 2s - 2, m + 2s + 2, 11)`
with `m` and `s` the mean and standard deviation of the pair's log-scale over
the pool, by the default criterion (see [`PartiallyCentered`](@ref)), in place
of the eleven constant centerings; the midpoints at either end are a constant
`c ≈ 0` or `c ≈ 1` over the pool. Otherwise a `ScaleCentered` source is kept
and a constant one scores the constants. With `nonlinear_adapt = false` a
`ScaleCentered` source is a fixed centering like any other.

Some evidence is scored as it streams in: that of a
[`CandidateScoringPlan`](@ref) and of `nonlinear_evidence = :all_good_leaves`
or `:nuts_weighted`. Its candidates must exist before the window's first draw.
So a window scores the midpoints placed on the pool that the previous
restarting window retained. The first window, which has no such pool, scores
what the source scores without midpoints. [`centering_at`](@ref) gives the
constant centering a candidate applies at a given log-scale.
"""
struct ScaleCentered{T<:Real}
    midpoint::T
end
const _AnyCentering = Union{PartiallyCentered,ScaleCentered}
_adaptable_centering(c) = c
_adaptable_centering(c::PartiallyCentered{<:Real}) = PartiallyCentered(float(c.c))
_adaptable_centering(c::ScaleCentered) = ScaleCentered(float(c.midpoint))
_centering_control(c::PartiallyCentered) = c.c
_centering_control(c::ScaleCentered) = c.midpoint

"""
    centering_at(centering, log_scale)

The constant [`PartiallyCentered`](@ref) that `centering` applies where its
pair's log-scale is `log_scale`. A `PartiallyCentered` is returned unchanged.
For [`ScaleCentered`](@ref)`(midpoint)` the result is

    PartiallyCentered(1 / (1 + exp(-2 (log_scale - midpoint))))

which is the `c(ℓ)` of `ScaleCentered`'s docstring. This is the formula the map
itself applies.

A [`CandidateScoringPlan`](@ref) can receive `ScaleCentered` candidates and
sources under `scale_centering = true` (see [`adaptive_warmup_mcmc`](@ref)). It
scores them by evaluating `centering_at(candidate, ℓ).c` at the log-scale `ℓ`
of each observation, instead of writing the logistic out again. The function
is generic in the type of `log_scale`, so it can be evaluated under AD.
"""
centering_at(c::PartiallyCentered, log_scale) = c
centering_at(c::ScaleCentered, log_scale) =
    PartiallyCentered(logistic(2 * (log_scale - c.midpoint)))
# The scalar map of ReparametrizableDistributions at the centerings in effect
# there. It treats the location and log-scale as fixed, as for constant
# centerings: dependence on other coordinates, here also through `c(ℓ)`, is the
# AD pass's, never this formula's.
reparam(target::ScaleCentered, source::_AnyCentering, x::Real, loc::Real, log_scale::Real) =
    reparam(centering_at(target, log_scale), centering_at(source, log_scale), x, loc, log_scale)
reparam(target::PartiallyCentered, source::ScaleCentered, x::Real, loc::Real, log_scale::Real) =
    reparam(target, centering_at(source, log_scale), x, loc, log_scale)
reparam(target::ScaleCentered, source::_AnyCentering, x::Real, g::Real, loc::Real, log_scale::Real) =
    reparam(centering_at(target, log_scale), centering_at(source, log_scale), x, g, loc, log_scale)
reparam(target::PartiallyCentered, source::ScaleCentered, x::Real, g::Real, loc::Real, log_scale::Real) =
    reparam(target, centering_at(source, log_scale), x, g, loc, log_scale)

"""
    SharedAccessor(f, index, stage = 1)

A location or log-scale accessor that reads element `index` of `f(x)`:
`SharedAccessor(f, i)(x) == f(x)[i]`. Use it when many coordinates take their
location or log-scale from one computation, such as a vector of locations a
model computes in one pass, so that the computation runs once per vector instead
of once per coordinate.

Within an [`IndexedReparametrization`](@ref), consecutive pairs in increasing
index order whose accessors read the same `f` (`===`) at the same `stage` form a
run, and WarmupHMC evaluates `f` once for all of them, on every path: the map and
its inverse, the gradient, the transport of retained states to new centerings,
and centering selection. A plain accessor that is the same object in consecutive
pairs, such as one rule reused for every pair of a block, is shared in the same
way without this wrapper. A location and a log-scale that read one `f` share its
evaluation, so one joint computation can serve both: an `f(x)` that
returns `[locations; log_scale]`, read with `SharedAccessor(f, i)` and
`SharedAccessor(f, n + 1)`. `index` is anything `f(x)` can be indexed with, so
`f` may instead return a frame of endpoint arrays read with
`CartesianIndex(family, element)`. Several blocks whose pairs all read one such `f`
form one run, so work they share, such as a common log-scale, also runs once;
with a function per block it runs once per block. The accessors of a
[`MarkovChain`](@ref) that read one `f` share its evaluation the same way, once
per chain.

The shared value is computed where its run of pairs starts, so `f` must not read
the coordinates of the pairs in its own run. It reads the coordinates of earlier
runs at their model values (see [`IndexedReparametrization`](@ref)).

`stage` splits one `f` into ordered runs for a nested hierarchy. Give the parent
level's pairs stage 1 and the pairs centred on it stage 2: `f` is then evaluated
once for each stage, the second time after the parent level has been mapped, so
the child locations it computes read the parents' model values. Without stages,
both levels would form one run, and the child locations would read coordinates
of their own run.

Called on its own, a `SharedAccessor` computes `f(x)` in full, so code that
calls accessors directly, such as a [`CandidateScoringPlan`](@ref), keeps
working unchanged.
"""
struct SharedAccessor{F,I}
    f::F
    index::I
    stage::Int
end
SharedAccessor(f, index) = SharedAccessor(f, index, 1)
(a::SharedAccessor)(x) = a.f(x)[a.index]

# --- Runs of pairs that share accessor work ---------------------------------------
#
# Every path that walks the pairs evaluates their accessors once per RUN: a maximal
# sequence of consecutive pairs, in strictly increasing index order, whose accessors
# agree position by position on what they compute (`_share_key`). Accessors applied
# to the whole vector once per pair cost O(N) each, so N pairs sharing one O(N)
# location made every map, gradient, transport and selection O(N^2) (snag
# `use-the-public-i-0660224b`).
#
# The run's shared values ("frames") are evaluated once per run, on the MODEL
# frame as far as the runs before it: every coordinate an earlier run transforms
# at its model value, every other one at the sampler's value. The forward map
# reads its output vector where the run starts, which holds exactly that. The
# inverse reads the model point itself, which agrees on everything a run may
# read: earlier runs' model values and the coordinates no pair transforms. A
# run's frames must not read its own coordinates or a later run's, where the two
# differ. So every frame is a function of the model point alone, and centering
# one block never moves the coordinates of a block centred on it (snag
# `indexedreparamet-1e1f6ef7`). A run of one pair is the per-pair evaluation.
# Increasing indices keep each coordinate in a run once, so the seed and pool
# updates of a run can be made together.
_share_key(a) = a
_share_key(a::SharedAccessor) = (a.f, a.stage)
_frame(a, x) = maybecall(a, x)
_frame(a::SharedAccessor, x) = a.f(x)
_read_frame(a, frame) = frame
_read_frame(a::SharedAccessor, frame) = frame[a.index]

_keys_match(a::NTuple{N,Any}, b::NTuple{N,Any}) where {N} =
    all(map((p, q) -> _share_key(p) === _share_key(q), a, b))
_keys_match(a, b) = false
_shares_work(a::Reparametrization, b::Reparametrization) = _keys_match(a.args, b.args)
_shares_work(a, b) = false
_index_follows(a::Integer, b::Integer) = a < b
_index_follows(a, b) = false
# Whether `next` continues the run that `previous` belongs to.
_continues_run(previous::Pair, next::Pair) =
    _index_follows(first(previous), first(next)) && _shares_work(last(previous), last(next))
# The last pair of the run starting at `i`, and the first of the run ending at `j`.
function _run_end(pairs, i, stop=lastindex(pairs))
    j = i
    while j < stop && _continues_run(pairs[j], pairs[j + 1])
        j += 1
    end
    j
end
function _run_start(pairs, j, start=firstindex(pairs))
    i = j
    while i > start && _continues_run(pairs[i - 1], pairs[i])
        i -= 1
    end
    i
end

# --- One evaluation per accessor computation within a rule ------------------------
#
# A location and a log-scale that compute the same thing (the same accessor, or
# `SharedAccessor`s over one `f`) share one frame, so a joint computation of both,
# such as an `f(x)` returning `[locations; log_scales]`, runs once per run of
# pairs (snag `centering-evalua-54d5e611`). Pairs of several blocks that read their
# endpoints from one such function form one run, so the function runs once for all
# of them. Positions whose share keys have different types are told apart at
# compile time.
_same_work(a, b) = a === b
@inline _find_frame(a, x, ::Tuple{}, ::Tuple{}) = _frame(a, x)
@inline _find_frame(a, x, ref::Tuple, frames::Tuple) =
    _same_work(_share_key(a), _share_key(first(ref))) ? first(frames) :
    _find_frame(a, x, Base.tail(ref), Base.tail(frames))
# The frames of `args` at `x`, each one taken from an earlier position of `args`
# that computes the same thing, and evaluated otherwise.
@inline _collect_frames(::Tuple{}, x, ref::Tuple, frames::Tuple) = ()
@inline function _collect_frames(args::Tuple, x, ref::Tuple, frames::Tuple)
    a = first(args)
    frame = _find_frame(a, x, ref, frames)
    (frame, _collect_frames(Base.tail(args), x, (a, ref...), (frame, frames...))...)
end

# A rule's shared values at `x`, and the rule evaluated from them. A pair value
# that is not a `Reparametrization` keeps reading the vector itself.
@inline _pair_frames(value::Reparametrization, x) = _collect_frames(value.args, x, (), ())
_pair_frames(value, x) = x

# The same frames from a sharing pattern decided beforehand: position `p` reuses
# the frame of position `P[p]`, or evaluates its own where that is 0. Under
# Enzyme, the runtime comparison of `_collect_frames` costs the reverse pass about
# a tenth of a gradient on a run of 4,096 pairs (positions whose keys share a
# type, as RKPPL's do), so the Enzyme extension decides the pattern outside the
# differentiated objective and passes it as a type.
_share_pattern(value::Reparametrization) = _share_pattern(value.args)
_share_pattern(value) = ()
_share_pattern(args::Tuple) = ntuple(length(args)) do p
    for q in 1:p-1
        _same_work(_share_key(args[q]), _share_key(args[p])) && return q
    end
    0
end
@generated function _frames_by(args::Tuple, x, ::Val{P}) where {P}
    names = [Symbol(:frame, p) for p in eachindex(P)]
    assignments = [:($(names[p]) = $(P[p] == 0 ? :(_frame(args[$p], x)) : names[P[p]]))
                   for p in eachindex(P)]
    :(begin $(assignments...); ($(names...),) end)
end
_patterned_frames(value::Reparametrization, x, pattern::Val) = _frames_by(value.args, x, pattern)
_patterned_frames(value, x, pattern::Val) = x

# --- Identity pairs ---------------------------------------------------------------
#
# A pair whose source and target centerings are equal maps its coordinate to
# itself with a zero log-Jacobian, whatever its location and log-scale, so it
# evaluates no accessor on the map, the inverse, the gradient or the transport,
# and a run of such pairs evaluates no frames. Scoring still evaluates them: its
# candidates differ from the source.
_is_identity(value::Reparametrization) = _same_centering(value.target, value.source)
_is_identity(value) = false
_same_centering(target::PartiallyCentered, source::PartiallyCentered) = target.c == source.c
_same_centering(target::ScaleCentered, source::ScaleCentered) = target.midpoint == source.midpoint
_same_centering(target, source) = false
# The first pair in `i:j` that is not an identity, or `j + 1`.
function _first_moved(pairs, i, j)
    k = i
    while k <= j && _is_identity(last(pairs[k]))
        k += 1
    end
    k
end

_framed_rargs((;source, args)::Reparametrization, xi, frames) =
    (source, xi, map(_read_frame, args, frames)...)
_framed_rargs((;source, args)::Reparametrization, xi, gi, frames) =
    (source, xi, gi, map(_read_frame, args, frames)...)
_framed_rargs(value, xi, gi, x) = reparam_rargs(value, xi, gi, x)
_reparam_framed(r::Reparametrization, xi, frames) = reparam(r.target, _framed_rargs(r, xi, frames)...)
_reparam_framed(r::Reparametrization, xi, gi, frames) = reparam(r.target, _framed_rargs(r, xi, gi, frames)...)
_reparam_framed(value, xi, x) = reparam(value, xi, x)
_reparam_framed(value, xi, gi, x) = reparam(value, xi, gi, x)

"""
    IndexedReparametrization(pairs; chains = ())

A vector of `index => Reparametrization(...)` pairs for a
[`ReparametrizedProblem`](@ref). Each index identifies one scalar coordinate in
the unconstrained position vector. Unlisted coordinates pass through unchanged;
the wrapper sums the maps' log-Jacobians. An empty vector applies no map and does
not infer a model's hierarchy.

`chains` adds latent Markov chains, a vector or tuple of [`MarkovChain`](@ref)s,
whose states warm-up centres per time step. A coordinate is a state of at most
one chain and takes no pair then. Pair accessors should not read chain states:
the map evaluates the chains before the pairs, but centering selection reads
chain states at their sampler coordinates. A vector of chains needs a concrete element type; chains
of different accessor types go in a tuple.

Warm-up replaces each pair's source centering in place. Independent adaptive
chains need independent problem state; the vector-of-RNGs overload copies a
shared problem, whereas a caller-supplied vector of problems is used as given.
The cooperative sampler shares a reparametrization across its chains and refits
it from pooled evidence.

Build the pairs deterministically in the same order and with the same length
when resuming. Checkpoint controls are restored positionally, so a matching
model dimension does not establish that a reordered map is compatible.

The pairs are applied in order, and the order is the dependency order. A
location or log-scale accessor may read any coordinate that no pair transforms,
and the coordinate of any EARLIER pair, which it reads at that pair's model
(`target`) value. It must not read the coordinate of its own pair, of a pair in
its own run (see below), or of a later pair. So a nested hierarchy lists the
parent level before the levels centred on it, and a child's location written
in the model's own terms, such as `x -> x[mu] + exp(x[log_tau]) * x[parent]`,
reads the parent's model value. The model point of every coordinate is then a
function of the sampler's coordinates through each pair's own centering only:
re-centering a parent does not change what a child's sampler coordinate means,
and the per-coordinate candidate scoring stays exact.

The vector must retain a concrete rule type. Mixing constants and differently
typed closures across pairs can widen that type and is rejected at construction.
Closures created at one source location, for example in a comprehension, share a
type. For heterogeneous blocks, one callable struct can represent either a
coordinate lookup or a constant; the [Reparametrization](@ref) guide executes
that construction. Every accessor argument must be a `Real` or callable.

Accessors are evaluated once per run of pairs that share them, not once per
pair: consecutive pairs, in increasing index order, whose location and
log-scale are the same accessor objects, or [`SharedAccessor`](@ref)s over the
same functions and stage, evaluate them once for the whole run on every path. A
location that many coordinates share therefore costs one evaluation per vector,
and a location and a log-scale that compute the same thing are evaluated once.
Order the pairs of such a block consecutively to benefit.

A pair whose source and target centerings are equal maps its coordinate exactly
to itself with a zero log-Jacobian, and evaluates neither accessor on the map,
its inverse, the gradient or the transport; centering selection still evaluates
them for its candidates.
"""
struct IndexedReparametrization{P,C} <: AbstractReparametrization
    pairs::P
    chains::C
    function IndexedReparametrization(pairs::P, chains::C) where {P,C}
        isempty(pairs) || isconcretetype(fieldtype(eltype(pairs), 2)) || throw(ArgumentError(
            "IndexedReparametrization pairs must have a concrete element type; " *
            "avoid mixing constants and differently typed accessor closures in one vector " *
            "(got eltype $(eltype(pairs)); the first pair's rule is a " *
            "$(typeof(last(first(pairs))))). " *
            "Closures written at different places in the source are different types. " *
            "Give every pair one accessor type: closures built at one place (a " *
            "comprehension), or one callable struct that holds either a coordinate " *
            "index or a constant; see the IndexedReparametrization docstring.",
        ))
        isempty(pairs) || _check_accessors(first(pairs))
        _check_chains(pairs, chains)
        new{P,C}(pairs, chains)
    end
end
IndexedReparametrization(pairs; chains=()) = IndexedReparametrization(pairs, chains)

# Selection acts on this component; maps, snapshots and transport retain the whole map.
_indexed_map(ir) = ir

# `scale_centering = true` (`_scale_centered_warmup_mcmc`) samples a copy of the
# caller's reparametrization whose pairs can take a `ScaleCentered` source. Pairs
# with a `PartiallyCentered` source and a callable log-scale are rebuilt with a
# source field that holds either, `Union{PartiallyCentered{F},ScaleCentered{F}}`,
# still a concrete rule type; a constant log-scale cannot vary, so its pairs keep
# their vector. Its Markov chains without a reference whose log-scale is a
# callable are rebuilt able to take scale-dependent controls
# (`_scale_centering_chains`). Only that copy is widened: a default fit's vector
# and chains, and so its map, gradients and draws, are untouched.
_scale_centering_reparametrizer(ir::IndexedReparametrization) =
    IndexedReparametrization(_widen_sources(copy(ir.pairs)); chains=_scale_centering_chains(ir.chains))
_widen_sources(pairs) = pairs
function _widen_sources(pairs::AbstractVector{Pair{I,Reparametrization{T,S,A}}}) where
        {I,T,F,S<:PartiallyCentered{F},A<:Tuple{Any,Any}}
    fieldtype(A, 2) <: Real && return pairs
    convert(Vector{Pair{I,Reparametrization{T,Union{S,ScaleCentered{F}},A}}}, pairs)
end

# The element type is concrete, so every pair's accessors share the first pair's
# types, and whether a value is callable depends only on its type.
_check_accessors(pair) = _check_accessors(first(pair), last(pair))
_check_accessors(idx, ::Any) = nothing
function _check_accessors(idx, value::Reparametrization)
    for (j, a) in enumerate(value.args)
        _is_accessor(a) || throw(ArgumentError(
            "IndexedReparametrization: argument $(j + 2) of the Reparametrization for " *
            "index $(idx) is a $(typeof(a)), which is neither a Real constant nor " *
            "callable. Each location/log-scale argument is a Real or a callable applied " *
            "to the whole position vector, such as `x -> x[9]`.",
        ))
    end
    nothing
end
# Chains first: a chain's states then hold their model values when the pairs'
# runs read their frames off `y`, as on the inverse and the gradient, which read
# the model point. Without chains this is `_forward!` alone, bit for bit.
function with_logabsdet_jacobian!(y::AbstractVector, (;pairs, chains)::IndexedReparametrization,
                                  x::AbstractVector)
    isempty(chains) && return _forward!(y, pairs, x)
    chain_ljac = _chains_forward!(0., y, chains, x)
    ljac, y = _forward!(y, pairs, x)
    chain_ljac + ljac, y
end
# `y` holds `x` on entry, as every caller arranges (`copy(x)`, `copyto!(y, x)`).
# Each run reads its frames off `y` where it starts: the runs before it are
# mapped there, and every other coordinate still holds its sampler value.
# `start:stop` maps only those pairs, for a caller that walks the map in steps;
# `start` must begin a run.
function _forward!(y, pairs, x, start=firstindex(pairs), stop=lastindex(pairs))
    ljac = 0.
    i = start
    while i <= stop
        j = _run_end(pairs, i, stop)
        k = _first_moved(pairs, i, j)
        if k <= j
            ljac = _forward_run!(ljac, y, pairs, x, i, j, _pair_frames(last(pairs[k]), y))
        else
            _copy_identities!(y, pairs, x, i, j)
        end
        i = j + 1
    end
    ljac, y
end
function _copy_identities!(y, pairs, x, i, j)
    for k in i:j
        idx = first(pairs[k])
        y[idx] = x[idx]
    end
    y
end
# One running sum over all pairs, in pair order, as before identity pairs were
# skipped: the log-Jacobian of a map without them is bit for bit the same.
@inline function _forward_run!(ljac, y, pairs, x, i, j, frames)
    for k in i:j
        idx, value = pairs[k]
        if _is_identity(value)
            y[idx] = x[idx]
        else
            tmp, y[idx] = _reparam_framed(value, x[idx], frames)
            ljac += tmp
        end
    end
    ljac
end

struct InverseIndexedReparametrization{I} <: AbstractReparametrization
    forward::I
end
InverseFunctions.inverse(ir::IndexedReparametrization) = InverseIndexedReparametrization(ir)
InverseFunctions.inverse(ir::InverseIndexedReparametrization) = ir.forward

# Recover the source coordinates of an indexed transform from a point in its
# target coordinates. Every run's frames are read off the target point itself:
# a run reads earlier runs' coordinates at their model values, which is what
# the target point holds, and the coordinates no pair transforms, which it
# shares with the source. So no run waits on another's recovery.
function _inverse_with_logabsdet_jacobian!(source::AbstractVector,
                                           ir::IndexedReparametrization,
                                           target::AbstractVector)
    # Recovering in place would overwrite the model values later runs read.
    Base.mightalias(source, target) && (target = copy(target))
    source .= target
    _inverse_owned!(source, ir, target), source
end
# Write the map's own coordinates of `source`, its pairs' and chains', recovered
# from the model point `target`; no other coordinate of `source` is read or
# written. Returns the inverse's log-Jacobian.
function _inverse_owned!(source::AbstractVector, ir::IndexedReparametrization,
                         target::AbstractVector)
    ljac = zero(eltype(target))
    # The chains read only the target point too, so they need no order with the
    # pairs.
    ljac = _chains_inverse!(ljac, source, ir.chains, target)
    pairs = ir.pairs
    i = firstindex(pairs)
    while i <= lastindex(pairs)
        j = _run_end(pairs, i)
        k = _first_moved(pairs, i, j)
        if k <= j
            ljac = _inverse_run!(ljac, source, pairs, target, i, j,
                                 _pair_frames(last(pairs[k]), target))
        else
            _copy_identities!(source, pairs, target, i, j)
        end
        i = j + 1
    end
    ljac
end
@inline function _inverse_run!(ljac, source, pairs, target, i, j, frames)
    for k in i:j
        idx, value = pairs[k]
        if _is_identity(value)
            source[idx] = target[idx]
        else
            ljac_i, source_i = _reparam_framed(inverse(value), target[idx], frames)
            source[idx] = source_i
            ljac += ljac_i
        end
    end
    ljac
end
_inverse_with_logabsdet_jacobian!(source::AbstractVector,
                                  ir::AbstractReparametrization,
                                  target::AbstractVector) =
    with_logabsdet_jacobian!(copyto!(source, target), inverse(ir), target)
_inverse_with_logabsdet_jacobian(ir::AbstractReparametrization,
                                 target::AbstractVector) =
    _inverse_with_logabsdet_jacobian!(copy(target), ir, target)
# `t(x)`, written into `y` instead of a fresh `copy(x)`.
_with_logabsdet_jacobian_into!(y, t, x) = with_logabsdet_jacobian!(copyto!(y, x), t, x)

# --- Controls: what adaptation changes, checkpoints record, transport compares ---
#
# `IndexedReparametrization` keeps its historical representation (a vector of
# `idx => PartiallyCentered` sources). Other reparametrizers define their own
# serializable controls; see `WindowSelectionPlan`.
has_reparametrization(ir::IndexedReparametrization) = !isempty(ir.pairs) || !isempty(ir.chains)
has_reparametrization(::AbstractReparametrization) = true
# With chains, the controls are `(; pairs, chains)`: the pairs' vector as without
# them, and each chain's states and controls. Without chains they stay a vector,
# so such checkpoints are unchanged.
reparam_controls(ir::IndexedReparametrization) = isempty(ir.chains) ?
    _pair_controls(ir) : (; pairs=_pair_controls(ir), chains=map(_chain_controls, collect(ir.chains)))
_pair_controls(ir::IndexedReparametrization) =
    [idx => value.source for (idx, value) in ir.pairs]
# Resume, back-transformation and re-scoring must interpret a checkpoint
# identically. Load into one private map, including all its stages, so a
# failure in the last chain or a custom restore cannot change the live map.
function _with_reparam_controls(ir, controls)
    trial = snapshot_reparametrization(ir)
    _load_reparam_controls!(trial, controls)
    trial
end
_restore_checked_controls!(ir, controls) =
    _restore_reparametrization!(ir, _with_reparam_controls(ir, controls))

# Custom maps own their control representation and compatibility check.
_load_reparam_controls!(ir, controls) = restore_reparam_controls!(ir, controls)
function _load_reparam_controls!(ir::IndexedReparametrization, controls)
    pairs, chains = if controls isa NamedTuple && haskey(controls, :pairs) && haskey(controls, :chains)
        controls.pairs, controls.chains
    else
        controls, ()
    end
    pairs isa AbstractVector && chains isa Union{Tuple,AbstractVector} ||
        throw(ArgumentError("expected indexed pair and chain controls for this reparametrization"))
    length(pairs) == length(ir.pairs) || throw(ArgumentError(
        "the checkpoint records $(length(pairs)) reparametrized coordinate(s), " *
        "the supplied map has $(length(ir.pairs)). Build the same map used for sampling."))
    length(chains) == length(ir.chains) || throw(ArgumentError(
        "the checkpoint records $(length(chains)) Markov chain(s), the supplied map has $(length(ir.chains))"))
    for i in eachindex(ir.pairs, pairs)
        idx, rule = ir.pairs[i]
        saved = pairs[i]
        saved isa Pair && isequal(first(saved), idx) || throw(ArgumentError(
            "checkpoint pair $i must refer to coordinate $idx. Supply the same coordinates in the same order."))
        ir.pairs[i] = idx => Reparametrization(rule.target, last(saved), rule.args...)
    end
    foreach(_restore_chain_controls!, ir.chains, chains, eachindex(chains))
    ir
end
snapshot_reparametrization(ir::IndexedReparametrization) =
    IndexedReparametrization(copy(ir.pairs); chains=_snapshot_chains(ir.chains))
snapshot_reparametrization(ir::AbstractReparametrization) = deepcopy(ir)
_restore_reparametrization!(ir::IndexedReparametrization, old) =
    (ir.pairs .= old.pairs; _restore_chains!(ir.chains, old.chains); ir)
_restore_reparametrization!(ir::AbstractReparametrization, old) =
    restore_reparam_controls!(ir, reparam_controls(old))

_require_indexed(ir) = _indexed_map(ir) isa _AdaptiveMap || throw(ArgumentError(
    "adapting a $(nameof(typeof(ir))) needs a WindowSelectionPlan; the candidate " *
    "grid needs an IndexedReparametrization or an OrderedReparametrization, directly " *
    "or inside a ComposedReparametrization (and CandidateScoringPlan an " *
    "IndexedReparametrization)"))
with_logabsdet_jacobian!(source::AbstractVector,
                         (;forward)::InverseIndexedReparametrization,
                         target::AbstractVector) =
    _inverse_with_logabsdet_jacobian!(source, forward, target)

# --- Online reparametrization loss tracking ---

# Every scoring path accumulates a candidate's observations with centred
# (Welford) moments. The `:linear_pool` search used OnlineStatsBase's raw
# moments, E[x x'] - E[x] E[x]', which cancel to a tiny NEGATIVE variance for a
# candidate whose positions do not move (the committed frame of a chain stuck
# in a funnel neck); `log` and `sqrt` of it threw a `DomainError` that ended the
# sampler call (snag `nested-centering-3858d508`). Centred moments cannot go
# negative: such a candidate's variance is zero or tiny, and a zero one gives a
# nonfinite loss, which selection excludes.
mutable struct WeightedReparametrizationLoss
    weight::Float64
    weight2::Float64
    mean_ljac::Float64
    mean_position::Float64
    mean_gradient::Float64
    m2_position::Float64
    m2_gradient::Float64
    co_position_gradient::Float64
    groups::Int
end
OnlineStatsBase.nobs(loss::WeightedReparametrizationLoss) = loss.groups
WeightedReparametrizationLoss(::AbstractMatrix) = WeightedReparametrizationLoss()
WeightedReparametrizationLoss(::AbstractMatrix, ::AbstractMatrix) = WeightedReparametrizationLoss()
WeightedReparametrizationLoss() = WeightedReparametrizationLoss(
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0,
)

function OnlineStatsBase.fit!(loss::WeightedReparametrizationLoss, obs;
                              weight::Real=1, count::Bool=true)
    weight >= 0 || throw(ArgumentError("nonlinear observation weight must be nonnegative, got $weight"))
    iszero(weight) && return loss
    w = Float64(weight)
    ljac, position, gradient = obs
    new_weight = loss.weight + w
    fraction = w / new_weight

    delta_ljac = ljac - loss.mean_ljac
    delta_position = position - loss.mean_position
    delta_gradient = gradient - loss.mean_gradient
    new_mean_position = loss.mean_position + fraction * delta_position
    new_mean_gradient = loss.mean_gradient + fraction * delta_gradient

    loss.mean_ljac += fraction * delta_ljac
    loss.mean_position = new_mean_position
    loss.mean_gradient = new_mean_gradient
    loss.m2_position += w * delta_position * (position - new_mean_position)
    loss.m2_gradient += w * delta_gradient * (gradient - new_mean_gradient)
    loss.co_position_gradient += w * delta_position * (gradient - new_mean_gradient)
    loss.weight = new_weight
    loss.weight2 += abs2(w)
    count && (loss.groups += 1)
    loss
end

function reset!(loss::WeightedReparametrizationLoss)
    loss.weight = 0
    loss.weight2 = 0
    loss.mean_ljac = 0
    loss.mean_position = 0
    loss.mean_gradient = 0
    loss.m2_position = 0
    loss.m2_gradient = 0
    loss.co_position_gradient = 0
    loss.groups = 0
    loss
end

function reparametrization_loss(loss::WeightedReparametrizationLoss; w1=0, w2=1-w1)
    covariance_denom = loss.weight - loss.weight2 / loss.weight
    variance_position = loss.m2_position / covariance_denom
    correlation = loss.co_position_gradient /
        sqrt(loss.m2_position * loss.m2_gradient)
    w1 * (-loss.mean_ljac + .5 * log(variance_position)) + w2 * correlation
end
scale_estimate(loss::WeightedReparametrizationLoss) = begin
    (loss.m2_position / loss.m2_gradient)^.25
end
effective_n(loss::WeightedReparametrizationLoss) = loss.weight^2 / loss.weight2

# --- OnlineReparametrizer: fits multiple candidates ---

struct OnlineReparametrizer{P}
    pairs::P
end
# Specialize on the number of forwarded arguments. Otherwise the direct
# scorer can allocate a new argument tuple per candidate at every NUTS node.
function OnlineStatsBase.fit!((;pairs)::OnlineReparametrizer, args::Vararg{Any,N}; kwargs...) where N
    for (candidate, accumulator) in pairs
        OnlineStatsBase.fit!(accumulator, reparam(candidate, args...); kwargs...)
    end
end
OnlineStatsBase.nobs((;pairs)::OnlineReparametrizer) = length(pairs) == 0 ? 0 : OnlineStatsBase.nobs(pairs[1][2])
# A nonfinite loss marks a candidate the scorer could not evaluate: an observation
# variance that underflowed to zero, a nonfinite scorer output. Bare `argmin`
# prefers `NaN`, so selection committed the first such candidate (snag
# `nonlinear-center-dd5bbc3d`). Only finite losses compete; `nothing` means none
# is finite. Among finite losses the winner is exactly `argmin`'s.
function minimizer((;pairs)::OnlineReparametrizer; kwargs...)
    losses = map(p -> reparametrization_loss(last(p); kwargs...), pairs)
    any(isfinite, losses) || return nothing
    pairs[argmin(i -> isfinite(losses[i]) ? losses[i] : Inf, eachindex(losses))]
end
scale_estimate(or::OnlineReparametrizer; kwargs...) = scale_estimate(last(minimizer(or; kwargs...)))

# The centering coordinate `idx` moves to. With no finite candidate it keeps
# `current`, as `_select_transformation!` keeps the active metric. The selection
# resets the recorder, so nothing else records an excluded candidate: collect
# `idx => kept` in `excluded` for `_warn_excluded_candidates`.
function _minimizing_source!(excluded, or::OnlineReparametrizer, idx, current; kwargs...)
    best = minimizer(or; kwargs...)
    any(p -> !isfinite(reparametrization_loss(last(p); kwargs...)), or.pairs) &&
        push!(excluded, idx => isnothing(best))
    isnothing(best) ? current : first(best)
end

function _warn_excluded_candidates(excluded; limit=5)
    isempty(excluded) && return
    @warn "Centering selection excluded candidates with a nonfinite loss (the scorer could not evaluate them)" n_coordinates=length(excluded) coordinates=first.(first(excluded, limit)) n_kept_centering=count(last, excluded)
end
reset!((;pairs)::OnlineReparametrizer) = (foreach(p -> reset!(last(p)), pairs); nothing)
_mark_group!(loss::WeightedReparametrizationLoss) = (loss.groups += 1; loss)
_mark_group!((;pairs)::OnlineReparametrizer) = foreach(p -> _mark_group!(last(p)), pairs)

# A row's `candidate` is a constant candidate's `c`, or a `ScaleCentered`
# candidate itself (only a pair that admits one scores those).
_candidate_value(candidate::PartiallyCentered) = candidate.c
_candidate_value(candidate::ScaleCentered) = candidate
function _candidate_scoring_loss_row(pair_number, index, candidate, accumulator, groups)
    (; pair_number,
       index,
       candidate=_candidate_value(candidate),
       loss=groups > 2 ? reparametrization_loss(accumulator) : missing,
       groups,
       effective_n=iszero(accumulator.weight2) ? missing : effective_n(accumulator))
end

function _candidate_scoring_losses((;pairs)::OnlineReparametrizer)
    [
        _candidate_scoring_loss_row(
            pair_number, index, candidate, accumulator,
            OnlineStatsBase.nobs(candidates),
        )
        for (pair_number, (index, candidates)) in enumerate(pairs)
        for (candidate, accumulator) in candidates.pairs
    ]
end

# Where the pool search placed `ScaleCentered` midpoints (`scale_grid`, only for
# a pair that admits one, `_scale_grids`), the candidates are those midpoints
# only. Mixed with the constants, online selection kept a constant for the pairs
# that needed the scale dependence; the grid's end midpoints are the constant
# endpoints over the pool (snag nested-centering-3858d508). Otherwise a
# `ScaleCentered` source keeps itself (a pair built with one may hold no
# constant), and a constant source scores the constant grid.
function reparametrization_candidates(source::_AnyCentering; n=11, scale_grid=())
    F = typeof(float(_centering_control(source)))
    isempty(scale_grid) || return ScaleCentered.(F.(scale_grid))
    source isa ScaleCentered && return [source]
    PartiallyCentered.(range(zero(F), one(F), n))
end
# A pair's candidates have the type its source field has. So a pair that can take
# a `ScaleCentered` source holds constants or midpoints in one accumulator type,
# and online evidence can swap the one for the other between windows
# (`_place_scale_candidates!`). Every other pair's type is its candidates' own.
function OnlineReparametrizer(value::Reparametrization, xg...; kwargs...)
    candidates = OnlineReparametrizer(value.source, xg...; kwargs...).pairs
    OnlineReparametrizer(_candidate_vector(fieldtype(typeof(value), :source), candidates))
end
_candidate_vector(::Type{S}, candidates::Vector{Pair{C,A}}) where {S,C<:S,A} =
    convert(Vector{Pair{S,A}}, candidates)
OnlineReparametrizer(source::_AnyCentering, xg...;
                     accumulator=WeightedReparametrizationLoss, kwargs...) = OnlineReparametrizer([
    target => accumulator(xg...)
    for target in reparametrization_candidates(source; kwargs...)
])

# --- Scale-dependent candidates ---
#
# A pair can take a `ScaleCentered` source when its vector was widened for it
# (`_widen_sources`: a `PartiallyCentered` source and a callable log-scale). Its
# midpoints are placed on the pool: eleven, evenly over the pair's log-scale mean
# plus or minus two standard deviations and two more units, the range beyond
# which `c(ℓ)` is within 0.02 of 0 or 1 at every log-scale the pool mostly
# holds (and so is a constant centering already on the grid). A log-scale that
# does not vary over the pool, or is not finite, places none.
_admits_scale(value::Reparametrization) = typeintersect(fieldtype(typeof(value), :source), ScaleCentered) !== Union{}
_admits_scale(value) = false
_log_scale_at(value::Reparametrization, frames) = _read_frame(value.args[2], frames[2])
mutable struct _LogScaleMoments
    n::Int
    mean::Float64
    m2::Float64
end
_LogScaleMoments() = _LogScaleMoments(0, 0.0, 0.0)
function _observe_log_scale!(m::_LogScaleMoments, l)
    m.n += 1
    delta = l - m.mean
    m.mean += delta / m.n
    m.m2 += delta * (l - m.mean)
    m
end
function _scale_grid(m::_LogScaleMoments; n=11)
    m.n > 1 || return Float64[]
    s = sqrt(m.m2 / (m.n - 1))
    isfinite(m.mean) && isfinite(s) && s > 0 || return Float64[]
    collect(range(m.mean - 2s - 2, m.mean + 2s + 2, n))
end
# The midpoints for the pairs of run `i:j`, observed on `columns` the way the pool
# search reads them: the run's frames off each column's partly mapped vector.
function _scale_grids(pairs, run, columns)
    old = [last(pairs[k]) for k in run]
    eligible = map(_admits_scale, old)
    any(eligible) || return [Float64[] for _ in run]
    moments = [_LogScaleMoments() for _ in run]
    for (yi, _) in columns
        frames = _pair_frames(first(old), yi)
        for n in eachindex(old)
            eligible[n] && _observe_log_scale!(moments[n], _log_scale_at(old[n], frames))
        end
    end
    [eligible[n] ? _scale_grid(moments[n]) : Float64[] for n in eachindex(old)]
end

# --- Batch optimization ---

optimize!(ir::IndexedReparametrization, xg::AbstractMatrix...; loss_kwargs=(;), kwargs...) = begin
    # Chains first, in the inverse map's order: a pair that reads a chain's state
    # then scores it in the chain's new frame.
    _select_chains_on_pool!(ir.chains, xg...; loss_kwargs...)
    _select_on_pool!(ir.pairs,
                     (k, scale_grid) -> OnlineReparametrizer(last(ir.pairs[k]), xg...; scale_grid, kwargs...),
                     xg, loss_kwargs)
    IndexedReparametrization(ir.pairs, ir.chains)
end

# The pool search: score every candidate centering of each pair on the pool
# columns, choose the pair's new centering, and move that coordinate of every
# column into it, pair after pair in order. A run's frames are read off each
# column's partly mapped vector, as in the map; once the run is scored, its
# model values are written there for the runs after it. Moving a coordinate
# keeps its model value, so the vector stays valid through the moves, and the
# frames the move reads are those the scoring read: they read no coordinate of
# their own run. A run of pairs sharing accessor work (`_run_end`) is scored
# and moved together, reading its shared values once per column: each pair
# reads and moves only its own coordinate, so a pair's observations and its
# move are exactly what the pair-by-pair order gives. `accumulator_for(k, grid)`
# is pair `k`'s candidate accumulator, with `grid` the `ScaleCentered` midpoints
# placed on this pool (`_scale_grids`; empty where the pair takes none, and
# never computed with `scale_grids = false`).
function _select_on_pool!(pairs, accumulator_for, xg, loss_kwargs; scale_grids=true)
    excluded = Pair{Any,Bool}[]
    model = copy(first(xg))
    columns = zip(eachcol(model), zip(eachcol.(xg)...))
    i = firstindex(pairs)
    while i <= lastindex(pairs)
        j = _run_end(pairs, i)
        run = i:j
        old = [last(pairs[k]) for k in run]
        grids = scale_grids ? _scale_grids(pairs, run, columns) : [Float64[] for _ in run]
        accumulators = [accumulator_for(k, grids[n]) for (n, k) in enumerate(run)]
        for (yi, xgi) in columns
            frames = _pair_frames(first(old), yi)
            for (n, k) in enumerate(run)
                OnlineStatsBase.fit!(accumulators[n], _framed_rargs(
                    old[n], getindex.(xgi, first(pairs[k]))..., frames)...)
            end
            j < lastindex(pairs) && _forward_run!(0.0, yi, pairs, first(xgi), i, j, frames)
        end
        moved = falses(length(run))
        for (n, k) in enumerate(run)
            OnlineStatsBase.nobs(accumulators[n]) > 2 || continue
            idx, value = first(pairs[k]), old[n]
            new_source = _minimizing_source!(excluded, accumulators[n], idx, value.source; loss_kwargs...)
            pairs[k] = idx => Reparametrization(value.target, new_source, value.args...)
            # Keeping its centering leaves the coordinate exactly where it is.
            moved[n] = !_same_centering(new_source, value.source)
        end
        if any(moved)
            for (yi, xgi) in columns
                frames = _pair_frames(first(old), yi)
                for (n, k) in enumerate(run)
                    moved[n] || continue
                    idx, value = pairs[k]
                    trans = Reparametrization(value.source, old[n].source, value.args...)
                    setindex!.(xgi, _reparam_framed(trans, getindex.(xgi, idx)..., frames)[2:end], idx)
                end
            end
        end
        i = j + 1
    end
    _warn_excluded_candidates(excluded)
    pairs
end

# --- Online fitting for IndexedReparametrization ---

_check_accumulator_index(stored, idx) = stored == idx || throw(ArgumentError(
    "nonlinear accumulator index $stored does not match reparametrizer index $idx"))

# `scale_grids`, when given, holds each pair's `ScaleCentered` midpoints.
OnlineReparametrizer((;pairs)::IndexedReparametrization; scale_grids=nothing, kwargs...) = OnlineReparametrizer([
    idx => OnlineReparametrizer(value; scale_grid=isnothing(scale_grids) ? () : scale_grids[k], kwargs...)
    for (k, (idx, value)) in enumerate(pairs)
])
# The midpoints the pool search would place for every pair on the columns of
# `positions` (source frame), read the way the map reads them: each run's frames
# off the column mapped through the runs before it.
function _scale_grids_on(pairs, positions)
    eligible = [_admits_scale(last(p)) for p in pairs]
    any(eligible) || return [Float64[] for _ in pairs]
    moments = [_LogScaleMoments() for _ in pairs]
    for position in eachcol(positions)
        mapped = collect(position)
        i = firstindex(pairs)
        while i <= lastindex(pairs)
            j = _run_end(pairs, i)
            frames = _pair_frames(last(pairs[i]), mapped)
            for k in i:j
                eligible[k] && _observe_log_scale!(moments[k], _log_scale_at(last(pairs[k]), frames))
            end
            j < lastindex(pairs) && _forward_run!(0.0, mapped, pairs, position, i, j, frames)
            i = j + 1
        end
    end
    [eligible[k] ? _scale_grid(moments[k]) : Float64[] for k in eachindex(pairs)]
end
# Online evidence (a `CandidateScoringPlan`, or `:all_good_leaves` and
# `:nuts_weighted`) is scored as it streams in, so a window's candidates must
# exist before its first draw. At a restarting window, each pair that can take
# a `ScaleCentered` source gets the next window's candidates. They are its
# midpoints, placed on the retained pool `positions` (current source frame) the
# way the pool search places them. Where the pool places none, the pair gets
# what its source scores without a grid. The first window has no pool yet, so it
# scores the candidates the recorder was built with. Every other pair keeps its
# accumulator. Call this on a reset recorder only.
# (`ChainEvidence` forwards to its pairs; MarkovChains.jl.)
_place_scale_candidates!(online, ir, positions) = online
function _place_scale_candidates!(online::OnlineReparametrizer, ir::IndexedReparametrization, positions)
    any(pair -> _admits_scale(last(pair)), ir.pairs) || return online
    grids = _scale_grids_on(ir.pairs, positions)
    for (k, (idx, value)) in enumerate(ir.pairs)
        _admits_scale(value) || continue
        _check_accumulator_index(first(online.pairs[k]), idx)
        online.pairs[k] = idx => OnlineReparametrizer(
            value; scale_grid=grids[k], accumulator=WeightedReparametrizationLoss)
    end
    online
end
function _fit_candidate_scoring!(::DirectCandidateScoring,
                                 ir::IndexedReparametrization,
                                 ors::OnlineReparametrizer,
                                 position::AbstractVector,
                                 gradient::AbstractVector;
                                 weight::Real=1, count::Bool=true)
    _fit_direct!(ir, ors, position, gradient, copy(position); weight, count)
    ir
end
# The direct scorer's walk with `mapped` holding `position` on entry: it leaves
# every run but the last mapped there, and touches no other coordinate.
function _fit_direct!(ir::IndexedReparametrization, ors::OnlineReparametrizer,
                      position::AbstractVector, gradient::AbstractVector,
                      mapped::AbstractVector; weight::Real=1, count::Bool=true)
    pairs = ir.pairs
    stop = min(lastindex(pairs), lastindex(ors.pairs))
    # The map's own walk: each run's frames are read where the map reads them,
    # and the run is then mapped, so the runs after it read its model values.
    i = firstindex(pairs)
    while i <= stop
        j = _run_end(pairs, i, stop)
        frames = _pair_frames(last(pairs[i]), mapped)
        for k in i:j
            idx, value = pairs[k]
            stored_idx, or = ors.pairs[k]
            _check_accumulator_index(stored_idx, idx)
            OnlineStatsBase.fit!(
                or,
                _framed_rargs(value, position[idx], gradient[idx], frames)...;
                weight, count,
            )
        end
        j < stop && _forward_run!(0.0, mapped, pairs, position, i, j, frames)
        i = j + 1
    end
    ir
end

function _fit_candidate_scoring!(plan::CandidateScoringPlan,
                                 ir::IndexedReparametrization,
                                 ors::OnlineReparametrizer,
                                 position::AbstractVector,
                                 gradient::AbstractVector;
                                 weight::Real=1, count::Bool=true)
    frame = plan.prepare(ir, position, gradient)
    pairs = ir.pairs
    stop = min(lastindex(pairs), lastindex(ors.pairs))
    # The map's partly mapped vector, mapped through pair `mapped_to`, built only
    # if the plan declines a candidate and only as far as the run that needs it.
    mapped, mapped_to = nothing, firstindex(pairs) - 1
    i = firstindex(pairs)
    while i <= stop
        j = _run_end(pairs, i, stop)
        # The direct scorer's shared values, computed only if the plan declines a
        # candidate of this run, and then once for the whole run.
        shared = nothing
        for k in i:j
            pair_number = k - firstindex(pairs) + 1
            idx, value = pairs[k]
            stored_idx, or = ors.pairs[k]
            _check_accumulator_index(stored_idx, idx)
            for (candidate, accumulator) in or.pairs
                observation = plan.score(frame, pair_number, idx, value, candidate)
                if isnothing(observation)
                    if isnothing(shared)
                        isnothing(mapped) && (mapped = copy(position))
                        _forward!(mapped, pairs, position, mapped_to + 1, i - 1)
                        mapped_to = i - 1
                        shared = _pair_frames(value, mapped)
                    end
                    observation = reparam(
                        candidate,
                        _framed_rargs(value, position[idx], gradient[idx], shared)...,
                    )
                end
                OnlineStatsBase.fit!(accumulator, observation; weight, count)
            end
        end
        if !isnothing(shared) && j < stop
            _forward_run!(0.0, mapped, pairs, position, i, j, shared)
            mapped_to = j
        end
        i = j + 1
    end
    ir
end

function OnlineStatsBase.fit!(ir::IndexedReparametrization, ors::OnlineReparametrizer,
                              position::AbstractVector, gradient::AbstractVector;
                              weight::Real=1, count::Bool=true,
                              scoring_plan=DIRECT_CANDIDATE_SCORING)
    _fit_candidate_scoring!(
        scoring_plan, ir, ors, position, gradient; weight, count,
    )
end

function optimize!(ir::IndexedReparametrization, ors::OnlineReparametrizer;
                   loss_kwargs=(;))
    excluded = Pair{Any,Bool}[]
    ir.pairs .= Base.broadcasted(ir.pairs, ors.pairs) do (idx, value), (stored_idx, or)
        _check_accumulator_index(stored_idx, idx)
        OnlineStatsBase.nobs(or) > 2 || return idx => value
        new_source = _minimizing_source!(excluded, or, idx, value.source; loss_kwargs...)
        idx => Reparametrization(value.target, new_source, value.args...)
    end
    _warn_excluded_candidates(excluded)
    ir
end

const NONLINEAR_EVIDENCE_MODES = (:linear_pool, :all_good_leaves, :nuts_weighted)
const NONLINEAR_TRAJECTORY_WEIGHTINGS = (
    :unit,
    :stepsize,
)

mutable struct NonlinearRecorder{O,T}
    mode::Symbol
    trajectory_weighting::Symbol
    good_leaf_threshold::T
    online::O
end

function _check_nonlinear_evidence(mode, trajectory_weighting)
    mode in NONLINEAR_EVIDENCE_MODES || throw(ArgumentError(
        "unknown nonlinear evidence mode $mode; expected one of $(join(NONLINEAR_EVIDENCE_MODES, ", "))",
    ))
    trajectory_weighting in NONLINEAR_TRAJECTORY_WEIGHTINGS || throw(ArgumentError(
        "unknown nonlinear trajectory weighting $trajectory_weighting; expected one of " *
        join(NONLINEAR_TRAJECTORY_WEIGHTINGS, ", "),
    ))
    nothing
end

function NonlinearRecorder(lpdf; mode=:linear_pool, trajectory_weighting=:unit,
                           good_leaf_threshold=_GOOD_LEAF_MIN_DH, capacity=1000)
    _check_nonlinear_evidence(mode, trajectory_weighting)
    plan = candidate_scoring_plan(lpdf)
    # Chains keep a leaf sample only where the evidence streams in.
    streaming = mode !== :linear_pool || _uses_online_candidate_scoring(plan)
    NonlinearRecorder(
        mode,
        trajectory_weighting,
        good_leaf_threshold,
        _nonlinear_accumulator(plan, reparametrizer(lpdf),
                               LogDensityProblems.dimension(lpdf), capacity;
                               chain_capacity=streaming ? capacity : 0),
    )
end

"""
    WeightedLeafSample(dimension, capacity)

`capacity` states drawn WITH replacement from a weighted stream: after any
prefix of the stream, every slot independently holds state `i` with
probability `w_i / sum(w)`. A new state replaces each slot with probability
`w / sum(w)`; geometric skips visit only the replaced slots.
"""
mutable struct WeightedLeafSample
    position::Matrix{Float64}
    gradient::Matrix{Float64}
    total::Float64
    rng::Random.Xoshiro
end
WeightedLeafSample(dimension, capacity) = WeightedLeafSample(
    zeros(dimension, capacity), zeros(dimension, capacity), 0.0, Random.Xoshiro(0x5eed))

function _observe_sample!(sample::WeightedLeafSample, position, gradient, weight)
    sample.total += weight
    p = weight / sample.total
    slots = size(sample.position, 2)
    slot = 0
    while true
        if p < 1
            skip = log(1 - rand(sample.rng)) / log1p(-p)   # misses before the next hit
            skip < slots - slot || break
            slot += floor(Int, skip) + 1
        else
            slot += 1
            slot <= slots || break
        end
        sample.position[:, slot] .= position
        sample.gradient[:, slot] .= gradient
    end
    sample
end
reset!(sample::WeightedLeafSample) = (sample.total = 0.0; sample)
_sample_evidence(sample::WeightedLeafSample) = sample.total > 0 ?
    (sample.position, sample.gradient) :
    (sample.position[:, 1:0], sample.gradient[:, 1:0])

_nonlinear_accumulator(::WindowSelectionPlan, ir, dimension, capacity; chain_capacity=capacity) =
    WeightedLeafSample(dimension, capacity)
# A fixed (`nonlinear_adapt=false`) custom reparametrizer records nothing;
# adapting one without a selection plan is refused by
# `_check_nonlinear_adaptable` before sampling starts. Chains add a leaf sample
# (`ChainEvidence`).
function _nonlinear_accumulator(plan, ir, dimension, capacity; chain_capacity=capacity)
    indexed = _indexed_map(ir)
    indexed isa OrderedReparametrization &&
        return _ordered_evidence(indexed, dimension, chain_capacity)
    indexed isa IndexedReparametrization ? _with_chain_evidence(
        OnlineReparametrizer(indexed; accumulator=WeightedReparametrizationLoss),
        indexed, dimension, chain_capacity) : nothing
end
_with_chain_evidence(online, ir, dimension, capacity) = isempty(ir.chains) ? online :
    ChainEvidence(online, WeightedLeafSample(dimension, capacity))

# Fail before sampling rather than at the first restarting window, which a run
# may never reach.
_check_nonlinear_adaptable(lpdf, nonlinear_adapt) = begin
    ir = reparametrizer(lpdf)
    nonlinear_adapt && has_reparametrization(ir) &&
        !(candidate_scoring_plan(lpdf) isa WindowSelectionPlan) && _require_indexed(ir)
    nothing
end

_observe_nonlinear!(plan, ir, online, position, gradient, weight) =
    OnlineStatsBase.fit!(_indexed_map(ir), online, position, gradient;
                         weight, count=false, scoring_plan=plan)
_observe_nonlinear!(::WindowSelectionPlan, ir, online, position, gradient, weight) =
    (_observe_sample!(online, position, gradient, weight); nothing)
_mark_nonlinear_group!(plan, online) = _mark_group!(online)
_mark_nonlinear_group!(::WindowSelectionPlan, online) = nothing

"""
    candidate_scoring_losses(payload::NamedTuple)
    candidate_scoring_losses(lpdf, positions, gradients; weights=nothing)

Return one row per reparametrized coordinate and candidate, with fields
`pair_number`, `index`, `candidate`, `loss`, `groups`, and `effective_n`.
`candidate` is the candidate partial-centering value on the fixed
`0.0:0.1:1.0` grid; for a pair built with a [`ScaleCentered`](@ref)-admitting
source it can instead be a `ScaleCentered` midpoint candidate, as the
`scale_centering = true` warm-up scores it. The matrix method places those
midpoints on the supplied columns, with or without a plan. `loss` is `missing` until more than two evidence groups
have accumulated, matching the sampler's selection threshold.

For finite, nondegenerate observations, the default candidate objective is

```
L = w₁ * (-mean(Δlog|J|) + log(var(position)) / 2) +
    (1 - w₁) * cor(position, gradient),       w₁ = 0
```

so each pair's choice minimizes weighted position-gradient correlation. The
sampler then checks every block of pairs reading one log-scale against the
block-wide candidates by the whole-frame metric-fit loss (see
[`adaptive_warmup_mcmc`](@ref), "Scale-dependent centering"); these rows are the
per-pair losses only.
Writing `W = sum(wᵢ)`, `q̄ = sum(wᵢqᵢ) / W`, and
`ḡ = sum(wᵢgᵢ) / W`, that correlation is exactly

```
sum(wᵢ * (qᵢ - q̄) * (gᵢ - ḡ)) /
sqrt(sum(wᵢ * (qᵢ - q̄)^2) * sum(wᵢ * (gᵢ - ḡ)^2))
```

The log-Jacobian/log-variance term is present but has zero default weight; a
`CandidateScoringPlan` changes how candidate observations are constructed, not
this criterion. WarmupHMC does not reject nonfinite candidate observations or
losses. The implementation evaluates both displayed terms before applying the
weights, so degenerate or nonfinite input can produce a nonfinite loss even at
`w₁ = 0`; this function returns that value unchanged. The sampler's selection
never picks such a candidate: it minimizes over the finite losses only, keeps a
coordinate's current centering when none of its losses is finite, and warns
which coordinates had a candidate excluded.

The `payload` method reads the serialized `nonlinear_recorder` accumulator from
an adaptive or cooperative checkpoint. It is the actual pending online curve
since the most recent nonlinear reset, not a history: after a restarting window
selects a candidate, the recorder is reset before that boundary's checkpoint is
written. A cooperative chain's curve covers its own transitions. The shared
refit merges the running chains' accumulators at the batch barrier. Payloads
without a recorder, including cooperative checkpoints before 0.3.14, raise an
`ArgumentError`.

The matrix method deliberately recomputes a retrospective curve. `positions`
and `gradients` must have identical `dimension × observations` shapes and be in
the current sampler/source coordinate frame. The attached
`CandidateScoringPlan`, when present, prepares its own candidate frame from
each column. Each positive-weight column counts as one evidence group; zero
weights are ignored and negative weights raise `ArgumentError`. This is the
same scorer and criterion, but it is the recorded warm-up curve only if the
caller supplies the exact online leaf stream, weights, and group boundaries.
Ordinary saved halo or posterior matrices do not contain those boundaries, so
their curves are retrospective diagnostics.

For an [`IndexedReparametrization`](@ref) with chains, the matrix method appends
one row per [`MarkovChain`](@ref) state and candidate centering, with fields
`chain_number`, `state_number` (the time step), `index`, `phi` and `psi` (the
regression coefficients the candidates are scored at; `psi` is zero without a
reference), `candidate`, `loss`, `groups` and `effective_n`, computed from the
supplied columns as a restarting window selects them. The payload method returns the pairs' rows only: a chain's candidates
depend on the coefficient fitted at the window's end, which the payload cannot
evaluate without the chain.
"""
candidate_scoring_losses(recorder::NonlinearRecorder) =
    _candidate_scoring_losses(recorder.online)

function candidate_scoring_losses(payload::NamedTuple)
    hasproperty(payload, :nonlinear_recorder) || throw(ArgumentError(
        "checkpoint payload has no nonlinear_recorder candidate-scoring state",
    ))
    recorder = payload.nonlinear_recorder
    recorder isa NonlinearRecorder || throw(ArgumentError(
        "checkpoint nonlinear_recorder has unsupported type $(typeof(recorder))",
    ))
    candidate_scoring_losses(recorder)
end

function candidate_scoring_losses(lpdf,
                                  positions::AbstractMatrix,
                                  gradients::AbstractMatrix;
                                  weights::Union{Nothing,AbstractVector}=nothing)
    size(positions) == size(gradients) || throw(DimensionMismatch(
        "positions and gradients must have identical shapes; got " *
        "$(size(positions)) and $(size(gradients))",
    ))
    dimension = LogDensityProblems.dimension(lpdf)
    size(positions, 1) == dimension || throw(DimensionMismatch(
        "positions and gradients must have $dimension rows; got $(size(positions, 1))",
    ))
    n_observations = size(positions, 2)
    if !isnothing(weights)
        length(weights) == n_observations || throw(DimensionMismatch(
            "weights must have $n_observations entries; got $(length(weights))",
        ))
    end

    ir = _indexed_map(reparametrizer(lpdf))
    _require_indexed(ir)
    plan = candidate_scoring_plan(lpdf)
    ir isa OrderedReparametrization &&
        return _ordered_candidate_scoring_losses(ir, plan, positions, gradients, weights)
    _indexed_candidate_scoring_losses(ir, plan, positions, gradients, weights)
end

function _indexed_candidate_scoring_losses(ir::IndexedReparametrization, plan, positions,
                                           gradients, weights)
    # The candidates are those the `:linear_pool` search scores on these
    # columns, `ScaleCentered` midpoints placed on them included. The direct
    # scorer scores them as that search does, and a plan scores them in its
    # own frame.
    online = OnlineReparametrizer(
        ir; accumulator=WeightedReparametrizationLoss,
        scale_grids=_scale_grids_on(ir.pairs, positions),
    )
    if isnothing(weights)
        for (position, gradient) in zip(eachcol(positions), eachcol(gradients))
            OnlineStatsBase.fit!(
                ir, online, position, gradient; scoring_plan=plan,
            )
        end
    else
        for (position, gradient, weight) in
            zip(eachcol(positions), eachcol(gradients), weights)
            OnlineStatsBase.fit!(
                ir, online, position, gradient; weight, scoring_plan=plan,
            )
        end
    end
    rows = _candidate_scoring_losses(online)
    isempty(ir.chains) ? rows :
        vcat(rows, _chain_candidate_scoring_losses(ir.chains, positions, gradients, weights))
end

_uses_online_candidate_scoring(::DirectCandidateScoring) = false
_uses_online_candidate_scoring(::CandidateScoringPlan) = true
_uses_online_candidate_scoring(::WindowSelectionPlan) = false

# `recorder.mode` is the DECLARED evidence mode; this returns the EFFECTIVE one.
# A custom scoring plan reads `:linear_pool` as online all-good-leaf evidence and
# never replays the retained linear pool, so the two disagree in exactly one
# case: a plan is attached AND the declared mode is `:linear_pool`.
#
# The remap is silent, which is what makes it worth a note here rather than at
# each caller. It matters most for CHECKPOINTS. A payload records the declared
# mode (`nonlinear_recorder.mode`) and the plan marker
# (`custom_candidate_scoring`) as two separate keys and never the effective
# mode, so a consumer that reads `mode` alone can be off by this remap.
#
# The two keys ARE sufficient to recover it: `_uses_online_candidate_scoring`
# and `_has_custom_candidate_scoring` are the same predicate spelled twice, so a
# consumer re-applies the rule below and needs nothing else.
#
# An `effective_nonlinear_evidence` key is deliberately NOT stored. It would be
# a derived value sitting beside both of its own inputs, which nothing forces to
# agree — and it fails in the silent direction: change this rule and every older
# checkpoint carries a value computed by the previous one, indistinguishable
# from a current one. The inputs are the data; this is a function of them.
#
function _effective_nonlinear_evidence(recorder::NonlinearRecorder, lpdf)
    plan = candidate_scoring_plan(lpdf)
    recorder.mode === :linear_pool && _uses_online_candidate_scoring(plan) ?
        :all_good_leaves : recorder.mode
end

function _trajectory_weight(weighting, stepsize)
    weighting === :unit && return 1.0
    weighting === :stepsize && return stepsize
    throw(ArgumentError("unsupported nonlinear trajectory weighting $weighting"))
end

function record_nonlinear!(recorder::NonlinearRecorder, lpdf, leaves, stepsize)
    mode = _effective_nonlinear_evidence(recorder, lpdf)
    mode === :linear_pool && return recorder
    ir = reparametrizer(lpdf)
    has_reparametrization(ir) || return recorder
    plan = candidate_scoring_plan(lpdf)
    plan isa WindowSelectionPlan || _require_indexed(ir)
    trajectory_weight = _trajectory_weight(recorder.trajectory_weighting, stepsize)
    iszero(trajectory_weight) && return recorder

    recorded = false
    for i in eachindex(leaves.dH)
        leaf_weight = if mode === :all_good_leaves
            i != 1 && leaves.dH[i] > recorder.good_leaf_threshold ? 1.0 : 0.0
        else
            leaves.weights[i]
        end
        weight = trajectory_weight * leaf_weight
        iszero(weight) && continue
        _observe_nonlinear!(
            plan,
            ir,
            recorder.online,
            @view(leaves.position[:, i]),
            @view(leaves.gradient[:, i]),
            weight,
        )
        recorded = true
    end
    recorded && _mark_nonlinear_group!(plan, recorder.online)
    recorder
end

reset!(recorder::NonlinearRecorder) = (reset!(recorder.online); recorder)
OnlineStatsBase.fit!(ir::IndexedReparametrization, ors::OnlineReparametrizer, xg::AbstractMatrix...; loss_kwargs=(;), kwargs...) = begin
    length(ors.pairs) == length(ir.pairs) || throw(DimensionMismatch(
        "$(length(ors.pairs)) candidate accumulators for $(length(ir.pairs)) reparametrization pairs"))
    _select_on_pool!(ir.pairs, (k, _) -> last(ors.pairs[k]), xg, loss_kwargs; scale_grids=false)
    ir
end

# --- Hooks for adaptive_warmup_mcmc ---

_reparametrization_ad_backend(p::ReparametrizedProblem) = p.ad_backend
_reparametrization_ad_backend(p::WrappedLogDensityProblem) =
    _reparametrization_ad_backend(parent(p))

# Same shape as `_reparam_objective` above, and for the same reason: a top-level
# function with `Constant` operands rather than a callable carrying them. A struct
# is no safer than a closure here — it is immutable, but its `old_gradient` field
# is an Array, so Enzyme still cannot prove the callable read-only. Both AD sites
# had to move together: `function_annotation` is set on the BACKEND, so leaving
# this one unfixed would keep the annotation mandatory and go on taxing every
# gradient through the hot path.
#
# The two maps write into `Cache` work vectors rather than fresh copies, so one
# gradient preparation serves every column of a transport without allocating:
# each copy was a d-vector, and its Enzyme shadow another, per halo column
# (snag `find-reparametri-e2a5b2a7`).
_transport_objective!(new_position, model_position, old_position,
                      new_ir, old_ir, old_gradient) = begin
    ljac_new, _ = _with_logabsdet_jacobian_into!(model_position, new_ir, new_position)
    ljac_old, _ = _inverse_with_logabsdet_jacobian!(old_position, old_ir, model_position)
    ljac_new + ljac_old + dot(old_gradient, old_position)
end

"""
    _jointly_transport_halo!(lpdf, old_ir, old_position, old_gradient,
                             position, gradient)

Transport halo positions and gradients from `old_ir`'s source coordinates to
the final source coordinates selected in `reparametrizer(lpdf)`. The marginal
search in `optimize!` may mutate its working pool as it selects each source;
this final pass rematerializes the pool from the original positions and
gradients once every source has settled.

For the new-to-old map `S = inverse(old_ir) ∘ new_ir`, the transported gradient
is

```
∇ log|J_S(x_new)| + J_S(x_new)' * g_old.
```

Compute the two terms together as the gradient of the scalar
`log|J_S(x_new)| + dot(g_old, S(x_new))`. This is one AD pass through the full
transform per halo column, so dependencies of a block's location or scale on
other coordinates contribute their chain-rule terms. The wrapped model is
never evaluated.

Every column is computed in a fixed set of d-vectors, allocated and prepared
once per call, so the cost in memory is independent of the number of columns.
Each column is read completely before it is written, so `position` may be
`old_position`.
"""
function _jointly_transport_halo!(lpdf, old_ir, old_position, old_gradient,
                                  position, gradient)
    size(position, 2) == 0 && return gradient
    _halo_transport(_reparametrization_ad_backend(lpdf), reparametrizer(lpdf), old_ir,
                    old_position, old_gradient)(position, gradient)
    gradient
end
# `transport!(position, gradient)` for the (nonempty) pool `old_position`,
# `old_gradient`. It reads the controls of `new_ir` when it is called, so block
# arbitration moves one pool into every trial with one preparation.
function _halo_transport(backend, new_ir, old_ir, old_position, old_gradient)
    # Reuse plain Vectors so the AD point and its gradient have matching
    # storage for every column. A column view can require a shadow of the
    # entire halo and misses the Enzyme extension's pairwise Vector method.
    model_position, x, g_old, g_new =
        ntuple(_ -> Vector{eltype(old_position)}(undef, size(old_position, 1)), 4)
    # Prepared at the first column's values, for backends whose preparation
    # evaluates the objective.
    _transport_position!(x, model_position, new_ir, old_ir, view(old_position, :, 1))
    copyto!(g_old, view(old_gradient, :, 1))
    transport_gradient! = _transport_gradient_method(backend, new_ir, old_ir, x, g_old)
    function (position, gradient)
        columns = zip(eachcol(old_position), eachcol(old_gradient),
                      eachcol(position), eachcol(gradient))
        for (x_old_j, g_old_j, x_new_j, g_new_j) in columns
            _transport_position!(x_new_j, model_position, new_ir, old_ir, x_old_j)
            copyto!(x, x_new_j)
            copyto!(g_old, g_old_j)
            transport_gradient!(g_new, x, g_old)
            g_new_j .= g_new
        end
        nothing
    end
end

"""
    WarmupHMC._transport_gradient_method(backend, new_ir, old_ir, x, g_old)

Return `f!(g_new, x, g_old)`, which writes into `g_new` the gradient in `x` of
`_transport_objective!` for the vectors `x` and `g_old` it is called with. Those
are the same two vectors on every call; their contents change per column.

This method prepares one DifferentiationInterface gradient of the whole objective.
With a reverse-mode `AutoEnzyme` backend and two
[`IndexedReparametrization`](@ref)s, the Enzyme extension differentiates it pair
by pair instead, as for [`_reparam_gradient`](@ref).
"""
function _transport_gradient_method(backend, new_ir, old_ir, x, g_old)
    contexts = (Cache(similar(x)), Cache(similar(x)),
                Constant(new_ir), Constant(old_ir), Constant(g_old))
    prep = prepare_gradient(_transport_objective!, backend, x, contexts...)
    (g_new, x, _) -> value_and_gradient!(_transport_objective!, g_new, prep, backend, x, contexts...)
end
_transport_position!(x_new, model_position, new_ir, old_ir, x_old) = begin
    _with_logabsdet_jacobian_into!(model_position, old_ir, x_old)
    _inverse_with_logabsdet_jacobian!(x_new, new_ir, model_position)
end

# Adding a tiny group effect to a location can round away the effect entirely.
# Compare each model coordinate separately so a large unrelated coordinate cannot
# hide the loss. The unit absolute scale also allows roundoff close to zero.
function _roundtrip_failure(before, after)
    tol = sqrt(eps(eltype(before)))
    for i in eachindex(before, after)
        a, b = before[i], after[i]
        if !(isfinite(a) && isfinite(b) && isapprox(a, b; atol=tol, rtol=tol))
            return (; coordinate=i, before=a, after=b)
        end
    end
    nothing
end

function _pool_roundtrip_rejection(old_ir, ir, old_position, position)
    before = Vector{eltype(position)}(undef, size(position, 1))
    after = similar(before)
    for j in axes(position, 2)
        _with_logabsdet_jacobian_into!(before, old_ir, view(old_position, :, j))
        _with_logabsdet_jacobian_into!(after, ir, view(position, :, j))
        failure = _roundtrip_failure(before, after)
        isnothing(failure) || return (;
            reason="the centering round trip changed a model coordinate of a retained point",
            fields=(; pool_column=j, failure...))
    end
    nothing
end

# A centering switch changes coordinate meaning. Preserve the active physical
# point, just as `_jointly_transport_halo!` preserves the stored history, then
# refresh the density and gradient in the new source frame. Re-evaluating the
# old source vector without transforming it can send the chain far outside the
# typical set at every restarting window.
function _checked_centering_point(lpdf, old_ir, position_and_gradient)
    ir = reparametrizer(lpdf)
    _, physical = old_ir(position_and_gradient.q)
    _, source = _inverse_with_logabsdet_jacobian(ir, physical)
    rejection = if !all(isfinite, source)
        _point_rejection("the chain's current point has nonfinite coordinates in the new frame",
                         ir, source, findall(!isfinite, source))
    else
        _, recovered = ir(source)
        failure = _roundtrip_failure(physical, recovered)
        isnothing(failure) || return position_and_gradient, (;
            reason="the centering round trip changed a model coordinate of the chain's current point",
            fields=failure)
        # Keep the actual nonfinite log density for the rejection diagnostic.
        ℓq, ∇ℓq = LogDensityProblems.logdensity_and_gradient(lpdf, source)
        isfinite(ℓq) && all(isfinite, ∇ℓq) &&
            return DynamicHMC.EvaluatedLogDensity(source, ℓq, ∇ℓq), nothing
        isfinite(ℓq) ?
            _point_rejection("the gradient at the chain's current point is not finite in the new coordinates",
                             ir, source, findall(!isfinite, ∇ℓq)) :
            (; reason="the log density at the chain's current point is not finite in the new coordinates",
               fields=(; log_density=ℓq))
    end
    position_and_gradient, rejection
end

# A candidate can be representable in the streaming scoring evidence but not
# in every point of the linear-adaptation pool (e.g. HSGP scales underflow).
# Treat the coordinate update as a transaction: an unusable transport must not
# poison the metric, nor change the meaning of the preserved sampler state.
# A rejection restores everything the update changed (the controls, the pool
# and the current point), so the run continues exactly as if the selection had
# kept the previous controls. Its warning identifies the failed check.
function _validated_transport!(lpdf, old_ir, old_position, old_gradient,
                               position, gradient, position_and_gradient)
    _jointly_transport_halo!(lpdf, old_ir, old_position, old_gradient,
                             position, gradient)
    ir = reparametrizer(lpdf)
    rejection = if !(all(isfinite, position) && all(isfinite, gradient))
        _pool_rejection(ir, position, gradient)
    else
        _pool_roundtrip_rejection(old_ir, ir, old_position, position)
    end
    if isnothing(rejection)
        point, failure = _checked_centering_point(lpdf, old_ir, position_and_gradient)
        isnothing(failure) && return point
        rejection = failure
    end
    _restore_reparametrization!(ir, old_ir)
    _synchronize_scoring!(lpdf)
    position .= old_position
    gradient .= old_gradient
    @warn "Rejected centering update: $(rejection.reason); keeping the previous coordinates, retained pool and current point" rejection.fields...
    position_and_gradient
end

# What a rejected centering update reports. Pool counts are of states (columns).
# At most five coordinates are listed, each moved pair among them with the
# location and log-scale its map reads there, evaluated as the map evaluates
# them. An identity pair reads neither, so a nonfinite one shows only once
# selection moves its pair.
function _pool_rejection(ir, position, gradient)
    bad_positions = vec(any(!isfinite, position; dims=1))
    bad_gradients = vec(any(!isfinite, gradient; dims=1))
    coordinates = findall(vec(any(!isfinite, position; dims=2) .| any(!isfinite, gradient; dims=2)))
    column = position[:, findfirst(bad_positions .| bad_gradients)]
    (; reason="moving the retained pool into the new coordinates gave nonfinite positions or gradients",
       fields=(; pool_states=size(position, 2),
                 nonfinite_pool_positions=count(bad_positions),
                 nonfinite_pool_gradients=count(bad_gradients),
                 _coordinate_fields(ir, column, coordinates)...))
end
_point_rejection(reason, ir, x, coordinates) =
    (; reason, fields=_coordinate_fields(ir, x, coordinates))
_coordinate_fields(ir, x, coordinates) = (;
    nonfinite_coordinates=Tuple(first(coordinates, 5)),
    n_nonfinite_coordinates=length(coordinates),
    endpoints=_endpoints_at(ir, x, first(coordinates, 5)))
function _endpoints_at(ir::IndexedReparametrization, x, coordinates)
    endpoints = []   # untyped, so each pair prints as `idx => (location = …, …)`
    # The map reads every pair's endpoints with the pairs before it mapped, which
    # the model point agrees with on everything they may read.
    model = nothing
    for (idx, value) in ir.pairs
        idx in coordinates && value isa Reparametrization && !_is_identity(value) || continue
        isnothing(model) && (model = last(ir(x)))
        push!(endpoints, idx => _named_endpoints(map(_read_frame, value.args, _pair_frames(value, model))))
    end
    Tuple(endpoints)
end
_endpoints_at(ir, x, coordinates) = nothing
_named_endpoints((location, log_scale)::Tuple{Any,Any}) = (; location, log_scale)
_named_endpoints(values) = values

# --- Block arbitration by the whole-frame metric-fit loss ---
#
# Per-pair selection (`_select_on_pool!`, or the online scorer) scores each pair
# by its own coordinate's position-gradient correlation. A frame that is wrong
# for a block of pairs reading one log-scale can leave each pair's coordinate
# looking fine while the stiffness lands on the log-scale and location
# coordinates the block reads, which no pair's score sees, and with blocks
# coupled through the data pair-by-pair choices end in a bad joint frame. On a
# joint model whose sites' natural level and Cs-137 inventory are coupled
# through the data, the frames chosen were 1.5-3 times worse by the loss below
# than a constant frame of the same candidate set, and that frame sampled at
# max R-hat 1.004 where the chosen ones reached 1.02-1.10 (snag
# warmuphmc-0-3-4-aeb3d521).
#
# So after the per-pair choice every block is checked against the block-wide
# candidates (each candidate given to all its pairs) by the loss the diagonal
# metric fits: the mean over ALL coordinates of std(position) * std(gradient),
# ≈ 1 where a frame fits, on the retained pool transported into the trial frame
# (`_jointly_transport_halo!`'s pass). A block-wide candidate replaces the
# per-pair choice only when it lowers that loss by `_BLOCK_ARBITRATION_MARGIN`,
# so estimate noise does not overrule the per-pair choice. Blocks are decided in
# order of their first pair (the dependency order), each against the frame the
# earlier decisions left.
#
# Why block-wise: scoring single pairs by the coordinates they read needs each
# pair's location and log-scale Jacobian at every pool state, one accessor VJP
# per pair and state, O(d²) for blocks whose pairs share one accessor
# computation. A block-wide trial is one transport per candidate, O(d) per pool
# state; at most `_MAX_ARBITRATED_BLOCKS` blocks (the largest) and
# `_ARBITRATION_COLUMNS` pool states are used, so the cost stays linear in the
# dimension.
const _BLOCK_ARBITRATION_MARGIN = 1.1
const _MAX_ARBITRATED_BLOCKS = 32
const _ARBITRATION_COLUMNS = 500

# Blocks: the pairs (positions in `pairs`) whose log-scale is one callable
# accessor (`===`), at least two of them, in order of their first pair. A pair
# with a constant log-scale is in no block.
function _centering_blocks(pairs)
    keys = Any[]
    blocks = Vector{Int}[]
    for (k, (_, value)) in enumerate(pairs)
        value isa Reparametrization || continue
        log_scale = value.args[2]
        log_scale isa Real && continue
        n = findfirst(key -> key === log_scale, keys)
        if isnothing(n)
            push!(keys, log_scale)
            push!(blocks, [k])
        else
            push!(blocks[n], k)
        end
    end
    blocks = filter(b -> length(b) > 1, blocks)
    if length(blocks) > _MAX_ARBITRATED_BLOCKS
        blocks = sort(blocks; by=length, rev=true)[1:_MAX_ARBITRATED_BLOCKS]
    end
    sort!(blocks; by=first)
end

# The block-wide candidates of a block: its first pair's `ScaleCentered`
# midpoints where the pool places a grid for it (`scale_centering`), otherwise
# the eleven constants, as the per-pair search scores them.
_block_candidates(grid) = isempty(grid) ? PartiallyCentered.(range(0, 1, 11)) : ScaleCentered.(grid)

# The whole-frame metric-fit loss of transported pool states: the mean over
# coordinates of std(position) * std(gradient), each coordinate's term from
# `_frame_fit_terms`. A coordinate the pool cannot measure (a zero or nonfinite
# spread) has the term `Inf`, so such a trial never wins.
_frame_fit_loss(position, gradient) = mean(_frame_fit_terms(position, gradient))
_frame_fit_terms(position, gradient) = map(axes(position, 1)) do i
    s1, s2 = std(view(position, i, :)), std(view(gradient, i, :))
    isfinite(s1) && isfinite(s2) && s1 > 0 && s2 > 0 ? s1 * s2 : Inf
end

# Re-decide the chains and blocks of `reparametrizer(lpdf)`, whose per-state and
# per-pair choice has just been made, on the pool `old_position`/`old_gradient`
# given in `old_ir`'s source coordinates (chains: "Whole-chain arbitration"
# below). Only the default candidate scoring is arbitrated: a
# `CandidateScoringPlan` owns its criterion. Writes the decisions into the
# reparametrizer's chains and pairs; the caller synchronizes and transports. The
# indexed stages of an `OrderedReparametrization` are arbitrated in stage order,
# each stage's chains before its blocks, each block's midpoint grid placed on its
# stage's frame of the pool, each trial transporting the whole map.
function _arbitrate_blocks!(lpdf, old_ir, old_position, old_gradient)
    ir = reparametrizer(lpdf)
    candidate_scoring_plan(lpdf) isa DirectCandidateScoring || return ir
    components = _native_components(_indexed_map(ir))
    isempty(components) && return ir
    n = size(old_position, 2)
    n > 2 || return ir
    component_blocks = map(c -> _centering_blocks(c.pairs), components)
    component_chain_groups = map(c -> _chain_groups(c.chains), components)
    all(isempty, component_blocks) && all(isempty, component_chain_groups) && return ir
    columns = n <= _ARBITRATION_COLUMNS ? (1:n) :
        unique(round.(Int, range(1, n, _ARBITRATION_COLUMNS)))
    P = old_position[:, columns]
    G = old_gradient[:, columns]
    old_components = _native_components(_indexed_map(old_ir))
    frames = Tuple(_native_frames(_indexed_map(old_ir), P))
    component_grids = map((c, F) -> _scale_grids_on(c.pairs, F), old_components, frames)
    trial = snapshot_reparametrization(ir)
    trial_components = _native_components(_indexed_map(trial))
    X, Gx = similar(P), similar(G)
    transport! = _halo_transport(_reparametrization_ad_backend(lpdf), trial, old_ir, P, G)
    trial_terms() = begin
        transport!(X, Gx)
        all(isfinite, X) && all(isfinite, Gx) || return fill(Inf, size(X, 1))
        _frame_fit_terms(X, Gx)
    end
    trial_loss() = mean(trial_terms())
    set_block!(pairs, block, sources) = for (k, source) in zip(block, sources)
        idx, value = pairs[k]
        pairs[k] = idx => Reparametrization(value.target, source, value.args...)
    end
    for (blocks, grids, groups, component, old_component, F) in
            zip(component_blocks, component_grids, component_chain_groups,
                trial_components, old_components, frames)
        # Chains first, as selection takes them: a group's learned controls
        # against its whole-chain alternatives.
        chains = component.chains
        for group in groups
            chosen = [_copied_controls(chains[k]) for k in group]
            alternatives = [_chain_alternatives(old_component.chains[k], chains[k], F, G)
                            for k in group]
            chosen_terms = trial_terms()
            proposals, terms = [chosen], [chosen_terms]
            for i in eachindex(first(alternatives))
                proposal = [something(alternatives[n][i], chosen[n]) for n in eachindex(group)]
                all(n -> _same_controls(proposal[n], chosen[n]), eachindex(group)) && continue
                foreach(_set_chain_controls!, chains[group], proposal)
                push!(proposals, proposal)
                push!(terms, trial_terms())
            end
            foreach(_set_chain_controls!, chains[group], proposals[_chain_choice(terms)])
        end
        pairs = component.pairs
        for block in blocks
            chosen = [last(pairs[k]).source for k in block]
            chosen_loss = trial_loss()
            best, best_loss = chosen, chosen_loss
            for candidate in _block_candidates(grids[first(block)])
                set_block!(pairs, block, Iterators.repeated(candidate))
                loss = trial_loss()
                loss < best_loss && ((best, best_loss) = (fill(candidate, length(block)), loss))
            end
            best_loss * _BLOCK_ARBITRATION_MARGIN < chosen_loss || (best = chosen)
            set_block!(pairs, block, best)
        end
    end
    foreach((c, t) -> (c.pairs .= t.pairs; _restore_chains!(c.chains, t.chains)),
            components, trial_components)
    ir
end

# --- Whole-chain arbitration ---
#
# A Markov chain's per-state selection fits each state's location share by an
# unweighted regression of the state on its location over the window's
# evidence, then scores each state's scale exponent by its own coordinate's
# position-gradient correlation, which does not change with the coordinate's
# scale. Neither sees what a share below one does where the chain's scale is
# small: the coordinate `(w - phi m) q^(c-1)` keeps `(1 - phi) m q^(c-1)`, which
# grows as the scale `q` falls and moves every state's coordinate with the
# scale and the location's own coordinates. On a weak shared AR(1) factor of 75
# quarters whose level sat near 0.75, the adapted shares of 0.87-0.98 left the
# scale's lower tail unvisited and gave 28 bulk ESS per chain where the
# standardized innovations gave 238 (snag markovchain-leve-166430a8).
#
# So after the per-state choice every chain (in at most
# `_MAX_ARBITRATED_CHAIN_GROUPS` groups of consecutive chains per stage, a group
# trialled as one) is checked, as blocks of pairs are, by the whole-frame
# metric-fit loss on the retained pool moved into each trial frame, against:
#
# - its two exact endpoints, the standardized innovation `(phi, c) = (1, 0)` and
#   the state as the readings see it `(0, 1)`, and for a chain with a reference
#   also the state relative to the reference `(phi, psi, c) = (0, 1, 1)`;
# - the shares refitted in the chosen frame's own units: each state's share
#   minimizes the variance of its chosen coordinate `(w - phi m) exp(-L)`, a
#   regression of `w exp(-L)` on `m exp(-L)` (and `R exp(-L)`), keeping each
#   state's chosen scale;
# - for a chain that can take scale-dependent controls, the constant per-state
#   choice it would make without them.
#
# The loss is taken over the coordinates the trials change (`_chain_choice`), and
# the learned loss must exceed the alternative's by the factor
# `_BLOCK_ARBITRATION_MARGIN`. The learned controls and up to five alternatives
# each transport at most `_ARBITRATION_COLUMNS` pool states once per group,
# so the cost stays linear in the dimension.
const _MAX_ARBITRATED_CHAIN_GROUPS = 32

# The index of the chosen trial among a chain group's trials, given each one's
# per-coordinate terms; the first trial is the learned controls.
#
# A coordinate no trial changes adds the same term to each. In the population,
# when integration by parts gives Cov(x_i, g_i) = -1, Cauchy-Schwarz bounds the
# product of the standard deviations below by 1. A finite pool need not satisfy
# that bound. Averaged over the whole
# frame, such coordinates dilute the chain's misfit below the margin: on the weak
# factor (75 states of 194 coordinates, a representative pool) the innovation's
# whole-frame loss was 7% below the learned controls' and did not replace them,
# while the sampling it gave was 2-3 times as efficient. So the trials are
# compared over the coordinates where some trial's term differs from the learned
# controls' (beyond rounding): the chain's states, and the coordinates its scale,
# location and reference read. The margin keeps its meaning for a chain alone.
function _chain_choice(terms)
    changed = findall(i -> any(t -> !(t[i] ≈ first(terms)[i]), terms), eachindex(first(terms)))
    isempty(changed) && return 1
    losses = [mean(view(t, changed)) for t in terms]
    best = argmin(losses)
    losses[best] * _BLOCK_ARBITRATION_MARGIN < first(losses) ? best : 1
end

# The chains of one stage in at most `_MAX_ARBITRATED_CHAIN_GROUPS` groups of
# consecutive chains.
function _chain_groups(chains)
    n = length(chains)
    groups = min(n, _MAX_ARBITRATED_CHAIN_GROUPS)
    [(div((i - 1) * n, groups) + 1):div(i * n, groups) for i in 1:groups]
end

_set_chain_controls!(chain, controls) = (_restore_chain!(chain, controls); nothing)
_same_controls(a, b) = a.phi == b.phi && a.c == b.c && a.psi == b.psi && a.curves == b.curves

# A chain's alternatives to its chosen controls, in a fixed order (`nothing`
# where one does not apply): the innovation, the state as read, the state
# relative to the reference, the refitted shares and the constant choice.
# `old` is the chain the evidence was drawn in; `positions` are in its stage's
# frame, `gradients` the sampler's.
function _chain_alternatives(old, chosen, positions, gradients)
    T = length(chosen.states)
    r = _chain_root(chosen)
    constant(phi, c, psi) = (; phi, psi, c,
        curves=_has_curves(chosen) ? ChainCurves(fill(Inf, T), zeros(T)) : nothing)
    [constant(ones(T), zeros(T), zeros(T)),
     constant(zeros(T), ones(T), zeros(T)),
     _has_reference(chosen) ? constant(zeros(T), ones(T), [t == r ? 0.0 : 1.0 for t in 1:T]) : nothing,
     _refitted_shares(old, chosen, positions, gradients),
     _has_curves(chosen) ? _constant_choice(old, positions, gradients) : nothing]
end

# The chosen controls with each constant state's shares refitted to minimize
# the variance of its chosen coordinate over the evidence.
function _refitted_shares(old, chosen, positions, gradients)
    T = length(chosen.states)
    r = _chain_root(chosen)
    decoded, selected = _controls(old), _controls(chosen)
    w, m, R, a = zeros(T), zeros(T), zeros(T), zeros(T)
    regression = [_ChainRegression() for _ in 1:T]
    for k in axes(positions, 2)
        x = view(positions, :, k)
        frames = _chain_frames(old, x)
        _chain_column!(w, m, R, a, old, decoded, decoded, x, view(gradients, :, k), frames)
        for t in 1:T
            scale = exp(-_rule_at(selected, frames, r, t)[2])
            _observe_regression!(regression[t], w[t] * scale, m[t] * scale, R[t] * scale, 1.0)
        end
    end
    controls = _copied_controls(chosen)
    for t in 1:T
        _has_curves(chosen) && chosen.curves.midpoint[t] != Inf && continue
        controls.phi[t], controls.psi[t] =
            _fit_location_shares(regression[t], chosen, t, chosen.phi[t], chosen.psi[t])
    end
    controls
end

# The constant per-state controls selection chooses from the evidence when it
# scores no scale-dependent candidates.
function _constant_choice(old, positions, gradients)
    chain = copy(old)
    _select_chain!(Pair{Any,Bool}[], chain, positions, gradients; curve_candidates=false)
    _copied_controls(chain)
end

# One change of centering at a restarting window, whatever selects it.
# `select!(old_ir, old_position, old_gradient)` writes the new controls into
# `reparametrizer(lpdf)`, given the map and the pool as they were, and returns
# whether it changed any. The scoring plans are then synchronized, and the pool
# and the chain's point moved into the new coordinates, or everything is restored
# (`_validated_transport!`). `select!` may use the live pool as working memory:
# the transport rewrites it.
function _refit_centering!(select!, lpdf, halo_position, halo_gradient, position_and_gradient)
    old_ir = snapshot_reparametrization(reparametrizer(lpdf))
    old_position, old_gradient = copy(halo_position), copy(halo_gradient)
    changed = select!(old_ir, old_position, old_gradient)
    _synchronize_scoring!(lpdf)
    changed || return position_and_gradient
    _validated_transport!(lpdf, old_ir, old_position, old_gradient,
                          halo_position, halo_gradient, position_and_gradient)
end

find_reparametrization!(lpdf, halo_position, halo_gradient, position_and_gradient) =
    _find_reparametrization!(lpdf, nothing, halo_position, halo_gradient, position_and_gradient)

function find_reparametrization!(lpdf, recorder::NonlinearRecorder,
                                  halo_position, halo_gradient,
                                  position_and_gradient)
    plan = candidate_scoring_plan(lpdf)
    plan isa WindowSelectionPlan && return _select_reparametrization!(
        plan, lpdf, recorder, halo_position, halo_gradient, position_and_gradient,
    )
    streaming = _effective_nonlinear_evidence(recorder, lpdf) !== :linear_pool
    _find_reparametrization!(lpdf, streaming ? recorder : nothing,
                             halo_position, halo_gradient, position_and_gradient)
end

# Select among the candidates scored on the retained pool (`recorder` is
# `nothing`), or among those `recorder` scored as the window streamed in.
function _find_reparametrization!(lpdf, recorder, halo_position, halo_gradient,
                                  position_and_gradient)
    ir = reparametrizer(lpdf)
    has_reparametrization(ir) || return position_and_gradient
    _require_indexed(ir)
    indexed = _indexed_map(ir)
    online = isnothing(recorder) ? nothing : recorder.online
    point = _refit_centering!(lpdf, halo_position, halo_gradient,
                              position_and_gradient) do old_ir, old_position, old_gradient
        if indexed isa OrderedReparametrization
            _select_ordered_stages!(indexed, _indexed_map(old_ir), online,
                                    _reparametrization_ad_backend(lpdf),
                                    position_and_gradient.q, old_position, old_gradient)
        elseif isnothing(online)
            optimize!(indexed, halo_position, halo_gradient)
        else
            optimize!(indexed, online)
        end
        _arbitrate_blocks!(lpdf, old_ir, old_position, old_gradient)
        true
    end
    isnothing(recorder) && return point
    reset!(recorder)
    # The pool is now in the frame the next window samples in, accepted or rolled back.
    _place_scale_candidates!(online, indexed, halo_position)
    point
end

# A selection plan's boundary step. `:linear_pool` hands over the retained pool;
# the streaming modes filled `recorder.online` during the window.
function _select_reparametrization!(plan::WindowSelectionPlan, lpdf,
                                    recorder::NonlinearRecorder,
                                    halo_position, halo_gradient,
                                    position_and_gradient)
    ir = reparametrizer(lpdf)
    has_reparametrization(ir) || return position_and_gradient
    point = _refit_centering!(lpdf, halo_position, halo_gradient,
                              position_and_gradient) do _, old_position, old_gradient
        evidence = _effective_nonlinear_evidence(recorder, lpdf) === :linear_pool ?
            (old_position, old_gradient) : _sample_evidence(recorder.online)
        plan.select!(ir, evidence...) === true
    end
    reset!(recorder.online)
    point
end

# Draws are stored in the SAMPLING parametrization: `logdensity` receives the
# sampler position in `source` coordinates and maps it through `ir`
# (source -> target) before handing `y` to the inner problem. Reporting draws in
# the model's own (`target`) parametrization therefore applies `ir` itself.
# Applying `inverse(ir)` here maps target -> source, i.e. the wrong direction —
# it was a no-op only while adaptation left `source == target`.
#
# A `log_density` vector, one recorded value per draw, moves with the draws:
# `logdensity` adds the map's log-Jacobian to the inner problem's, so the
# model's own log density at the mapped draw is the recorded value minus it.
reparametrize!(lpdf, posterior_position, log_density=nothing) = begin
    ir = reparametrizer(lpdf)
    has_reparametrization(ir) || return
    for (j, col) in enumerate(eachcol(posterior_position))
        ljac, y = ir(col)
        col .= y
        isnothing(log_density) || (log_density[j] -= ljac)
    end
end
