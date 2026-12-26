_initial_diagonal_scale(squared_scale::AbstractMatrix) =
    Diagonal(sqrt.(Float64.(diag(squared_scale))))

# EVERYTHING HERE MUST SCALE LINEARLY IN THE DIMENSION (user rule, decision
# `1o12joq`). Pathfinder's covariance is a low-rank-plus-diagonal
# `WoodburyPDMat`, and its own factorization keeps that structure: O(d k)
# memory and O(d k) per product. `f210206` replaced it with a dense
# `cholesky(Symmetric(Σ)).L` for every init — O(d²) memory, O(d³) to build,
# O(d²) per leapfrog step (425 µs against 35 µs per product at d = 2000) — as
# a side effect of fixing plain-matrix inits. The methods below keep the
# structure wherever the input has one.
_initial_pathfinder_scale(squared_scale::Pathfinder.WoodburyPDMat, dimension) =
    MatrixFactorization(factorize(squared_scale).L, Diagonal(ones(dimension)))
_initial_pathfinder_scale(squared_scale::Diagonal, dimension) =
    MatrixFactorization(_initial_diagonal_scale(squared_scale), Diagonal(ones(dimension)))
function _initial_pathfinder_scale(squared_scale::AbstractMatrix, dimension)
    # Only a caller-supplied DENSE squared scale (an explicit `init` NamedTuple)
    # lands here, and it is already O(d²): the caller chose dense. Ask for the
    # Cholesky factor explicitly — `factorize(::Matrix)` may return a
    # `BunchKaufman` decomposition, which can be upper-factorized and has no
    # `.L`, so the generic factorization is not a portable square root.
    MatrixFactorization(cholesky(Symmetric(squared_scale)).L, Diagonal(ones(dimension)))
end

initialize_mcmc(lpdf, ::Missing; kwargs...) = initialize_mcmc(lpdf, 2.; kwargs...)
initialize_mcmc(lpdf, init::Real; kwargs...) = initialize_mcmc(lpdf, Uniform(-init,+init); kwargs...)

# A locally plausible fit can still be far down a log-scale tail, or on the way
# to the region with the mass. Compare the paths by the ELBO of their refined fits
# (`_pathfinder_score`), retaining only the best checked start. Keep the first on
# ties, including an all-nonfinite batch.
_pathfinder_rank(elbo) = isfinite(elbo) ? elbo : -Inf

function initialize_mcmc(lpdf, init::Distribution; rng, ntries=10,
        pathfinder_paths=_DEFAULT_PATHFINDER_PATHS, kwargs...)
    paths = _check_pathfinder_paths(pathfinder_paths)
    target = _PathfinderTarget(lpdf)
    for attempt in 1:ntries
        best, best_score = nothing, nothing
        for i in 1:paths
            candidate = try
                q = rand(rng, init, LogDensityProblems.dimension(lpdf))
                label = paths == 1 ? "Pathfinder" : "Pathfinder $i/$paths"
                _pathfinder_from_start(lpdf, q; rng, recover=false, label, kwargs...)
            catch err
                err isa Union{InterruptException,OutOfMemoryError,StackOverflowError} && rethrow()
                isnothing(best) && i == paths && attempt == ntries && rethrow()
                @warn "Skipping failed Pathfinder path" attempt path=i exception=err
                continue
            end
            paths == 1 && return candidate.start
            score = _pathfinder_score(target, candidate; rng)
            if isnothing(best) || score > best_score
                best, best_score = candidate, score
            end
        end
        isnothing(best) || return best.start
    end
end
pathfinder_callback(progress) = (state, args...) -> (update_progress!(progress, state.iter); false)

# ── Initialization diagnostics ──────────────────────────────────────────────
#
# A non-finite log density at the starting point used to surface five frames
# downstream, as a bare length check on `elbo_estimates` — an ELBO diagnostic for
# what is really a broken model or a broken starting point. The chain: Pathfinder's
# `OptimizationCallback` runs with `fail_on_nonfinite=true`, so a non-finite
# objective OR gradient halts L-BFGS at iteration 0; a zero-length trajectory
# leaves no fit distributions to score; `maximize_elbo` returns an empty ELBO
# vector; and `pathfinder` does not throw — it warns and hands back a structurally
# valid `PathfinderResult` carrying that empty vector.
#
# BOTH checks below are needed, and the second is not made redundant by the first:
# an empty `elbo_estimates` can also follow a first-step line-search failure or
# convergence at iteration 0, both from a perfectly finite starting point.

"Bounded one-line summary of `v`'s non-finite entries, so a large vector stays readable."
function _nonfinite_summary(v; limit=5)
    bad = findall(!isfinite, v)
    isempty(bad) && return "all $(length(v)) components finite"
    shown = first(bad, limit)
    detail = join(("[$i] = $(v[i])" for i in shown), ", ")
    length(bad) > length(shown) && (detail *= ", …")
    "$(length(bad)) of $(length(v)) components non-finite ($detail)"
end

_nonfinite_init_message(logdensity, gradient, init) = """
    Initialization failed: $(
        !isfinite(logdensity) && !all(isfinite, gradient) ? "the log density and its gradient are" :
        !isfinite(logdensity)                             ? "the log density is" :
                                                            "the gradient of the log density is"
    ) not finite at the initial point.

      log density at init: $logdensity
      gradient at init:    $(_nonfinite_summary(gradient))
      init:                $(length(init)) components, extrema \
    $(isempty(init) ? "(empty)" : string(extrema(init)))

    An optimizer cannot move away from such a point. Pathfinder's optimization
    callback runs with `fail_on_nonfinite=true`, so L-BFGS halts at iteration 0 and
    no variational approximation is ever formed.

    WarmupHMC only sees the numbers your log-density callable returned. If that
    callable catches the model's own exception and returns NaN — a common pattern
    around BridgeStan — then the underlying message (e.g. "Exception: ... at line N
    of model.stan") exists only inside that callable and never reaches WarmupHMC.
    Surface it there if you need the cause.

    Usual causes: the model errors, overflows or underflows at this parameter value;
    a badly scaled parameterization; or an `init=` outside the model's support.
    """

# The bounded fork stores the selected estimate even without a trace.
# Released Pathfinder keeps the estimates indexed by iteration.
function _pathfinder_estimate(result)
    hasproperty(result, :fit_elbo_estimate) && return result.fit_elbo_estimate
    isempty(result.elbo_estimates) ? nothing : result.elbo_estimates[result.fit_iteration]
end
_has_pathfinder_fit(result) = !isnothing(_pathfinder_estimate(result))

_empty_elbo_message(result) = """
    Initialization failed: Pathfinder produced no ELBO estimates, so there is no
    variational fit to initialize from.

    No scored fit means the L-BFGS trajectory had length zero — not one
    step was ever accepted, so no approximating distribution was formed and there was
    nothing to score. Pathfinder does not throw for this: it warns ("Pathfinder failed
    after N tries") and returns a structurally valid result without a scored fit.
    This one reports num_tries = $(result.num_tries), fit_iteration = $(result.fit_iteration).

    Three ways to get here:
      * a non-finite log density or gradient at the starting point — the optimization
        callback halts L-BFGS at iteration 0. When the result came from WarmupHMC's own
        Pathfinder call that case is already checked and reported explicitly BEFORE
        Pathfinder runs, so reaching THIS message points at one of the other two.
      * the line search failed on its very first step, from a finite but pathological
        starting point.
      * the optimizer declared convergence at iteration 0 — the starting point is
        already stationary.

    Pathfinder does not retry from a fresh point by default (`mypathfinder` sets
    `ntries=1`). A caller-supplied vector `init` does not reach this error: a
    stationary start, or one Pathfinder returns no fit from, is retried from
    jittered starts and then falls back to a unit diagonal metric at the start
    (`_pathfinder_from_start`). So this result came from a `PathfinderResult`
    passed as `init`, or from one of WarmupHMC's own random starts, which
    `initialize_mcmc(lpdf, ::Distribution)` draws in up to `ntries` batches.
    """

"""
    _check_finite_init(lpdf, init)

Evaluate `lpdf` and its gradient at `init`; return the gradient, or throw an
explicit, actionable error when either is non-finite.

The evaluation itself is not optional — it also works around
https://github.com/roualdes/bridgestan/issues/272, which is why its result used to
be computed and discarded here.
"""
function _check_finite_init(lpdf, init)
    logdensity, gradient = LogDensityProblems.logdensity_and_gradient(lpdf, init)
    (isfinite(logdensity) && all(isfinite, gradient)) && return gradient
    error(_nonfinite_init_message(logdensity, gradient, init))
end

# ── A stationary start ──────────────────────────────────────────────────────
#
# A caller-supplied start can be a stationary point of the log density: a MAP
# estimate, an empirical-Bayes mode (snag `pathfinder-start-890fde27`:
# NLMEEstimation's Louis information and `saem(…; η0 = modes)` start every
# subject's chain at its FOCE(I) mode). Optim's L-BFGS then declares convergence
# before its first step, Pathfinder's trajectory has length zero, no Gaussian is
# scored, and the result carries an empty `elbo_estimates` — the shape a
# first-step line-search failure from a finite start gives too. Pathfinder
# cannot fit anything there, but the sampler does not need it to: L-BFGS from a
# point a small random distance away walks back to the mode, and its
# inverse-Hessian fit along that path is the same curvature-informed metric
# Pathfinder gives from any other start. Measured on a 20-dimensional Gaussian
# whose scales span e^±1.5 (`bench/stationary_start.jl`): the fitted scales'
# mean |log ratio| to the true ones is 0.13–0.17 for jitters of 0.01–3, against
# 0.14 from a random ±2 start and 0.79 for a unit metric, 20 of 20 seeds. So a
# stationary start, or one Pathfinder returns no fit from, is retried from the
# start plus a Gaussian jitter of `_STATIONARY_START_JITTERS[i]` per coordinate,
# once per entry; if no try fits, the chain starts exactly at the given position
# with a unit diagonal metric (the `NamedTuple` form), with a warning. Only
# caller-supplied vector starts recover this way: WarmupHMC's own random draws
# have no basin worth keeping and redraw instead (`initialize_mcmc(lpdf,
# ::Distribution)`). The retries are WarmupHMC's own loop rather than
# Pathfinder's `ntries`, which `deepcopy`s the optimization problem, and so the
# target, on every retry.

"Per-coordinate standard deviations of the successive jitters of a stationary start."
const _STATIONARY_START_JITTERS = (0.05, 1.0)

"""
    _stationary_start(gradient)

Whether Optim's L-BFGS declares convergence at a start with this `gradient`
before taking a step: its largest component is at most the optimizer's gradient
tolerance (`Optim.Options().g_abstol`, 1e-8). Measured on a Gaussian, a start
whose largest gradient component is 1e-7 gives a 29-iteration trajectory, 1e-8
none.
"""
_stationary_start(gradient) = maximum(abs, gradient) <= Pathfinder.Optim.Options().g_abstol

initialize_mcmc(lpdf, init::AbstractVector; pathfinder_paths=_DEFAULT_PATHFINDER_PATHS, kwargs...) =
    _pathfinder_from_start(lpdf, init; recover=true, kwargs...).start

# A large immutable target would be copied inline into the progress closure,
# both optimizer callbacks and the Pathfinder result's input. LLVM can spend
# minutes compiling those copies. Keep one typed reference for the whole start.
mutable struct _PathfinderTarget{P} <: WrappedLogDensityProblem{P}
    const posterior::P
end
Base.parent(p::_PathfinderTarget) = p.posterior

"""
    _pathfinder_from_start(lpdf, init; rng, progress, maxiters=100, recover, kwargs...)

Return the checked `start` and its fit's `elbo` from the optimizer start `init`.
With `recover=true` a stationary start, or one Pathfinder returns no fit from, is
retried from jittered starts and then falls back to a unit diagonal metric at
`init` (the comment above); with `recover=false` such a start throws the
`_empty_elbo_message` error.
"""
function _pathfinder_from_start(problem, init; rng, progress, maxiters=100, recover,
        label="Pathfinder", kwargs...)
    lpdf = _PathfinderTarget(problem)
    with_progress(progress, maxiters; description=label, transient=true) do pprogress
        gradient = _check_finite_init(lpdf, init)
        callback = pathfinder_callback(pprogress)
        # Each run with the recorder of its trajectory (`_pathfinder_path`).
        pathfind(start) = let recorder = _TrajectoryRecorder(lpdf)
            (_pathfinder_or_refit(lpdf; rng, init=start, callback, maxiters, recorder, kwargs...), recorder)
        end
        stationary = recover && _stationary_start(gradient)
        result, recorder = stationary ? (nothing, nothing) : pathfind(init)
        if recover && (stationary || !_has_pathfinder_fit(result))
            why = stationary ?
                "the start is a stationary point of the log density (largest gradient " *
                "component $(maximum(abs, gradient)))" :
                "Pathfinder returned no fit from the start (its L-BFGS trajectory had length zero)"
            for scale in _STATIONARY_START_JITTERS
                jittered = init .+ scale .* randn(rng, length(init))
                isnothing(_evaluate_if_finite(lpdf, jittered)) && continue
                result, recorder = pathfind(jittered)
                _has_pathfinder_fit(result) && break
            end
            if isnothing(result) || !_has_pathfinder_fit(result)
                @warn "Initialization: $why, and Pathfinder found no fit from the jittered starts " *
                    "either (per-coordinate sd $(join(_STATIONARY_START_JITTERS, ", "))). The " *
                    "chain starts exactly at the given position with a unit diagonal metric."
                start = initialize_mcmc(lpdf, (; position=collect(Float64, init),
                    squared_scale=ones(length(init))))
                return (; start, elbo=-Inf)
            end
            @info "Initialization: $why; Pathfinder ran from the start plus a Gaussian jitter " *
                "instead, and the chain starts from that run's draw with its metric." maxlog=1
        end
        _pathfinder_candidate(lpdf, result; progress=pprogress, maxiters, recorder, kwargs...)
    end
end

initialize_mcmc(lpdf, init::PathfinderResult; pathfinder_paths=_DEFAULT_PATHFINDER_PATHS, kwargs...) =
    _pathfinder_candidate(lpdf, init; kwargs...).start

function _pathfinder_candidate(lpdf, init; rng=init.rng, progress=nothing, maxiters=100,
        recorder=nothing, kwargs...)
    estimate = _pathfinder_estimate(init)
    isnothing(estimate) && error(_empty_elbo_message(init))
    # What the checks read of the L-BFGS trajectory, in memory independent of
    # its length: `recorder` rode along WarmupHMC's own run; a caller's result
    # without its trace is replayed (`_pathfinder_path`).
    path = _pathfinder_path(lpdf, init, recorder)
    # The start is a point at which the target is finite: the draw, a redraw, or
    # an L-BFGS iterate (`_finite_pathfinder_start`). `rng` is the stream
    # Pathfinder drew on, so a redraw continues it as a second draw would have.
    # A fit can be too wide even when its draw is finite. In that case retry
    # on a rescaled target (`_rescaled_pathfinder_start`).
    position_and_gradient = _finite_pathfinder_start(lpdf, init, path, rng)
    isnothing(position_and_gradient) &&
        return _rescaled_pathfinder_start(lpdf, init, path; rng, progress, maxiters, kwargs...)
    position = position_and_gradient.q
    dimension = length(position)
    squared_scale = init.fit_distribution.Σ
    scale = _initial_pathfinder_scale(squared_scale, dimension)
    start = initialize_mcmc(lpdf, (;position, position_and_gradient, scale, squared_scale,
        center=init.fit_distribution.μ))
    (; start, elbo=estimate.value)
end
# What a sampler whose first metric is diagonal reads from an initializer: its
# covariance. Only the adaptive sampler applies a bare factor `scale`.
_covariance_start(initial) = hasproperty(initial, :squared_scale) ? initial : throw(ArgumentError(
    "`init=(; position, scale)` starts `adaptive_warmup_mcmc` and `completion_warmup_mcmc` only. " *
    "This sampler starts from a diagonal metric: pass `init=(; position, squared_scale)`, " *
    "a covariance or a vector of variances."))
initialize_mcmc(lpdf, init::NamedTuple; kwargs...) = begin
    haskey(init, :position) && (haskey(init, :squared_scale) || haskey(init, :scale)) || throw(ArgumentError(
        "init NamedTuple must contain `position` and `squared_scale` or `scale`; got keys $(keys(init))"
    ))

    dimension = LogDensityProblems.dimension(lpdf)
    position = init.position
    position isa AbstractVector || throw(ArgumentError(
        "init.position must be an AbstractVector of length $dimension; got $(typeof(position))"
    ))
    length(position) == dimension || throw(ArgumentError(
        "init.position must have length $dimension; got length $(length(position))"
    ))

    # Existing initializers can contain both fields; their covariance remains
    # authoritative. A scale-only initializer never constructs its covariance.
    if !haskey(init, :squared_scale)
        scale = _initial_supplied_scale(init.scale, dimension)
        return merge(init, (; position=copy(position), scale))
    end
    squared_scale = init.squared_scale
    if squared_scale isa AbstractVector
        length(squared_scale) == dimension || throw(ArgumentError(
            "init.squared_scale as a diagonal variance vector must have length $dimension; " *
            "got length $(length(squared_scale))"
        ))
        squared_scale = Diagonal(collect(Float64, squared_scale))
    elseif squared_scale isa AbstractMatrix
        size(squared_scale) == (dimension, dimension) || throw(ArgumentError(
            "init.squared_scale as a full squared-scale matrix must have size " *
            "($dimension, $dimension); got size $(size(squared_scale))"
        ))
    else
        throw(ArgumentError(
            "init.squared_scale must be either a diagonal variance vector of length $dimension " *
            "or a full squared-scale matrix of size ($dimension, $dimension); " *
            "got $(typeof(squared_scale))"
        ))
    end
    # A zero or non-finite diagonal variance becomes a singular metric that only
    # fails at the first momentum draw, as a bare `SingularException`. (A dense
    # matrix that is not positive definite already fails in its Cholesky.)
    if squared_scale isa Diagonal
        bad = findfirst(v -> !(isfinite(v) && v > 0), squared_scale.diag)
        isnothing(bad) || throw(ArgumentError(
            "init.squared_scale must hold finite, positive variances; " *
            "entry $bad is $(squared_scale.diag[bad])"
        ))
    end

    merge(init, (;position, squared_scale))
end

function _initial_supplied_scale(scale, dimension)
    scale isa AbstractVector && return _initial_supplied_scale(Diagonal(collect(Float64, scale)), dimension)
    scale isa AbstractMatrix || throw(ArgumentError(
        "init.scale must be a scale vector or a finite, nonsingular real matrix factor"))
    size(scale) == (dimension, dimension) || throw(DimensionMismatch(
        "init.scale must have size ($dimension, $dimension); got $(size(scale))"))
    L = _copy_initial_scale(scale)
    logdet, sign = logabsdet(L)
    isfinite(logdet) && !iszero(sign) || throw(ArgumentError(
        "init.scale must be finite and nonsingular"))
    L
end

_copy_initial_scale(scale::Union{Diagonal,LinearAlgebra.AbstractTriangular,AbstractMatrixExpression}) = deepcopy(scale)
_copy_initial_scale(scale::AbstractMatrix) = _DenseScale(scale)

# The policy is part of the checkpoint's kernel contract. Old checkpoints
# predate this choice and retain their adaptive interpretation.
function _resolve_adaptation(adaptation, nonlinear_adapt, centering_schedule;
                             saved=nothing, scale_centering=false)
    mode = something(adaptation, isnothing(saved) ? :all : get(saved, :adaptation, :all))
    mode in (:all, :stepsize) || throw(ArgumentError("adaptation must be :all or :stepsize"))
    if !isnothing(saved) && mode !== get(saved, :adaptation, :all)
        throw(ArgumentError("adaptation cannot change on resume; omit it to inherit the checkpoint's policy"))
    end
    if mode === :stepsize
        nonlinear_adapt === true && throw(ArgumentError("adaptation=:stepsize requires nonlinear_adapt=false (or omitted)"))
        something(centering_schedule, :window) === :window || throw(ArgumentError(
            "adaptation=:stepsize requires centering_schedule=:window (or omitted)"))
        scale_centering && throw(ArgumentError("adaptation=:stepsize cannot be combined with scale_centering=true"))
        nonlinear_adapt = false
    end
    mode, nonlinear_adapt
end
# ── The optimizer's objective: O(d), never a d × d Hessian buffer ───────────
#
# Pathfinder builds Optimization.jl's `OptimizationFunction` from a log density
# itself, without a `hess_prototype`. OptimizationOptimJL then wraps EVERY Optim
# optimizer, L-BFGS included, in an `Optim.TwiceDifferentiable`, whose Hessian
# buffer defaults to `NLSolversBase.alloc_H(x, F) = x * x'` — a dense d × d
# matrix the constructor copies once more: 2 × d² × 8 bytes that a first-order
# method never reads (OptimizationOptimJL 0.4.22 `src/OptimizationOptimJL.jl:289`;
# SciML/Optimization.jl#893 reported it and was closed by #910, which converted
# only the constrained path). At d = 35,784 that is 20 GB for a start whose
# every other part is O(d · k) (snag `pathfinder-start-ff294a50`). The buffer
# takes the prototype's shape when one is given, so WarmupHMC hands Pathfinder
# the objective itself with a `Diagonal` prototype: O(d). `pathfinder` on an
# `OptimizationFunction` is Pathfinder's public entry point, and its contract
# is the one Pathfinder's own builder satisfies — `f` is the NEGATIVE log
# density, `grad` its gradient — so the trajectory, the fit, the ELBO and the
# draw are bit-identical (`test/linear_scaling.jl`). No `hess` is supplied even
# for a second-order target: L-BFGS never asks for one, and WarmupHMC never
# forms a full Hessian.
#
# `threw` is set when an evaluation of the target throws. Pathfinder evaluates
# the target only through this objective (its ELBO's `logp` is `-f`), so a
# `PosDefException` that leaves a Pathfinder run with `threw` unset came from
# Pathfinder's own fit (`_pathfinder_or_refit`).
function _pathfinder_objective(lpdf, adtype, threw::Base.RefValue{Bool}=Ref(false))
    f(x, _...) = _flag_throw(threw) do
        -LogDensityProblems.logdensity(lpdf, x)
    end
    grad(res, x, _...) = _flag_throw(threw) do
        res .= .-last(LogDensityProblems.logdensity_and_gradient(lpdf, x))
        res
    end
    Pathfinder.SciMLBase.OptimizationFunction(f, adtype; grad,
        hess_prototype=Diagonal(zeros(LogDensityProblems.dimension(lpdf))))
end

"`f()`, setting `threw[]` before rethrowing anything it throws."
function _flag_throw(f, threw)
    try
        f()
    catch
        threw[] = true
        rethrow()
    end
end

"The L-BFGS Pathfinder's trajectory is optimized with: `history_length` curvature pairs, Hager–Zhang line search."
_pathfinder_optimizer(history_length) = Pathfinder.Optim.LBFGS(;
    m=history_length,
    linesearch=Pathfinder.LineSearches.HagerZhang(),
    alphaguess=Pathfinder.LineSearches.InitialHagerZhang()
)

# ── Pathfinder without its trace: memory independent of `maxiters` ──────────
#
# A released Pathfinder (0.10.9) keeps its whole L-BFGS trajectory, the
# Gaussian it fits at every iterate and the ELBO draws of every fit until it
# returns: 8 · d · L · (4 · history + 5 + ndraws_elbo) bytes for L iterates
# (snag `atlas-pathfinder-5cae9aa7`), so a start's memory grows with `maxiters`
# (snag `pathfinder-start-30deca51`: Bruno passes the fit's `maxiters`, 1000
# in its reports). Our fork's `save_trace=false` (nsiccha/Pathfinder.jl
# `save-trace-false`, upstream draft mlcolab/Pathfinder.jl#437, pinned in
# Project.toml's [sources]) scores each fit as its iterate is reached and keeps
# only the selected one, its ELBO estimate, draws and log density.
# `mypathfinder` asks for it whenever the loaded Pathfinder has it; a caller's
# `save_trace` in `pathfinder_kw` overrides that.
#
# The checks of the start below need more of the trajectory than the selected
# fit: the fit's own iterate, and the stretch of iterates its L-BFGS history
# is built from. `_TrajectoryRecorder` rides along the run as its callback and
# keeps the last `_RECORDED_ITERATES` iterates; when the stretch lies before
# them, L-BFGS is replayed to the fit's iterate, which reproduces the
# trajectory exactly (`_replay_trajectory`). Either way the start holds
# O(d · (history + _RECORDED_ITERATES)) memory, whatever `maxiters` is
# (`_pathfinder_path`).

"""
Whether the loaded Pathfinder takes `save_trace`: our fork's
`save-trace-false`, not a Pathfinder release up to 0.10.9.
"""
const _PATHFINDER_SAVE_TRACE_OPTIONAL = isdefined(Pathfinder, :_pathfinder) &&
    any(m -> :save_trace in Base.kwarg_decl(m), methods(Pathfinder._pathfinder))

"Whether a Pathfinder run with these keywords keeps no trace (`save_trace=false`)."
_pathfinder_without_trace(kwargs) =
    _PATHFINDER_SAVE_TRACE_OPTIONAL && !get(kwargs, :save_trace, false)

"""
Set other defaults and works around https://github.com/mlcolab/Pathfinder.jl/issues/248

`threw` is the flag `_pathfinder_objective` sets when the target throws.
"""
mypathfinder(lpdf;
    ndraws=1, ndraws_elbo=1, ntries=1,
    # Curvature pairs of the optimizer and of the fitted inverse Hessian alike.
    history_length=Pathfinder.DEFAULT_HISTORY_LENGTH,
    # WarmupHMC targets already provide `logdensity_and_gradient`. Telling
    # Optimization to synthesize another gradient makes its default path call
    # `logdensity` with tracer-valued parameters, which native-backed targets
    # such as BridgeStan cannot accept. `NoAD()` keeps that default unreachable,
    # so no second AD package is ever pulled into the initializer.
    adtype=Pathfinder.SciMLBase.NoAD(),
    optimizer=_pathfinder_optimizer(history_length),
    threw=Ref(false),
    kwargs...
) = pathfinder(
    _pathfinder_objective(lpdf, adtype, threw);
    input=lpdf, dim=LogDensityProblems.dimension(lpdf),
    ndraws, ntries, ndraws_elbo, history_length, optimizer,
    (_PATHFINDER_SAVE_TRACE_OPTIONAL ? (; save_trace=false) : (;))..., kwargs...
)

"""
Iterates `_TrajectoryRecorder` keeps of the end of a Pathfinder run: 2 × d words
each, with their gradients.
"""
const _RECORDED_ITERATES = 32

"""
    _TrajectoryRecorder(lpdf)

What WarmupHMC keeps of a Pathfinder run's L-BFGS trajectory, filled by
`_record!` from the run's callback: the number of iterates seen, the start
(iterate 0), and the last `_RECORDED_ITERATES` iterates with the log-density
gradients there. Memory: O(d · _RECORDED_ITERATES), independent of iteration
count. `lpdf` supplies a gradient
the optimizer does not report.
"""
mutable struct _TrajectoryRecorder{P}
    const lpdf::P
    n::Int
    const start::Vector{Float64}
    const iterates::Vector{Tuple{Int,Vector{Float64},Vector{Float64}}}
end
_TrajectoryRecorder(lpdf) = _TrajectoryRecorder(lpdf, 0, Float64[],
    Tuple{Int,Vector{Float64},Vector{Float64}}[])

function Base.empty!(recorder::_TrajectoryRecorder)
    recorder.n = 0
    empty!(recorder.start)
    empty!(recorder.iterates)
    recorder
end

"The log-density gradient at the optimizer's `state`: its own, else from `lpdf`."
_state_gradient(lpdf, state) = isnothing(state.grad) ?
    collect(Float64, last(LogDensityProblems.logdensity_and_gradient(lpdf, state.u))) :
    -collect(Float64, state.grad)

"""
    _accepts_pair(xs, gs, xt, gt)

Whether Pathfinder's L-BFGS inverse Hessian takes the curvature pair from iterate
`xs` (log-density gradient `gs`) to the next one `xt` (`gt`): `s'y > ϵ |y|²` with
`s = xt - xs`, `y = gs - gt` (`_PATHFINDER_CURVATURE_EPS`).
"""
function _accepts_pair(xs, gs, xt, gt)
    sy = yy = 0.0
    for i in eachindex(xs)
        s, y = xt[i] - xs[i], gs[i] - gt[i]
        sy += s * y
        yy += y * y
    end
    sy > _PATHFINDER_CURVATURE_EPS * yy
end

"""
    _record!(recorder, x, g)

Add the next iterate `x` of the trajectory, with log-density gradient `g`.
"""
function _record!(recorder::_TrajectoryRecorder, x, g)
    i = recorder.n
    iszero(i) && append!(recorder.start, x)
    if length(recorder.iterates) == _RECORDED_ITERATES
        # Reuse the oldest iterate's buffers: no allocation per iterate.
        _, xo, go = popfirst!(recorder.iterates)
        push!(recorder.iterates, (i, copyto!(xo, x), copyto!(go, g)))
    else
        push!(recorder.iterates, (i, collect(Float64, x), collect(Float64, g)))
    end
    recorder.n += 1
    recorder
end
_record!(recorder::_TrajectoryRecorder, state) =
    _record!(recorder, state.u, _state_gradient(recorder.lpdf, state))

"The callback that records each iterate in `recorder`, then calls `callback`."
_recording(recorder, callback) = (state, args...) -> (_record!(recorder, state); callback(state, args...))

# ── Pathfinder's fit on a stalled trajectory ────────────────────────────────
#
# Pathfinder fits a Gaussian at every L-BFGS iterate, with that iterate's L-BFGS
# inverse Hessian as covariance, factorized as a `WoodburyPDMat`. It keeps a
# curvature pair (s, y) whenever `s'y > 1e-12 |y|²`. When the log density has a
# kink at its mode (an `fmin`, `abs` or `max` in the model), L-BFGS ends on the
# kink: steps of 1e-7 to 1e-12 units while the gradient jumps by O(1) between
# iterates. Some of those pairs pass the test, the inverse Hessian built from
# them is no longer positive definite in floating point, and the factorization
# throws a `PosDefException` out of `pathfinder` (snag `adaptive-warmup-9e5a75a0`:
# all 10 random starts of one chain on a GP whose covariance uses a min-plus
# closure). Every iterate before the first failing one has a valid fit, and
# both L-BFGS and the fit are deterministic, so Pathfinder rerun from the same
# start for fewer iterations reproduces that prefix and succeeds.
#
# Without its trace (`save_trace=false`), Pathfinder fits each iterate as the
# optimizer reaches it, so the exception leaves the run at the first failing
# iterate: the last one `_TrajectoryRecorder` saw. With its trace it leaves only
# after the optimization, and `_first_unfactorizable_iterate` finds the iterate
# by fitting prefixes of a recorded trajectory.

"""
    _pathfinder_or_refit(lpdf; rng, init, callback, maxiters, recorder=_TrajectoryRecorder(lpdf), kwargs...)

`mypathfinder`, or, when its inverse-Hessian fit throws a `PosDefException`, the
same Pathfinder run on the longest prefix of its L-BFGS trajectory that Pathfinder
can factorize. A run that succeeds is not touched. The refit is Pathfinder from the
same `rng` state with fewer iterations. A `PosDefException` the target threw is
rethrown. `recorder` records the trajectory of the run returned.
"""
function _pathfinder_or_refit(lpdf; rng, init, callback, maxiters,
        recorder=_TrajectoryRecorder(lpdf), kwargs...)
    without_trace = _pathfinder_without_trace(kwargs)
    # A run without its trace draws one seed from `rng` per iterate before it
    # can throw; the refit starts from the same state as the failed run.
    saved_rng = without_trace && applicable(copy, rng) ? copy(rng) : nothing
    threw = Ref(false)
    try
        return mypathfinder(lpdf; rng, init, callback=_recording(recorder, callback), maxiters, threw, kwargs...)
    catch err
        err isa PosDefException || rethrow()
        failing = if without_trace
            # The target's own exception, or Pathfinder's fit of the last iterate seen.
            threw[] ? nothing : recorder.n - 1
        else
            _first_unfactorizable_iterate(lpdf; rng, init, callback, maxiters, kwargs...)
        end
        # Not Pathfinder's fit of this trajectory, or no iterate before it to fit.
        (isnothing(failing) || failing < 2) && rethrow()
        @warn "Pathfinder's inverse-Hessian fit is not positive definite at iteration $failing " *
            "of its L-BFGS trajectory (a PosDefException; typical of an optimizer stalled on a " *
            "kink of the log density). Refitting on the first $(failing - 1) iterations."
        isnothing(saved_rng) || !applicable(copy!, rng, saved_rng) || copy!(rng, saved_rng)
        empty!(recorder)
        return mypathfinder(lpdf; rng, init, callback=_recording(recorder, callback),
            maxiters=failing - 1, kwargs...)
    end
end

"""
    _first_unfactorizable_iterate(lpdf; rng, init, callback, maxiters, kwargs...)

Rerun `mypathfinder` on a copy of `rng`, recording its L-BFGS trajectory, and return
the first iterate (counting the start as iterate 0) at which Pathfinder's fit of
that trajectory throws a `PosDefException`. `nothing` when the rerun does not throw
one, or when the recorded trajectory fits, i.e. the exception came from elsewhere.
`_pathfinder_or_refit` uses it for a Pathfinder that keeps its trace, which throws
only after the optimization; it records the whole trajectory.
"""
function _first_unfactorizable_iterate(lpdf; rng, init, callback, maxiters, kwargs...)
    # The same iterates and log-density gradients Pathfinder's own trace records.
    points, gradients = Vector{Float64}[], Vector{Float64}[]
    record = (state, args...) -> begin
        push!(points, copy(state.u))
        push!(gradients, isnothing(state.grad) ?
            last(LogDensityProblems.logdensity_and_gradient(lpdf, state.u)) : -state.grad)
        callback(state, args...)
    end
    try
        mypathfinder(lpdf; rng=deepcopy(rng), init, callback=record, maxiters, kwargs...)
        return nothing
    catch err
        err isa PosDefException || return nothing
    end
    failing = _first_unfactorizable(points, gradients,
        get(kwargs, :history_length, Pathfinder.DEFAULT_HISTORY_LENGTH))
    isnothing(failing) ? nothing : failing - 1
end

"""
    _first_unfactorizable(points, gradients, history_length)

The length of the shortest prefix of the trajectory `(points, gradients)` whose
Pathfinder fit with `history_length` curvature pairs throws a `PosDefException`,
or `nothing` when the whole trajectory fits. A prefix fits only if every shorter
one does, because the fit at an iterate uses only the iterates up to it, so the
search bisects. A single point always fits: it has no curvature pair.
"""
function _first_unfactorizable(points, gradients, history_length)
    fits(n) = try
        Pathfinder.fit_mvnormals(points[1:n], gradients[1:n]; history_length)
        true
    catch err
        err isa PosDefException || rethrow()
        false
    end
    fits(length(points)) && return nothing
    fitting, failing = 1, length(points)
    while failing - fitting > 1
        n = (fitting + failing) ÷ 2
        fits(n) ? (fitting = n) : (failing = n)
    end
    failing
end

# ── Pathfinder's draw outside the support ───────────────────────────────────
#
# Pathfinder's approximation is a Gaussian, so the draw it starts the chain from
# can land where the target is not finite: outside a bounded support (snag
# `pathfinder-draw-c1e43cb7`, reporter NLMEEstimation: a SAEM conditional whose
# first random effect is bounded at 0.6 in magnitude; on a Gaussian whose mode
# sits 0.2 SD inside such a bound the draw crossed it in 12 of 40 seeds), or
# where the model answers NaN. The caller's `init` was finite
# (`_check_finite_init`), and a NUTS transition cannot start from a point of
# zero density (`_evaluate_transition_start`, DynamicHMC's step-size search), so
# every sampler refused a position the caller never chose. The start the
# initializer settles on is therefore always a point at which the target is
# finite: the draw when it is; else up to `_PATHFINDER_REDRAWS` fresh draws from
# the same fit, which keep the start a draw from Pathfinder's approximation (and
# chains with the same `init` apart); else an L-BFGS iterate, the one the fit
# was made at first and then the others from the trajectory's end back to the
# start, which the optimizer evaluated and so are finite wherever the target is
# deterministic. A run whose first draw is finite is untouched: the same
# position, the same evaluation, no further random number.

"Fresh draws from Pathfinder's fit tried before an L-BFGS iterate stands in for the start."
const _PATHFINDER_REDRAWS = 10

"""
    _evaluate_if_finite(lpdf, q)

`lpdf` and its gradient evaluated at `q` (a `DynamicHMC.EvaluatedLogDensity`),
or `nothing` when the log density is not finite there or the gradient has a
non-finite entry: DynamicHMC's lenient evaluation, which folds every such answer
into a `-Inf` log density, as at a leapfrog position.
"""
function _evaluate_if_finite(lpdf, q)
    pg = DynamicHMC.evaluate_ℓ(lpdf, q; strict=false)
    isfinite(pg.ℓq) ? pg : nothing
end

# ── A fit that is far too wide: the draw is finite but implausible ──────────
#
# Finite is not enough. Pathfinder keeps an L-BFGS curvature pair (s, y) only
# when `s'y > 1e-12 |y|²` (`Pathfinder.lbfgs_inverse_hessians`), i.e. when the
# curvature along `s` is below 1e12. A target with a scale below about 1e-6 (a
# collapsed random-effect variance beside normal ones, as NLMEEstimation's SAEM
# conditionals have when Ω collapses) has every pair that moves that coordinate
# rejected, and L-BFGS, starting from an identity inverse Hessian, stalls after
# one step on such an ill-conditioned target. The fit is then the identity
# covariance, 1e6 to 1e12 times too wide, and Pathfinder reports success
# because its ELBO is finite (snag `warmuphmc-contin-51744bcf`, reporter
# NLMEEstimation: a 2-d Gaussian with scales 1e-12 and 0.5 started every
# chain at a log density of -1e23 to -3e24 from a caller's init at -0.425, 13 of
# 24 SAEM subjects on Bruno's joint TGI model never recovered). The draw is
# finite, so it used to be the start, and the fit's scale the first metric.
#
# Two checks find such a fit; neither evaluates the target again nor draws a
# random number, and a fit either one rejects is not used at all, neither its
# draw nor its scale (`_rescaled_pathfinder_start`).
#
# * The curvature the trajectory measured. For a curvature pair (s, y) of the
#   L-BFGS trajectory, `s'y` is the variance of the target along `y` when the
#   target is Gaussian, and `y'Σy` the fit's; a correct fit makes them equal.
#   Over the pairs up to the fit's iterate with `s'y > 0`, the largest ratio
#   `y'Σy / s'y` stayed at or below 6.4e3 on the healthy targets below (40
#   random starts each), and was 1 on the bounded-support fits of snag
#   `pathfinder-draw-c1e43cb7`; a pair Pathfinder dropped for its curvature
#   makes it exceed 1e12 times the fit's variance along `y`, and the
#   collapsed-variance fits put it at 1e14 to 1e24. Above
#   `_DROPPED_CURVATURE_RATIO` the fit is unusable. This check needs no draw, so
#   it also covers a fit so wide that none of its draws is finite (the
#   log-density overflows), where the fit's scale would otherwise stand in at an
#   L-BFGS iterate. Only the pairs the fit is built from count: those its
#   L-BFGS history spans (`_history_span_start`), including rejected pairs in
#   that span. Earlier pairs can measure much higher curvature in the tails
#   than at the selected fit. Comparing that fit against them falsely rejects
#   it and sends a usable start through recovery. When all pairs were rejected,
#   the whole trajectory still counts, preserving the collapsed-scale check.
# * The draw. A narrow coordinate can stay at its mode throughout L-BFGS.
#   No pair then measures its curvature, yet the fit can draw far out in that
#   coordinate. Compare the target log density at the first finite draw with
#   the one recorded at the selected fit's own iterate. Using the highest
#   density on the path instead can reject a sound draw on a funnel, where
#   L-BFGS climbs the neck after the selected iterate.

"""
Largest `y'Σy / s'y` over the L-BFGS curvature pairs the fit is built from at
which Pathfinder's fit still counts as usable (`_HistorySpan`'s `drops_curvature`).
"""
const _DROPPED_CURVATURE_RATIO = 1e8

"""
The `ϵ` of `Pathfinder.lbfgs_inverse_hessians`: Pathfinder accepts an L-BFGS
curvature pair `(s, y)` into its inverse-Hessian history only when
`s'y > ϵ |y|²`. `mypathfinder` leaves it at Pathfinder's default.
"""
const _PATHFINDER_CURVATURE_EPS = 1e-12

"""
    _history_span_start(accepted, k, history_length)

The first iterate of the stretch of the L-BFGS trajectory Pathfinder's fit at
iterate `k` is built from: going back from `k`, the curvature pairs up to the
`history_length`-th one its inverse-Hessian history takes (`accepted[l]` for the
pair of iterates `l - 1` and `l`), with the rejected pairs between them. If no
pair was accepted, every pair up to `k`, from the start (iterate 0).
"""
function _history_span_start(accepted, k, history_length)
    iszero(history_length) && return 0
    first_pair, n = k + 1, 0
    for l in k:-1:1
        first_pair = l
        accepted[l] && (n += 1)
        n == history_length && break
    end
    first_pair - 1
end

"""
The number of curvature pairs in the L-BFGS history of a Pathfinder fit with
covariance `Σ`: its Woodbury factor has two columns per pair, so this also
respects a caller-supplied fit's history length.
"""
_fit_history_length(Σ) = size(Σ.B, 2) ÷ 2

"""
    _HistorySpan(Σ, lo, k)

Fed the iterates `lo, …, k` of an L-BFGS trajectory in order (`_visit!`), with
their log-density gradients: the stretch the Pathfinder fit at iterate `k`, of
covariance `Σ`, is built from (`_history_span_start`). It accumulates what the
checks of the start read, in O(d) memory however long the stretch is:

* `drops_curvature`: whether the fit is far wider than a curvature that stretch
  measured: some pair `(s, y)` with `s'y > 0` has
  `y'Σy > _DROPPED_CURVATURE_RATIO * s'y`;
* the per-coordinate variances of the positions and gradients, and the gradient
  at `lo` (`_trajectory_scale`);
* `fit_point`, the iterate `k` the fit was made at.
"""
mutable struct _HistorySpan{S}
    const Σ::S
    const lo::Int
    const k::Int
    n::Int
    drops_curvature::Bool
    const position_mean::Vector{Float64}
    const position_m2::Vector{Float64}
    const gradient_mean::Vector{Float64}
    const gradient_m2::Vector{Float64}
    const first_gradient::Vector{Float64}
    const previous_position::Vector{Float64}
    const previous_gradient::Vector{Float64}
    const fit_point::Vector{Float64}
end
_HistorySpan(Σ, lo, k) = _HistorySpan(Σ, lo, k, 0, false, (zeros(size(Σ, 1)) for _ in 1:8)...)

"Welford's update of a per-coordinate running `mean` and sum of squares `m2` by the `n`-th value `x`."
function _welford!(mean, m2, x, n)
    for i in eachindex(mean, m2, x)
        δ = x[i] - mean[i]
        mean[i] += δ / n
        m2[i] += δ * (x[i] - mean[i])
    end
end

"""
    _visit!(span, i, x, g)

Feed iterate `i` (point `x`, log-density gradient `g`) to `span`; an iterate
outside `span.lo:span.k` is ignored. The iterates inside it come in order.
"""
function _visit!(span::_HistorySpan, i, x, g)
    span.lo <= i <= span.k || return span
    if i > span.lo
        s = x .- span.previous_position
        y = span.previous_gradient .- g
        sy = dot(s, y)
        sy > 0 && dot(y, span.Σ * y) > _DROPPED_CURVATURE_RATIO * sy && (span.drops_curvature = true)
    else
        copyto!(span.first_gradient, g)
    end
    span.n += 1
    _welford!(span.position_mean, span.position_m2, x, span.n)
    _welford!(span.gradient_mean, span.gradient_m2, g, span.n)
    copyto!(span.previous_position, x)
    copyto!(span.previous_gradient, g)
    i == span.k && copyto!(span.fit_point, x)
    span
end

"""
    _PathfinderPath

What the checks of a Pathfinder start read of its L-BFGS trajectory
(`_pathfinder_path`): the `start` (iterate 0), the fit's history stretch `span`
(`_HistorySpan`, which holds the fit's iterate), the iterates kept for the
fallback of `_finite_pathfinder_start` as `(iterate, point)`, latest first, and
the trajectory's number of iterates.
"""
struct _PathfinderPath{S}
    start::Vector{Float64}
    span::S
    iterates::Vector{Tuple{Int,Vector{Float64}}}
    n_iterates::Int
end

"""
    _replay_trajectory(visit, lpdf, result, stop)

The L-BFGS trajectory of the Pathfinder run `result` again, from its optimization
problem with its optimizer, up to iterate `stop`: `visit(i, x, g)` for every
iterate `i` with point `x` and log-density gradient `g` (from `lpdf` when the
optimizer reports none). Neither the fits nor the ELBO are computed, and no
random number is drawn. L-BFGS is deterministic, so this is the trajectory
Pathfinder took (`_pathfinder_or_refit` relies on that too), measured bit for
bit against the recorded one (`test/pathfinder_trace.jl`). Pathfinder's other
solve keywords only stop the optimizer, so they cannot change that prefix.
"""
function _replay_trajectory(visit, lpdf, result, stop)
    i = Ref(0)
    callback = (state, args...) -> begin
        visit(i[], state.u, _state_gradient(lpdf, state))
        i[] += 1
        false
    end
    Pathfinder.SciMLBase.solve(result.optim_prob, result.optimizer; maxiters=stop, callback)
    i[] == stop + 1 || error("""
        Initialization failed: replaying Pathfinder's L-BFGS trajectory to the iterate its fit
        was made at ($stop) ended after iterate $(i[] - 1). L-BFGS is deterministic, so the
        target answers differently now from when Pathfinder ran.""")
    nothing
end

"The history's first iterate when the recorder contains it, otherwise `nothing`."
function _recorded_history_start(recorder, k, history_length)
    kept = recorder.iterates
    isempty(kept) && return nothing
    first(first(kept)) <= k <= first(last(kept)) || return nothing
    iszero(history_length) && return 0
    n = 0
    for j in length(kept):-1:2
        i, x, g = kept[j]
        i > k && continue
        _, xs, gs = kept[j - 1]
        _accepts_pair(xs, gs, x, g) && (n += 1)
        n == history_length && return i - 1
    end
    first(first(kept)) == 0 ? 0 : nothing
end

"Replay to the selected fit, keeping only its last `history_length` accepted pair indices."
function _replay_history(lpdf, result, k, history_length)
    recorder = _TrajectoryRecorder(lpdf)
    accepted = Int[]
    _replay_trajectory(lpdf, result, k) do i, x, g
        if history_length > 0 && !isempty(recorder.iterates)
            _, xs, gs = last(recorder.iterates)
            if _accepts_pair(xs, gs, x, g)
                length(accepted) == history_length && popfirst!(accepted)
                push!(accepted, i)
            end
        end
        _record!(recorder, x, g)
    end
    lo = history_length > 0 && length(accepted) == history_length ? first(accepted) - 1 : 0
    recorder, lo
end

"""
    _pathfinder_path(lpdf, result, recorder=nothing)

What the checks of a start from the Pathfinder run `result` read of its L-BFGS
trajectory (`_PathfinderPath`). With the trajectory in `result` (Pathfinder's
trace) it is read from there. Without it (`save_trace=false`), from `recorder`,
the `_TrajectoryRecorder` that rode along the run; when the fit's history
stretch lies before the iterates it kept, L-BFGS is replayed to find its start,
keeping only the last accepted history indices. A second replay accumulates
the span when it exceeds the retained tail (`_replay_trajectory`). A `result` without its trace and without the
recorder of its run (a caller's `PathfinderResult`) is replayed to its fit's
iterate first, to record it. Memory: O(d · (history + _RECORDED_ITERATES)),
whatever the trajectory's length.
"""
function _pathfinder_path(lpdf, result, recorder=nothing)
    k, Σ = result.fit_iteration, result.fit_distribution.Σ
    history_length = _fit_history_length(Σ)
    trace = result.optim_trace
    if !isempty(trace.points)
        P, G = trace.points, trace.gradients
        accepted = [_accepts_pair(P[l], G[l], P[l + 1], G[l + 1]) for l in 1:k]
        span = _HistorySpan(Σ, _history_span_start(accepted, k, history_length), k)
        foreach(i -> _visit!(span, i, P[i + 1], G[i + 1]), span.lo:k)
        return _PathfinderPath(collect(Float64, first(P)), span,
            [(i - 1, P[i]) for i in length(P):-1:1], length(P))
    end
    n_iterates = length(trace)
    if isnothing(recorder) || recorder.n != n_iterates
        recorder, lo = _replay_history(lpdf, result, k, history_length)
        history_recorder = recorder
    else
        lo = _recorded_history_start(recorder, k, history_length)
        if isnothing(lo)
            history_recorder, lo = _replay_history(lpdf, result, k, history_length)
        else
            history_recorder = recorder
        end
    end
    span = _HistorySpan(Σ, lo, k)
    kept = history_recorder.iterates
    if first(first(kept)) <= span.lo && first(last(kept)) >= k
        foreach(((i, x, g),) -> _visit!(span, i, x, g), kept)
    else
        _replay_trajectory((i, x, g) -> _visit!(span, i, x, g), lpdf, result, k)
    end
    # Preserve the original run's tail for the finite-start fallback, even when
    # the selected fit's history required a separate replay.
    iterates = [(i, x) for (i, x, _) in Iterators.reverse(recorder.iterates)]
    first(last(iterates)) == 0 || push!(iterates, (0, recorder.start))
    _PathfinderPath(copy(recorder.start), span, iterates, n_iterates)
end

"""
    _implausible_drop(dimension)

Maximum drop in target log density (nats) from the selected iterate to the
first finite draw. Allow a wide margin over the typical order-`d` drop.
"""
_implausible_drop(dimension) = 10 * (dimension + 10)

"""
    _finite_pathfinder_start(lpdf, result, path, rng)

The position Pathfinder's `result` starts the chain from, evaluated: its first
draw when the target is finite there; else the first of up to
`_PATHFINDER_REDRAWS` fresh draws from `result.fit_distribution` on `rng` at
which it is; else the first L-BFGS iterate at which it is, the one the fit was
made at and then the other iterates `path` kept from the latest back to the start
(all of them when Pathfinder kept its trace), with a warning.
`nothing` when the fit is unusable, and the caller recovers
(`_rescaled_pathfinder_start`): when it is far wider than the curvature its
L-BFGS history measured (`path.span.drops_curvature`), or when the target log
density at its first finite draw is more than `_implausible_drop(d)` nats
below that at the selected iterate.
"""
function _finite_pathfinder_start(lpdf, result, path, rng)
    path.span.drops_curvature && return nothing
    # The bounded fork saves this value even without the trace. In the
    # original trace the initial point occupies index 1 (iteration zero).
    ℓfit = hasproperty(result, :fit_log_density) ? result.fit_log_density :
        result.optim_trace.log_densities[result.fit_iteration + 1]
    usable(pg) = pg.ℓq - ℓfit >= -_implausible_drop(length(pg.q))
    pg = _evaluate_if_finite(lpdf, collect(Float64, result.draws[:, 1]))
    isnothing(pg) || return usable(pg) ? pg : nothing
    for _ in 1:_PATHFINDER_REDRAWS
        pg = _evaluate_if_finite(lpdf, collect(Float64, rand(rng, result.fit_distribution)))
        isnothing(pg) || return usable(pg) ? pg : nothing
    end
    k = result.fit_iteration
    candidates = [(k, path.span.fit_point); [(i, x) for (i, x) in path.iterates if i != k]]
    for (i, x) in candidates
        pg = _evaluate_if_finite(lpdf, collect(Float64, x))
        isnothing(pg) && continue
        @warn "Pathfinder's draw and $(_PATHFINDER_REDRAWS) further draws from its fit lie " *
            "where the log density is not finite (outside the target's support); the " *
            "candidate uses L-BFGS iterate $i of $(path.n_iterates - 1) instead, " *
            "with the fit's scale."
        return pg
    end
    error("""
        Initialization failed: no point of Pathfinder's run has a finite log density and
        gradient. Not its draw, not $(_PATHFINDER_REDRAWS) further draws from its fit, and
        not one of the $(length(candidates)) L-BFGS iterates kept of its trajectory, which
        the optimizer evaluated as finite: the target answers differently now from when it ran.
        """)
end

# ── Recovering from an unusable fit ─────────────────────────────────────────
#
# What the failed run still knows is its L-BFGS trajectory: positions and
# gradients, as a NUTS trajectory's leaves are. Their per-coordinate Nutpie
# ratio `(var(position) / var(gradient))^(1/4)` (the estimate
# `ContinuousNUTSState` adapts with) is exact for a Gaussian along every
# coordinate the optimizer moved: on the collapsed-variance targets above it
# gave 1e-12 for a 1e-12 scale from a single L-BFGS step. A coordinate it never
# moved gets Nutpie's start-point estimate `1/sqrt|∂ℓ/∂x|` at the first iterate,
# and 1 where that gradient component is zero or not finite. Use the same
# history span as the curvature check: extreme gradients early in the path
# otherwise shrink the recovery scale even after the optimizer reaches the
# bulk. The collapsed-scale trajectories above are one step long, so their
# diagonal is unchanged.
# Pathfinder then runs again from the same start, on the target in coordinates
# divided by that diagonal, where its scales are of order one; its fit is
# mapped back (a low-rank-plus-diagonal covariance stays one), and its draw,
# checked like any other, is the start. If that run is unusable too, the chain
# starts at the first run's fit iterate with the diagonal as its metric.
# Measured from a finite init on four collapsed-variance targets (the
# reporter's Gaussian, a 20-d Gaussian with scales 1e-10 and e^±2, a Poisson
# GLMM conditional with random-effect scales 1e-12, 0.5 and 1, and a logistic
# regression with prior scale 1e-12 on one of 5 coefficients; 4 seeds, 200
# `continuous_nuts_step`s): every rescaled run was usable, its draw lay between
# 13 nats below and 11 above the init's log density, and the chains took 2.5–6
# gradient evaluations per transition with step sizes 0.77–1.4 and the target's
# marginal SDs. Before, three of the four started at log densities of -2e18 to
# -9e23 and diverged on 8–78 % of their transitions with step sizes of 2e-10
# to 6e-9; the Poisson fit's draws all overflowed, so it started at an L-BFGS
# iterate with the fit's unit metric and took 890–960 evaluations per
# transition with marginal SDs 7–29× too small. Refusing the draw alone and
# keeping the fit's scale took 700–1,023 evaluations per transition, with
# marginal SDs 3–80× too small after 200 transitions, on all four.

"""
    _DiagonallyScaled(lpdf, scale)

`lpdf` in the coordinates `u = x ./ scale`: log density `ℓ(scale .* u)` and
gradient `scale .* ∇ℓ(scale .* u)` (the constant log-Jacobian is dropped).
"""
struct _DiagonallyScaled{P}
    lpdf::P
    scale::Vector{Float64}
end
LogDensityProblems.capabilities(::Type{<:_DiagonallyScaled}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.dimension(p::_DiagonallyScaled) = length(p.scale)
LogDensityProblems.logdensity(p::_DiagonallyScaled, u) = LogDensityProblems.logdensity(p.lpdf, p.scale .* u)
function LogDensityProblems.logdensity_and_gradient(p::_DiagonallyScaled, u)
    ℓ, g = LogDensityProblems.logdensity_and_gradient(p.lpdf, p.scale .* u)
    (ℓ, p.scale .* g)
end

"""
    _trajectory_scale(span)

A diagonal scale from the stretch of Pathfinder's L-BFGS trajectory its fit is
built from (`_HistorySpan`): per coordinate the Nutpie ratio
`(var(position) / var(gradient))^(1/4)` over those iterates where that is finite
and positive, else `1/sqrt|g|` with `g` the gradient at the first of them, else 1.
"""
function _trajectory_scale(span::_HistorySpan)
    span.n == span.k - span.lo + 1 ||
        error("internal: the history span was fed $(span.n) of iterates $(span.lo):$(span.k)")
    map(eachindex(span.first_gradient)) do i
        s = (span.position_m2[i] / span.gradient_m2[i])^(1 / 4)
        isfinite(s) && s > 0 && return s
        g = abs(span.first_gradient[i])
        isfinite(g) && g > 0 ? 1 / sqrt(g) : 1.0
    end
end

"`squared_scale` of the coordinates `x ./ scale`, as a squared scale of `x`."
_unscale_squared_scale(squared_scale::Pathfinder.WoodburyPDMat, scale) = begin
    S = Diagonal(scale)
    Pathfinder.WoodburyPDMat(S * squared_scale.A * S, S * squared_scale.B, squared_scale.D)
end
_unscale_squared_scale(squared_scale::AbstractMatrix, scale) =
    Diagonal(scale) * squared_scale * Diagonal(scale)

"""
    _rescaled_pathfinder_start(lpdf, result, path; rng, progress, maxiters, kwargs...)

The initialization for a Pathfinder `result` whose fit is unusable
(`_finite_pathfinder_start` returned `nothing`): Pathfinder from the same start
on `lpdf` rescaled by `_trajectory_scale(path.span)`, its draw and its covariance
mapped back; failing that, `result`'s fit iterate with that diagonal as metric.
`path` is `result`'s `_PathfinderPath`.
"""
function _rescaled_pathfinder_start(lpdf, result, path; rng, progress, maxiters, kwargs...)
    scale = _trajectory_scale(path.span)
    scaled = _DiagonallyScaled(lpdf, scale)
    start = path.start
    why = path.span.drops_curvature ?
        "Pathfinder's fit is far wider than the curvature measured along its L-BFGS trajectory" :
        "the target log density at Pathfinder's first finite draw is more than " *
        "$(_implausible_drop(length(scale))) nats below that at the selected iterate"
    recorder = _TrajectoryRecorder(scaled)
    rescaled = with_progress(progress, maxiters; description="Pathfinder (rescaled)", transient=true) do pprogress
        _pathfinder_or_refit(scaled; rng, init=start ./ scale,
            callback=pathfinder_callback(pprogress), maxiters, recorder, kwargs...)
    end
    if _has_pathfinder_fit(rescaled)
        draw = _finite_pathfinder_start(scaled, rescaled, _pathfinder_path(scaled, rescaled, recorder), rng)
        if !isnothing(draw)
            position = scale .* draw.q
            position_and_gradient = _evaluate_if_finite(lpdf, position)
            if !isnothing(position_and_gradient)
                @info "Initialization: $why; Pathfinder ran again on the target rescaled by a " *
                    "diagonal estimated from its L-BFGS trajectory, and this candidate uses " *
                    "that run's draw with its metric." maxlog=1
                squared_scale = _unscale_squared_scale(rescaled.fit_distribution.Σ, scale)
                recovered = initialize_mcmc(lpdf, (; position, position_and_gradient,
                    scale=_initial_pathfinder_scale(squared_scale, length(scale)), squared_scale,
                    center=scale .* rescaled.fit_distribution.μ))
                # _DiagonallyScaled omits the constant log-Jacobian. Restore
                # it to compare this fit with paths in the original coordinates.
                elbo = _pathfinder_estimate(rescaled).value + sum(log, scale)
                return (; start=recovered, elbo)
            end
        end
    end
    iterate = copy(path.span.fit_point)
    @warn "Initialization: $why, and Pathfinder on the target rescaled by a diagonal " *
        "estimated from its L-BFGS trajectory gave no usable fit either. This candidate uses " *
        "L-BFGS iterate $(result.fit_iteration) with that diagonal as its metric."
    fallback = initialize_mcmc(lpdf, (; position=iterate, squared_scale=abs2.(scale)))
    (; start=fallback, elbo=_pathfinder_estimate(result).value)
end

# ── Windowed adaptive warm-up: explicit state object + stage functions ──────
#
# The single-chain sampler is factored into a state object plus three stage
# functions so that the two checkpoint boundaries the caller cares about —
# CP-0 "after initialization" and CP-N "after each outer (warm-up-window)
# iteration" — become explicit seams for callbacks / resume / on-disk state.
# This factoring is byte-for-byte identical to the previous monolith: no
# arithmetic is reordered, every mutation keeps its original order, and the one
# `rng` object stays shared between the driver and the recording posterior.
#
#   init_state          → setup + Pathfinder init + initial step size  (→ CP-0)
#   run_outer_iteration! → one warm-up window: transitions, adaptation  (→ CP-N)
#   finalize_warmup!    → back-transform + assemble the return NamedTuple
#
# `AWMState` carries EVERY value that lives across a checkpoint boundary. Config
# fields (set once) precede dynamic fields (mutated during warm-up). `lpdf`,
# `progress` and `start_time` are runtime handles that are re-supplied rather
# than restored on resume (the inner problem may wrap a non-serializable native
# gradient; wall-clock timing is display-only).
const _LINEAR_RESTART_SOURCES = (
    :halo,
    :all_good_leaves,
    :nuts_weighted,
)
const _LINEAR_TRAJECTORY_WEIGHTINGS = (:unit, :stepsize)

function _validate_linear_restart_source(source, weighting)
    source in _LINEAR_RESTART_SOURCES || throw(ArgumentError(
        "linear_restart_source must be one of " *
        "$(join(repr.(_LINEAR_RESTART_SOURCES), ", ")); got $(repr(source))",
    ))
    source === :halo && weighting !== :unit && throw(ArgumentError(
        "linear_trajectory_weighting=$(repr(weighting)) cannot affect " *
        "linear_restart_source=:halo; use :unit or opt into a running source",
    ))
    source
end
function _validate_linear_trajectory_weighting(weighting)
    weighting in _LINEAR_TRAJECTORY_WEIGHTINGS || throw(ArgumentError(
        "linear_trajectory_weighting must be one of " *
        "$(join(repr.(_LINEAR_TRAJECTORY_WEIGHTINGS), ", ")); got $(repr(weighting))",
    ))
    weighting
end
_uses_running_linear_restart(source) = source !== :halo

# Built by name in `init_state` and `restore_state`. A default is the value a new
# chain starts from; `restore_state` also takes it for a key the checkpoint's
# writer did not have yet (`_ADDITIVE_STATE_KEYS`).
Base.@kwdef mutable struct AWMState{L,K,A,DA,P,R,RL,NR,SO,EO,VP,VG,TA,POS,PG,SS,MN}
    # ── config (set once) ──
    lpdf::L
    n_draws::Int
    stepsize_adaptation_limit::Int
    variance_cond_target::Float64
    max_divergent_fraction::Float64
    divergence_tolerance::Float64
    max_log_density_rise::Float64
    centering_restart_gap::Float64
    linear_restart_source::Symbol
    linear_trajectory_weighting::Symbol
    linear_metric_fallback::Bool
    adaptation::Symbol
    nonlinear_adapt::Bool
    monitor_ess::Bool
    recording_target::Int
    kwargs::K
    algorithm::A
    # Rebuilt for `target_acceptance` at a restart after a halving; same type.
    stepsize_adaptation::DA
    dimension::Int
    # ── runtime handles (re-supplied on resume, not restored) ──
    progress::P
    start_time::UInt64 = time_ns()
    # Transitions and evaluations before `start_time` (`_resumed_counts`).
    resumed_counts::NTuple{2,Int} = (0, 0)
    # What the caller says this run's model and data are (`_check_run_key`).
    run_key::Union{Nothing,String} = nothing
    # ── dynamic (mutated during warm-up) ──
    rng::R
    recording_lpdf::RL
    nonlinear_recorder::NR
    position::POS
    scale_options::SO
    energy_options::EO
    active_transformation::Symbol
    # Untyped: reassigned across `energy_options` entries, which are
    # heterogeneously typed (each transformation yields a distinct
    # GaussianKineticEnergy type), so no single concrete type fits.
    kinetic_energy::Any
    variance_memory::Vector{Float64}
    transformed_position_memory::Vector{Float64}
    variance_position::VP
    variance_gradient::VG
    transformed_adaptation::TA
    variance_cond::Float64 = Inf
    scale_changes::Vector{Float64} = Float64[]
    linear_metric_fallbacks::Int = 0
    position_and_gradient::PG
    stepsize::Float64
    stepsize_state::SS
    n_evaluations::Int
    total_evaluation_counter::Int = 0
    # Gradient evaluations for the RETAINED posterior epoch only: accumulated
    # exclusively for transitions actually appended to `posterior_position`
    # (those past `stepsize_adaptation_limit`), and zeroed wherever the
    # retained draws are discarded (a restart reset). The cost denominator for
    # min-ESS-per-gradient reporting over the draws the run keeps.
    sampling_evaluation_counter::Int = 0
    # Draws restored from a checkpoint that predates the retained-cost counter.
    uncosted_retained_draws::Int = 0
    # Warm-up windows entered so far.
    outer_counter::Int = 0
    # A suspended window resumes without entering a new window or refitting its
    # metric. The budget spent in this window used to live only on the stack.
    window_in_progress::Bool = false
    current_evaluation_counter::Int = 0
    current_transition_counter::Int = 0
    total_transition_counter::Int = 0
    # Per-coordinate bulk ESS of the WORKING-frame draws, in coordinate order
    # (`_coordinate_ess`), as of the last window that retained more than 10 draws.
    ess::Vector{Float64} = zeros(dimension)
    steps_per_draw::MN
    # Divergences of the current window, and those among its retained draws.
    n_divergent::Int = 0
    n_divergent_samples::Int = 0
    restart::Bool = true
    n_samples::Int = 0
    # Restarts the divergence gate has requested in this run (`_divergence_gate!`),
    # bounded by `_MAX_DIVERGENCE_GATE_RESTARTS`. Checkpointed, so a resume keeps
    # the bound.
    divergence_gate_restarts::Int = 0
    # Restarts the rising-log-density gate has requested in this run
    # (`_rising_gate!`), bounded by `_MAX_RISING_GATE_RESTARTS`. Checkpointed, so a
    # resume keeps the bound.
    rising_gate_restarts::Int = 0
    # Opt-in step-size halvings so far (`_halve_stepsize!`), bounded by
    # `_MAX_STEPSIZE_HALVINGS`. Checkpointed, so a resume keeps the bound.
    stepsize_halvings::Int = 0
    # The acceptance rate step-size adaptation targets: the caller's
    # `target_acceptance_rate` until a halving, then the EFFECTIVE rate of the
    # halved step size, which every later adaptation targets (`stepsize_adaptation`
    # is rebuilt for it at the next restart). A halving first sets the
    # leapfrog-scaling estimate and `acceptance_pending`; the next window that
    # retains more than 10 draws at the halved step size replaces it with their
    # mean acceptance statistic. `retained_acceptance_sum` is that statistic
    # summed over the retained draws, zeroed with them. All three checkpointed.
    target_acceptance::Float64
    acceptance_pending::Bool = false
    retained_acceptance_sum::Float64 = 0.0
    # The log density `ℓq` at each retained draw, in the sampling frame of
    # `posterior_position` and in its column order, zeroed with the draws.
    # `finalize_warmup!` moves it into the model frame with the draws. The
    # completion quorum's mass check reads it (`_log_mass_estimate`).
    posterior_log_density::Vector{Float64} = Float64[]
    # ── draws DROPPED at the most recent restart or halving (consumer-facing, inert on resume) ──
    # A restarting window empties the recorder (`reset!(recording_lpdf)`) and the
    # checkpoint is serialized AFTER that, so CP-N would otherwise pair complete
    # resume state with ZERO retained draws. These hold exactly what that reset
    # threw away: the post-stepsize-adaptation draws of the epoch that just
    # ended, sampled under the metric and step size that were frozen for it. A
    # step-size halving drops the retained draws the same way.
    #
    # They are NEVER read back into the sampler — `restore_state` carries them
    # forward verbatim and nothing else touches them — so a resumed run cannot
    # mistake them for draws it still holds. `dimension × 0` until the first
    # restart.
    dropped_posterior_position::Matrix{Float64} = zeros(dimension, 0)
    dropped_posterior_gradient::Matrix{Float64} = zeros(dimension, 0)
    # `n_divergent_samples` as of that reset, so the dropped draws' divergence
    # rate is recoverable (the live counter is zeroed with them).
    dropped_n_divergent_samples::Int = 0
    # The reparametrization controls (`reparam_sources`) those draws were sampled
    # under, copied when they were dropped. A restart refits the centering AFTER
    # dropping, so from then on the live controls describe the new epoch and no
    # longer these draws; `back_transform` maps them with this copy. `nothing`
    # until the first drop, and for dropped draws restored from a checkpoint
    # written before the key existed, whose controls are not recorded anywhere.
    dropped_reparam_sources::Any = nothing
    # Explicit target re-scoring is separate from sampler evaluation counters.
    rescored::Vector{NamedTuple} = NamedTuple[]
    # Leapfrog points of the whole run where the target answered +Inf or NaN, or
    # a finite log density with a non-finite gradient (`_evaluate_leaf!`): counted
    # as divergences, reported here, never reset. Checkpointed; ADDITIVE.
    n_nonfinite_leaves::Int = 0
end

function _fit_transformed_observation!(adaptation, position_memory, gradient_memory, scale,
                                       position, gradient, weight)
    iszero(weight) && return adaptation
    ldiv!(position_memory, scale, position)
    mul!(gradient_memory, scale', gradient)
    OnlineStatsBase.fit!(adaptation, position_memory, gradient_memory; dw=weight)
end

function _fit_transformed_trajectory!(adaptation, position_memory, gradient_memory,
                                      scale, leaves,
                                      source, weighting, stepsize)
    source === :halo && return zero(stepsize)
    trajectory_weight = weighting === :unit ? one(stepsize) : stepsize
    total_weight = zero(stepsize)
    if source === :all_good_leaves
        for i in 2:length(leaves)
            leaves.dH[i] > _GOOD_LEAF_MIN_DH || continue
            _fit_transformed_observation!(
                adaptation, position_memory, gradient_memory, scale,
                view(leaves.position, :, i), view(leaves.gradient, :, i),
                trajectory_weight,
            )
            total_weight += trajectory_weight
        end
    else
        source === :nuts_weighted || throw(ArgumentError(
            "unsupported running linear restart source $(repr(source))",
        ))
        for i in eachindex(leaves.weights)
            weight = trajectory_weight * leaves.weights[i]
            iszero(weight) && continue
            _fit_transformed_observation!(
                adaptation, position_memory, gradient_memory, scale,
                view(leaves.position, :, i), view(leaves.gradient, :, i), weight,
            )
            total_weight += weight
        end
    end
    total_weight
end

function _halo_restart_scales!(out, position_stats, gradient_stats, memory,
                               scale, halo_position, halo_gradient)
    for (position, gradient) in zip(eachcol(halo_position), eachcol(halo_gradient))
        ldiv!(memory, scale, position)
        OnlineStatsBase.fit!(position_stats, memory)
        mul!(memory, scale', gradient)
        OnlineStatsBase.fit!(gradient_stats, memory)
    end
    out .= sqrt.(std.(position_stats.stats) ./ std.(gradient_stats.stats))
    for i in eachindex(position_stats.stats)
        position_stats.stats[i] = OnlineStatsBase.Variance()
        gradient_stats.stats[i] = OnlineStatsBase.Variance()
    end
    out
end

function _linear_restart_scales!(out, source, transformed_adaptation,
                                 position_stats, gradient_stats, memory, scale,
                                 halo_position, halo_gradient)
    if source === :halo
        _halo_restart_scales!(
            out, position_stats, gradient_stats, memory,
            scale, halo_position, halo_gradient,
        )
    else
        out .= marginal_scales(transformed_adaptation)
    end
    out
end

function _linear_restart_condition(scales)
    all(x -> isfinite(x) && x > 0, scales) || return Inf
    lo, hi = extrema(scales)
    hi / lo
end

# A window whose recorded positions did not move at all in some coordinates: the
# chain's step size times its metric scale there is below what a Float64 position
# can resolve, so it cannot leave where it is. The restart test has no finite
# factor for such a window (`_linear_restart_condition` is `Inf`, and the progress
# label reads `frozen`). Warm-up restarts, but re-adapting in place does not
# reliably move such a chain (user principle `caller-recovers-lost-chain`), so the
# first such window of a run warns, naming what the caller can do (snag
# collapsed-chains-10d2df94). `scale_changes` is the run's record of earlier
# windows, restored on resume, so a resumed run does not warn twice.
_warn_frozen(state) = begin
    isinf(state.variance_cond) || return nothing
    any(!isfinite, state.scale_changes) && return nothing
    # A zero scale is a coordinate whose positions never moved; `NaN`, one whose
    # positions and gradient both never changed.
    frozen = count(x -> iszero(x) || isnan(x), state.variance_memory)
    frozen > 0 || return nothing
    @warn "adaptive_warmup_mcmc: in warm-up window $(state.outer_counter) the chain's " *
          "recorded positions did not move in $frozen of $(state.dimension) coordinates " *
          "(step size $(state.stepsize)): there its step size times its metric scale is " *
          "below what a Float64 position can resolve. Warm-up restarts, but re-adapting in " *
          "place does not reliably move such a chain. Rerun it from another start, or " *
          "sample with completion_warmup_mcmc, which leaves such a chain out."
    nothing
end

const _DEFAULT_MAX_DIVERGENT_FRACTION = 0.5
const _MAX_DIVERGENCE_GATE_RESTARTS = 2

_validate_max_divergent_fraction(f) = begin
    f isa Real && 0 <= f <= 1 || throw(ArgumentError(
        "max_divergent_fraction must be a number in [0, 1] (1 switches the " *
        "divergence gate off); got $(repr(f))",
    ))
    Float64(f)
end

# The divergence gate. The window that reaches `n_draws` returns its draws without
# the restart test, which runs only once a window has spent its evaluation budget.
# That is deliberate: re-running that noisy test there restarts healthy runs. But a
# chain that moved on from the region its kernel was adapted in can reach the draw
# floor cheaply on mostly divergent transitions, under a kernel that no longer fits
# (snag final-window-mos-3252ed56: 937 of 1000 returned draws divergent). So when
# more than `max_divergent_fraction` of the retained draws diverged, restart warm-up
# where the chain is instead of returning: the usual restart, which re-adapts the
# step size and metric without moving the chain. Re-adapting cannot help a chain
# whose position is the problem, so the gate fires at most
# `_MAX_DIVERGENCE_GATE_RESTARTS` times per run; after that the draws are returned
# with a warning, and rerunning is the caller's job. Returns whether it fired.
_divergence_gate!(state::AWMState) = begin
    state.n_divergent_samples > state.max_divergent_fraction * state.n_samples || return false
    if state.divergence_gate_restarts >= _MAX_DIVERGENCE_GATE_RESTARTS
        @warn "adaptive_warmup_mcmc: $(state.n_divergent_samples) of the " *
              "$(state.n_samples) returned draws are divergent (more than " *
              "max_divergent_fraction = $(state.max_divergent_fraction)) after " *
              "$(state.divergence_gate_restarts) divergence-gate restarts. Re-adapting " *
              "in place has not helped, so the chain's position is the likely " *
              "problem: rerun, for example from different initial points."
        return false
    end
    state.divergence_gate_restarts += 1
    state.restart = true
    true
end

const _DEFAULT_MAX_LOG_DENSITY_RISE = 50.0
const _MAX_RISING_GATE_RESTARTS = 2

_validate_max_log_density_rise(r) = begin
    r isa Real && r > 0 || throw(ArgumentError(
        "max_log_density_rise must be a positive number, in units of sqrt(d/2) " *
        "(Inf switches the rising-log-density gate off); got $(repr(r))",
    ))
    Float64(r)
end

# How far the retained draws' log density is still rising: the mean of their
# second half minus the mean of their first half, in units of sqrt(d/2). That
# unit is the posterior standard deviation of the log density of a
# d-dimensional Gaussian. Heavier-tailed and funnel-shaped targets fluctuate by
# more, which the default threshold allows for. The chain's own spread cannot set
# the scale: a trend makes the series look almost perfectly autocorrelated and
# inflates its spread along with its rise. Positive when rising, negative when
# falling (a chain started at the mode settling into the typical set).
_log_density_rise(ℓ, d) = begin
    h = length(ℓ) ÷ 2
    (mean(view(ℓ, h+1:length(ℓ))) - mean(view(ℓ, 1:h))) / sqrt(d / 2)
end

# The rising-log-density gate, a stopgap (todo 0nqig9w, user decision
# WarmupHMC/decisions/2026-12-01T13-11-56-744-12wz3r0). The window that reaches
# `n_draws` ends the run, which is intentional (`n-draws-ends-run`). But a chain
# that has not reached the bulk of the posterior yet was returned as finished
# while its log density was still climbing (snag completion-quoru-307af450: a
# chain rose 7,318 nats over its 250 retained draws, at no divergence and an
# ordinary step size, with 26 leapfrog steps per draw against its siblings' 11).
# Nothing bounds how long the way to the bulk takes: where the geometry on the way
# differs from what the adapted step size and metric suit, a chain climbs for
# hundreds of draws. When the retained draws rise by
# more than `max_log_density_rise` (`_log_density_rise`), restart warm-up where
# the chain is: the usual restart, which re-adapts the step size and metric for
# where the chain now is. It reads only the log densities already recorded, so it
# costs no evaluation and no random number, and a run it does not fire on is
# unchanged. At most `_MAX_RISING_GATE_RESTARTS` per run, after which the draws
# are returned with a warning: a chain that keeps climbing needs more draws or a
# better start, which is the caller's call. Returns whether it fired.
_rising_gate!(state::AWMState) = begin
    ℓ = state.posterior_log_density
    length(ℓ) >= 4 || return false
    rise = _log_density_rise(ℓ, state.dimension)
    rise > state.max_log_density_rise || return false
    if state.rising_gate_restarts >= _MAX_RISING_GATE_RESTARTS
        h = length(ℓ) ÷ 2
        nats = mean(view(ℓ, h+1:length(ℓ))) - mean(view(ℓ, 1:h))
        @warn "adaptive_warmup_mcmc: the log density of the returned draws is still " *
              "rising, by $(round(nats; sigdigits=4)) nats from the mean of their first " *
              "half to the mean of their second ($(round(rise; sigdigits=4)) times " *
              "sqrt(d/2), more than max_log_density_rise = $(state.max_log_density_rise)), " *
              "after $(state.rising_gate_restarts) rising-gate restarts. The chain has not " *
              "reached the bulk of the posterior: rerun with a larger n_draws or from a " *
              "better start."
        return false
    end
    state.rising_gate_restarts += 1
    state.restart = true
    true
end

# A chain only ever sits where its target answered finite: initialization refuses
# a nonfinite start, and a NUTS transition never ends on a divergent leaf. So a
# target that is a function of the position alone answers finite there again. At
# every window boundary the chain's current point is evaluated once more, before
# anything is decided from the window. A nonfinite answer means the target changed
# its answer at an unchanged point: it keeps state between evaluations, and an
# earlier evaluation broke it (snag centred-latent-l-16f7838d: after one NaN
# evaluation at a leapfrog point, an RKPPL sampler target returned NaN in part of
# every later gradient). Every transition from such a point diverges at its first
# evaluation whatever the step size, so the run would only drive the step size
# towards zero and the divergence gate would blame the chain's position. Raise
# instead, as for a nonfinite start. The evaluation is neither recorded nor
# counted, and uses no random numbers.
function _check_current_point(lpdf, point, where)
    isfinite(point.ℓq) && all(isfinite, point.∇ℓq) || return nothing
    ℓq, ∇ℓq = LogDensityProblems.logdensity_and_gradient(lpdf, point.q)
    isfinite(ℓq) && all(isfinite, ∇ℓq) && return nothing
    bad = findall(!isfinite, ∇ℓq)
    gradient = isempty(bad) ? "a finite gradient" :
        "$(length(bad)) nonfinite gradient entries (coordinates $(join(first(bad, 5), ", "))" *
        (length(bad) > 5 ? ", …)" : ")")
    error("$where: the target no longer answers finite at the chain's current point. " *
          "The chain reached that point with log density $(point.ℓq) and a finite " *
          "gradient; evaluated again at the same position, the target now gives log " *
          "density $ℓq and $gradient. A log density that depends on the position alone " *
          "cannot do that: the target keeps state between evaluations, and an earlier " *
          "evaluation changed it. Every transition from here would diverge at its first " *
          "evaluation whatever the step size. A newly built target evaluated at this " *
          "position tells whether its state is the cause; fix the target, then rerun.")
end

const _DEFAULT_DIVERGENCE_TOLERANCE = 1.0
const _MAX_STEPSIZE_HALVINGS = 3

_validate_divergence_tolerance(f) = begin
    f isa Real && 0 <= f <= 1 || throw(ArgumentError(
        "divergence_tolerance must be a number in [0, 1] (1, the default, switches " *
        "step-size halving off); got $(repr(f))",
    ))
    Float64(f)
end

# Opt-in step-size halving (snag regularised-hors-bcdcdd84). A target whose
# curvature varies strongly across the posterior, such as the regularised
# horseshoe, keeps diverging at the step size dual averaging picks for
# `target_acceptance_rate`, wherever the chain is: re-adapting does not help, a
# smaller step size does. So when the window that reaches `n_draws` has more than
# `divergence_tolerance` of its retained draws divergent (and the divergence gate
# did not restart warm-up), halve the frozen step size, drop those draws and
# sample `n_draws` new ones under the same metric, from where the chain is. No
# step size or metric is re-adapted.
#
# The halving is also recorded as an acceptance rate, which, unlike a step-size
# factor, carries over to another metric or centering: `target_acceptance`
# becomes the rate the halved step size achieves, which every later step-size
# adaptation targets (decision 1cmvvcj, feedback 1). Until the halved step size
# has retained draws to measure it on, the estimate is the leapfrog scaling of
# one minus the acceptance rate with the squared step size: a quarter of the
# dropped draws' shortfall (0.8 → 0.95). At most `_MAX_STEPSIZE_HALVINGS` per
# run, after which the draws are returned with a warning. Returns whether it
# halved.
_halve_stepsize!(state::AWMState) = begin
    state.n_divergent_samples > state.divergence_tolerance * state.n_samples || return false
    if state.stepsize_halvings >= _MAX_STEPSIZE_HALVINGS
        @warn "adaptive_warmup_mcmc: $(state.n_divergent_samples) of the " *
              "$(state.n_samples) returned draws are divergent (more than " *
              "divergence_tolerance = $(state.divergence_tolerance)) after " *
              "$(state.stepsize_halvings) step-size halvings. Returning them."
        return false
    end
    state.stepsize_halvings += 1
    state.stepsize /= 2
    achieved = _retained_acceptance(state)
    state.target_acceptance = _clamp_target_acceptance(1 - (1 - achieved) / 4)
    state.acceptance_pending = true
    _drop_retained_draws!(state)
    # Past `stepsize_adaptation_limit` the next transition is retained under the
    # frozen kernel, now with the halved step size; this also keeps the progress
    # counter at `stepsize_adaptation_limit + n_samples`, as after a restart.
    state.current_transition_counter = state.stepsize_adaptation_limit
    true
end

# Dual averaging needs a target strictly below 1.
const _MAX_TARGET_ACCEPTANCE = 0.999
_clamp_target_acceptance(x) = clamp(x, 0.0, _MAX_TARGET_ACCEPTANCE)
_retained_acceptance(state::AWMState) = state.retained_acceptance_sum / state.n_samples

# At a window end: once the halved step size has retained more than 10 draws,
# its effective acceptance rate is their mean acceptance statistic.
_measure_target_acceptance!(state::AWMState) = begin
    state.acceptance_pending && state.n_samples > 10 || return state
    state.target_acceptance = _clamp_target_acceptance(_retained_acceptance(state))
    state.acceptance_pending = false
    state
end

# Copy the retained draws of `chain` (an `AWMState` or a `CoopChain`), about to be
# discarded, to its `dropped_*` fields. `sampled_under` is the reparametrization
# controls they were sampled under.
_keep_dropped_draws!(chain, sampled_under) = begin
    chain.dropped_posterior_position = Matrix{Float64}(chain.recording_lpdf.posterior_position)
    chain.dropped_posterior_gradient = Matrix{Float64}(chain.recording_lpdf.posterior_gradient)
    chain.dropped_n_divergent_samples = chain.n_divergent_samples
    chain.dropped_reparam_sources = sampled_under
    chain
end

# Move the retained draws to `dropped_*` and zero what counts them: at a restart
# and at a step-size halving. The recorder's halo is NOT touched here.
_drop_retained_draws!(state::AWMState) = begin
    (; recording_lpdf) = state
    # Preserve what is about to be thrown away, BEFORE any counter is zeroed. The
    # checkpoint is written after the window ends, so without this copy its
    # payload carries no draws at all — see `AWMState.dropped_posterior_position`
    # and `checkpoint_payload`.
    # Their coordinates, read HERE: every caller drops before it refits the
    # centering, and the checkpoint's `reparam_sources` is read after the refit.
    _keep_dropped_draws!(state, deepcopy(reparam_sources(state.lpdf)))
    state.steps_per_draw = OnlineStatsBase.Mean()
    state.n_divergent_samples = 0
    state.retained_acceptance_sum = 0.0
    # The draws are gone, so their sampling cost goes with them: the next epoch
    # re-accumulates from zero.
    state.sampling_evaluation_counter = 0
    _reset_sampling_cost!(_completion_cost(parent(recording_lpdf)))
    state.uncosted_retained_draws = 0
    # `n_samples` mirrors `size(posterior_position, 2)`, and the CP-N checkpoint
    # is serialized after this, so it must be zeroed with the draws: a stale value
    # would pair a non-zero `n_samples` with zero retained draws in the payload.
    state.n_samples = 0
    reset!(recording_lpdf.posterior_position)
    reset!(recording_lpdf.posterior_gradient)
    empty!(state.posterior_log_density)
    state
end

_grow_window!(state::AWMState) = begin
    # Double the targeted number of GRADIENT EVALUATIONS in the next warm-up window
    state.n_evaluations *= 2
    # Recompute the thinning factor for the intermediate positions and gradients,
    # so the larger window still fills exactly the `recording_target`-slot ring.
    state.recording_lpdf.recorder.thin = max(1, state.n_evaluations ÷ state.recording_target)
    state
end

# Update every linear transformation candidate from the window's evidence and
# return the one to activate: the smallest loss. Only a finite loss is evidence —
# `update_loss!` scores `Inf` where the window could not measure a frame's fit —
# so when no candidate has one the active transformation is kept. `argmin` alone
# resolves that all-`Inf` tie to the first key, `:diagonal`: a frame switch on no
# evidence at all.
_select_transformation!(scale_options, active, positions, gradients; kwargs...) =
    first(_select_transformation!(scale_options, active, positions, gradients, nothing; kwargs...))
function _select_transformation!(scale_options, active, positions, gradients, report; kwargs...)
    limits = isnothing(report) ? map(_ -> nothing, scale_options) : report.limits
    losses = _candidate_losses!(scale_options, positions, gradients; tail_limits=limits, kwargs...)
    winner = any(isfinite, losses) ? argmin(losses) : active
    winner, losses
end
# Refit every candidate on the same window evidence without changing the
# caller's positions or gradients, and return its loss.
function _candidate_losses!(scale_options, positions, gradients;
                            tail_limits=map(_ -> nothing, scale_options), kwargs...)
    map(scale_options, tail_limits) do L, limits
        update_loss!(L, positions, gradients; tail_limits=limits, kwargs...)
    end
end

# The loss of the frame `L` as it stands, refitting nothing: the mean over
# coordinates of std(position) · std(gradient) in that frame, the loss
# `update_loss!` reports for a candidate after its refit. The diagonal part of
# `L` does not change it. One pass over the columns with per-coordinate running
# moments, so its workspace is O(d), not a transformed copy of the halo.
_frame_loss(L, positions, gradients) = first(_frame_loss_summary(L, positions, gradients))
function _frame_loss_summary(L, positions, gradients)
    d, n = size(positions)
    x, y = zeros(d), zeros(d)
    mx, my, sx, sy = zeros(d), zeros(d), zeros(d), zeros(d)
    Lt = L'
    for j in 1:n
        ldiv!(x, L, view(positions, :, j))
        mul!(y, Lt, view(gradients, :, j))
        @. sx += (x - mx)^2 * (j - 1) / j
        @. mx += (x - mx) / j
        @. sy += (y - my)^2 * (j - 1) / j
        @. my += (y - my) / j
    end
    ratios = sqrt.(sx ./ (n - 1)) .* sqrt.(sy ./ (n - 1))
    mean(ratios), maximum(ratios)
end

# Whether a restart would install a metric of a different SHAPE that fits this
# window's halo much better than the active one: copies of every candidate are
# refit and selected exactly as `_select_transformation!` does at a restart (the
# run's candidates and halo are left untouched). The result is the smaller of two
# factors, each measured against the restart threshold `variance_cond_target`:
#   * how much better the selected candidate fits the halo: the active frame's
#     loss as it stands over the candidate's loss after its refit (the loss is a
#     per-coordinate ratio of marginal to conditional scale, ≈ 1 where the frame
#     fits, and the diagonal part of a frame does not change it);
#   * how far the candidate's metric is from the active one: the relative
#     condition number of the change (`_relative_metric_condition`).
#
# The marginal-scale test (`_linear_restart_condition`) sees only how much the
# active frame's per-coordinate scales are off. Once they fit it reads ≈ 1 on
# ANY posterior, however correlated, so on its own it never restarts to install
# the reflections the `:adaptive` candidate fits from a bigger window, and an
# early window's metric stays for the whole run (snag `adaptive-metric-ec8b47d3`:
# 360–600 leapfrog steps per draw on a 35-dimensional posterior where the
# reflections need 23). This measures what that test cannot see. It returns 1
# when the restart would refit only the active candidate's diagonal (the
# selection keeps `:diagonal` or `:pathfinder`): that change is the
# marginal-scale test's to judge, which keeps its decisions as they were.
#
# Requiring the fit to improve by the threshold, not merely to improve, is what
# keeps estimate noise from restarting: on 18 targets (15 posteriordb models)
# the candidates that won by noise fit 1.00–1.35 times better, the structure the
# active metric was missing 2.1–70 times better.
# A distributed ridge can hide its one severely mismatched coordinate among
# many mildly mismatched ones. After an adaptive candidate improves the mean
# by a factor above 1.1, also compare the largest coordinate loss in each frame.
# The same restart threshold and relative metric condition still apply; a
# small mean improvement alone does not force a restart.
_metric_change_condition(scale_options, active, positions, gradients; kwargs...) =
    _metric_change_condition_impl(scale_options, active, positions, gradients; kwargs...)
function _metric_change_condition_impl(scale_options, active, positions, gradients;
                                       collective_restart=true, kwargs...)
    size(positions, 2) > 2 || return 1.0
    candidates = deepcopy(scale_options)
    losses = _candidate_losses!(candidates, copy(positions), copy(gradients); kwargs...)
    any(isfinite, losses) || return 1.0
    next = argmin(losses)
    next === active && active !== :adaptive && return 1.0
    old_mean, old_max = _frame_loss_summary(scale_options[active], positions, gradients)
    improvement = old_mean / losses[next]
    isfinite(improvement) && improvement > 1 || return 1.0
    if collective_restart && improvement > 1.1 && next === :adaptive
        _, new_max = _frame_loss_summary(candidates[next], positions, gradients)
        improvement = max(improvement, old_max / new_max)
    end
    condition = _relative_metric_condition(scale_options[active], candidates[next])
    isfinite(condition) ? min(improvement, condition) : 1.0
end

# The centering's part of the restart test (snag window-centering-d8bb2388).
# Windowed centering is refit only at a restarting window, and the linear tests
# above read the linear frame alone. When that frame fits the window's marginal
# scales and shape, nothing re-examined the centering: on Neal's funnel a chain
# could keep its first centering for the whole run and return a too-narrow
# marginal with divergences, depending only on which factor Pathfinder supplied
# (decision 1312sap had documented that frame dependence). This test reads the
# evidence the refit would read with the same per-pair scorer
# (`candidate_scoring_losses`, the position-gradient correlation of each candidate
# centering): the window's halo under the default `:linear_pool` evidence, the
# recorder's pending curve under a streaming mode or a `CandidateScoringPlan`
# (whose own scores fill it). It restarts when some pair's
# current centering scores worse than its best candidate by more than
# `centering_restart_gap`. It takes no linear factor, so two square roots of the
# same metric decide alike on the same evidence. A pair whose current centering
# is not among its scored candidates (an initial value off the grid, or a
# `ScaleCentered` source the pool's midpoints do not reproduce) and a pair whose
# current loss is not finite are not tested; Markov chain states and a
# `WindowSelectionPlan`, which scores no candidates, keep the linear tests alone.
# The window that reaches `n_draws` returns its draws whatever this test says, so
# it is not run there.
const _DEFAULT_CENTERING_RESTART_GAP = 0.1

_validate_centering_restart_gap(gap) = begin
    gap isa Real && gap > 0 || throw(ArgumentError(
        "centering_restart_gap must be a positive number, a difference of " *
        "position-gradient correlations (Inf switches the centering restart test " *
        "off); got $(repr(gap))",
    ))
    Float64(gap)
end

_centering_restart(state) = begin
    isfinite(state.centering_restart_gap) || return false
    (; recording_lpdf) = state
    size(recording_lpdf.posterior_position, 2) < state.n_draws || return false
    state.nonlinear_adapt && _window_centering(recording_lpdf.leaves) || return false
    lpdf = parent(recording_lpdf)
    candidate_scoring_plan(lpdf) isa WindowSelectionPlan && return false
    ir = _indexed_map(reparametrizer(lpdf))
    ir isa Union{IndexedReparametrization,OrderedReparametrization} || return false
    _centering_loss_gap(ir, _centering_evidence_losses(state, lpdf)) > state.centering_restart_gap
end

# The loss rows the window's refit would select from (`find_reparametrization!`).
_centering_evidence_losses(state, lpdf) = begin
    (; recording_lpdf, nonlinear_recorder) = state
    _effective_nonlinear_evidence(nonlinear_recorder, lpdf) === :linear_pool ||
        return candidate_scoring_losses(nonlinear_recorder)
    position, gradient = recording_lpdf.halo_position, recording_lpdf.halo_gradient
    size(position, 2) > 2 ? candidate_scoring_losses(lpdf, position, gradient) : NamedTuple[]
end

# The largest amount by which a pair's current centering scores worse than its
# best finite candidate, over the pairs of `rows` (`candidate_scoring_losses`).
function _centering_loss_gap(ir, rows)
    groups = Dict{Tuple{Int,Int},Vector{Any}}()
    for row in rows
        hasproperty(row, :pair_number) || continue
        push!(get!(groups, (_row_stage(row), row.pair_number), Any[]), row)
    end
    gap = 0.0
    for ((stage, pair), candidates) in groups
        finite = filter(row -> !ismissing(row.loss) && isfinite(row.loss), candidates)
        isempty(finite) && continue
        current = _candidate_value(_current_centering(ir, stage, pair))
        i = findfirst(row -> _same_candidate(row.candidate, current), finite)
        isnothing(i) && continue
        gap = max(gap, finite[i].loss - minimum(row -> row.loss, finite))
    end
    gap
end
_row_stage(row) = hasproperty(row, :stage_number) ? row.stage_number : 0
_current_centering(ir::IndexedReparametrization, _, pair) = last(ir.pairs[pair]).source
_current_centering(ir::OrderedReparametrization, stage, pair) = last(ir.stages[stage].pairs[pair]).source
_same_candidate(candidate::Real, current::Real) = isapprox(candidate, current; atol=1e-12)
_same_candidate(candidate, current) = isequal(candidate, current)

function _apply_linear_metric_fallback!(scale_options, old_diagonal, correction;
                                        enabled, old_active, new_active,
                                        nonlinear_changed)
    enabled && old_active === :diagonal && new_active === :diagonal &&
        !nonlinear_changed && all(x -> isfinite(x) && x > 0, correction) || return false
    scale_options.diagonal.diag .= old_diagonal .* correction
    true
end

# Setup + initialization, up to and including the initial step-size search and
# the first progress tick. Returns the state as of CP-0 ("after Pathfinder").
init_state(
    rng, lpdf, progress;
    n_draws, n_evaluations, recording_target, stepsize_adaptation_limit,
    target_acceptance_rate, max_tree_depth, init, monitor_ess,
    nonlinear_adapt, nonlinear_evidence, nonlinear_trajectory_weighting,
    nonlinear_good_leaf_threshold, variance_cond_target,
    centering_schedule=:window, centering_persistence=nothing, centering_max_updates=nothing,
    centering_terminal_buffer=nothing, centering_initial_ensemble=nothing,
    max_divergent_fraction=_DEFAULT_MAX_DIVERGENT_FRACTION,
    divergence_tolerance=_DEFAULT_DIVERGENCE_TOLERANCE,
    max_log_density_rise=_DEFAULT_MAX_LOG_DENSITY_RISE,
    centering_restart_gap=_DEFAULT_CENTERING_RESTART_GAP,
    linear_restart_source=:halo, linear_trajectory_weighting=:unit,
    linear_metric_fallback=true, max_reflections=_DEFAULT_MAX_REFLECTIONS, adaptation=:all, kwargs...
) = begin
    max_divergent_fraction = _validate_max_divergent_fraction(max_divergent_fraction)
    divergence_tolerance = _validate_divergence_tolerance(divergence_tolerance)
    max_log_density_rise = _validate_max_log_density_rise(max_log_density_rise)
    centering_restart_gap = _validate_centering_restart_gap(centering_restart_gap)
    _validate_linear_trajectory_weighting(linear_trajectory_weighting)
    _validate_linear_restart_source(linear_restart_source, linear_trajectory_weighting)
    start_time = time_ns()
    # Standard Dual Averaging
    stepsize_adaptation = DynamicHMC.DualAveraging(δ=target_acceptance_rate)
    # Standard NUTS
    algorithm = DynamicHMC.NUTS(;max_depth=max_tree_depth)
    # The dimension of the posterior
    dimension = LogDensityProblems.dimension(lpdf)
    # A thin wrapper around the posterior that enables us to record the intermediate positions and gradients
    recorder = LimitedRecorder2(
        recording_target,
        # The initial "thinning" of intermediate positions and gradients: one
        # retained state per `thin` leaf evaluations, so a window of
        # `n_evaluations` gradient evaluations fills the whole ring.
        max(1, n_evaluations ÷ recording_target),
    )
    _check_nonlinear_adaptable(lpdf, nonlinear_adapt)
    nonlinear_recorder = NonlinearRecorder(
        lpdf;
        mode=nonlinear_evidence,
        trajectory_weighting=nonlinear_trajectory_weighting,
        good_leaf_threshold=nonlinear_good_leaf_threshold,
        capacity=recording_target,
    )
    leaves = _centering_leaves(lpdf, nonlinear_recorder, linear_restart_source, centering_schedule,
                               centering_persistence, centering_max_updates, nonlinear_adapt; terminal_buffer=centering_terminal_buffer)
    recording_lpdf = RecordingPosterior2(lpdf; recorder, rng, leaves)
    # Use Stan's initialization procedure if no initial position is given
    initialized = initialize_mcmc(lpdf, init; rng, progress, kwargs...)
    position = copy(initialized.position)
    covariance_init = haskey(initialized, :squared_scale)
    # We currently learn three linear transformation options
    scale_options = (;
        # Corresponds to a standard diagonal mass matrix
        diagonal=covariance_init ? _initial_diagonal_scale(initialized.squared_scale) : Diagonal(ones(dimension)),
        # Corresponds to Pathfinder's linear transformation with an added diagonal scaling term that can be updated
        pathfinder=covariance_init ? deepcopy(_initial_pathfinder_scale(initialized.squared_scale, dimension)) :
            MatrixFactorization(initialized.scale, Diagonal(ones(eltype(initialized.scale), dimension))),
        # Something new. Corresponds to a sequence of Householder reflections, followed by a diagonal scaling term.
        # Both the reflections and the diagonal scaling term will be updated.
        adaptive=MatrixFactorization(SuccessiveReflections(dimension), Diagonal(ones(dimension)))
    )
    # This is needed to make DynamicHMC "accept" our linear transformations
    energy_options = map(_scale_energy, scale_options)
    # At the beginning, we will use Pathfinder's transformation.
    active_transformation = centering_schedule === :continuous ? :diagonal : :pathfinder
    kinetic_energy = energy_options[active_transformation]
    # Online variance recorders
    variance_memory = zeros(dimension)
    transformed_position_memory = zeros(dimension)
    variance_position = OnlineStatsBase.Group([OnlineStatsBase.Variance() for i in 1:dimension])
    variance_gradient = OnlineStatsBase.Group([OnlineStatsBase.Variance() for i in 1:dimension])
    transformed_adaptation = WeightedScaleAdaptation(dimension)

    # The below tries to find a good initial stepsize.
    position_and_gradient = DynamicHMC.evaluate_ℓ(lpdf, position; strict=true)
    if centering_schedule === :continuous
        position_and_gradient = _initialize_continuous!(leaves, lpdf, position_and_gradient,
                                                       scale_options.diagonal.diag, centering_initial_ensemble)
        position = position_and_gradient.q
    end
    find_stepsize = _adapts_stepsize(stepsize_adaptation_limit) ? _initial_stepsize : _unadapted_stepsize
    stepsize = find_stepsize(rng, kinetic_energy, lpdf, position_and_gradient)
    # Every counter starts at its field's default. Pathfinder, the initial
    # step-size search and the initial `evaluate_ℓ` run before this and are
    # counted by neither evaluation counter.
    stepsize_state = DynamicHMC.initial_adaptation_state(stepsize_adaptation, stepsize)
    state = AWMState(;
        lpdf=_callback_target(lpdf), n_draws, stepsize_adaptation_limit, variance_cond_target,
        max_divergent_fraction, divergence_tolerance, max_log_density_rise,
        centering_restart_gap, linear_restart_source, linear_trajectory_weighting,
        linear_metric_fallback, adaptation, nonlinear_adapt, monitor_ess, recording_target,
        # `max_reflections` reaches `update_loss!` through these, and never the
        # initializer: Pathfinder forwards unknown keywords into the optimizer.
        kwargs=(; kwargs..., max_reflections),
        algorithm, stepsize_adaptation, dimension, progress, start_time,
        rng, recording_lpdf, nonlinear_recorder,
        position, scale_options, energy_options, active_transformation, kinetic_energy,
        variance_memory, transformed_position_memory, variance_position, variance_gradient,
        transformed_adaptation, position_and_gradient, stepsize, stepsize_state, n_evaluations,
        steps_per_draw=OnlineStatsBase.Mean(), target_acceptance=stepsize_adaptation.δ,
    )
    _initial_chain_progress!(progress, state.current_transition_counter, state)
    state
end

# Bulk ESS of each coordinate of the `dimension × n` draw matrix `draws`, in
# COORDINATE order: element `k` is the ESS of `draws[k, :]`, the parameter order
# `MCMCDiagnosticTools.ess` itself uses. Every sampler monitors and returns this
# one vector; a display that wants it ranked sorts a copy (`_ess_label`).
# `MCMCDiagnosticTools.ess` wants (draws, chains, params) and the draws are stored
# as columns, hence the transpose into a dense single-chain array.
_coordinate_ess(draws) = MCMCDiagnosticTools.ess(
    reshape(collect(transpose(draws)), (size(draws, 2), 1, size(draws, 1))))

# The smallest per-coordinate ESS, skipping `NaN` (the ESS of a constant
# coordinate); `NaN` only when every coordinate is `NaN`. Equal to element 1 of
# the ascending sort, which places `NaN` last.
_min_ess(ess) = begin
    estimable = Iterators.filter(!isnan, ess)
    isempty(estimable) ? NaN : minimum(estimable)
end

# Progress label for a per-coordinate ESS vector. Treebars' vector `short_string`
# prints the first three and last three entries, so the label ranks a COPY: it
# shows the three worst- and three best-mixing coordinates, while `ess` itself
# stays in coordinate order.
_ess_label(ess) = short_string(sort(ess))

# The `ess` a finalizer returns, recomputed on the draws it returns AFTER the
# back-transform, so `ess[k]` is the ESS of `posterior_position[k, :]` in the
# model's own parametrization. The monitored vector is the working-frame
# estimate, which differs for a reparametrized target, since a model coordinate
# can depend on several source coordinates. Without monitoring, or with 10 draws
# or fewer, the monitored vector is returned as it stands.
_returned_ess(monitored, draws, monitor_ess) =
    monitor_ess && size(draws, 2) > 10 ? _coordinate_ess(draws) : monitored

# A finished chain node describes the draws returned beside it. `ess` is what
# `_returned_ess` gave for those `n` draws: when it was recomputed (more than 10
# draws), the `ess` label is refreshed from it, and the final message's minimum
# is always its minimum. For a reparametrized target that is the model frame,
# while each window's label, the checkpoints and the stopping rules keep the
# sampler's working frame (decision `1ws8a55`).
_final_chain_progress!(progress, state, ess, n) = begin
    state.monitor_ess && n > 10 && _ess_progress!(progress, (; ess, n_samples=n))
    update_progress!(progress, (state.monitor_ess ? "min. ESS: $(short_string(_min_ess(ess))), " : "") *
        "divergent: $(short_string(100 * state.n_divergent_samples / state.n_samples))%")
end

# The step size the adaptation so far has settled on: the average of its iterates.
# A dual averaging state starts at `m = 1` with an average of 1, whatever step size
# it was started from, so before its first update the step size in use stays.
_settled_stepsize(state) = state.stepsize_state.m == 1 ? state.stepsize :
    DynamicHMC.final_ϵ(state.stepsize_state)

# One warm-up/sampling window ("big iteration"): the inner transition loop plus
# the end-of-window step-size freeze, variance-condition check, and (on restart)
# reparametrization + transformation reselection. Mutates `state` in place;
# returns after one window (CP-N), or with its phase intact after a checkpointed
# in-window stop.
_window_has_transitions(state::AWMState) =
    size(state.recording_lpdf.posterior_position, 2) < state.n_draws &&
    state.current_evaluation_counter < state.n_evaluations

run_outer_iteration!(state::AWMState, control=nothing) = begin
    (; progress, recording_lpdf, algorithm, stepsize_adaptation) = state
    lpdf = parent(recording_lpdf)
    cost = _completion_cost(lpdf)
    # Some setup that has to happen at the beginning of every warm-up window
    if !state.window_in_progress
        state.outer_counter += 1
        state.current_evaluation_counter = 0
        state.window_in_progress = true
    end
    # We run the current warm-up/sampling window until
    #   a) we have collected enough samples and can break out of the outer loop as well or
    #   b) we have reached the current targeted number of gradient evaluations AND we estimate that
    #       restarting (adding a new warm-up window) is better than finishing sampling with the current adaptation
    while _window_has_transitions(state)
        state.current_transition_counter += 1
        state.total_transition_counter += 1
        # One MCMC transition
        _begin_centering_tree!(recording_lpdf.leaves, state)
        trajectory_stepsize = state.stepsize
        before = _call_count(cost)
        (; next, stats, divergent, hamiltonian) = _nuts_transition(state.rng, algorithm,
            state.kinetic_energy, recording_lpdf, state.position_and_gradient, trajectory_stepsize)
        state.position_and_gradient = next
        trajectory_calls = _call_count(cost) - before
        state.total_evaluation_counter += stats.steps
        state.n_nonfinite_leaves = _take_nonfinite!(hamiltonian, state.n_nonfinite_leaves)
        finalize_leaf_recording!(recording_lpdf, stats.depth)
        state.nonlinear_adapt && record_nonlinear!(
            state.nonlinear_recorder,
            lpdf,
            recording_lpdf.leaves,
            state.stepsize,
        )
        state.current_evaluation_counter += stats.steps
        OnlineStatsBase.fit!(state.steps_per_draw, stats.steps)
        divergent && (state.n_divergent += 1)
        if state.adaptation === :all && _uses_running_linear_restart(state.linear_restart_source)
            _fit_transformed_trajectory!(
                state.transformed_adaptation,
                state.transformed_position_memory, state.variance_memory,
                state.scale_options[state.active_transformation],
                _linear_leaves(recording_lpdf.leaves), state.linear_restart_source,
                state.linear_trajectory_weighting, trajectory_stepsize,
            )
        end
        if state.current_transition_counter < state.stepsize_adaptation_limit
            # The current warm-up window has seen fewer MCMC transitions than our step size adaptation limit.
            # Continue adapting the step size.
            state.stepsize_state = DynamicHMC.adapt_stepsize(stepsize_adaptation, state.stepsize_state, stats.acceptance_rate)
            state.stepsize = DynamicHMC.current_ϵ(state.stepsize_state)
            _update_centering!(state, recording_lpdf.leaves, trajectory_stepsize)
        elseif state.current_transition_counter == state.stepsize_adaptation_limit
            # The current warm-up window hits the step size adaptation limit.
            # Finalize the stepsize.
            state.stepsize = _settled_stepsize(state)
        else
            # The current warm-up window has been sampling with the same linear transformation and step size.
            # Record posterior positions, gradients and whether the current transition diverged
            append!(recording_lpdf.posterior_position, state.position_and_gradient.q)
            append!(recording_lpdf.posterior_gradient, state.position_and_gradient.∇ℓq)
            push!(state.posterior_log_density, state.position_and_gradient.ℓq)
            divergent && (state.n_divergent_samples += 1)
            state.retained_acceptance_sum += stats.acceptance_rate
            # ... and charge this transition's gradient evaluations to the
            # retained-epoch sampling counter: this is the ONLY arm that appends
            # a draw, so the counter holds exactly the sampling cost behind
            # `posterior_position` — never the step-size-adaptation transitions
            # above, never a discarded epoch's.
            state.sampling_evaluation_counter += stats.steps
            _charge_draw!(cost, trajectory_calls)
        end
        if state.current_evaluation_counter >= state.n_evaluations &&
                (state.adaptation === :stepsize || _continuous_schedule(recording_lpdf.leaves))
            # Evaluation windows still bound callbacks, quorum checks and checkpoints.
            # A continuous diagonal fit spans them until the tuning horizon.
            state.restart = false
        elseif state.current_evaluation_counter >= state.n_evaluations
            scale = state.scale_options[state.active_transformation]
            _linear_restart_scales!(
                state.variance_memory, state.linear_restart_source,
                state.transformed_adaptation,
                state.variance_position, state.variance_gradient,
                state.variance_memory, scale,
                recording_lpdf.halo_position, recording_lpdf.halo_gradient,
            )
            state.variance_cond = _linear_restart_condition(state.variance_memory)
            _warn_frozen(state)
            pushfirst!(state.scale_changes, sqrt(state.variance_cond))
            # The marginal scales fit: restart anyway when the metric the restart
            # would install differs from the active one in shape, and fits the
            # window's evidence better, each by the same factor.
            if state.variance_cond < state.variance_cond_target
                state.variance_cond = max(state.variance_cond, _metric_change_condition(
                    state.scale_options, state.active_transformation,
                    recording_lpdf.halo_position, recording_lpdf.halo_gradient;
                    state.kwargs...,
                ))
            end
            # The linear frame fits: restart anyway when the window's evidence
            # would move a centering by more than `centering_restart_gap`.
            state.restart = state.variance_cond >= state.variance_cond_target ||
                _centering_restart(state)
        end
        state.n_samples = size(recording_lpdf.posterior_position, 2)
        _transition_progress!(progress, state.current_transition_counter, state)
        # Finish a naturally ended window before honoring a stop. Otherwise all
        # effects of this transition are now complete and serializable.
        _window_has_transitions(state) && _poll_adaptive_control!(control, state) && return state
    end
    state.window_in_progress = false
    _finish_outer_iteration!(state)
end

_finish_outer_iteration!(state::AWMState) = begin
    (; progress, recording_lpdf) = state
    lpdf = parent(recording_lpdf)
    _check_current_point(lpdf, state.position_and_gradient,
        "adaptive_warmup_mcmc, at the end of warm-up window $(state.outer_counter)")
    if state.monitor_ess && state.n_samples > 10
        state.ess .= _coordinate_ess(recording_lpdf.posterior_position)
        _ess_progress!(progress, state)
    end
    _measure_target_acceptance!(state)
    # A window that reached `n_draws` returns its draws, unless the divergence gate
    # or the rising-log-density gate restarts warm-up, or the opt-in step-size
    # halving resamples them.
    if state.n_samples >= state.n_draws && !_divergence_gate!(state) && !_rising_gate!(state)
        _halve_stepsize!(state) || return state
        _reset_chain_progress!(progress, state, "step size halved")
        return _grow_window!(state)
    end
    reached_budget = state.current_evaluation_counter >= state.n_evaluations
    _grow_window!(state)
    state.restart || return state
    _drop_retained_draws!(state)
    # Re-adapt for the effective target a halving recorded, measured or not: the
    # new epoch's step size is adapted for it, so there is nothing left to measure.
    state.acceptance_pending = false
    state.target_acceptance == state.stepsize_adaptation.δ ||
        (state.stepsize_adaptation = DynamicHMC.DualAveraging(δ=state.target_acceptance))
    state.stepsize = _settled_stepsize(state)
    state.stepsize_state = DynamicHMC.initial_adaptation_state(state.stepsize_adaptation, state.stepsize)
    state.stepsize = DynamicHMC.current_ϵ(state.stepsize_state)
    # Reset the so far recorded intermediate and MCMC positions and gradients
    state.current_transition_counter = 0
    _reset_chain_progress!(progress, state, "warm-up restarted")
    state.n_divergent = 0
    if state.adaptation === :stepsize
        # Health gates restart calibration, with the same factor and frame.
        reset!(recording_lpdf)
        return _restart_unadapted_stepsize!(state)
    end
    if _continuous_schedule(recording_lpdf.leaves)
        recording_lpdf.leaves.schedule.frozen_after = nothing
        reset!(recording_lpdf)
        return _restart_unadapted_stepsize!(state)
    end
    # Update the linear transformation candidates and estimate the transformation loss,
    # using the INTERMEDIATE POSITIONS AND GRADIENTS.
    uses_running_restart = _uses_running_linear_restart(state.linear_restart_source)
    old_active = state.active_transformation
    old_diagonal = uses_running_restart ? copy(state.scale_options.diagonal.diag) : nothing
    report = _refit_snapshot(progress, state, reached_budget)
    old_sources = uses_running_restart || !isnothing(report) ? reparam_sources(lpdf) : nothing
    state.nonlinear_adapt && _window_centering(recording_lpdf.leaves) &&
        (state.position_and_gradient = find_reparametrization!(
        lpdf, state.nonlinear_recorder, recording_lpdf.halo_position,
        recording_lpdf.halo_gradient, state.position_and_gradient,
    ))
    # Update the new linear transformation to be the one with the minimal estimated transformation loss.
    state.active_transformation, losses = _select_transformation!(state.scale_options,
        old_active, recording_lpdf.halo_position, recording_lpdf.halo_gradient, report; state.kwargs...)
    nonlinear_changed = !isnothing(old_sources) && reparam_sources(lpdf) != old_sources
    # Before the budget is spent `variance_memory` is still the scratch vector of the
    # last fitted leaf's gradient, not the correction scales: a health gate restarted.
    fallback_applied = uses_running_restart && _apply_linear_metric_fallback!(
        state.scale_options, old_diagonal, state.variance_memory;
        enabled=state.linear_metric_fallback && reached_budget, old_active,
        new_active=state.active_transformation, nonlinear_changed)
    fallback_applied && (state.linear_metric_fallbacks += 1)
    state.kinetic_energy = state.energy_options[state.active_transformation]
    _transformation_progress!(progress, state)
    _refit_progress!(report, state, losses, nonlinear_changed, fallback_applied)
    uses_running_restart && reset!(state.transformed_adaptation)
    reset!(recording_lpdf)
    _restart_unadapted_stepsize!(state)
end

# Where no transition adapts the step size, a restart searches for it again, at the
# current point and under the metric the restart installed. The step size of the last
# window belongs to that window's metric. Halvings stay in force.
_restart_unadapted_stepsize!(state::AWMState) = begin
    _adapts_stepsize(state.stepsize_adaptation_limit) && return state
    state.stepsize = _unadapted_stepsize(state.rng, state.kinetic_energy,
        parent(state.recording_lpdf), state.position_and_gradient) / 2^state.stepsize_halvings
    state.stepsize_state = DynamicHMC.initial_adaptation_state(state.stepsize_adaptation, state.stepsize)
    state
end

# Back-transform the posterior draws into the original parametrization, write
# the final progress line, and assemble the returned NamedTuple.
finalize_warmup!(state::AWMState) = begin
    (; progress, recording_lpdf, lpdf) = state
    # NOT gated on `nonlinear_adapt`. That flag gates whether the centering is
    # FITTED; it must not gate whether the returned draws are reported in the
    # model's own parametrization. The sampler works in the reparametrizer's
    # SOURCE frame whether or not anything was adapted, so gating this too meant
    # `nonlinear_adapt=false` silently returned source-frame draws with nothing
    # in the return value saying so — and the obvious consumer, a pinned-`c`
    # control arm compared against an adapted arm, then summarised two different
    # frames as if they were one.
    #
    # Safe unconditionally: `reparametrizer(::Any)` is an empty
    # `IndexedReparametrization` and `reparametrize!` returns immediately unless
    # `has_reparametrization(ir)`, so this is a no-op for a plain lpdf and for a
    # `ReparametrizedProblem` carrying no spec.
    handoff = _centering_handoff(recording_lpdf.leaves, state)
    reparametrize!(lpdf, recording_lpdf.posterior_position, state.posterior_log_density)
    ess = _returned_ess(state.ess, recording_lpdf.posterior_position, state.monitor_ess)
    _final_chain_progress!(progress, state, ess, size(recording_lpdf.posterior_position, 2))
    (;
        _centering_result(recording_lpdf.leaves)...,
        handoff...,
        initial_position=state.position,
        halo_position=recording_lpdf.halo_position,
        halo_gradient=recording_lpdf.halo_gradient,
        posterior_position=recording_lpdf.posterior_position,
        posterior_gradient=recording_lpdf.posterior_gradient,
        posterior_log_density=state.posterior_log_density,
        ess,
        scale_options=state.scale_options,
        active_transformation=state.active_transformation,
        adaptation=state.adaptation,
        linear_restart_source=state.linear_restart_source,
        linear_trajectory_weighting=state.linear_trajectory_weighting,
        linear_metric_fallback=state.linear_metric_fallback,
        linear_metric_fallbacks=state.linear_metric_fallbacks,
        stepsize=state.stepsize,
        stepsize_halvings=state.stepsize_halvings,
        effective_target_acceptance_rate=state.target_acceptance,
        total_evaluation_counter=state.total_evaluation_counter,
        sampling_evaluation_counter=state.sampling_evaluation_counter,
        n_divergent_samples=state.n_divergent_samples,
        n_nonfinite_leaves=state.n_nonfinite_leaves,
        position_and_gradient=state.position_and_gradient,
        scale_changes=state.scale_changes,
    )
end

# Extract the reparametrizer's DYNAMIC scalar state — the per-index `source`
# centering that `optimize!` mutates in place. The lpdf itself (possibly a
# non-serializable native problem) and the reparametrizer's index-extraction
# closures are NOT serialized; on resume these `source` values are restored onto
# a freshly supplied lpdf. Empty for a plain lpdf.
reparam_sources(lpdf) = reparam_controls(reparametrizer(lpdf))

# A serializable snapshot of the TRANSIENT SAMPLER STATE at a checkpoint —
# nothing else.
#
# Three categories are deliberately absent:
#
#   * the lpdf and runtime handles (`progress`/`start_time`) — the lpdf is
#     possibly non-serializable, and the caller re-supplies it;
#   * `energy_options`/`kinetic_energy` — pure functions of `scale_options`
#     (which they alias), rebuilt on resume;
#   * **CONFIG** — `n_draws`, `stepsize_adaptation_limit`, `variance_cond_target`,
#     `max_divergent_fraction`, `divergence_tolerance`, `max_log_density_rise`,
#     `centering_restart_gap`, `linear_restart_source`, `linear_trajectory_weighting`,
#     `linear_metric_fallback`, `nonlinear_adapt`,
#     `monitor_ess`, `recording_target`, `kwargs`, `algorithm` and
#     `stepsize_adaptation` all used to live here. They are caller-owned
#     INPUT, exactly like the lpdf, and persisting one but not the other was
#     arbitrary. Taking config from the resuming CALL instead is what makes
#     post-hoc reconfiguration possible at all — most importantly resuming with a
#     larger `n_draws` to keep sampling rather than re-running a fixed-length
#     batch. See `resume=` on `adaptive_warmup_mcmc`.
#
# `dimension` is kept, but as a VALIDATION anchor rather than config: it must
# still match the freshly-supplied lpdf.
#
# The old `stage` field is gone. It was written at every boundary and read by
# nothing — the filename (`cp_init.jls` vs `cp_window_<n>.jls`) already carries it.
#
# READING DRAWS OUT OF A CHECKPOINT. `posterior_position` holds the draws the
# run still HAS, and is empty at every checkpoint whose window restarted (the
# reset happens before the write). `dropped_posterior_position` holds the ones
# that restart discarded. So a consumer materializing partial results wants:
#
#     draws = isempty(payload.posterior_position) ?
#         get(payload, :dropped_posterior_position, nothing) : payload.posterior_position
#
# Both are in the sampler's WORKING parametrization — `finalize_warmup!` is what
# applies the back-transform, and it never runs for a checkpoint; `reparam_sources`
# is in the payload for exactly that, and `back_transform(payload, lpdf, draws)`
# is the entry point that applies it. The dropped draws are legitimate MCMC draws
# for a shorter run under a less-adapted metric: within an epoch the kernel is
# fixed (metric and step size frozen once `stepsize_adaptation_limit` is passed),
# which is precisely why the sampler recorded them.
#
# They are NOT in the same working coordinates as everything else, though. A
# restart drops the draws and THEN refits the centering, and this payload is
# written after both: `reparam_sources` holds the controls the restart installed,
# `dropped_reparam_sources` the ones the dropped draws were sampled under.
# `back_transform` picks between the two per position, so the expression above
# is still the whole recipe; a reader that applies `reparam_sources` to the
# dropped draws by hand gets plausible, wrong model coordinates.
#
# The four `dropped_*` keys are ADDITIVE — `checkpoint_schema_version` does NOT
# move for them, so existing readers are unaffected and new readers use
# `get(payload, key, default)`.
#
# ESS. `ess` is the per-coordinate bulk ESS, in coordinate order and in the same
# WORKING frame as the draws, of the most recent window that retained more than
# 10 draws. At a restart checkpoint those are the `dropped_posterior_position`
# draws. Payloads written before the coordinate-order change carry `ess` sorted
# ascending, and `checkpoint_schema_version` does not record the difference. A
# resumed run replaces it at its next such window, and a monitored run
# recomputes its returned `ess` from the returned draws (`_returned_ess`).
#
# EVALUATION COUNTERS. `total_evaluation_counter` is the RUN total: every
# `DynamicHMC.stats.steps` from every MCMC transition — step-size-adaptation
# transitions and discarded restart epochs included — and it is never reset.
# It EXCLUDES everything before the transition loop: Pathfinder, the initial
# step-size search, and the initial `evaluate_ℓ` (the counter starts at zero in
# `init_state`, after all three). It also excludes the search after a restart where
# nothing adapts the step size (`_restart_unadapted_stepsize!`). `sampling_evaluation_counter` is the
# RETAINED-EPOCH sampling total: only transitions actually appended to
# `posterior_position`, zeroed with the draws on a restart. It is the exact
# gradient-cost denominator for min-ESS-per-evaluation over the draws the run
# keeps; `total` minus `sampling` still contains the retained epoch's own
# step-size-adaptation transitions, so it is NOT that denominator. The sampling
# key is ADDITIVE like `dropped_*` (no schema move): checkpoints written before
# it existed resume with the counter starting at zero at resume time — exact
# from resume onward, with the pre-resume sampling cost of the live epoch
# unrecoverable and never estimated. When such draws survive a resume,
# `uncosted_retained_draws` carries their count until the epoch ends.
#
# `divergence_gate_restarts` counts the restarts `_divergence_gate!` requested,
# so a resumed run keeps its bound. ADDITIVE as well: a checkpoint written before
# the key existed resumes with the count at zero. `rising_gate_restarts` does the
# same for `_rising_gate!`, and is additive in the same way.
#
# `stepsize_halvings` counts the opt-in halvings (`_halve_stepsize!`), and
# `target_acceptance`, `acceptance_pending` and `retained_acceptance_sum` carry
# the effective target acceptance they recorded (see `AWMState`), so a resumed
# run keeps the bound and adapts for that target. ADDITIVE: an older checkpoint
# resumes with no halving and the call's `target_acceptance_rate`. `stepsize` is
# already the halved value.
#
# `posterior_log_density` is the log density `ℓq` at each retained draw, in the
# same WORKING frame and column order as `posterior_position`, emptied with it.
# ADDITIVE: an older checkpoint resumes with the values re-evaluated once on
# the restored density (`_restored_log_density`).
#
# `nonlinear_recorder.mode` and `custom_candidate_scoring` are both DECLARED
# state. The EFFECTIVE evidence mode is a function of the two rather than a
# stored key, because a plan silently reads `:linear_pool` as online
# all-good-leaf evidence — see `_effective_nonlinear_evidence` in
# `Reparametrizations.jl` for the rule and for why storing it is the wrong move.
checkpoint_payload(state::AWMState) = (;
    # Old readers may ignore additive keys at a completed boundary, but must
    # NEVER mistake an unfinished window for the beginning of the next one.
    schema_version=state.adaptation === :stepsize ? 6 :
                   _continuous_schedule(state.recording_lpdf.leaves) ? 5 :
                   !_window_centering(state.recording_lpdf.leaves) ? 4 :
                   state.window_in_progress ? 3 : checkpoint_schema_version(),
    _centering_checkpoint(state.recording_lpdf.leaves)...,
    sampler=:adaptive,
    state.run_key,
    state.adaptation,
    state.dimension,
    halo_position=state.recording_lpdf.halo_position,
    halo_gradient=state.recording_lpdf.halo_gradient,
    posterior_position=state.recording_lpdf.posterior_position,
    posterior_gradient=state.recording_lpdf.posterior_gradient,
    recorder=state.recording_lpdf.recorder,
    nonlinear_recorder=state.nonlinear_recorder,
    state.rng, state.position, state.scale_options, state.active_transformation,
    state.variance_memory, state.variance_position, state.variance_gradient,
    linear_recorder=(;
        source=state.linear_restart_source,
        trajectory_weighting=state.linear_trajectory_weighting,
        adaptation=state.transformed_adaptation,
    ),
    state.variance_cond, state.scale_changes,
    state.linear_metric_fallbacks, state.position_and_gradient, state.stepsize,
    state.stepsize_state, state.n_evaluations, state.total_evaluation_counter,
    state.sampling_evaluation_counter,
    _cost_fields(_completion_cost(parent(state.recording_lpdf)))...,
    (state.uncosted_retained_draws > 0 ? (; state.uncosted_retained_draws) : (;))...,
    state.outer_counter, state.current_transition_counter, state.total_transition_counter,
    state.window_in_progress, state.current_evaluation_counter,
    state.ess, state.steps_per_draw, state.n_divergent, state.n_divergent_samples,
    state.restart, state.n_samples, state.divergence_gate_restarts,
    state.rising_gate_restarts, state.stepsize_halvings, state.target_acceptance, state.acceptance_pending,
    state.retained_acceptance_sum, state.posterior_log_density,
    state.dropped_posterior_position, state.dropped_posterior_gradient,
    state.dropped_n_divergent_samples, state.dropped_reparam_sources,
    state.rescored, state.n_nonfinite_leaves,
    reparam_sources=reparam_sources(state.lpdf),
    custom_candidate_scoring=_has_custom_candidate_scoring(state.lpdf),
)

# Opt-in on-disk checkpoint write at a boundary. Pure read of `state` + file
# writes — consumes no rng and mutates nothing, so it never perturbs the run.
# Writes both a stage-specific file (`cp_init.jls` / `cp_window_<n>.jls`, for
# "enter at a specific state") and an overwritten `cp_latest.jls`.
#
# Writes are ATOMIC: serialize to a temp file in the SAME directory, then rename.
# A rename within one filesystem is atomic, so a crash (or a kill) mid-write can
# never leave a truncated file behind — a reader sees either the previous
# complete checkpoint or the new one. This matters most for `cp_latest.jls`,
# which is what `resume_warmup_mcmc` reads by default: a plain `serialize`
# straight to that path leaves it corrupt if the process dies mid-write, i.e.
# exactly the crash the checkpoint exists to survive.
_write_checkpoint(::Nothing, state::AWMState, stage::Symbol; keep_windows=nothing) = nothing
_write_checkpoint(dir, state::AWMState, stage::Symbol; keep_windows=nothing) = begin
    mkpath(dir)
    payload = checkpoint_payload(state)
    if stage !== :transition
        name = stage === :init ? "cp_init.jls" : "cp_window_$(state.outer_counter).jls"
        _atomic_serialize(joinpath(dir, name), payload)
    end
    _atomic_serialize(joinpath(dir, "cp_latest.jls"), payload)
    stage === :window && _prune_windows(dir, state.outer_counter, keep_windows)
    nothing
end

# Runtime control belongs to this invocation, never to the serialized state.
# Nothing dispatch removes the predicate, interrupt and clock reads entirely
# from the legacy transition loop.
mutable struct AdaptiveCheckpointControl{F,D}
    stop_requested::F
    directory::D
    interval::Float64
    last_checkpoint::UInt64
end

function _adaptive_checkpoint_control(stop_requested, interval, directory)
    if !isnothing(interval)
        interval isa Real && !(interval isa Bool) && isfinite(interval) && interval > 0 ||
            throw(ArgumentError("checkpoint_interval must be nothing or a positive finite number of seconds"))
        interval = Float64(interval)
        isfinite(interval) && interval > 0 || throw(ArgumentError("checkpoint_interval is outside the supported range"))
        isnothing(directory) && throw(ArgumentError("checkpoint_interval requires checkpoint_dir"))
    end
    isnothing(stop_requested) || applicable(stop_requested) ||
        throw(ArgumentError("stop_requested must be a callable with no arguments"))
    isnothing(stop_requested) && isnothing(interval) && return nothing
    AdaptiveCheckpointControl(stop_requested, directory, something(interval, Inf), time_ns())
end

_external_stop_requested(::Nothing) = false
_external_stop_requested(predicate) = predicate() === true
_checkpoint_saved!(::Nothing) = nothing
_checkpoint_saved!(control::AdaptiveCheckpointControl) = (control.last_checkpoint = time_ns(); nothing)
_poll_adaptive_control!(::Nothing, state::AWMState) = false
function _poll_adaptive_control!(control::AdaptiveCheckpointControl, state::AWMState)
    stop = _external_stop_requested(control.stop_requested) || _interrupted(state.progress)
    if stop || (time_ns() - control.last_checkpoint) / 1e9 >= control.interval
        _write_checkpoint(control.directory, state, :transition)
        _checkpoint_saved!(control)
    end
    stop
end

# Shared by the sampler and the deprecated file-based resume entry point.
function _run_adaptive_windows!(state, callback, checkpoint_dir, control; keep_windows=nothing)
    while size(state.recording_lpdf.posterior_position, 2) < state.n_draws
        _poll_adaptive_control!(control, state) && break
        run_outer_iteration!(state, control)
        state.window_in_progress && break  # checkpointed stop inside the window
        _write_checkpoint(checkpoint_dir, state, :window; keep_windows)
        _checkpoint_saved!(control)
        _stop_requested(callback, state, :window) && break
    end
    finalize_warmup!(state)
end

_checkpoint_files(dir) = isdir(dir) ?
    sort!(filter(f -> startswith(f, "cp_") && endswith(f, ".jls"), readdir(dir))) : String[]

"""
    resolve_checkpoint_dir(dir, resume, overwrite) -> payload_or_nothing

Decide what pointing a sampler at `checkpoint_dir` means, and refuse to guess.

A checkpoint directory that already holds state is ambiguous: the caller might
mean "continue that run" or "throw it away and start over", and silently picking
either one is a way to lose a long run. So a non-empty directory REQUIRES
`resume=true` or `overwrite=true`; without one, this errors and names what it
found. An empty or absent directory needs no flag.

Returns the deserialized `cp_latest.jls` payload to resume from, or `nothing` to
start fresh. `discard=false` performs the same guard without deleting an
overwritten run; the caller must discard it after replacement initialization.
"""
resolve_checkpoint_dir(::Nothing, resume::Bool, overwrite::Bool; discard=true) = begin
    (resume || overwrite) && throw(ArgumentError(
        "`resume`/`overwrite` are meaningless without `checkpoint_dir`."))
    nothing
end
resolve_checkpoint_dir(dir, resume::Bool, overwrite::Bool; discard=true) = begin
    resume && overwrite && throw(ArgumentError(
        "`resume=true` and `overwrite=true` are mutually exclusive."))
    existing = _checkpoint_files(dir)
    if isempty(existing)
        resume && throw(ArgumentError(
            "`resume=true` but no checkpoints were found in $(repr(dir))."))
        return nothing
    end
    if overwrite
        discard && foreach(f -> rm(joinpath(dir, f)), existing)
        return nothing
    end
    resume || throw(ArgumentError("""
    $(repr(dir)) already contains $(length(existing)) checkpoint(s): $(join(existing, ", ")).

    Refusing to guess. Pass one of:
      resume=true     continue that run (config comes from THIS call, so a larger
                      `n_draws` keeps sampling rather than restarting)
      overwrite=true  discard them and start fresh
    """))
    latest = joinpath(dir, "cp_latest.jls")
    isfile(latest) || throw(ArgumentError(
        "`resume=true` but $(repr(latest)) is missing (found: $(join(existing, ", ")))."))
    deserialize(latest)
end

"""
    guard_run_dir!(dir, resume, overwrite, sampler::Symbol)

The multi-chain / whole-run counterpart of [`resolve_checkpoint_dir`](@ref), for
samplers that lay out `dir/chain_<i>/` subdirectories rather than a single
`cp_*.jls` set.

Same rule: a directory that already holds a run is ambiguous, so it requires an
explicit `resume=true` or `overwrite=true`. On `resume=true` the guard returns
normally and the caller restores each chain from its `chain_<i>/` checkpoints
— the per-payload sampler tag (checked at restore) is what rejects a directory
written by a different sampler, not this guard.

`resume=true` continues an UNFINISHED run only. A directory holding
`run_summary.json` is a finalized run and is refused: that file is write-once
and its existence is the run-completed signal, so a resumed run could only
rewrite it or leave it standing over a run that is sampling again.
"""
guard_run_dir!(::Nothing, resume::Bool, overwrite::Bool, sampler::Symbol) = begin
    (resume || overwrite) && throw(ArgumentError(
        "`resume`/`overwrite` are meaningless without `checkpoint_dir`."))
    nothing
end
guard_run_dir!(dir, resume::Bool, overwrite::Bool, sampler::Symbol) = begin
    resume && overwrite && throw(ArgumentError(
        "`resume=true` and `overwrite=true` are mutually exclusive."))
    existing = isdir(dir) ?
        sort!(filter(f -> startswith(f, "chain_") || startswith(f, "run_"), readdir(dir))) : String[]
    if isempty(existing)
        resume && throw(ArgumentError(
            "`resume=true` but no run was found in $(repr(dir))."))
        return nothing
    end
    if overwrite
        foreach(f -> rm(joinpath(dir, f); recursive=true), existing)
        return nothing
    end
    if resume
        "run_summary.json" in existing && throw(ArgumentError("""
        $(repr(dir)) holds a FINALIZED $(sampler) run: run_summary.json exists.

        `resume=true` continues an unfinished (crashed) run only. The summary is
        write-once and its existence is the run-completed signal, so resuming
        would either rewrite it or leave it standing over a run that is sampling
        again. Read the finished run as it is, or pass `overwrite=true` to start
        over.
        """))
        return nothing
    end
    throw(ArgumentError("""
    $(repr(dir)) already contains a run: $(join(existing, ", ")).

    Refusing to guess — a second run writing here would interleave with it. Pass
    `overwrite=true` to discard it, or point `checkpoint_dir` somewhere empty.
    """))
end

# Observational checkpoint callback. Fires at the two checkpoint boundaries
# (`stage = :init` after CP-0, `stage = :window` after each CP-N) with the live
# `state`. It is OBSERVATIONAL: it may read `state` and request an early stop by
# returning `true`, but must not mutate `state` (mutation would break the
# byte-identity guarantee, which is then the caller's responsibility). The
# default (`nothing`) is never called, so the default path is byte-identical.
_fire_callback(::Nothing, state::AWMState, stage::Symbol) = false
_fire_callback(callback, state::AWMState, stage::Symbol) = callback(state, stage) === true

# Opt-in early stop through Treebars: `request_interrupt!` on a progress node
# stops every sampler reporting into that node or below it, at its next stop
# point, exactly as a `callback` returning `true` would — partial results kept,
# no error, the node finalized normally. Scope is Treebars' subtree rule: a
# request on one chain's node stops that chain, on the caller's node all of
# them. `progress=nothing` is never interrupted.
_interrupted(progress) = Treebars.interrupt_requested(progress)

# The callback is fired FIRST at every boundary: it is observational, and a
# checkpoint a caller relies on must not be skipped because a stop was also
# requested through the progress tree.
_stop_requested(callback, state::AWMState, stage::Symbol) =
    _fire_callback(callback, state, stage) || _interrupted(state.progress)

# Empty controls describe a plain frame. They too must pass the supplied
# map's compatibility check before any caller state is updated.
function restore_reparam_sources!(lpdf, sources)
    _restore_checked_controls!(reparametrizer(lpdf), sources)
    _synchronize_scoring!(lpdf)
    lpdf
end

# Validate a payload/lpdf pair for `back_transform` and build the reparametrizer
# that boundary's draws were sampled under. Returns `nothing` when there is
# nothing to apply, which is the plain-lpdf case.
#
# The mismatch checks are the whole point of the function existing. Applying the
# WRONG spec to source-frame draws does not error and does not produce NaN — it
# produces a different, plausible posterior. So a spec that cannot be the one
# that wrote the payload is refused here rather than silently honoured.
_back_transform_reparametrizer(payload, lpdf, n_rows) = begin
    hasproperty(payload, :reparam_sources) || throw(ArgumentError(
        "this object has no `reparam_sources` field, so it is not a WarmupHMC " *
        "checkpoint payload. Pass the NamedTuple deserialized from `cp_latest.jls` " *
        "or `cp_window_<n>.jls`, not the file path and not the sampler's result."
    ))
    _back_transform_reparametrizer(payload, lpdf, n_rows, payload.reparam_sources)
end
# With the controls to apply named: the payload's `reparam_sources`, or the
# `dropped_reparam_sources` its dropped draws were sampled under. Both are
# validated against `lpdf` the same way.
_back_transform_reparametrizer(payload, lpdf, n_rows, controls) = begin
    n_rows == payload.dimension || throw(DimensionMismatch(
        "checkpoint holds a $(payload.dimension)-dimensional problem but the supplied " *
        "positions have $n_rows rows. Positions are dimension × ndraws — draws are COLUMNS."
    ))
    _check_checkpoint_dimension(payload, lpdf)
    ir = _with_reparam_controls(reparametrizer(lpdf), controls)
    ir isa IndexedReparametrization && !has_reparametrization(ir) ? nothing : ir
end

"""
    back_transform(payload, lpdf, positions::AbstractMatrix) -> Matrix
    back_transform(payload, lpdf, position::AbstractVector) -> Vector

Map raw checkpoint coordinates into the model's own parametrization — the frame
`adaptive_warmup_mcmc` returns, and the frame a downstream transform such as
BridgeStan's `param_constrain!` expects.

Every position in a checkpoint payload is in the sampler's WORKING (source)
frame: `posterior_position`, `dropped_posterior_position`, `halo_position` and
`position_and_gradient.q` alike. The back-transform runs in `finalize_warmup!`,
which a checkpoint never reaches, so a consumer materializing a running fit's
partial results owes it. This is that entry point.

Rebuild `lpdf` with the original model, data, targets and accessors.
As on resume, the saved controls determine the frame. The reader rejects
mismatches in recorded pair indices, chain layouts, ordered stages and
fixed-map descriptions. Earlier indexed checkpoints can lack chain state
indices. The caller must ensure these and all callable definitions match.
The reader leaves `lpdf` unchanged. Use a separate object if a sampler is
still adapting its map.

Returns a fresh array; `positions` is not modified. For a plain log density, or
any problem whose reparametrizer is empty, the result is a copy — so it is safe
to call unconditionally in code that handles both arms.

```julia
payload = deserialize(joinpath(checkpoint_dir, "cp_latest.jls"))
raw = isempty(payload.posterior_position) ?
    get(payload, :dropped_posterior_position, payload.posterior_position) :
    payload.posterior_position
draws = WarmupHMC.back_transform(payload, lpdf, raw)   # ready to constrain
```

# Dropped draws

A restart drops its draws and THEN refits the centering, so the payload's
`dropped_posterior_position` was sampled under the controls it records as
`dropped_reparam_sources`, not under `reparam_sources`, which holds what the
restart installed. `back_transform` chooses between the two per position:
positions that are, value for value, columns of the payload's
`dropped_posterior_position` are mapped with `dropped_reparam_sources`, every
other position with `reparam_sources`. So the call above is right for either
matrix. Pass the payload's own values — the matrix, a view, or a selection of
its columns. Positions that were rounded or averaged first are not recognized
and are mapped with `reparam_sources`.

It raises, rather than guess, when one call mixes dropped draws with positions
sampled under other controls, and for the dropped draws of a checkpoint that
does not record their controls (one written before `dropped_reparam_sources`
existed). The exception to the second: when that checkpoint's current point is
still its last dropped draw, the restart left the controls unchanged, and the
dropped draws are mapped with `reparam_sources`.

Works on both samplers' payloads. It is *not* the right call for draws a sampler
already returned: `adaptive_warmup_mcmc` and `cooperative_warmup_mcmc`
back-transform theirs at finalization, for either `nonlinear_adapt`, and
applying this on top double-transforms them.
"""
function back_transform(payload, lpdf, positions::AbstractMatrix)
    ir = _back_transform_reparametrizer(payload, lpdf, size(positions, 1))
    out = Matrix{eltype(positions)}(undef, size(positions))
    copyto!(out, positions)
    isnothing(ir) && return out
    ir = _positions_reparametrizer(payload, lpdf, positions, ir)
    for col in eachcol(out)
        _, y = ir(col)
        col .= y
    end
    out
end

# A payload key an earlier writer may not have set.
_payload_value(payload, key, default) =
    hasproperty(payload, key) ? getproperty(payload, key) : default

# How many columns of `positions` are, value for value, a column of `dropped`.
# One pass over each matrix.
function _columns_among(dropped::AbstractMatrix, positions::AbstractMatrix)
    size(dropped, 1) == size(positions, 1) || return 0
    columns = Dict{UInt,Vector{Int}}()
    for j in axes(dropped, 2)
        push!(get!(() -> Int[], columns, hash(view(dropped, :, j))), j)
    end
    count(axes(positions, 2)) do k
        column = view(positions, :, k)
        any(j -> isequal(view(dropped, :, j), column), get(columns, hash(column), ()))
    end
end

# Whether the chain's current point is still, value for value, the last draw
# that was dropped. A restart that refits the centering moves the current point
# into the new coordinates, so an unmoved point means the restart (or step-size
# halving) behind these dropped draws left the controls as they were. The only
# evidence a payload without `dropped_reparam_sources` carries either way.
function _current_point_is_last_dropped(payload, dropped)
    point = _payload_value(payload, :position_and_gradient, nothing)
    hasproperty(point, :q) || return false
    q = point.q
    q isa AbstractVector && length(q) == size(dropped, 1) &&
        isequal(q, view(dropped, :, size(dropped, 2)))
end

# The reparametrizer `positions` were sampled under: `current`, built from the
# payload's `reparam_sources`, unless they are columns of its dropped draws and
# those were sampled under other controls (see `AWMState.dropped_reparam_sources`).
# Never a guess: a set of positions that no one mapping fits, and dropped draws
# whose controls are not recorded, are refused.
function _positions_reparametrizer(payload, lpdf, positions, current)
    dropped = _payload_value(payload, :dropped_posterior_position, nothing)
    dropped isa AbstractMatrix && !isempty(dropped) || return current
    recorded = _payload_value(payload, :dropped_reparam_sources, nothing)
    if isnothing(recorded)
        _current_point_is_last_dropped(payload, dropped) && return current
    elseif recorded == payload.reparam_sources
        return current
    end
    n, n_dropped = size(positions, 2), _columns_among(dropped, positions)
    n_dropped == 0 && return current
    isnothing(recorded) && throw(ArgumentError("""
    $n_dropped of the $n supplied positions are columns of this checkpoint's
    `dropped_posterior_position`, and the checkpoint does not record the
    reparametrization controls they were sampled under: it has no
    `dropped_reparam_sources`, because it, or the checkpoint its dropped draws
    were resumed from, was written before WarmupHMC recorded them.

    A restart that refits the centering leaves the dropped draws in the
    coordinates used BEFORE it, while `reparam_sources` holds the controls it
    installed, and nothing in this checkpoint shows the two to be the same.
    Mapped with `reparam_sources` these positions could come back as model
    coordinates that look plausible and are wrong, so they are refused.

    With `centering_schedule=:window` (the default) their controls are the
    `reparam_sources` of the checkpoint written at the window boundary before
    the restart that dropped them: `back_transform` with that payload maps them.
    """))
    n_dropped == n || throw(ArgumentError("""
    $n_dropped of the $n supplied positions are columns of this checkpoint's
    `dropped_posterior_position` and the rest are not. The dropped draws were
    sampled under other reparametrization controls (`dropped_reparam_sources`)
    than the checkpoint's current ones (`reparam_sources`), so no single mapping
    fits all of them. Map the two groups in separate calls.
    """))
    _back_transform_reparametrizer(payload, lpdf, size(positions, 1), recorded)
end

# The single-position case — `position_and_gradient.q`, or one column pulled out
# of a draw matrix. Same contract, same validation; a vector in, a vector out.
back_transform(payload, lpdf, position::AbstractVector) =
    vec(back_transform(payload, lpdf, reshape(collect(position), :, 1)))

"""
    checkpoint_sampler(payload) -> Symbol

Which sampler wrote `payload`. Checkpoints written before the `sampler` tag
existed carry no field; adaptive was the only writer then, so an absent tag reads
as `:adaptive`. That keeps every pre-tag checkpoint readable — no migration.
"""
checkpoint_sampler(p) = hasproperty(p, :sampler) ? p.sampler : :adaptive

"""
    check_checkpoint_compatible(payload, reader::Symbol, accepted)

The masquerade guard. Every sampler writes into the same `chain_<i>/cp_*.jls`
layout, so a directory alone cannot say which sampler produced it — a reader must
check the tag rather than discover the mismatch as a missing field several frames
deep.

`accepted` encodes which writers a reader can use: adaptive and cooperative each
resume only their own state, and the fixed-kernel readers read either. A
cooperative chain's scale and step size are pooled across the run's chains, so
its state is only meaningful as a whole run and must never be resumed as a lone
adaptive chain.
"""
check_checkpoint_compatible(p, reader::Symbol, accepted) = begin
    writer = checkpoint_sampler(p)
    writer in accepted && return nothing
    throw(ArgumentError("""
    This checkpoint was written by `$(writer)_warmup_mcmc`, which `$(reader)_warmup_mcmc` cannot resume.

      accepted here: $(join(string.(accepted), ", "))

    Sampler state does not transfer in this direction. Resume it with \
    `$(writer)_warmup_mcmc`, or point `checkpoint_dir` at a fresh directory.
    """))
end

# The fail-loudly half of the `checkpoint_schema_version` policy: additive keys
# never bump, so a version NEWER than this reader means existing semantics
# changed and the payload must be refused rather than misread. An absent version
# reads as 1 — pre-tag payloads predate the field and stay readable.
_check_schema_version(p) = begin
    supported = checkpoint_schema_version(Val(checkpoint_sampler(p)))
    v = get(p, :schema_version, 1)
    v <= supported && return nothing
    throw(ArgumentError(
        "this checkpoint uses schema version $v, newer than this WarmupHMC " *
        "knows ($supported): existing key semantics may " *
        "have changed. Update WarmupHMC to resume it."
    ))
end

# What every reader checks before it uses a payload: a writer it can read, at a
# schema it knows. A reader given the target also checks its dimension.
_check_checkpoint(p, reader::Symbol, accepted) = begin
    check_checkpoint_compatible(p, reader, accepted)
    _check_schema_version(p)
end
_check_checkpoint_dimension(p, lpdf) = begin
    dimension = LogDensityProblems.dimension(lpdf)
    p.dimension == dimension || throw(DimensionMismatch(
        "checkpoint holds a $(p.dimension)-dimensional problem but the supplied " *
        "lpdf has dimension $dimension."))
end

function _check_candidate_scoring_compatible(p, lpdf)
    checkpoint_custom = get(p, :custom_candidate_scoring, false)
    supplied_custom = _has_custom_candidate_scoring(lpdf)
    checkpoint_custom == supplied_custom && return nothing
    if checkpoint_custom
        throw(ArgumentError(
            "this checkpoint was written with a custom scoring or selection plan, but " *
            "the supplied log density has only the default scoring plan; reconstruct " *
            "the ReparametrizedProblem with scoring_plan=plan before resuming",
        ))
    end
    throw(ArgumentError(
        "this checkpoint was written with the default candidate scoring plan, but " *
        "the supplied log density has a custom scoring or selection plan; resume with " *
        "the same strategy that wrote the checkpoint",
    ))
end

# Resolve the nonlinear evidence config for a restored chain. An explicit call
# value wins (rebuilding the accumulator from scratch); otherwise the
# checkpoint's persisted recorder is reused verbatim. Shared by the adaptive
# and cooperative restores — the mode/weighting/threshold triple means the same
# thing everywhere it appears, so it resolves in one place.
_restore_nonlinear_recorder(p, lpdf, capacity;
    nonlinear_evidence=nothing,
    nonlinear_trajectory_weighting=nothing,
    nonlinear_good_leaf_threshold=nothing) = begin
    saved = get(p, :nonlinear_recorder, nothing)
    restored_mode = something(
        nonlinear_evidence,
        isnothing(saved) ? :linear_pool : saved.mode,
    )
    restored_threshold = something(
        nonlinear_good_leaf_threshold,
        isnothing(saved) ? _GOOD_LEAF_MIN_DH : saved.good_leaf_threshold,
    )
    restored_weighting = something(
        nonlinear_trajectory_weighting,
        isnothing(saved) ? :unit : saved.trajectory_weighting,
    )
    can_reuse = !isnothing(saved) &&
        saved.mode === restored_mode &&
        saved.trajectory_weighting === restored_weighting &&
        saved.good_leaf_threshold == restored_threshold
    can_reuse && return saved
    NonlinearRecorder(
        lpdf;
        mode=restored_mode,
        trajectory_weighting=restored_weighting,
        good_leaf_threshold=restored_threshold,
        capacity,
    )
end

# Reconstruct a live `AWMState` from a deserialized checkpoint `p`, a freshly
# supplied `lpdf`, and CALLER-SUPPLIED CONFIG. Rewires the recording posterior
# around `lpdf` (sharing the one deserialized rng between driver and recorder),
# rebuilds `energy_options` from `scale_options`, recomputes `kinetic_energy`, and
# restores the reparametrizer scalars onto `lpdf`. `progress`/`start_time` are
# fresh runtime handles.
#
# `algorithm` and `stepsize_adaptation` are rebuilt from the scalars the caller
# passed rather than read back from the payload. That is safe in both directions:
# `DualAveragingState`'s type does not depend on δ, so a rebuilt adaptation always
# accepts the persisted `stepsize_state`.
restore_state(p, lpdf, progress;
    n_draws=1000, stepsize_adaptation_limit=50, variance_cond_target=2.,
    max_divergent_fraction=_DEFAULT_MAX_DIVERGENT_FRACTION,
    divergence_tolerance=_DEFAULT_DIVERGENCE_TOLERANCE,
    max_log_density_rise=_DEFAULT_MAX_LOG_DENSITY_RISE,
    centering_restart_gap=_DEFAULT_CENTERING_RESTART_GAP,
    linear_restart_source=nothing, linear_trajectory_weighting=nothing,
    linear_metric_fallback=true, adaptation=nothing,
    nonlinear_adapt=nothing, monitor_ess=!isnothing(progress),
    centering_schedule=nothing, centering_persistence=nothing, centering_max_updates=nothing,
    centering_terminal_buffer=nothing,
    target_acceptance_rate=.8, max_tree_depth=10, recording_target=nothing,
    nonlinear_evidence=nothing, nonlinear_trajectory_weighting=nothing,
    nonlinear_good_leaf_threshold=nothing,
    kwargs...
) = begin
    _check_checkpoint(p, :adaptive, (:adaptive,))
    adaptation, nonlinear_adapt = _resolve_adaptation(adaptation, nonlinear_adapt, centering_schedule; saved=p)
    _check_candidate_scoring_compatible(p, lpdf)
    saved_continuous = get(p, :continuous_centering, nothing)
    nonlinear_adapt = something(nonlinear_adapt, isnothing(saved_continuous) ? true : saved_continuous.adapt_controls)
    _check_nonlinear_adaptable(lpdf, nonlinear_adapt)
    # The call's target, unless a halving recorded a higher effective one.
    halvings = get(p, :stepsize_halvings, 0)
    target_acceptance = halvings > 0 ?
        max(Float64(target_acceptance_rate), get(p, :target_acceptance, 0.0)) :
        target_acceptance_rate
    _check_checkpoint_dimension(p, lpdf)
    # `recording_target` sizes the recorder's ring buffer, and `outer_count` (the
    # next destination) is persisted with it — so shrinking it below the retained
    # contents would corrupt the ring. `nothing` (the default) inherits the
    # persisted value, which keeps a plain resume working when the original run
    # used a non-default target; an explicit DIFFERENT value is refused rather
    # than silently discarding recorded halo state.
    isnothing(recording_target) || recording_target == p.recorder.target || throw(ArgumentError(
        "`recording_target` cannot change on resume (checkpoint has " *
        "$(p.recorder.target), got $recording_target): the recorder's ring buffer " *
        "and its retained contents are part of the persisted state. Omit it to inherit."
    ))
    restore_reparam_sources!(lpdf, p.reparam_sources)
    nonlinear_recorder = _restore_nonlinear_recorder(p, lpdf, p.recorder.target;
        nonlinear_evidence, nonlinear_trajectory_weighting,
        nonlinear_good_leaf_threshold)
    saved_linear_recorder = get(p, :linear_recorder, nothing)
    restored_linear_source = something(
        linear_restart_source,
        isnothing(saved_linear_recorder) ? :halo : saved_linear_recorder.source,
    )
    saved_schedule = get(p, :continuous_centering, get(p, :online_centering, nothing))
    schedule = haskey(p, :continuous_centering) ? :continuous : isnothing(saved_schedule) ? :window : :online
    isnothing(centering_schedule) || centering_schedule === schedule ||
        throw(ArgumentError("checkpoint uses centering_schedule=:$schedule; resume with the saved schedule"))
    leaves = _centering_leaves(lpdf, nonlinear_recorder, restored_linear_source, schedule,
                               centering_persistence, centering_max_updates, nonlinear_adapt; terminal_buffer=centering_terminal_buffer, saved=saved_schedule)
    if schedule === :online && nonlinear_recorder !== p.nonlinear_recorder
        fill!(saved_schedule.winners, NaN)
        fill!(saved_schedule.streaks, 0)
    end
    recording_lpdf = RecordingPosterior2(
        lpdf, p.halo_position, p.halo_gradient, p.posterior_position, p.posterior_gradient,
        leaves, p.recorder, p.rng,
    )
    restored_linear_weighting = something(
        linear_trajectory_weighting,
        isnothing(saved_linear_recorder) ? :unit : saved_linear_recorder.trajectory_weighting,
    )
    _validate_linear_trajectory_weighting(restored_linear_weighting)
    _validate_linear_restart_source(restored_linear_source, restored_linear_weighting)
    can_reuse_linear = !isnothing(saved_linear_recorder) &&
        saved_linear_recorder.source === restored_linear_source &&
        saved_linear_recorder.trajectory_weighting === restored_linear_weighting
    energy_options = map(_scale_energy, p.scale_options)
    kinetic_energy = energy_options[p.active_transformation]
    transformed_adaptation = can_reuse_linear ?
        saved_linear_recorder.adaptation : WeightedScaleAdaptation(p.dimension)
    AWMState(;
        lpdf=_callback_target(lpdf), n_draws, stepsize_adaptation_limit, variance_cond_target,
        max_divergent_fraction=_validate_max_divergent_fraction(max_divergent_fraction),
        divergence_tolerance=_validate_divergence_tolerance(divergence_tolerance),
        max_log_density_rise=_validate_max_log_density_rise(max_log_density_rise),
        centering_restart_gap=_validate_centering_restart_gap(centering_restart_gap),
        linear_restart_source=restored_linear_source,
        linear_trajectory_weighting=restored_linear_weighting,
        linear_metric_fallback, adaptation, nonlinear_adapt, monitor_ess,
        recording_target=p.recorder.target, kwargs=(; kwargs...),
        algorithm=DynamicHMC.NUTS(; max_depth=max_tree_depth),
        stepsize_adaptation=DynamicHMC.DualAveraging(δ=target_acceptance),
        progress, resumed_counts=_resumed_counts(p), recording_lpdf, nonlinear_recorder, energy_options, kinetic_energy,
        transformed_position_memory=zeros(p.dimension), transformed_adaptation,
        p.dimension, p.rng, p.position, p.scale_options, p.active_transformation,
        p.variance_memory, p.variance_position, p.variance_gradient, p.variance_cond,
        p.scale_changes, p.position_and_gradient, p.stepsize, p.stepsize_state,
        p.n_evaluations, p.total_evaluation_counter, p.outer_counter,
        p.current_transition_counter, p.total_transition_counter, p.ess, p.steps_per_draw,
        p.n_divergent, p.n_divergent_samples, p.restart, p.n_samples,
        _saved_keys(p, _ADDITIVE_STATE_KEYS)...,
        uncosted_retained_draws=get(p, :uncosted_retained_draws,
            haskey(p, :sampling_evaluation_counter) ? 0 : size(p.posterior_position, 2)),
        target_acceptance=Float64(target_acceptance),
        posterior_log_density=_restored_log_density(p, lpdf),
    )
end

# Payload keys later writers added, restored under the same name. A checkpoint
# written before one of them existed still resumes: the `AWMState` default stands
# in, which is why adding a key does NOT move `checkpoint_schema_version`. The
# `dropped_*` ones are carried forward, never read back into the sampler; without
# `dropped_reparam_sources` the controls of those draws stay unrecorded
# (`_positions_reparametrizer`).
const _ADDITIVE_STATE_KEYS = (
    :linear_metric_fallbacks, :sampling_evaluation_counter, :window_in_progress,
    :current_evaluation_counter, :divergence_gate_restarts, :rising_gate_restarts,
    :stepsize_halvings, :acceptance_pending, :retained_acceptance_sum,
    :dropped_posterior_position, :dropped_posterior_gradient, :dropped_n_divergent_samples,
    :dropped_reparam_sources, :rescored, :n_nonfinite_leaves,
)
# The `keys` that payload `p` has, by name.
_saved_keys(p, keys) = NamedTuple{filter(k -> haskey(p, k), keys)}(p)

# The retained draws' log densities, one per column of `posterior_position`. A
# checkpoint written before they were recorded has them evaluated here, once,
# on the density with its saved reparametrization already restored. A copy, so
# the resumed run never writes into the caller's payload.
_restored_log_density(p, lpdf) = haskey(p, :posterior_log_density) ?
    Vector{Float64}(p.posterior_log_density) :
    Float64[DynamicHMC.evaluate_ℓ(lpdf, collect(x)).ℓq for x in eachcol(p.posterior_position)]

"""
    adaptive_warmup_mcmc(rng, lpdf; kwargs...)
    adaptive_warmup_mcmc(rng, lpdf; n_chains, parallel=true, kwargs...)
    adaptive_warmup_mcmc(rngs::AbstractArray, lpdf_or_lpdfs; parallel=true, kwargs...)

Run windowed adaptive NUTS warm-up + sampling against the
`LogDensityProblems`-compatible `lpdf`, returning a `NamedTuple` of
posterior positions/gradients plus diagnostics. Multi-chain dispatch
broadcasts over `rngs` and (optionally) per-chain log densities. With one `rng`
and `n_chains`, each chain's stream is seeded from `rng`, as in
[`cooperative_warmup_mcmc`](@ref), and the result is a vector, for one chain too.

The warm-up procedure is windowed and inspired by [Stan](https://mc-stan.org/docs/reference-manual/mcmc.html#automatic-parameter-tuning)'s
and [nutpie](https://github.com/pymc-devs/nutpie)'s warm-up procedures, but differs in several important ways:

* Initializes via Pathfinder (LBFGS-based variational approximation).
* Warm-up windows target a number of GRADIENT EVALUATIONS rather than
  MCMC transitions. Default 1000, doubled after every window.
* Uses POSITIONS AND GRADIENTS (like nutpie), plus one state from every NUTS
  tree traversal. The state is drawn from the exact marginal proposal
  probabilities induced by all leaf Hamiltonian errors, including the
  probability of staying at the initial state. Up to `recording_target` such
  states are kept.
* Compares three candidate linear transformations when refitting the metric.
    * `:diagonal` fits a diagonal scale.
    * `:pathfinder` updates the diagonal scaling in Pathfinder's initial frame.
    * `:adaptive` fits Householder reflections and a diagonal scale.

  In each candidate's frame, let `pᵢ` and `gᵢ` be the recorded positions
  and log-density gradients for coordinate `i`. The score is the arithmetic
  mean of `std(pᵢ) * std(gᵢ)` over coordinates. A zero spread or an unusable
  fitted scale in any coordinate gives the candidate a score of `Inf`.
  The lowest finite score wins, with ties resolved in the order above.
  If no score is finite, the sampler keeps the active transformation.

  The `:adaptive` fit groups coordinates whose squared log-product
  `log(std(pᵢ) * std(gᵢ))^2` reaches a threshold. It projects the positions
  and gradients in that group onto proposed directions and takes the first
  whose squared log-product is at or below the threshold for a reflection.
  It also tries the leading centered position direction over all coordinates,
  followed by the same gradient search with the remaining reflection budget.
  This includes individually well-fitted coordinates in a collective ridge.
  The projected direction must pass the same check, and this alternative must
  improve the ordinary fit's mean score by a factor above 1.1 to replace it.
* Adapts step size for only the first `stepsize_adaptation_limit`
  transitions per window (default 50), then freezes the step size and
  treats subsequent transitions as posterior samples.
* Stops warm-up adaptively: if the marginal-scale condition number drops
  below `variance_cond_target` (default `2.0`), no new window starts, unless
  the candidates refit on the window's halo select a metric of another shape
  (a different candidate, or new reflections) that fits the halo at least
  `variance_cond_target` times better than the active metric and differs from
  it by at least that relative condition number. Without that second test a
  correlated posterior whose marginal scales fit never restarted, so the
  reflections a later, larger window could find were never installed.
  When an adaptive candidate improves the mean score by a factor above 1.1, the shape
  test also compares the worst coordinate score in the two frames. Either
  improvement can meet the restart threshold; the relative metric condition
  must still meet it. This prevents a distributed ridge's single bad coordinate
  from disappearing in the mean. A fixed linear metric cannot in general
  resolve state-dependent funnels or curved ridges.
  With windowed centering, a window whose linear frame passes both tests still
  restarts when the centering refit would move a pair: when, on the evidence
  the refit reads, some pair's current centering scores worse than its best candidate by
  more than `centering_restart_gap` (default `0.1`) in the per-pair selection
  loss (the position-gradient correlation, see [`candidate_scoring_losses`](@ref)).
  Without it, whether the centering was ever refit depended on the linear
  frame alone: on Neal's funnel, a chain whose Pathfinder factor fit the
  marginal scales kept its centered start for the whole run and returned a
  too-narrow log-scale marginal with divergences.
  `linear_restart_source=:halo` preserves the existing thinned-halo criterion.
  Opt-in `:nuts_weighted` uses each trajectory's exact NUTS proposal
  distribution, while `:all_good_leaves` weights every eligible noninitial
  leaf equally. `linear_trajectory_weighting=:unit` gives each trajectory or
  eligible leaf unit exposure; `:stepsize` multiplies those weights by the
  trajectory step size. There is no adaptation-phase or validity-fraction
  branch: unit versus step-size weighting is an empirical choice throughout.
* Ends as soon as the retained draws reach `n_draws`, without running that
  test on the window that got there, unless more than `max_divergent_fraction`
  (default `0.5`) of the retained draws diverged. Then the kernel no longer fits
  where the chain is, typically because the chain moved on from the region the
  kernel was adapted in, and warm-up restarts there instead, at most twice per
  run. Past that bound the draws are returned with a warning: re-adapting in
  place cannot rescue a chain whose position is the problem, and rerunning is
  the caller's job.
* Also restarts warm-up there, instead of returning, when the chain's log
  density is still rising: when the mean log density of the second half of the
  retained draws exceeds that of the first half by more than
  `max_log_density_rise` times `sqrt(d/2)` (`d` the dimension; the posterior
  standard deviation of the log density of a `d`-dimensional Gaussian). Such a
  chain has not reached the bulk of the posterior yet, for example because it
  started far out along a direction the adapted step size and metric do not
  suit. The check reads only the log densities already recorded, so a run
  it does not fire on is unchanged. At most twice per run; past that bound the
  draws are returned with a warning, and a larger `n_draws` or a better start is
  the caller's call. A stopgap until initialization gets such chains there.
* Evaluates the chain's current point once more at the end of every window,
  before deciding anything from it, and raises an `ErrorException` when the
  target no longer answers a finite log density and gradient there. The chain
  only ever sits where the target answered finite, so such an answer means the
  target keeps state between evaluations and an earlier evaluation broke it;
  every transition from that point would diverge at its first evaluation. The
  evaluation is not counted and uses no random numbers.
* Opt-in (`divergence_tolerance` below 1): when more than `divergence_tolerance`
  of the draws of that window diverged and the gate did not restart, halves the
  step size, drops the draws and samples `n_draws` new ones under the same metric
  from where the chain is, without re-adapting anything. For targets whose
  curvature varies strongly everywhere, such as the regularised horseshoe. Each
  halving costs about twice the gradient evaluations per draw. It also records
  the acceptance rate the halved step size achieves (the mean acceptance
  statistic of its draws, estimated as 0.8 → 0.95 until measured), and every
  later step-size adaptation targets that rate instead of
  `target_acceptance_rate`, under whatever metric and centering a restart
  picks. At most three halvings per run; past that the draws are returned with
  a warning.

If `nonlinear_adapt=true` (the default) and `lpdf` wraps a
[`ReparametrizedProblem`](@ref), the active [`IndexedReparametrization`](@ref)
is optimized at restarting windows by default. The online centering schedule
considers stable controls between completed trees during step-size adaptation.
Both schedules return posterior draws in the original parametrization.

# Scale-dependent centering (`scale_centering = true`)

!!! warning "Deprecated"
    This mode will be removed, and it warns when used. It chooses the centering
    from a first run whose draws are discarded, which is a pilot fit. Use the
    default warm-up, and leave a level with few groups out of the adapted pairs,
    in the model's non-centered frame. A ReactiveKernelsPPL model can instead
    learn its parametrization during warm-up, with PreWarmupHMC.

Opt-in. It was built for a hierarchy whose group scale's posterior spans orders of
magnitude (few groups; an eight-schools-like funnel). One constant centering cannot fit
both ends of such a scale: any `PartiallyCentered(c)` with `c > 0` keeps a funnel
neck where the scale is small, and `c = 0` gives up efficiency where it is
large. [`ScaleCentered`](@ref) lets the centering follow the sampled scale.

With `scale_centering = true` the call runs two passes on a copy of `lpdf`
whose pairs with a callable log-scale can take a `ScaleCentered` source, and
whose [`MarkovChain`](@ref)s without a `reference` and with a callable
`log_scale` can take controls that follow their scale (see "Controls that
follow the sampled scale" there):

1. **Selection.** An ordinary adaptive run, except that at a restarting window
   such a pair scores eleven `ScaleCentered` midpoints placed on the pool's
   log-scales instead of the eleven constants (a pair whose log-scale does not
   vary over the pool scores the constants). With a
   [`CandidateScoringPlan`](@ref), the plan scores them as the evidence streams
   in. Each window therefore scores the midpoints placed on the pool the
   previous restarting window retained, and the first window scores the
   constants. When pass 1 reaches `n_draws`, one more selection is made from
   the evidence of its last window, as a restarting window would. Without it,
   the midpoints that window scored would never be selected among. The states
   of such a chain score eleven midpoints of their own log-scale, placed on the
   window's own evidence with or without a plan. Pass 1's draws are discarded.
2. **Sampling.** A fresh run from `init` with the frame pass 1 ended on held
   fixed, as with `nonlinear_adapt = false`. Its draws are returned.

Selection only scores the states it has, and a scale-dependent centering only
differs from a constant at scales the pool has not visited, so online selection
alone can leave a chain stuck where its pool was: in the measurement that
motivated this, selection without the second pass left one chain of 16 in the
child scale's neck on three of six datasets. The frames it selected, rerun from a
fresh start, sampled cleanly (snag `nested-centering-3858d508`).

It costs a second warm-up. On that two-level toy (16 chains, six datasets) it
removed 90–100% of the default's divergent transitions (0.06–2.5% → 0–0.15%),
at 30–40% lower bulk ESS per gradient where the default already worked and up to
twice it where it did not.

Default selection first scores each pair on its own: at a restarting window it
picks, for every pair, the constant centering whose position-gradient
correlation on the retained states is lowest. That criterion averages over the
states it has and does not see the neck a constant `c > 0` keeps where the
pair's scale is small. So adding a level's pairs is not guaranteed to sample at
least as well as leaving that level in the model's frame, although the model's
frame is one of the candidates. On a three-level toy (3 groups of 3 units, 72
four-chain runs; snag `adaptive-two-lev-635adfff`), adding the group level's
pairs to the unit level's raised the runs with max R-hat above 1.02 from 2 to 9,
in 5 of them with one chain held at small group scales, and multiplied the
divergent transitions by 2.5 to 4. With `scale_centering = true` the same runs
had 1 such run and 95% fewer divergent transitions than without it.

Nor does a pair's own correlation see the stiffness its frame puts on the
log-scale and location coordinates it reads. So every block of pairs reading one
log-scale is then checked against the block-wide candidates (each candidate
given to all its pairs; under `scale_centering = true`, the block's midpoints)
by the loss the diagonal metric fits: the mean over all coordinates of
std(position) · std(gradient), ≈ 1 where a frame fits, on the retained states
moved into the trial frame. A block-wide candidate replaces the per-pair choice
only if `1.1 * candidate_loss < per_pair_loss`. Blocks are decided in the order
of their first pair. Before the blocks, each [`MarkovChain`](@ref) is checked
as a whole against its exact endpoints and its shares refitted in the chosen
frame's units. The same margin applies to the mean over coordinates whose
loss terms change across trials. Each stage checks at most 32 groups of
consecutive chains and the 32 largest blocks. Each trial transports at most
500 retained states once, so the cost is linear in the dimension.
A [`CandidateScoringPlan`](@ref) or a
[`WindowSelectionPlan`](@ref) keeps its own choice. On a joint model whose
sites' natural level and Cs-137 inventory are coupled through the data (snag
`warmuphmc-0-3-4-aeb3d521`), the per-pair choices differed between chains and
left the trajectories at the tree-depth limit; the block check centres those two
blocks in every chain, and the chains mix several times faster.

Requirements and limits:

* `lpdf` is a [`ReparametrizedProblem`](@ref) over an
  [`IndexedReparametrization`](@ref), and at least one pair, or one Markov
  chain without a `reference`, reads its log-scale from a callable. It uses the
  default candidate scoring or a [`CandidateScoringPlan`](@ref). A
  [`WindowSelectionPlan`](@ref) is refused, because it chooses the controls
  itself and so would receive no candidate. Otherwise the call throws.
* `nonlinear_adapt = true` and `nonlinear_evidence = :linear_pool`.
* Not with `checkpoint_dir`, `checkpoint_interval`, `resume` or `overwrite`,
  nor with a `PathfinderResult` `init`. A vector or `NamedTuple` `init` is read
  in `lpdf`'s coordinates, as always; pass 2 starts at the same model point in
  its own coordinates.
* `callback(state, stage)` and `stop_requested` reach both passes. At pass 1's
  boundaries the callback's `stage` is `:first_pass_init` or
  `:first_pass_window`; at pass 2's it is `:init` or `:window`, as for a
  single-pass run. Stopped during pass 1 (a literal `true` from the callback,
  the predicate, or a Treebars interrupt), the call runs no pass 2 and returns
  pass 1's draws so far, fewer than `n_draws`.
* `lpdf` is not mutated: `reparam_sources(lpdf)` keeps the caller's centerings.
  The frame pass 2 sampled in is returned as `selected_centering` (the
  `reparam_controls` of the copy: `index => source` pairs, and the chains'
  controls when it has any). A scoring plan is shared with the copy. Its
  `synchronize!` sees the copy's pairs during the call, `ScaleCentered`
  sources included, and `lpdf`'s own pairs again when the call ends.
* `total_evaluation_counter` is both passes' total; `sampling_evaluation_counter`
  and everything else describe pass 2. `first_pass` holds pass 1's
  `total_evaluation_counter`, `sampling_evaluation_counter` and
  `n_divergent_samples`.
* [`completion_warmup_mcmc`](@ref) takes it and runs both passes per chain;
  its quorum and admission checks judge pass 2's draws.
  [`cooperative_warmup_mcmc`](@ref) and [`resume_warmup_mcmc`](@ref) do not
  take it.

# `init` kwarg

`init` controls per-chain initialization:

* `missing` (default) — random `Uniform(-2, +2)` start, then Pathfinder.
* a `Real` — random `Uniform(-init, +init)` start, then Pathfinder.
* a `Distribution` — sample from it, then Pathfinder.
* an `AbstractVector` of numbers — use as the unconstrained starting position,
  then Pathfinder. With several chains, every chain starts there. Any other
  vector holds one `init` per chain.
* a `PathfinderResult` — take the first draw, skip running Pathfinder.
* a `NamedTuple` — interpret as a pre-built initialization and skip
  Pathfinder entirely. The required keys are `position`, an unconstrained
  vector of target dimension, and `squared_scale`, either a same-length vector
  of diagonal variances or a full target-dimension × target-dimension matrix.
  A `Diagonal` matrix is accepted. Optional extra keys are preserved.
  Alternatively, `(; position=q, scale=L)` supplies a covariance factor:
  `L*L'` is the inverse mass matrix. `L` can be a vector of scales, a
  `Diagonal`, a triangular factor, a WarmupHMC matrix expression or a finite,
  nonsingular real dense matrix. The factor is copied without forming its
  covariance. A dense factor preserves its full operator action, with a cached
  LU factorization for solves; its storage and applications cost O(d²), and
  initialization costs O(d³). If both keys are present,
  `squared_scale` keeps its historical precedence. With a factor-only start,
  the initial active `:pathfinder` candidate wraps `L` with an identity
  diagonal correction; the other candidates start at identity.

For `missing`, a `Real` or a `Distribution`, `pathfinder_paths` (positive integer,
default 4) sets how many fresh optimizer starts each chain tries in sequence.
Warm-up uses the checked position and metric of the path whose fit has the
highest evidence lower bound (ELBO) once it is refined: 160 gradients per path
adjust the mean and the widths of a copy of the fit, because an unfinished fit
is often far too narrow and its own ELBO then ranks it too low. The start itself
stays as Pathfinder left it. Ties favor the first path, as does a
batch with no finite score. Failed paths are skipped. Only if every path
fails does the chain try another batch, up to `ntries` batches (default 10).
All paths consume the chain's random stream; their comparison does not. Set
`pathfinder_paths=1` for a single path, which is not scored. The count has no effect
on supplied vectors, Pathfinder results or named tuples.

Pathfinder normally draws from the best Gaussian fit along an L-BFGS path.
That fit can lie in a different basin from the optimizer start. The first step
has no curvature information yet, and its line search can carry a poor start
tens of unconstrained units. To begin warm-up exactly at a position, pass the
`NamedTuple` form, e.g. `(; position = q, squared_scale = ones(length(q)))`.

An `AbstractVector` start may be a stationary point of the log density (a mode:
a MAP estimate, an empirical-Bayes estimate). L-BFGS has nothing to do there, so
Pathfinder is run from the start plus a Gaussian jitter instead (standard
deviation 0.05 per coordinate, then 1.0 if that run yields no fit), and the chain
starts from that run's draw with its metric, as from any other start. The same
retry serves a finite start from which Pathfinder's first line search fails. If
no jittered run yields a fit either, the chain starts exactly at the given
position with a unit diagonal metric, with a warning.

The start is a point at which `lpdf` is finite. Pathfinder's fit is a Gaussian,
so its draw can land outside a bounded support, or where the model answers
`NaN`; such a draw is replaced by a fresh draw from the same fit, up to ten
times, and failing that by the L-BFGS iterate the fit was made at (then the
other iterates, from the trajectory's end back to the start), with a warning.
The fit's covariance gives the initial metric if the fit passes the checks below.

On a target with a collapsed variance, Pathfinder's fit can be far too wide.
The initializer discards both the draw and the scale if the fit is far wider
than the curvature measured by its retained L-BFGS history, or if the target
log density at the first finite draw lies more than `10 (d + 10)` nats below
that at the iterate used to fit the Gaussian (`d` is the dimension).
Pathfinder then runs again from the same start on the target
rescaled by a diagonal estimated from that trajectory, and the chain starts
from that run's draw with its metric; if that run is unusable too, the chain
starts at the first run's fit iterate with that diagonal as its metric, with a
warning. A run whose fit passes both checks is unchanged.

When Pathfinder's inverse-Hessian fit is not positive definite (a
`PosDefException`, typically from L-BFGS stalling on a kink of the log density,
such as an `fmin` in the model), the fit is redone on the longest prefix of the
L-BFGS trajectory that factorizes, with a warning naming the iteration.

For the multi-chain method, pass either a scalar to broadcast or a
`Vector` of length `length(rngs)` for per-chain initial values. There is
no separate `initial_params` kwarg.

# The multi-chain method and `lpdf`

`adaptive_warmup_mcmc(rngs, lpdf)` gives each chain its own `deepcopy(lpdf)`,
exactly as [`cooperative_warmup_mcmc`](@ref) does, so chain `i` is byte-identical to running that chain on its own and the
`lpdf` you pass is never mutated. This matters when the lpdf carries adaptation
state — a [`ReparametrizedProblem`](@ref)'s
[`IndexedReparametrization`](@ref) is optimised in place at every window
boundary — and it is why the chains do not have to share one centering.

Pass `lpdfs::AbstractArray` instead (`adaptive_warmup_mcmc(rngs, lpdfs)`) to
control the per-chain problems yourself: independently built problems for
independent adaptation, or `fill(lpdf, n)` to deliberately share one object.

# Selected keyword arguments

* `n_draws=1000` — number of posterior draws to collect.
* `n_evaluations=1000` — gradient-evaluation budget for the first
  window; doubled each subsequent window.
* `recording_target=1000` — maximum number of acceptance-weighted NUTS leaf
  positions/gradients to keep.
* `stepsize_adaptation_limit=50` — per-window cap on step-size
  adaptation transitions. The last of them only fixes the step size, so 0 and 1
  adapt nothing. Each window then samples with the step size of a short search at
  its first point: the largest, in factors of 2 from 0.1, that one leapfrog step
  accepts with a probability above 0.8.
* `target_acceptance_rate=0.8`, `max_tree_depth=10` — standard NUTS knobs.
* `max_reflections=$(_DEFAULT_MAX_REFLECTIONS)` — the most Householder reflections each window's
  `:adaptive` metric fit may add, including its collective position reflection.
  Storing and applying the metric costs
  O(d · max_reflections). Raise it for a target with many strongly correlated
  blocks of parameters (one reflection decorrelates roughly one direction);
  `typemax(Int)` removes the bound.
* `adaptation=:all` — the fresh-run default. `:stepsize` calibrates only step
  size, keeping the initial linear factor and nonlinear controls fixed.
  Metric-mismatch windows cannot restart or refit it. Divergence and rising
  log-density gates keep their existing bounded restarts, discarding draws
  and recalibrating step size in the same frame. Opt-in step-size halving
  keeps that frame too. The retained epoch has a finalized step size.
  Explicit `nonlinear_adapt=true`, online/continuous centering, and
  `scale_centering=true` conflict with `:stepsize` and are rejected before
  checkpoint writes. Omitted `adaptation` on resume inherits the saved policy;
  changing it is rejected. Older checkpoints mean `:all`.
* `nonlinear_adapt=true` (`false` with `adaptation=:stepsize`) — whether to activate the reparametrization
  hooks (no-op when `lpdf` carries no reparametrization).
* `scale_centering=false` — opt-in two-pass warm-up that can select a
  centering following each pair's sampled scale; see "Scale-dependent
  centering" above.
* `centering_schedule=:window` considers source controls at restarting windows.
  `:online` considers indexed constant `PartiallyCentered` controls between
  completed adapting trees using `nonlinear_evidence=:nuts_weighted` (the
  online default). Each coordinate needs three tree groups and a finite winner
  for `centering_persistence` consecutive checks (default 3). A successful
  change clears all previous candidate evidence, restarts dual averaging with
  a unit diagonal metric and refreshes the gradient. `centering_max_updates`
  optionally caps installations. `centering_terminal_buffer` reserves 16 full
  dual-averaging updates by default, within the existing transition budget.
  For an uninterrupted tuning horizon `L` and buffer `B`, the last eligible
  tree is `max(0, L - B - 1)`. The online result reports the configured buffer,
  every installation in `centering_installations`, and the effective freeze
  boundary in `centering_frozen_after`.
* `centering_schedule=:continuous` updates real-valued scalar source controls,
  a diagonal inverse mass and step size between adapting trees. With fixed or
  absent controls it fits the ordinary online diagonal. Optional
  `centering_initial_ensemble=(;positions, gradients, source_controls)` supplies
  dimension-by-draw matrices of positions and full gradients in the initial
  source coordinates. The control vector follows indexed pair order. Results
  count supplied rows and fitted trees separately in `initializer_rows` and
  `adaptation_trees`. The diagonal and centering stay fixed for retained draws.
* `nonlinear_evidence=:linear_pool` — evidence used to fit the nonlinear
  reparametrization. The default preserves the existing bounded halo fit.
  `:all_good_leaves` streams every noninitial leaf whose log Hamiltonian error
  exceeds `nonlinear_good_leaf_threshold=log(1e-2)`, with equal within-trajectory
  weight. `:nuts_weighted` streams every leaf with its exact marginal NUTS
  proposal probability. Neither streaming mode retains leaves after the current
  trajectory.
* `nonlinear_trajectory_weighting=:unit` — whole-trajectory multiplier for a
  streaming evidence mode, independent of the selected evidence source.
  The only alternative is `:stepsize`; a policy never changes when step-size
  adaptation ends.
  On the window schedule these settings change the evidence used at a restart.
* `variance_cond_target=2.0` — restart threshold on the marginal-scale
  condition number. The scales are computed per coordinate in the active
  linear transformation's frame, so two square roots of the same metric can
  restart differently. With windowed centering and `nonlinear_adapt=true` a
  restart also refits the centering, and `centering_restart_gap` restarts a
  window whose centering would move even when the linear frame fits. The same factor
  bounds the shape test: a window also restarts when the metric its halo would
  select is of another shape, fits the halo this many times better, and differs
  from the active metric by this relative condition number. After a mean-score
  improvement factor above 1.1 by an adaptive candidate, the worst-coordinate score
  improvement can also meet the shape test's threshold.
* `centering_restart_gap=0.1` — the centering restart test at an ordinary window
  boundary (one that has not reached `n_draws`), with windowed centering,
  `nonlinear_adapt=true` and the default candidate scorer or a
  [`CandidateScoringPlan`](@ref): the window restarts,
  and so refits the centering, when on the evidence that refit would select
  from (the window's halo for `:linear_pool`, the pending candidate curve for
  `:all_good_leaves`, `:nuts_weighted` and every plan) some pair's current centering has a
  per-pair selection loss (a position-gradient correlation, from -1 to 1)
  larger than its best candidate's by more than this. The test reads no
  linear factor, so two square roots of the same metric decide alike on the
  same evidence. `Inf` switches it off and restores the
  linear-only restart test; with `variance_cond_target=Inf` too, no window
  restarts on either test. Pairs of an [`IndexedReparametrization`](@ref) or of
  the indexed stages of an [`OrderedReparametrization`](@ref) are tested;
  Markov chain states are not, nor is a [`WindowSelectionPlan`](@ref), which scores
  no candidates, and a pair whose current centering is not one of its scored
  candidates (an initial value off the `0:0.1:1` grid, a `ScaleCentered`
  source) is skipped until a refit places it on one. A refit's block
  arbitration can still keep the old centering. Config, not checkpoint state.
* `max_divergent_fraction=0.5` — the divergence gate on the window that reaches
  `n_draws`: when more than this fraction of the retained draws diverged, warm-up
  restarts instead of returning them (at most twice per run, see above). `1.0`
  switches it off; `0` restarts on any divergent draw.
* `max_log_density_rise=50.0` — the rising-log-density gate on the same window:
  when the retained draws' mean log density rose by more than this many times
  `sqrt(d/2)` from their first half to their second, warm-up restarts instead of
  returning them (at most twice per run, see above). `Inf` switches it off. The
  log density of a chain that has arrived varies by more than `sqrt(d/2)` on
  heavy-tailed and funnel-shaped targets, and slowly; the default leaves room
  for that, so lower it only for a near-Gaussian posterior.
* `divergence_tolerance=1.0` — opt-in step-size halving on the same window: when
  more than this fraction of the retained draws diverged, the step size is halved
  and the draws are resampled (at most three times per run, see above). `1.0`
  (default) switches it off; `0` halves on any divergent draw. The returned
  `stepsize_halvings` says how often it fired, `stepsize` is the halved value
  and `effective_target_acceptance_rate` the rate later adaptation targets (the
  call's `target_acceptance_rate` when it never fired): pass it as
  `target_acceptance_rate` to the next fit of the same model to start there.
* `linear_restart_source=:halo` — source for that condition number. The
  running alternatives above replace (rather than supplement) the halo-only
  criterion and retain `sum(w)` plus `sum(w^2)` for general weighted moments.
* `linear_trajectory_weighting=:unit` — trajectory exposure for a running
  source; set to `:stepsize` to use step-size exposure. `:halo` requires
  `:unit`, because it has no trajectory weights to modify.
* `linear_metric_fallback=true` — for an opt-in running estimator, if a restart
  at the end of a window's evaluation budget keeps the diagonal family and
  nonlinear parametrization unchanged, apply the running transformed marginal
  correction to that diagonal metric. Other families, and a restart by a health
  gate before the budget is spent, use their ordinary halo fit.
* `progress=nothing`, `description="MCMC"`, `monitor_ess` — progress and
  diagnostic reporting via Treebars. `Treebars.request_interrupt!` on the node
  passed here (or on one chain's node, or an ancestor) stops the affected
  chains at their next checkpoint boundary exactly as a `callback` returning
  `true` would: partial draws kept, no error.
* `parallel=true` (multi-chain only) — run chains on `Threads.@threads`.
* `blas_threads=1` — the number of BLAS threads for the duration of the call;
  the caller's count is restored when the call returns or throws, and `nothing`
  leaves BLAS untouched. The count is process-global, so nested and concurrent
  sampler calls share one setting. Every leapfrog step takes `dot` products of
  posterior-length vectors; OpenBLAS runs those on all its threads above 10,000
  entries, and its idle workers then busy-wait while the gradient is computed,
  which takes CPU from the gradient under a CPU quota or with chains on Julia
  threads. Single-threaded BLAS is also what makes a fixed seed reproduce its
  draws. Pass a larger count when the target's own gradient spends its time in
  large BLAS operations and spare cores are available.
* `callback=nothing` — observational checkpoint callback (see below).
* `checkpoint_dir=nothing` — opt-in on-disk checkpointing (see below).

# Checkpoints, callbacks and resume

The warm-up has two checkpoint boundaries: **CP-0**, right after initialization
(Pathfinder), and **CP-N**, after each outer warm-up window ("big iteration").
Three opt-in, independent mechanisms hang off these boundaries; all default to
off, and with them off the run is byte-for-byte identical to the plain sampler.

* **`callback=(state, stage) -> should_stop`** fires at each boundary
  (`stage ∈ (:init, :window)`) with the live state. It is *observational*: it
  may read `state` and request an early stop by returning `true`, but must not
  mutate `state` (mutation makes byte-identity the caller's responsibility).
* **`checkpoint_dir=path`** serializes a resumable snapshot at each boundary
  (`cp_init.jls`, `cp_window_<n>.jls`, and an overwritten `cp_latest.jls`). The
  snapshot excludes the inner problem and stores reparametrization controls
  and layout information under `reparam_sources`. Resume checks the recorded
  layout before installing controls, even for an empty pair vector. Rebuild
  the same model, data and accessor functions. The multi-chain method
  writes chain `i` under `path/chain_<i>/`.
* **`run_key="..."`** names the model and data the run belongs to, for example a
  hash of the model source and the data. A checkpoint does not hold either, so
  without a key a resume after a change continues the old draws on the new
  model. The key is saved with the checkpoint, and `resume=true` refuses another
  key, or none. A checkpoint saved without a key still resumes, with a warning
  that nothing could be compared.
* **`keep_windows=n`** (at least 2) keeps only the `n` newest `cp_window_<k>.jls`
  files of each chain. The default `nothing` keeps all of them. Without
  `checkpoint_dir`, `run_key` and `keep_windows` have no effect.
* **`stop_requested=() -> Bool`** opts into stopping inside a window. It is
  polled before starting/continuing a window and after each complete transition
  inside it; only literal `true` stops. The sampler saves `cp_latest.jls` when
  `checkpoint_dir` is set, then returns partial results (possibly zero draws).
* **`checkpoint_interval=seconds`** saves `cp_latest.jls` at the next poll after
  a positive finite interval since the last save; it requires `checkpoint_dir`.
  Timers are per-chain and reset on resume. Neither option adds callback stages
  or numbered window files. With either enabled, Treebars interrupts are also
  polled at these points. Initialization, a single NUTS transition, window
  finalization, and checkpoint I/O are not interrupted: this is not a hard
  deadline. Predicates may run concurrently in the multi-chain method and must
  be thread-safe; they must not mutate sampler state.
  An unfinished window resumes its remaining budget and adaptation state.
  Exact continuation requires the same target, sampler configuration, and
  Julia/dependency/thread settings. Such checkpoints use schema v3 (0.2.14+);
  completed boundaries retain v2 compatibility. Predicates, intervals, and
  clocks are call-owned configuration and are never serialized.
* **[`resume_warmup_mcmc`](@ref)`(lpdf, cp_path; ...)`** re-supplies `lpdf` and
  continues from a checkpoint, returning the same result as an uninterrupted
  run. The multi-chain form takes the parent `dir` and resumes each chain from
  its `chain_<i>/` subdirectory.

# Returns

For the single-chain method, a `NamedTuple` with fields including
`initial_position`, `halo_position`, `halo_gradient`,
`posterior_position`, `posterior_gradient`, `posterior_log_density`, `ess`, `scale_options`,
`active_transformation`, `stepsize`, `stepsize_halvings`,
`effective_target_acceptance_rate`, `total_evaluation_counter`,
`sampling_evaluation_counter`,
`n_divergent_samples`, `n_nonfinite_leaves`, `position_and_gradient`, `scale_changes`.
For the multi-chain method, a `Vector` of such `NamedTuple`s.

`n_nonfinite_leaves` counts the leapfrog points of the whole run, over every
transition, where the target answered `+Inf` or `NaN`, or a finite log density
with a non-finite gradient. Such a point is a divergent leaf, as one outside the
support (`-Inf`) is, but it is a defect of the target: the run warns at the
first one.

`posterior_log_density[j]` is the log density of the model, in its own
parametrization, at the draw `posterior_position[:, j]`: for a
[`ReparametrizedProblem`](@ref), the inner problem's log density, without the
reparametrization's log-Jacobian. The sampler records it as it samples.

`ess` is the per-coordinate bulk ESS of the returned `posterior_position`, in
coordinate order and in the model's own parametrization: `ess[k]` is the ESS of
`posterior_position[k, :]`, and `sortperm(ess)` lists the coordinates from worst-
to best-mixing. It is computed after the back-transform when `monitor_ess` is on and
more than 10 draws are retained; otherwise it is not an estimate for these draws
(all zeros when monitoring was off throughout). A constant coordinate's ESS is
`NaN`.

Two evaluation counters, different scopes. `total_evaluation_counter` is the
RUN total over every MCMC transition — the retained epoch's
step-size-adaptation transitions and all discarded restart epochs included —
but it excludes Pathfinder, the step-size searches (one at the start, and one
after each restart where `stepsize_adaptation_limit` is 0 or 1), and the initial
evaluation. `sampling_evaluation_counter` counts only the transitions actually
appended to the returned `posterior_position` (past
`stepsize_adaptation_limit`, in the retained epoch): the exact gradient-cost
denominator for min-ESS-per-evaluation over the draws the run keeps.
"""
function adaptive_warmup_mcmc(rng, lpdf; scale_centering::Bool=false, n_chains=nothing, kwargs...)
    if !isnothing(n_chains)
        n_chains isa Integer && n_chains >= 1 ||
            throw(ArgumentError("`n_chains` must be an integer of at least 1, got $(repr(n_chains))"))
        return adaptive_warmup_mcmc(_chain_streams(rng, n_chains), lpdf; scale_centering, kwargs...)
    end
    _resolve_adaptation(get(kwargs, :adaptation, nothing), get(kwargs, :nonlinear_adapt, nothing),
        get(kwargs, :centering_schedule, nothing); scale_centering)
    scale_centering ? _scale_centered_warmup_mcmc(rng, lpdf; kwargs...) :
                      _adaptive_warmup_mcmc(rng, lpdf; kwargs...)
end

# The single-chain sampler. `adaptive_warmup_mcmc` above is its public name; the
# opt-in `scale_centering` path runs it twice (`_scale_centered_warmup_mcmc`).
_adaptive_warmup_mcmc(
    rng, lpdf;
    # The number of posterior draws
    n_draws=1000,
    # The number of GRADIENT EVALUATIONS in the first window
    n_evaluations=1000,
    # The upper limit of (intermediate) positions and gradients that will be recorded and then used for adaptation.
    # `nothing` means "unset": 1000 for a fresh run, and on `resume=true` it
    # inherits the checkpoint's value (which cannot be changed — see `restore_state`).
    recording_target=nothing,
    # The maximum number of transitions (per window) for which the stepsize gets adapted
    stepsize_adaptation_limit=50,
    target_acceptance_rate=.8,
    max_tree_depth=10,
    init=missing,
    progress=nothing,
    description="MCMC",
    monitor_ess=!isnothing(progress),
    adaptation=nothing,
    nonlinear_adapt=nothing,
    centering_schedule=nothing, centering_persistence=nothing, centering_max_updates=nothing,
    centering_terminal_buffer=nothing, centering_initial_ensemble=nothing,
    # Nonlinear evidence source. `nothing` means `:linear_pool` for a fresh run
    # and inherits the persisted source on resume.
    nonlinear_evidence=nothing,
    # `nothing` means `:unit` for a fresh run and inherits the persisted policy
    # on resume.
    nonlinear_trajectory_weighting=nothing,
    nonlinear_good_leaf_threshold=nothing,
    variance_cond_target=2.,
    # Divergence gate on the window that reaches `n_draws`; see `_divergence_gate!`.
    # Config, not state: a resume takes it from the call.
    max_divergent_fraction=_DEFAULT_MAX_DIVERGENT_FRACTION,
    # Opt-in step-size halving on that window; see `_halve_stepsize!`. `1.0`
    # (default) is off. Config, not state: a resume takes it from the call.
    divergence_tolerance=_DEFAULT_DIVERGENCE_TOLERANCE,
    # Rising-log-density gate on that window; see `_rising_gate!`. `Inf` is off.
    # Config, not state: a resume takes it from the call.
    max_log_density_rise=_DEFAULT_MAX_LOG_DENSITY_RISE,
    # Centering restart test at an ordinary window boundary; see
    # `_centering_restart`. `Inf` is off. Config, not state.
    centering_restart_gap=_DEFAULT_CENTERING_RESTART_GAP,
    linear_restart_source=nothing,
    linear_trajectory_weighting=nothing,
    linear_metric_fallback=true,
    # Upper bound on the reflections each window's `:adaptive` fit may add; see
    # `_DEFAULT_MAX_REFLECTIONS`. Config, not state: a resume takes it from the call.
    max_reflections=_DEFAULT_MAX_REFLECTIONS,
    # Observational checkpoint callback `(state, stage) -> should_stop`; see
    # `_fire_callback`. Default `nothing` keeps the run byte-identical.
    callback=nothing,
    # Opt-in on-disk checkpointing: a directory to write resumable state into at
    # each checkpoint. Default `nothing` writes nothing and keeps the run
    # byte-identical (the write is a pure read + file I/O).
    checkpoint_dir=nothing,
    checkpoint_interval=nothing,
    # Numbered window files to keep; `nothing` keeps all. See `_prune_windows`.
    keep_windows=nothing,
    # The caller's name for this model and data; see `_check_run_key`.
    run_key=nothing,
    stop_requested=nothing,
    # Continue from `checkpoint_dir`'s `cp_latest.jls` instead of initializing.
    # Config comes from THIS call, so resuming with a larger `n_draws` keeps
    # sampling rather than re-running a fixed-length batch.
    resume=false,
    # Discard whatever `checkpoint_dir` already holds and start fresh.
    overwrite=false,
    # Keywords forwarded verbatim to the Pathfinder initializer. This is the
    # escape hatch that lets a bare unrecognised keyword be an ERROR (see
    # `_check_kwargs`) without closing off Pathfinder's open kwarg surface.
    pathfinder_kw=(;),
    # BLAS threads for the duration of the call; `nothing` leaves BLAS alone.
    # See `_with_blas_threads`.
    blas_threads=_DEFAULT_BLAS_THREADS,
    kwargs...
    # For monitoring purposes: Displays the progress and additional info
) = _with_blas_threads(blas_threads) do
    _check_kwargs(:adaptive_warmup_mcmc, kwargs)
    _refuse_unsafe_concurrent_gradients(:adaptive_warmup_mcmc, (lpdf,), 1)
    # Validate explicit conflicts before an overwrite can remove checkpoints.
    checked_mode, nonlinear_adapt = _resolve_adaptation(adaptation, nonlinear_adapt, centering_schedule)
    resume || (adaptation = checked_mode)
    control = _adaptive_checkpoint_control(stop_requested, checkpoint_interval, checkpoint_dir)
    keep_windows = _validate_keep_windows(keep_windows)
    run_key = _validate_run_key(run_key)
    resume || _check_fresh_centering(lpdf, centering_schedule, centering_persistence, centering_max_updates,
                                     centering_terminal_buffer, something(nonlinear_adapt, true), nonlinear_evidence, centering_initial_ensemble)
    # Refuse ambiguous directories before initialization, but keep the old
    # checkpoints until the replacement state has initialized successfully.
    resumed = resolve_checkpoint_dir(checkpoint_dir, resume, overwrite; discard=false)
    isnothing(resumed) || (run_key = _check_run_key(resumed, run_key, checkpoint_dir))
    with_progress(progress, n_draws+stepsize_adaptation_limit; description) do progress
        # On resume, do NOT re-fire the init callback or rewrite CP-0: the
        # original run already did both at that boundary.
        cost = _completion_cost(lpdf)
        fresh = isnothing(resumed)
        state = _measure_setup(cost, fresh) do
            fresh || return restore_state(
                resumed, lpdf, progress;
                n_draws, stepsize_adaptation_limit, variance_cond_target,
                max_divergent_fraction, divergence_tolerance, max_log_density_rise,
                centering_restart_gap, linear_restart_source, linear_trajectory_weighting,
                linear_metric_fallback, adaptation,
                centering_schedule, centering_persistence, centering_max_updates, centering_terminal_buffer,
                nonlinear_adapt, monitor_ess, target_acceptance_rate,
                max_tree_depth, recording_target, nonlinear_evidence,
                nonlinear_trajectory_weighting, nonlinear_good_leaf_threshold,
                max_reflections, kwargs...
            )
            init_state(
                rng, lpdf, progress;
                n_draws, n_evaluations, recording_target=something(recording_target, 1000),
                stepsize_adaptation_limit,
                target_acceptance_rate, max_tree_depth, init, monitor_ess,
                adaptation, nonlinear_adapt=something(nonlinear_adapt,true),
                centering_schedule=something(centering_schedule, :window),
                centering_persistence, centering_max_updates, centering_terminal_buffer, centering_initial_ensemble,
                nonlinear_evidence=something(nonlinear_evidence, centering_schedule in (:online, :continuous) ? :nuts_weighted : :linear_pool),
                nonlinear_trajectory_weighting=something(
                    nonlinear_trajectory_weighting, :unit,
                ),
                nonlinear_good_leaf_threshold=something(
                    nonlinear_good_leaf_threshold, _GOOD_LEAF_MIN_DH,
                ),
                variance_cond_target, max_divergent_fraction, divergence_tolerance,
                max_log_density_rise, centering_restart_gap,
                linear_restart_source=something(linear_restart_source, :halo),
                linear_trajectory_weighting=something(linear_trajectory_weighting, :unit),
                linear_metric_fallback, max_reflections,
                kwargs..., pathfinder_kw...
            )
        end
        state.run_key = run_key
        try
            fresh && overwrite && resolve_checkpoint_dir(checkpoint_dir, false, true)
            fresh && _write_checkpoint(checkpoint_dir, state, :init)
            stop = fresh && _stop_requested(callback, state, :init)
            _checkpoint_saved!(control)
            stop ? finalize_warmup!(state) :
                _run_adaptive_windows!(state, callback, checkpoint_dir, control; keep_windows)
        finally
            _finish_pass!(cost, state, fresh)
        end
    end
end

# --- Scale-dependent centering: two passes (`scale_centering = true`) ---
#
# Pass 1 selects on a copy of `lpdf` whose pairs can take a `ScaleCentered`
# source (`_scale_centering_problem`); pass 2 samples that copy from a fresh
# start with the frame pass 1 ended on held fixed. Why two passes: see
# "Scale-dependent centering" in `adaptive_warmup_mcmc`'s docstring (snag
# nested-centering-3858d508). The keywords captured here are the ones the two
# passes cannot honour, or must set themselves; the rest go to both passes.
#
# `callback` and `stop_requested` reach both passes (snag
# adaptive-two-lev-635adfff, so that `completion_warmup_mcmc`'s quorum can stop
# a chain in either). The callback sees pass 1's boundaries as
# `_first_pass_stage(stage)`, pass 2's as the usual `:init` and `:window`. A
# pass 1 stopped short of `n_draws` (callback, predicate or Treebars interrupt)
# runs no pass 2: the call returns pass 1's draws so far.
function _scale_centered_warmup_mcmc(rng, lpdf;
        n_draws=1000, init=missing, nonlinear_adapt=true, nonlinear_evidence=nothing, centering_schedule=nothing,
        callback=nothing, checkpoint_dir=nothing, checkpoint_interval=nothing,
        stop_requested=nothing, resume=false, overwrite=false, kwargs...)
    _check_scale_centering(; init, nonlinear_adapt, nonlinear_evidence, centering_schedule, checkpoint_dir,
                           checkpoint_interval, resume, overwrite)
    problem = _scale_centering_problem(lpdf)
    try
        initial = snapshot_reparametrization(reparametrizer(problem))
        # Pass 1's state, kept from its `:init` boundary for `_select_pending_centering!`.
        first_state = Ref{Any}(nothing)
        first_callback = (state, stage) -> begin
            stage === :init && (first_state[] = state)
            !isnothing(callback) && callback(state, _first_pass_stage(stage))
        end
        first_pass = _adaptive_warmup_mcmc(rng, problem; kwargs..., n_draws,
            callback=first_callback, stop_requested,
            init=deepcopy(init), nonlinear_adapt=true, nonlinear_evidence=:linear_pool)
        selected = reparametrizer(problem)
        first_summary = (; total_evaluation_counter=first_pass.total_evaluation_counter,
                           sampling_evaluation_counter=first_pass.sampling_evaluation_counter,
                           n_divergent_samples=first_pass.n_divergent_samples)
        size(first_pass.posterior_position, 2) < n_draws && return merge(first_pass, (;
            selected_centering=reparam_controls(selected), first_pass=first_summary))
        _select_pending_centering!(first_state[])
        second_pass = _adaptive_warmup_mcmc(rng, problem; kwargs..., n_draws,
            callback, stop_requested,
            init=_scale_centering_init(init, initial, selected),
            nonlinear_adapt=false, nonlinear_evidence=:linear_pool)
        merge(second_pass, (;
            total_evaluation_counter=first_pass.total_evaluation_counter +
                                     second_pass.total_evaluation_counter,
            n_nonfinite_leaves=first_pass.n_nonfinite_leaves + second_pass.n_nonfinite_leaves,
            selected_centering=reparam_controls(selected),
            first_pass=first_summary,
        ))
    finally
        _resynchronize_scale_centering!(lpdf)
    end
end

# Pass 1's last selection, for a plan that scores its evidence online. Such a
# plan scores a window's midpoints one restarting window after they were placed
# (`_place_scale_candidates!`). So the window pass 1 ends with has scored
# midpoints that no restart has selected among, and with a single restarting
# window these are the only midpoints scored. This selects on that evidence the
# way a restarting window does (`find_reparametrization!`: select, synchronize,
# validate the transport or roll back), and pass 2 then fixes the result. Pass
# 1's draws were already returned in model coordinates, and the halo and the
# current point it moves are pass 1's own. The default scoring places and scores
# the midpoints on the same pool at every restart, so its frame already
# reflects them and is left as it is.
function _select_pending_centering!(state)
    isnothing(state) && return nothing
    (; lpdf, recording_lpdf) = state
    _uses_online_candidate_scoring(candidate_scoring_plan(lpdf)) || return nothing
    state.position_and_gradient = find_reparametrization!(lpdf, state.nonlinear_recorder,
        recording_lpdf.halo_position, recording_lpdf.halo_gradient, state.position_and_gradient)
    nothing
end

# The stages a `scale_centering = true` callback sees at pass 1's boundaries.
_first_pass_stage(stage::Symbol) =
    stage === :init ? :first_pass_init : stage === :window ? :first_pass_window : stage
_is_first_pass_stage(stage) = stage === :first_pass_init || stage === :first_pass_window

# What `scale_centering = true` cannot honour, refused before any work, and its
# deprecation warning (once per session). Shared with `completion_warmup_mcmc`,
# which checks it before starting a chain.
function _check_scale_centering(; init=missing, nonlinear_adapt=true, nonlinear_evidence=nothing, centering_schedule=nothing,
        checkpoint_dir=nothing, checkpoint_interval=nothing, resume=false, overwrite=false)
    something(centering_schedule, :window) === :window || throw(ArgumentError(
        "scale_centering=true requires centering_schedule=:window"))
    nonlinear_adapt || throw(ArgumentError(
        "`scale_centering = true` selects the centering during warm-up, so it cannot be " *
        "combined with `nonlinear_adapt = false`"))
    something(nonlinear_evidence, :linear_pool) === :linear_pool || throw(ArgumentError(
        "`scale_centering = true` places its ScaleCentered candidates on the retained pool, " *
        "so it needs `nonlinear_evidence = :linear_pool` (got `:$nonlinear_evidence`)"))
    for (name, value) in (:checkpoint_dir => checkpoint_dir,
                          :checkpoint_interval => checkpoint_interval)
        isnothing(value) || throw(ArgumentError(
            "`scale_centering = true` does not support `$name` yet: its two passes are " *
            "two runs, and no checkpoint of either resumes the whole call"))
    end
    resume && throw(ArgumentError("`scale_centering = true` does not support `resume` yet"))
    overwrite && throw(ArgumentError("`scale_centering = true` does not support `overwrite` yet"))
    init isa PathfinderResult && throw(ArgumentError(
        "`scale_centering = true` cannot start from a `PathfinderResult`: its draws are in " *
        "the coordinates pass 1 starts in, not the ones pass 2 samples in. Pass a draw " *
        "as a vector `init` instead"))
    @warn "`scale_centering = true` is deprecated and will be removed. It chooses the " *
          "centering from a first run whose draws are discarded, which is a pilot fit. Use " *
          "the default warm-up, and keep a level with few groups non-centered. A " *
          "ReactiveKernelsPPL model can learn its parametrization during warm-up with " *
          "PreWarmupHMC instead." maxlog=1
    nothing
end

_scale_centering_problem(lpdf) = throw(ArgumentError(
    "`scale_centering = true` needs a ReparametrizedProblem whose IndexedReparametrization " *
    "has a pair or Markov chain with a callable log-scale; got a $(nameof(typeof(lpdf)))"))
# Both passes share the slot's call counter while the inner model changes frame.
_scale_centering_problem(p::_CompletionTarget) =
    _CompletionTarget(_scale_centering_problem(parent(p)), p.cost)
function _scale_centering_problem(p::ReparametrizedProblem)
    ir = p.reparametrizer
    _indexed_map(ir) isa _AdaptiveMap || throw(ArgumentError(
        "`scale_centering = true` needs an indexed or ordered map, directly or composed; " *
        "this problem has a $(nameof(typeof(ir)))"))
    # A `CandidateScoringPlan` scores the midpoints WarmupHMC places, per pair. A
    # selection plan chooses the controls itself, so no per-pair candidate reaches it.
    p.scoring_plan isa WindowSelectionPlan && throw(ArgumentError(
        "`scale_centering = true` selects a ScaleCentered midpoint per pair; this problem's " *
        "WindowSelectionPlan chooses the controls itself, so no midpoint candidate would " *
        "reach it. Use the default scoring or a CandidateScoringPlan"))
    widened = _scale_centering_reparametrizer(ir)
    any(c -> any(pair -> _admits_scale(last(pair)), c.pairs) || any(_has_curves, c.chains),
        _native_components(_indexed_map(widened))) || throw(ArgumentError(
        "`scale_centering = true` found no pair or Markov chain whose centering could follow " *
        "a sampled scale: every log-scale is a constant. Only a pair, or a MarkovChain " *
        "without a `reference`, that reads its log-scale from a callable (a closure, a " *
        "callable struct, a `SharedAccessor`) has one"))
    ReparametrizedProblem(widened, p.problem, p.ad_backend, p.scoring_plan)
end

# The copy shares `lpdf`'s scoring plan, and building and selecting on it
# synchronized the plan with the copy's pairs, `ScaleCentered` sources included.
# Hand the plan back `lpdf`'s own pairs, which the copy never changed, so a plan
# holding derived state agrees with `lpdf` again on its next use.
_resynchronize_scale_centering!(lpdf) = (_synchronize_scoring!(lpdf); nothing)
# The refusal check `completion_warmup_mcmc` runs before any chain starts.
_check_scale_centering_problem(lpdf) =
    (_scale_centering_problem(lpdf); _resynchronize_scale_centering!(lpdf))

# Pass 2's `init`. A random start is drawn in pass 2's own coordinates. A given
# position is in `lpdf`'s coordinates (pass 1's starting frame); pass 2 starts at
# the same model point, in the frame pass 1 selected.
_scale_centering_init(init, initial_ir, selected_ir) = deepcopy(init)
_scale_centering_init(init::AbstractVector, initial_ir, selected_ir) =
    _scale_centering_position(init, initial_ir, selected_ir)
_scale_centering_init(init::NamedTuple, initial_ir, selected_ir) =
    haskey(init, :position) ?
        merge(init, (; position=_scale_centering_position(init.position, initial_ir, selected_ir))) :
        deepcopy(init)
function _scale_centering_position(position, initial_ir, selected_ir)
    _, model = initial_ir(collect(Float64, position))
    _, source = _inverse_with_logabsdet_jacobian(selected_ir, model)
    source
end

"""
    resume_warmup_mcmc(lpdf, checkpoint_path; progress=nothing, description="MCMC",
                       callback=nothing, checkpoint_dir=nothing, run_key=nothing, blas_threads=1)

!!! warning "Deprecated"
    Resuming is no longer a separate function. Point the sampler itself at the
    directory instead:

    ```julia
    adaptive_warmup_mcmc(rng, lpdf; checkpoint_dir=dir, resume=true)
    ```

    That form takes its config from the CALL, so resuming with a larger `n_draws`
    keeps sampling rather than re-running a fixed-length batch. This function
    remains for existing callers and is implemented on the same machinery.

Resume [`adaptive_warmup_mcmc`](@ref) from an on-disk checkpoint written by the
`checkpoint_dir` kwarg. `lpdf` is re-supplied by the caller (the checkpoint does
not store the — possibly non-serializable — inner problem; only the
reparametrizer's scalar state is restored onto it). The run continues from the
saved boundary.

Config kwargs (`n_draws`, `stepsize_adaptation_limit`, …) are accepted here too
and default to the same values as `adaptive_warmup_mcmc` — they are NO LONGER
read from the checkpoint, so a resume that relied on the payload carrying the
original run's config must now pass it explicitly.
"""
resume_warmup_mcmc(lpdf, checkpoint_path;
    progress=nothing, description="MCMC", callback=nothing, checkpoint_dir=nothing,
    checkpoint_interval=nothing, stop_requested=nothing, run_key=nothing,
    n_draws=1000, stepsize_adaptation_limit=50, blas_threads=_DEFAULT_BLAS_THREADS, kwargs...
) = _with_blas_threads(blas_threads) do
    _refuse_unsafe_concurrent_gradients(:resume_warmup_mcmc, (lpdf,), 1)
    control = _adaptive_checkpoint_control(stop_requested, checkpoint_interval, checkpoint_dir)
    payload = deserialize(checkpoint_path)
    run_key = _check_run_key(payload, run_key, checkpoint_path)
    with_progress(progress, n_draws+stepsize_adaptation_limit; description) do progress
        state = restore_state(payload, lpdf, progress;
            n_draws, stepsize_adaptation_limit, monitor_ess=!isnothing(progress), kwargs...)
        state.run_key = run_key
        # Continue from AFTER the resumed boundary: the original run already fired
        # the callback / wrote the checkpoint there, so we do not re-fire it here.
        _run_adaptive_windows!(state, callback, checkpoint_dir, control)
    end
end

"""
    resume_warmup_mcmc(lpdfs::AbstractArray, dir; checkpoint_name="cp_latest.jls",
                       parallel=true, progress=nothing, description="MCMC",
                       callback=nothing, checkpoint_dir=nothing, run_key=nothing, blas_threads=1)

Multi-chain resume: resume chain `i` from `dir/chain_<i>/<checkpoint_name>` — the
per-chain layout written by the multi-chain `adaptive_warmup_mcmc(rngs, lpdfs;
checkpoint_dir=dir)`. Returns a `Vector` of per-chain result `NamedTuple`s.
"""
resume_warmup_mcmc(lpdfs::AbstractArray, dir; checkpoint_name="cp_latest.jls",
    parallel=true, progress=nothing, description="MCMC", callback=nothing, checkpoint_dir=nothing,
    checkpoint_interval=nothing, stop_requested=nothing, run_key=nothing,
    blas_threads=_DEFAULT_BLAS_THREADS,
) = _with_blas_threads(blas_threads) do
    _refuse_unsafe_concurrent_gradients(:resume_warmup_mcmc, lpdfs,
        parallel ? _concurrent_chains(length(lpdfs), length(lpdfs)) : 1)
    paths = [joinpath(_chain_dir(dir, i), checkpoint_name) for i in eachindex(lpdfs)]
    _refuse_other_run_keys(paths, run_key)
    with_progress(progress, length(lpdfs); description) do progress
        _map_chains(length(lpdfs), parallel, progress) do i
            resume_warmup_mcmc(lpdfs[i], paths[i];
                progress, description=description*".$i", callback, checkpoint_dir=_chain_dir(checkpoint_dir, i),
                checkpoint_interval, stop_requested, run_key,
                blas_threads)
        end
    end
end

# Both array entry points keep results in original chain order and advance the
# parent only after a chain returns. @threads joins its tasks before returning
# or throwing; the serial path propagates the first exception immediately.
function _map_chains(f, n, parallel, progress)
    results = Vector{Any}(undef, n)
    run_chain = function (i)
        results[i] = f(i)
        update_progress!(progress)
    end
    if parallel
        Threads.@threads for i in 1:n
            run_chain(i)
        end
    else
        foreach(run_chain, 1:n)
    end
    identity.(results)
end

# The `init` of each of `n` chains. A vector of numbers is one position, which every
# chain gets its own copy of (as in the cooperative sampler, `_chain_init`); any other
# vector holds one entry per chain.
ensurevector(x, n) = Fill(x, n)
ensurevector(x::AbstractVector{<:Real}, n) = [copy(x) for _ in 1:n]
ensurevector(x::AbstractVector, n) = length(x) == n ? x : throw(ArgumentError(
    "a per-chain `init` vector needs one entry per chain: got $(length(x)) for $n chains."))
# One stream per chain, seeded from the one generator of a call. Unlike `seed + i`,
# two calls with neighbouring seeds share no chain (decision `0m8p12j`, prong `rng`).
_chain_streams(rng, n_chains) = [Random.Xoshiro(rand(rng, UInt64)) for _ in 1:n_chains]

# Per-chain checkpoint subdirectory, so chains never collide on `cp_*.jls`.
_chain_dir(::Nothing, i) = nothing
_chain_dir(dir, i) = joinpath(dir, "chain_$i")

# Stack chains for pooled `MCMCDiagnosticTools` diagnostics, which need equal-length
# chains laid out as (draws, chains, params). `draws` are `dimension × n` matrices,
# draws as columns, and may be RAGGED: chains with fewer than `min_chain_draws` draws
# are left out, and the rest are truncated to their LAST `m` draws, `m` the shortest
# kept chain (equal-length chains are untouched). `nothing` when no chain qualifies
# or `m ≤ 3`. The result is a fresh `Array` that never aliases `draws`.
#
# The one pooling rule shared by the multi-chain adaptive sampler's final message
# and `cooperative_warmup_mcmc`'s `_best_pooled_ess`.
_stack_chain_tails(draws; min_chain_draws) = begin
    usable = [d for d in draws if size(d, 2) >= min_chain_draws]
    isempty(usable) && return nothing
    m = minimum(d -> size(d, 2), usable)
    m > 3 || return nothing
    dim = size(first(usable), 1)
    stacked = Array{Float64}(undef, m, length(usable), dim)
    for (j, d) in enumerate(usable)
        stacked[:, j, :] = @view(d[:, end-m+1:end])'
    end
    stacked
end

# The multi-chain parent node's final message. Chains stopped early — a `callback`
# returning `true` or a Treebars interrupt — retain DIFFERENT draw counts, zero when
# stopped at `:init`, so this must not assume equal-length chains: with no draws at
# all it says so, and ESS pools the chains past the single-chain ESS gate (more than
# 10 draws) over their common tail, naming that subset whenever it is not every draw
# of every chain. Equal-length chains past that gate read exactly as before.
_multichain_message(rv, monitor_ess) = begin
    n_samples = sum(r -> size(r.posterior_position, 2), rv)
    n_samples == 0 && return "no draws retained"
    divergent = "divergent: $(short_string(100*sum(r -> r.n_divergent_samples, rv)/n_samples))%"
    monitor_ess || return divergent
    stacked = _stack_chain_tails(getproperty.(rv, :posterior_position); min_chain_draws=11)
    isnothing(stacked) && return "min. ESS: $(short_string(0.0)), $divergent"
    m, k = size(stacked, 1), size(stacked, 2)
    subset = all(r -> size(r.posterior_position, 2) == m, rv) ? "" : " (last $m draws of $k/$(length(rv)) chains)"
    "min. ESS: $(short_string(minimum(MCMCDiagnosticTools.ess(stacked))))$subset, $divergent"
end

# Scalar-lpdf multi-chain entry point: each chain gets its OWN `deepcopy(lpdf)`,
# matching `cooperative_warmup_mcmc`.
#
# This used to be a `fill`, which stores the SAME object in every slot. A stateful
# lpdf was then shared by every chain — notably a `ReparametrizedProblem`, whose
# `IndexedReparametrization` is mutated IN PLACE (`optimize!`: `pairs .= ...`) at
# every window boundary while `logdensity`/`logdensity_and_gradient` read those same
# pairs on the gradient hot path. Under the default `parallel=true` that is a data
# race; even single-threaded, chain i>1 sampled under whatever centering chain i-1
# last wrote, and every chain's `reparam_sources` checkpoint recorded the same
# last-writer values. Both were silent.
#
# Callers that genuinely want the chains to share one object can still say so
# explicitly by passing `fill(lpdf, n)` to the `lpdfs::AbstractArray` method.
adaptive_warmup_mcmc(rngs::AbstractArray, lpdf; kwargs...) =
    adaptive_warmup_mcmc(rngs, map(_ -> deepcopy(lpdf), rngs); kwargs...)
adaptive_warmup_mcmc(rngs::AbstractArray, lpdfs::AbstractArray; parallel=true, progress=nothing,
monitor_ess=!isnothing(progress), description="MCMC", init=missing, checkpoint_dir=nothing,
resume=false, run_key=nothing, blas_threads=_DEFAULT_BLAS_THREADS, kwargs...) = _with_blas_threads(blas_threads) do
    # `n_chains` in particular, which each chain would take as its own number of chains.
    _check_kwargs(:adaptive_warmup_mcmc, kwargs)
    _refuse_unsafe_concurrent_gradients(:adaptive_warmup_mcmc, lpdfs,
        parallel ? _concurrent_chains(length(rngs), length(rngs)) : 1)
    resume && !isnothing(checkpoint_dir) && _refuse_other_run_keys(
        [joinpath(_chain_dir(checkpoint_dir, i), "cp_latest.jls") for i in eachindex(rngs)], run_key)
    with_progress(progress, length(rngs); description) do progress
        n_chains = length(rngs)
        init = ensurevector(init, n_chains)
        rv = _map_chains(n_chains, parallel, progress) do i
            adaptive_warmup_mcmc(rngs[i], lpdfs[i]; progress, monitor_ess, description=description*".$i",
                init=init[i], checkpoint_dir=_chain_dir(checkpoint_dir, i), resume, run_key, blas_threads, kwargs...)
        end
        isnothing(progress) || update_progress!(progress, _multichain_message(rv, monitor_ess))
        rv
    end
end
