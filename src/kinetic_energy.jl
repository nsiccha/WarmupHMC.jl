# ------------------------------------------------------- per-leapfrog metric work
#
# Every sampler stores its metric as DynamicHMC's
# `GaussianKineticEnergy(M⁻¹ = L L', W = L'⁻¹)` built from a scale `L`
# (`_scale_energy`).
# DynamicHMC applies `M⁻¹` three times per leapfrog step: to the half-step
# momentum in `leapfrog`, and twice to the new momentum, for the leaf's kinetic
# energy (`logdensity`) and for its turn statistic (`calculate_p♯`). With
# WarmupHMC's structured scales one `M⁻¹` is two operator products, each
# O(d · k) for the Pathfinder and reflection scales, so a step cost six of them:
# more than the gradient itself on a 1,000- to 2,000-dimensional logistic
# regression (snag `fixed-kernel-nut-d274a5f0`).
#
# `TrajectoryEnergy` wraps that kinetic energy in a `Hamiltonian` and carries
# the products along the trajectory, so a leapfrog step costs ONE `M⁻¹`
# product:
#   * it keeps, for the last leaf reached in each direction, its momentum `p`
#     with `p♯ = M⁻¹ p`, and its gradient `∇ℓ` with `g♯ = M⁻¹ ∇ℓ`;
#   * the step's `M⁻¹ pₘ` is `p♯ + ϵ/2 g♯` (linearity, no product), the new
#     point's `g♯′ = M⁻¹ ∇ℓ′` is the step's one product, and the new leaf's
#     `p♯′ = M⁻¹ pₘ + ϵ/2 g♯′`;
#   * the leaf's kinetic energy `dot(p′, p♯′) / 2` and its turn statistic read
#     that `p♯′`.
# A vector the wrapper does not hold (a transition's random start momentum, the
# gradient a transition starts from, the selected leaf's final kinetic energy) is
# multiplied directly and kept in a third slot, so a transition adds two or three
# products to its one per step. The keys are the vectors themselves (`===`):
# DynamicHMC never mutates a momentum or gradient after creating it, a pooled
# gradient vector (`GradientPool` below) is rewritten only once no slot holds it
# as a key, and the wrapper holds every key it compares, so no address is reused
# while it is held.
#
# `p♯′` and `M⁻¹ pₘ` equal the direct products in exact arithmetic and differ
# from them by rounding, so draws differ from a direct-product run by rounding
# too; the kernel is the same. A divergent leaf (non-finite log density) gets no
# product: its gradient is never read, as before.
#
# Build one per transition (`_hamiltonian` for each `sample_tree` call, or for
# each initial step-size search), never one per window: a carried product read
# from a slot and the same product computed directly differ by rounding, so a
# wrapper that outlived its transition would make a draw depend on the
# transitions before it, and a resumed run would no longer reproduce the
# uninterrupted one bit for bit. The stored kinetic energy stays free of
# scratch space, so states sharing it may still be stepped concurrently.

mutable struct TrajectoryEnergy{K<:DynamicHMC.GaussianKineticEnergy,V<:AbstractVector,P} <: DynamicHMC.EuclideanKineticEnergy
    κ::K
    # slot 1: the last leaf reached forward; 2: backward; 3: the last vector
    # multiplied directly
    p::Vector{Union{Nothing,V}}
    p♯::Vector{Union{Nothing,V}}
    g::Vector{Union{Nothing,V}}
    g♯::Vector{Union{Nothing,V}}
    # The transition's leapfrog points where the target answered a non-finite
    # log density other than -Inf, or a finite one with a non-finite gradient
    # (`_evaluate_leaf!`), and the first one's log density and up to five of its
    # non-finite gradient coordinates.
    nonfinite::Int
    first_nonfinite::Union{Nothing,Tuple{Float64,Vector{Int}}}
    # The chain's `GradientPool` the target writes this transition's gradients
    # into, or `nothing`: every leaf then asks the target for a new vector.
    pool::P
end
TrajectoryEnergy(κ::DynamicHMC.GaussianKineticEnergy, pool=nothing) = begin
    V = Vector{eltype(κ.M⁻¹)}
    slots() = Union{Nothing,V}[nothing, nothing, nothing]
    pool = pool isa GradientPool{V} ? pool : nothing
    TrajectoryEnergy{typeof(κ),V,typeof(pool)}(κ, slots(), slots(), slots(), slots(), 0, nothing, pool)
end

# ------------------------------------------------------- reused gradient vectors
#
# A target that can write its gradient into a vector it is given (snag
# `warmuphmc-evalua-1b399db6`: ReactiveKernelsPPL's `sampler_value_and_gradient!`,
# through `ext/WarmupHMCReactiveKernelsPPLExt.jl`) writes each leaf's gradient
# into a vector of the chain's pool, and the chain reuses a vector once no
# trajectory point needs it. LogDensityProblems' owning call returns a new
# vector per leaf instead, because its caller may keep every result.
#
# A gradient is needed while it is
#   * the gradient of the chain's current point (`current`), from the start of
#     the transition that leaves it until the next transition starts: the
#     trajectory's edge in both directions until a step is taken each way, and
#     a candidate draw until another wins;
#   * a key of `TrajectoryEnergy.g`: the last leaf reached in each direction,
#     where the next leapfrog in that direction starts, and the vector last
#     multiplied directly, whose product slot 3 still answers for that key;
#   * a candidate draw (`proposal`): every leaf starts as its own subtree's, and
#     stops being one when `combine_proposals` picks the other subtree's.
# A turn statistic holds momenta only. A divergent or turning subtree ends the
# transition, so its leaves are simply never reused in it. The draw a
# transition returns becomes the next `current`. The sampler copies what it
# keeps (`posterior_gradient`, the halo, the leaf weights); a callback that keeps
# `state.position_and_gradient` must copy the gradient too.
#
# The pool grows to the largest number needed at once: at most the deepest tree
# so far plus five vectors. Nothing is copied or cleared; the bookkeeping
# compares vector identities.
mutable struct GradientPool{V<:AbstractVector,C}
    # How the innermost target writes in place (`_in_place_gradient_call`).
    call::C
    buffers::Vector{V}
    proposal::Vector{Bool}
    current::Any
end
GradientPool{V}(call) where {V} = GradientPool{V,typeof(call)}(call, V[], Bool[], nothing)

# The in-place call the target `ℓ` (already unwrapped by `_in_place_target`)
# answers to, or `nothing` for LogDensityProblems' owning call. An extension
# supplies it; a test target may define its own method.
_in_place_gradient_call(ℓ) = begin
    ext = Base.get_extension(@__MODULE__, :WarmupHMCReactiveKernelsPPLExt)
    isnothing(ext) ? nothing : ext.in_place_gradient_call(ℓ)
end
# `_call_in_place!(call, gradient, ℓ, x)`: writes ℓ's gradient at `x` into
# `gradient` and returns the log density. One method per `call`.
function _call_in_place! end
# A new chain's pool, or `nothing` if `lpdf` cannot write in place.
_new_gradient_pool(lpdf) = begin
    call = _in_place_gradient_call(_in_place_target(lpdf))
    isnothing(call) ? nothing : GradientPool{Vector{Float64}}(call)
end
# The target under the wrappers that pass a gradient through unchanged
# (`_logdensity_and_gradient!` forwards through exactly these).
_in_place_target(ℓ) = ℓ

_begin_transition!(::Nothing, Q) = nothing
_begin_transition!(pool::GradientPool, Q) = begin
    fill!(pool.proposal, false)
    pool.current = Q.∇ℓq
    pool
end
_is_free(e::TrajectoryEnergy, pool::GradientPool, i) = begin
    b = pool.buffers[i]
    !pool.proposal[i] && b !== pool.current && _slot(e.g, b) == 0
end
function _acquire!(e::TrajectoryEnergy{K,V,<:GradientPool}, n) where {K,V}
    pool = e.pool
    for i in eachindex(pool.buffers)
        if _is_free(e, pool, i)
            pool.proposal[i] = true
            return pool.buffers[i]
        end
    end
    b = V(undef, n)
    push!(pool.buffers, b)
    push!(pool.proposal, true)
    b
end
_release_proposal!(pool::GradientPool, z) = begin
    for i in eachindex(pool.buffers)
        pool.buffers[i] === z.Q.∇ℓq && (pool.proposal[i] = false; return)
    end
end

# DynamicHMC's choice between two subtrees' candidate draws, which also frees
# the loser's gradient. The random draw is DynamicHMC's own.
function DynamicHMC.combine_proposals(rng,
        t::DynamicHMC.TrajectoryNUTS{<:DynamicHMC.Hamiltonian{<:TrajectoryEnergy{<:Any,<:Any,<:GradientPool}}},
        z₁, z₂, logprob2::Real, is_forward)
    winner, loser = DynamicHMC.rand_bool_logprob(rng, logprob2) ? (z₂, z₁) : (z₁, z₂)
    _release_proposal!(t.H.κ.pool, loser)
    winner
end

# The Hamiltonian a sampler builds for its transitions. Only the Gaussian
# kinetic energy WarmupHMC stores is wrapped.
_trajectory_energy(κ::DynamicHMC.GaussianKineticEnergy, pool=nothing) = TrajectoryEnergy(κ, pool)
_trajectory_energy(κ, pool=nothing) = κ
_hamiltonian(κ, lpdf) = DynamicHMC.Hamiltonian(_trajectory_energy(κ), lpdf)
# A chain's transition from `Q`: if the chain has a gradient pool (by default
# its recording target's, `_gradient_pool`), the transition's gradients go into it.
_hamiltonian(κ, lpdf, Q, pool=_gradient_pool(lpdf)) =
    DynamicHMC.Hamiltonian(_trajectory_energy(κ, _begin_transition!(pool, Q)), lpdf)
_gradient_pool(lpdf) = nothing

Base.size(e::TrajectoryEnergy, args...) = size(e.κ, args...)
Base.show(io::IO, e::TrajectoryEnergy) = show(io, e.κ)

_slot(keys, x) = begin
    for i in eachindex(keys)
        keys[i] === x && return i
    end
    0
end
# `M⁻¹ x` for a momentum (`keys = e.p`) or a gradient (`keys = e.g`): read from
# a slot, or multiplied directly and kept in slot 3.
_carried_product!(e::TrajectoryEnergy{K,V}, keys, values, x) where {K,V} = begin
    i = _slot(keys, x)
    i == 0 || return something(values[i])  # a stored vector key always has a product
    v = e.κ.M⁻¹ * x
    if x isa V && v isa V
        keys[3] = x
        values[3] = v
    end
    v
end

DynamicHMC.calculate_p♯(e::TrajectoryEnergy, p, q=nothing) = _carried_product!(e, e.p, e.p♯, p)
DynamicHMC.∇kinetic_energy(e::TrajectoryEnergy, p, q=nothing) = DynamicHMC.calculate_p♯(e, p)
DynamicHMC.kinetic_energy(e::TrajectoryEnergy, p, q=nothing) = dot(p, DynamicHMC.calculate_p♯(e, p)) / 2
DynamicHMC.rand_p(rng::Random.AbstractRNG, e::TrajectoryEnergy, q=nothing) = DynamicHMC.rand_p(rng, e.κ)

# DynamicHMC's leapfrog with the carried products. `(p, ∇ℓ)` of the point it
# starts from are normally the last leaf in this direction (or the
# transition's start, kept in slot 3), so `p♯` and `g♯` are read, not computed.
function DynamicHMC.leapfrog(H::DynamicHMC.Hamiltonian{<:TrajectoryEnergy{K,V}},
        z::DynamicHMC.PhasePoint, ϵ) where {K,V}
    (; ℓ, κ) = H
    (; p, Q) = z
    isfinite(Q.ℓq) ||
        throw(ArgumentError("Internal error: leapfrog called from non-finite log density"))
    p♯ = _carried_product!(κ, κ.p, κ.p♯, p)
    g♯ = _carried_product!(κ, κ.g, κ.g♯, Q.∇ℓq)
    pₘ = p .+ (ϵ / 2) .* Q.∇ℓq
    p♯ₘ = p♯ .+ (ϵ / 2) .* g♯                  # M⁻¹ pₘ
    q′ = Q.q .+ ϵ .* p♯ₘ
    Q′ = _evaluate_leaf!(κ, ℓ, q′)
    pₘ .+= (ϵ / 2) .* Q′.∇ℓq                    # p′
    if isfinite(Q′.ℓq)
        g♯′ = κ.κ.M⁻¹ * Q′.∇ℓq
        p♯ₘ .+= (ϵ / 2) .* g♯′                  # M⁻¹ p′
        if pₘ isa V && p♯ₘ isa V && Q′.∇ℓq isa V && g♯′ isa V
            k = ϵ > 0 ? 1 : 2
            κ.p[k] = pₘ
            κ.p♯[k] = p♯ₘ
            κ.g[k] = Q′.∇ℓq
            κ.g♯[k] = g♯′
        end
    end
    DynamicHMC.PhasePoint(Q′, pₘ)
end

# ------------------------------------------------------- non-finite target answers
#
# A leapfrog point where the target answers `+Inf` or `NaN`, or a finite log
# density with a non-finite gradient, becomes a divergent leaf exactly as
# DynamicHMC's `evaluate_ℓ` makes it: its log density is replaced by `-Inf` and
# its gradient is never read, so the draws do not change. Unlike `-Inf`, the
# answer for a point outside the support, it is never legitimate (warmuphmc-use
# §1a), and as a plain divergence it is invisible: in snag
# `hierarchical-spa-1a7808bd` Stan's linear-space `simplex` underflowed to 0,
# `dirichlet` answered `+Inf`, and the run showed only 5.9–11% divergences. So
# the leapfrog counts these answers, every sampler reports the count as
# `n_nonfinite_leaves` (the one-step entry points as `nonfinite`), and a run warns
# at its first one.
function _evaluate_leaf!(e::TrajectoryEnergy, ℓ, q)
    all(isfinite, q) || return DynamicHMC.evaluate_ℓ(ℓ, q)   # DynamicHMC's own error
    ℓq, ∇ℓq = _leaf_value_and_gradient(e, ℓ, q)
    ((isfinite(ℓq) && all(isfinite, ∇ℓq)) || ℓq == -Inf) &&
        return DynamicHMC.EvaluatedLogDensity(q, ℓq, ∇ℓq)
    e.nonfinite += 1
    isnothing(e.first_nonfinite) &&
        (e.first_nonfinite = (Float64(ℓq), first(findall(!isfinite, ∇ℓq), 5)))
    DynamicHMC.EvaluatedLogDensity(q, oftype(ℓq, -Inf), ∇ℓq)
end

_leaf_value_and_gradient(::TrajectoryEnergy{K,V,Nothing}, ℓ, q) where {K,V} =
    LogDensityProblems.logdensity_and_gradient(ℓ, q)
_leaf_value_and_gradient(e::TrajectoryEnergy{K,V,<:GradientPool}, ℓ, q) where {K,V} = begin
    g = _acquire!(e, length(q))
    (_logdensity_and_gradient!(e.pool.call, g, ℓ, q), g)
end

# --------------------------------------------- the kernel every sampler shares

# The kinetic energy of a metric's scale `L`, whose `L * L'` is the inverse mass
# matrix (≈ the posterior covariance): momenta are drawn with covariance
# `inv(L * L')`, and a diagonal `L` holds per-coordinate standard deviations.
_scale_energy(L) =
    DynamicHMC.GaussianKineticEnergy(MatrixFactorization(L, L'), MatrixInverse(L'))

# DynamicHMC's initial step-size search from the evaluated point `Q`, with one
# momentum drawn from `rng`.
_initial_stepsize(rng, κ, lpdf, Q) = DynamicHMC.find_initial_stepsize(
    DynamicHMC.InitialStepsizeSearch(),
    DynamicHMC.local_log_acceptance_ratio(
        _hamiltonian(κ, lpdf),
        DynamicHMC.PhasePoint(Q, DynamicHMC.rand_p(rng, κ)),
    ),
)

# A `stepsize_adaptation_limit` of 0 or 1 adapts nothing: the last transition of the
# limit only fixes the step size.
_adapts_stepsize(limit) = limit > 1

# The step size to sample with where nothing adapts it. DynamicHMC's search starts at
# `initial_ϵ` and doubles or halves until one leapfrog step crosses the acceptance
# threshold. Where it doubled, it returns the first step size that failed, which is a
# start for an adaptation but too large to keep: take the last one that passed.
_unadapted_stepsize(rng, κ, lpdf, Q) = begin
    ϵ = _initial_stepsize(rng, κ, lpdf, Q)
    ϵ > DynamicHMC.InitialStepsizeSearch().initial_ϵ ? ϵ / 2 : ϵ
end

# One NUTS transition from the evaluated point `Q` under the kernel `(κ, ϵ)`: the
# only `sample_tree` call in the package. Returns the next evaluated point,
# DynamicHMC's tree statistics, whether the trajectory diverged, and the
# Hamiltonian it was built for, which holds the non-finite answers
# (`_nonfinite_leaves`, `_take_nonfinite!`). What a sampler does with the
# trajectory's leaves and the acceptance rate stays with the sampler.
function _nuts_transition(rng, algorithm, κ, lpdf, Q, ϵ, pool=_gradient_pool(lpdf))
    # A fresh Hamiltonian per transition: its kinetic energy carries M⁻¹
    # products along this trajectory only (`TrajectoryEnergy`), and the chain's
    # gradient pool, if the target writes in place (`GradientPool`).
    hamiltonian = _hamiltonian(κ, lpdf, Q, pool)
    next, stats = DynamicHMC.sample_tree(rng, algorithm, hamiltonian, Q, ϵ)
    (; next, stats, divergent=DynamicHMC.is_divergent(stats.termination), hamiltonian)
end

# The non-finite answers of the transition `H` was built for (`_hamiltonian`).
_nonfinite_leaves(H::DynamicHMC.Hamiltonian) = H.κ isa TrajectoryEnergy ? H.κ.nonfinite : 0

# Adds a transition's non-finite answers to a run's `total` and warns at the
# run's first one; returns the new total.
function _take_nonfinite!(H::DynamicHMC.Hamiltonian, total::Integer)
    n = _nonfinite_leaves(H)
    n == 0 && return total
    if total == 0
        ℓq, coordinates = H.κ.first_nonfinite
        @warn "The target answered a non-finite log density (+Inf or NaN), or a finite " *
              "one with a non-finite gradient, at a leapfrog point (first: log density " *
              "$ℓq, non-finite gradient coordinates $coordinates). It is counted as a " *
              "divergence; `n_nonfinite_leaves` counts these answers. -Inf is the answer " *
              "for a point outside the target's support; any other non-finite answer " *
              "is a defect of the target, such as an underflow or overflow."
    end
    total + n
end
