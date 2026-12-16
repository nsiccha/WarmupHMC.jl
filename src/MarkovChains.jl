# Latent Markov chains (random walks, AR(1) and OU series) whose states are
# centred adaptively per time step (snag random-walk-bloc-fc175e21, decision
# 1idvzrg). A chain is carried by an `IndexedReparametrization` next to its
# pairs and takes part in every path the pairs do: the map and its inverse, the
# gradient (one Enzyme reverse sweep per chain in `WarmupHMCEnzymeExt`), the
# window-end transport, selection, controls, snapshots and checkpoints.
#
# A chain whose readings see it relative to one of its own states takes that
# state as its `reference` (snag markovchain-on-a-ed98880f, decision 11fctf6):
# the walk then starts there and goes outward, and every other state's location
# gains a fitted share of the reference value.

"""
    MarkovChain(states; log_scale, coefficient = 1.0, drift = 0.0, initial = 0.0,
                reference = nothing, level = nothing, offset = nothing,
                phi = 0.0, c = 1.0, psi = 0.0, midpoint = nothing, kappa = nothing)

A latent Markov chain, such as a random walk, an AR(1) series or a discretely
observed Ornstein–Uhlenbeck process, whose states warm-up centres adaptively,
with two controls per time step, three with a `reference`. Pass chains to an
[`IndexedReparametrization`](@ref) with `chains = [...]`.

`states` lists the chain's coordinates in time order, and the model is written in
the states `w_t` themselves. State `t`'s location `m_t` is `initial` for the
first state and `coefficient_t * w_{t-1} + drift_t` for every later one, with the
previous state read in the model's frame. The sampler works in

```
x_t = (w_t - phi_t * m_t) * exp((c_t - 1) * log_scale_t)
```

so `(phi_t, c_t) = (0, 1)` is the state itself (the model as written, centred)
and `(1, 0)` is the standardized innovation (non-centred) of a chain whose state
`t` given the previous one has mean `m_t` and standard deviation
`exp(log_scale_t)`. The log-Jacobian is `sum((1 - c_t) * log_scale_t)`.

At every restarting warm-up window, `phi_t` is refitted by least-squares
regression of `w_t` on `m_t` over the window's evidence, bounded to `[0, 1]`
(between the state and its innovation, where a Gaussian Markov posterior's
conditional slope lies), then `c_t` is chosen on the grid `range(0, 1, 11)` by
the default criterion of
[`candidate_scoring_losses`](@ref), the smallest position–gradient correlation,
with the gradients taken in the frame of the new `phi`. The aim is to centre
states that observations pin down and approach the innovation where the
observations give little information, such as in an unobserved stretch.

Neither step sees what a share `phi_t < 1` does where the sampled scale is
small: the coordinate keeps `(1 - phi_t) m_t exp((c_t - 1) log_scale_t)`,
which grows as the scale falls when `m_t` is far from zero, and moves every
state's coordinate with the scale (snag `markovchain-leve-166430a8`: shares of
0.87–0.98 on a weak shared factor around 0.75 gave 28 bulk ESS per chain where
the innovation gave 238). So each chain's per-state choice is then checked as
a whole, as blocks of pairs are (see [`adaptive_warmup_mcmc`](@ref)), by the
loss a diagonal metric fits on the retained states moved into each trial
frame, against the two exact endpoints, the innovation `(1, 0)` and the state
as written `(0, 1)` (with a reference also the state relative to it,
`(phi, psi, c) = (0, 1, 1)`), and against the shares refitted to minimize the
variance of each state's chosen coordinate. The comparison includes only
coordinates whose loss term changes across trials, including any affected
scale, location and reference coordinates. In the 194-coordinate example,
including unchanged terms reduced the apparent gain to 7% for a frame that
sampled 2–3 times as efficiently. The best alternative replaces the per-state
choice only if `1.1 * alternative_loss < per_state_loss`. The check can still
miss a poor fit at small scales if the retained states never reach them.
A [`CandidateScoringPlan`](@ref) or
[`WindowSelectionPlan`](@ref) keeps its own choice.

# Absolute readings with an offset

When readings see `b_t + w_t`, pass `offset = b`, a constant or accessor.
The model stays written in `w_t`, with `initial` and `drift` still describing
its prior. The sampler instead uses

```
x_t = (w_t + b_t - phi_t * (m_t + b_t)) * exp((c_t - 1) * log_scale_t)
```

Now `(phi_t, c_t) = (0, 1)` is the absolute reading `b_t + w_t`, and `(1, 0)`
is the original standardized innovation. Regression fits `w_t + b_t` on
`m_t + b_t`; the Jacobian and scale selection are unchanged. Returned draws
are still the model's states `w_t`. The offset may read only coordinates no
chain or pair transforms. It cannot be combined with `reference` or `level`,
which describe relative readings instead.

# Readings relative to one of the chain's states

When the model sees the chain only through its change since one of its own
states `w_r` (an anchor time), plus an offset, pass that state's number as
`reference = r` (in `1:length(states)`) and the offset as `level`: the readings
see state `t` as `level_t + (w_t - w_r)`. The regression on the previous state
alone cannot follow such a posterior, because every read state also depends on
`w_r`. With a reference:

- the walk starts at `r`, located at `initial`, and goes forward over
  `r+1, …, T` as above and backward over `r-1, …, 1`, where state `t` is
  located at its next state through that state's transition,
  `coefficient_{t+1} * w_{t+1} + drift_{t+1}`, with scale
  `log_scale_{t+1}`;
- every state but `r` gets a third control `psi_t`, the share of the reference
  value `R_t = w_r - level_t` in its location:

  ```
  x_t = (w_t - phi_t * m_t - psi_t * R_t) * exp((c_t - 1) * log_scale_t)
  ```

  with `m_t` and `log_scale_t` those of its place in the walk;
- at every restarting window `(phi_t, psi_t)` are refitted together by
  least-squares regression of `w_t` on `(m_t, R_t)`, bounded to the triangle
  `phi, psi >= 0`, `phi + psi <= 1` whose corners are the state, the state
  relative to the reference (`(0, 1)`, what the readings see) and the
  innovation; then `c_t` is chosen as above.

The backward stretch is exact for a random walk without drift and for a
stationary AR(1) or OU series; for a walk with a sampled trend its location
carries the drift with the sign as written, so it is approximate there. A
reference that the readings do not use costs nothing: `psi` then fits to zero.
The reference must be exactly the state the readings are relative to; the
consumer knows it from its likelihood.

# Controls that follow the sampled scale

Constant controls fit one scale. When the scale's posterior spans orders of
magnitude, the Gaussian conditional of a state given its location is the
innovation where the scale is small and the reading where it is large. A
state with a finite `midpoint_t` (`μ`) and location `kappa_t` (`κ`) uses, at
`q = exp(log_scale_t)`,

```
f = phi_t / (1 + (q / exp(μ))^2)
x_t = (w_t - f m_t - (1 - f) κ) * sqrt(1 + (q / exp(μ))^2) / exp((1 - c_t) log_scale_t)
```

which at `(phi_t, c_t) = (1, 0)` is `(w_t - f m_t - (1 - f) κ) / (q sqrt(f))`:
the standardized Gaussian conditional of a state whose observations put it at
`κ` with precision `exp(-2μ)`, at every scale. Its log-Jacobian term is
`(1 - c_t) log_scale_t - log1p((q / exp(μ))^2) / 2`. With an `offset`, `κ` is
relative to the reading's offset. A `midpoint_t` of `Inf` (with `kappa_t = 0`)
is the constant rule exactly.

[`adaptive_warmup_mcmc`](@ref)`(rng, lpdf; scale_centering = true)` selects
them on a copy of every chain without a reference whose `log_scale` is
callable: at a restarting window such a state, if its log-scale varies over the
evidence, scores eleven midpoints placed on its log-scales as a pair's
[`ScaleCentered`](@ref) midpoints are, each with the location `κ` minimizing
the variance of its coordinate, instead of the eleven constants, and takes
`(phi_t, c_t) = (1, 0)` with the winner. The whole-chain check then also
compares the constant choice. Default warm-up scores no scale-dependent
candidate for a chain built without `midpoint`. A chain built with `midpoint`
(one number, or a vector with one entry per state) is adapted among midpoints
by default warm-up too and keeps its controls with `nonlinear_adapt = false`;
build one with the recorded `midpoint` and `kappa` to reuse a selected frame.
A chain with a `reference` takes no midpoints.

An Enzyme without the repair `boxed_constant_argument_slot` (registered releases
lack it) can change these controls while it differentiates the chain on Julia
1.10, and returned a NaN derivative on Julia 1.13.
[`ReparametrizedProblem`](@ref) therefore refuses such a chain with it.
The `dogfood` branch of https://github.com/nsiccha/Enzyme.jl carries the repair
from `5296a321`.

# Arguments

`log_scale`, `coefficient`, `drift`, `initial`, `level` and `offset` are each a `Real`
constant or a callable applied to the whole source position vector, as a
[`Reparametrization`](@ref)'s location and log-scale are. A callable may return
one number for every state, or a vector with one entry per state: a `log_scale`
whose first entry is the stationary scale of an AR(1) series, a `coefficient`
and `log_scale` for an OU process on an irregular time grid, or a reading offset that
varies over time. The first entries of `coefficient` and `drift` are not read,
nor is `level` at the reference; `initial` is a number.

They may read only coordinates that no chain or pair transforms, such as a log
step size, an autoregression coefficient, a mean or a reading offset. To read
coordinates that pairs adapt, such as a random walk the readings are offset by,
put the pairs in an earlier stage of an [`OrderedReparametrization`](@ref): the
chain then reads them at their model values. Accessors are
evaluated once per chain on every path, and they run under AD on every gradient
evaluation, so keep them cheap and type-generic, as for a `Reparametrization`.
Accessors that compute the same thing share one evaluation, as a pair's location
and log-scale do: when several of them read one function `f`, such as a frame
holding every state's log-scale, coefficient and drift, read each with a
[`SharedAccessor`](@ref) over `f` (`SharedAccessor(f, i)` is `f(x)[i]`, so
`initial` can read `SharedAccessor(f, CartesianIndex(family, 1))`) and `f` runs
once per chain on every path, not once per accessor. One accessor object passed
for two of them is shared the same way.

`phi`, `c` and `psi` are the starting controls, one number for every state or a
vector with one entry per state; the default is the state, shifted by `offset`
when supplied. `psi` needs a
reference and is zero there. `midpoint` and `kappa` are the starting
scale-dependent controls (see above); `kappa` needs `midpoint` and defaults to
zero. `nonlinear_adapt = false` keeps them fixed.
Adaptation writes the controls in place: after an adaptive run, `chain.phi`,
`chain.c` and `chain.psi` hold them, and `chain.curves.midpoint` and
`chain.curves.kappa` for a chain built with `midpoint`. Checkpoints record the
controls and a copy of each chain's ordered `states` under `reparam_sources`,
and `midpoint` and `kappa` where a state has a finite midpoint.

# Examples

A random walk with a sampled log step size at coordinate 601, and an AR(1)
series around a mean, with a stationary first state:

```julia
walk = MarkovChain(1:600; log_scale = x -> x[601])
rho(x) = tanh(x[702])
ar1 = MarkovChain(602:700; coefficient = rho, drift = x -> (1 - rho(x)) * x[703],
    initial = x -> x[703],
    log_scale = x -> [x[701] - log1p(-rho(x)^2) / 2; fill(x[701], 98)])
ir = IndexedReparametrization(pairs; chains = [walk])
```

A walk whose readings are `base + (w_t - w_67)`, with the sampled offset `base`
at coordinate 602:

```julia
anchored = MarkovChain(1:600; log_scale = x -> x[601], reference = 67,
                       level = x -> x[602])
```

For absolute readings `base + w_t`, use `offset` instead:

```julia
absolute = MarkovChain(1:600; log_scale = x -> x[601], offset = x -> x[602])
```
"""
struct MarkovChain{L,R,D,I,V,B,K}
    states::Vector{Int}
    log_scale::L
    coefficient::R
    drift::D
    initial::I
    # The reference state's number in `1:length(states)`, or 0 without one; then
    # `level` is `nothing` and `psi` is zero.
    reference::Int
    level::V
    offset::B
    phi::Vector{Float64}
    c::Vector{Float64}
    psi::Vector{Float64}
    # Scale-dependent controls (`ChainCurves`), or `nothing` for a chain whose
    # controls are constants, as every chain built without `midpoint` is: its
    # map, gradient and selection then run exactly the constant-control code.
    curves::K
end

# The scale-dependent controls of a chain that can take them: state `t`'s
# midpoint `midpoint[t]` (`Inf` for a state with constant controls) and the
# location `kappa[t]` the observations put it at (see `MarkovChain`).
struct ChainCurves
    midpoint::Vector{Float64}
    kappa::Vector{Float64}
end
Base.copy(k::ChainCurves) = ChainCurves(copy(k.midpoint), copy(k.kappa))
Base.:(==)(a::ChainCurves, b::ChainCurves) = a.midpoint == b.midpoint && a.kappa == b.kappa

function MarkovChain(states; log_scale, coefficient=1.0, drift=0.0, initial=0.0,
                     reference=nothing, level=nothing, offset=nothing, phi=0.0, c=1.0, psi=0.0,
                     midpoint=nothing, kappa=nothing)
    s = collect(Int, states)
    isempty(s) && throw(ArgumentError("a MarkovChain needs at least one state"))
    allunique(s) || throw(ArgumentError(
        "a MarkovChain's states must be distinct coordinates; got a repeated one in $s"))
    isnothing(offset) || (isnothing(reference) && isnothing(level)) || throw(ArgumentError(
        "MarkovChain: `offset` describes absolute readings `offset_t + w_t`; " *
        "it cannot be combined with `reference` or `level` for relative readings"))
    isnothing(midpoint) && !isnothing(kappa) && throw(ArgumentError(
        "MarkovChain: `kappa` is the location of a scale-dependent state; pass `midpoint` with it"))
    isnothing(midpoint) || isnothing(reference) || throw(ArgumentError(
        "MarkovChain: scale-dependent controls (`midpoint`) are not available for a chain " *
        "with a `reference`; its states keep constant controls"))
    if isnothing(reference)
        isnothing(level) || throw(ArgumentError(
            "MarkovChain: `level` is the offset of readings relative to the `reference` " *
            "state; pass `reference` with it"))
        r = 0
    else
        reference isa Integer && !(reference isa Bool) && 1 <= reference <= length(s) ||
            throw(ArgumentError(
                "MarkovChain: `reference` is the number of one of the chain's states, in " *
                "1:$(length(s)); got $(repr(reference))"))
        r = Int(reference)
        isnothing(level) && (level = 0.0)
    end
    accessors = ((:log_scale, log_scale), (:coefficient, coefficient),
                 (:drift, drift), (:initial, initial))
    r == 0 || (accessors = (accessors..., (:level, level)))
    isnothing(offset) || (accessors = (accessors..., (:offset, offset)))
    for (name, a) in accessors
        _is_accessor(a) || throw(ArgumentError(
            "MarkovChain: `$name` is a $(typeof(a)), which is neither a Real constant " *
            "nor callable. Pass a Real or a callable applied to the whole source " *
            "position vector, such as `x -> x[9]`."))
    end
    psi = _chain_controls(psi, length(s), :psi)
    r == 0 && any(!iszero, psi) && throw(ArgumentError(
        "MarkovChain: `psi` is the share of the reference state in each location; " *
        "pass `reference` with it"))
    r == 0 || iszero(psi[r]) || throw(ArgumentError(
        "MarkovChain: `psi` must be zero at the reference state $r"))
    curves = isnothing(midpoint) ? nothing :
        ChainCurves(_chain_midpoints(midpoint, length(s)),
                    _chain_controls(something(kappa, 0.0), length(s), :kappa))
    MarkovChain(s, log_scale, coefficient, drift, initial, r, level, offset,
                _chain_controls(phi, length(s), :phi), _chain_controls(c, length(s), :c), psi,
                curves)
end

function _chain_controls(value, n, name)
    v = value isa Real ? fill(Float64(value), n) : collect(Float64, value)
    length(v) == n || throw(DimensionMismatch(
        "MarkovChain: `$name` has $(length(v)) entries for $n states"))
    all(isfinite, v) || throw(ArgumentError("MarkovChain: `$name` must be finite"))
    v
end
# A midpoint is finite, or `Inf` for a state with constant controls.
function _chain_midpoints(value, n)
    v = value isa Real ? fill(Float64(value), n) : collect(Float64, value)
    length(v) == n || throw(DimensionMismatch(
        "MarkovChain: `midpoint` has $(length(v)) entries for $n states"))
    all(m -> isfinite(m) || m == Inf, v) || throw(ArgumentError(
        "MarkovChain: `midpoint` must be finite, or `Inf` for a state with constant controls"))
    v
end

Base.copy(chain::MarkovChain) = MarkovChain(chain.states, chain.log_scale,
    chain.coefficient, chain.drift, chain.initial, chain.reference, chain.level, chain.offset,
    copy(chain.phi), copy(chain.c), copy(chain.psi), _copy_curves(chain.curves))
_copy_curves(::Nothing) = nothing
_copy_curves(k::ChainCurves) = copy(k)

_has_reference(chain::MarkovChain) = chain.reference != 0
_has_curves(chain::MarkovChain) = !isnothing(chain.curves)

"""
    _unsafe_scale_dependent_chains(backend) -> Union{Nothing,String}

`nothing` when the gradients WarmupHMC takes with `backend` leave a chain's
scale-dependent controls (`midpoint`, `kappa`) as they are; otherwise why not, in a
sentence. `WarmupHMCEnzymeExt` answers for an Enzyme backend.
"""
_unsafe_scale_dependent_chains(backend) = nothing

# Refuse, before any gradient, a map with scale-dependent chains that `backend`
# would change while differentiating it: the density would move under the sampler
# and the draws would come from no single map, with no error. The defect and its
# repair are Enzyme's (Enzyme snag `reverse-writes-i-948aad77`), so this names the
# repaired Enzyme rather than working around the defect, as
# `_refuse_unsafe_concurrent_gradients` does. Maps without such chains never ask.
function _refuse_unsafe_scale_dependent_chains(ir, backend)
    any(c -> any(_has_curves, c.chains), _native_components(_indexed_map(ir))) || return nothing
    reason = _unsafe_scale_dependent_chains(backend)
    isnothing(reason) && return nothing
    throw(ArgumentError(
        "a MarkovChain whose controls follow its scale (built with `midpoint`, or widened " *
        "by `scale_centering = true`) cannot be differentiated safely here. $reason Such a " *
        "gradient can add derivatives into the chain's own `midpoint` and `kappa`, so the " *
        "map changes while the chain samples and the draws are silently wrong. Use Enzyme " *
        "from the `dogfood` branch of https://github.com/nsiccha/Enzyme.jl (5296a321 or " *
        "later), which carries the repair."))
end
# The same chain, able to take scale-dependent controls (all constant for now):
# `scale_centering = true` selects on such a copy.
_with_curves(chain::MarkovChain) = MarkovChain(chain.states, chain.log_scale,
    chain.coefficient, chain.drift, chain.initial, chain.reference, chain.level, chain.offset,
    copy(chain.phi), copy(chain.c), copy(chain.psi),
    ChainCurves(fill(Inf, length(chain.states)), zeros(length(chain.states))))

# --- Validation, as part of `IndexedReparametrization`'s constructor -------------

_check_chains(pairs, ::Tuple{}) = nothing
function _check_chains(pairs, chains)
    chains isa Union{Tuple,AbstractVector} && all(c -> c isa MarkovChain, chains) ||
        throw(ArgumentError(
            "IndexedReparametrization: `chains` must be a vector or tuple of " *
            "MarkovChain; got a $(typeof(chains))"))
    chains isa AbstractVector && !isempty(chains) && !isconcretetype(eltype(chains)) &&
        throw(ArgumentError(
            "IndexedReparametrization chains must have a concrete element type " *
            "(got $(eltype(chains))): give the chains of one vector the same accessor " *
            "types, or pass chains of different types as a tuple"))
    owner = Dict{Int,Int}()
    for (n, chain) in enumerate(chains), idx in chain.states
        haskey(owner, idx) && throw(ArgumentError(
            "IndexedReparametrization: coordinate $idx is a state of chains " *
            "$(owner[idx]) and $n; a coordinate belongs to one chain"))
        owner[idx] = n
    end
    for (idx, _) in pairs
        idx isa Integer && haskey(owner, idx) && throw(ArgumentError(
            "IndexedReparametrization: coordinate $idx is a state of chain " *
            "$(owner[idx]) and also has a pair; a chain's states take no pairs"))
    end
    nothing
end

# --- The map ------------------------------------------------------------------
#
# Every path evaluates a chain's accessors once (`_chain_frames`) and walks its
# states in the walk order with `_chain_step` (source to model) or
# `_chain_unstep` (model to source), so the map, its inverse, the Enzyme
# objectives and the selection share one formula.
#
# The walk starts at the root `r` (the reference, or the first state without
# one), located at `initial`; then come `r+1, …, T`, each located at the state
# before it through its own transition, and `r-1, …, 1`, each located at the
# state after it through that state's transition. Without a reference the root
# is state 1 and the walk is the time order, the chain as it was before
# references, operation for operation.

# Optional reading accessors take part in the same shared evaluation as the
# prior accessors. Their absent frames stay `nothing` on every path.
@inline _optional_accessor(::Nothing) = ()
@inline _optional_accessor(a) = (a,)
@inline _chain_accessors(chain::MarkovChain) =
    (chain.log_scale, chain.coefficient, chain.drift, chain.initial,
     _optional_accessor(chain.level)..., _optional_accessor(chain.offset)...)
@inline function _chain_values(chain, args, frames)
    values = map(_read_frame, args, frames)
    (values[1], values[2], values[3], values[4],
     isnothing(chain.level) ? nothing : values[5],
     isnothing(chain.offset) ? nothing : values[5])
end
# The accessors' values at `x`. Accessors that compute the same thing (the same
# object, or `SharedAccessor`s over one `f` at one stage) share one evaluation,
# as a pair's location and log-scale do (`_collect_frames`): a chain whose
# accessors all read one frame function, such as RKPPL's compiled chain kernel,
# runs it once per chain, not once per accessor (snag
# `markovchain-acce-da401817`).
@inline function _chain_frames(chain::MarkovChain, x)
    args = _chain_accessors(chain)
    _chain_values(chain, args, _collect_frames(args, x, (), ()))
end
# The same from a sharing pattern decided beforehand (`_share_pattern`), for the
# Enzyme extension, which keeps the comparisons out of its objectives as it does
# for the pairs' runs.
@inline function _chain_frames(chain::MarkovChain, x, pattern::Val)
    args = _chain_accessors(chain)
    _chain_values(chain, args, _frames_by(args, x, pattern))
end
_chain_share_pattern(chain::MarkovChain) = Val(_share_pattern(_chain_accessors(chain)))
@inline _per_state(value::Real, t) = value
@inline _per_state(value::AbstractVector, t) = value[t]
@inline _per_state(::Nothing, t) = nothing

@inline _chain_root(chain::MarkovChain) = max(chain.reference, 1)
# The `j`-th state after the root in the walk order, `j` in `1:T-1`.
@inline _walk_state(r, T, j) = j <= T - r ? r + j : T - j
# The state a non-root state is located at, and the one it locates.
@inline _walk_neighbour(r, t) = t > r ? t - 1 : t + 1
@inline _walk_child(r, T, t) = t > r ? (t < T ? t + 1 : 0) : (t > 1 ? t - 1 : 0)
# The transition (the index into `coefficient`, `drift` and `log_scale`) that
# state `t` takes in the walk: its own forward and at the root, its next
# state's backward.
@inline _walk_transition(r, t) = t < r ? t + 1 : t
@inline _transition_location(frames, k, neighbour) =
    _per_state(frames[2], k) * neighbour + _per_state(frames[3], k)
# The reference value `R_t = w_r - level_t` in state `t`'s location, or nothing.
@inline _reference_term(::Nothing, wr, t) = nothing
@inline _reference_term(level, wr, t) = wr - _per_state(level, t)
@inline _shift(phi, location, psi, ::Nothing) = phi * location
@inline _shift(phi, location, psi, reference) = phi * location + psi * reference
# x = (w + b - phi * (m + b)) / scale, keeping m in the model's frame.
@inline _shift(phi, location, psi, reference, ::Nothing) = _shift(phi, location, psi, reference)
@inline _shift(phi, location, psi, reference, offset) =
    _shift(phi, location, psi, reference) - (1 - phi) * offset
# A scale-dependent state's location `kappa` enters as a constant subtracted
# from the reading offset: x = (w + b - kappa - share * (m + b - kappa)) / scale.
@inline _located_shift(share, location, psi, reference, offset, ::Nothing) =
    _shift(share, location, psi, reference, offset)
@inline _located_shift(share, location, psi, reference, offset, kappa::Real) =
    _shift(share, location, psi, reference, _less(offset, kappa))
@inline _less(::Nothing, kappa) = -kappa
@inline _less(offset, kappa) = offset - kappa

# State `t`'s rule at the log-scale `log_scale` of its transition: the share of
# its location it subtracts, its log step (the log-Jacobian term) and its fitted
# location. Constant controls `(phi, c)` give `(phi, (1 - c) * log_scale)`, and
# nothing else is computed for a chain built without `midpoint`. A
# scale-dependent state `(midpoint, kappa)` multiplies the share by
# `logistic(2 * (midpoint - log_scale))` and lowers the log step by
# `log1pexp(2 * (log_scale - midpoint)) / 2`; at `(phi, c) = (1, 0)`, as
# selection sets them, that is the Gaussian conditional
# `(w - f m - (1 - f) kappa) / (q sqrt(f))` with `f = 1 / (1 + (q / exp(midpoint))^2)`
# and `q = exp(log_scale)`. A midpoint of `Inf` is the constant rule exactly
# (with `kappa = 0`).
@inline _state_rule(phi, c, ::Nothing, log_scale) = phi, (1 - c) * log_scale, nothing
@inline function _state_rule(phi, c, (midpoint, kappa)::Tuple, log_scale)
    phi * logistic(2 * (midpoint - log_scale)),
        (1 - c) * log_scale - log1pexp(2 * (log_scale - midpoint)) / 2, kappa
end
@inline _curve_at(::Nothing, t) = nothing
@inline _curve_at(curves::ChainCurves, t) = (curves.midpoint[t], curves.kappa[t])

# The model value of a state and its log-Jacobian term.
@inline function _chain_step(phi, psi, c, curve, location, log_scale, reference, xt, offset)
    share, log_step, kappa = _state_rule(phi, c, curve, log_scale)
    log_step, _located_shift(share, location, psi, reference, offset, kappa) + xt * exp(log_step)
end
# The source value of a state and its inverse log-Jacobian term.
@inline function _chain_unstep(phi, psi, c, curve, location, log_scale, reference, yt, offset)
    share, log_step, kappa = _state_rule(phi, c, curve, log_scale)
    -log_step, (yt - _located_shift(share, location, psi, reference, offset, kappa)) * exp(-log_step)
end

# Where the walks write their values (`nothing`: nowhere) and what they add to
# their total besides the log-Jacobian (`nothing`: nothing; `false` is a strong
# zero, so `log_step + false` is `log_step`, bit for bit).
@inline _record!(::Nothing, idx, value) = nothing
@inline _record!(out, idx, value) = (out[idx] = value; nothing)
@inline _seeded(::Nothing, idx, value) = false
@inline _seeded(seed, idx, value) = seed[idx] * value

# Source to model: the log-Jacobian plus `seed` times the model values, writing
# the model values into `y` (either may be `nothing`). The map, and the Enzyme
# extension's objective, which differentiates this.
function _chain_walk!(y, seed, chain, phi, psi, c, curves, x, frames)
    states = chain.states
    T = length(states)
    r = _chain_root(chain)
    log_step, wr = _chain_step(phi[r], psi[r], c[r], _curve_at(curves, r), frames[4],
                               _per_state(frames[1], r), nothing, x[states[r]],
                               _per_state(frames[6], r))
    _record!(y, states[r], wr)
    total = zero(eltype(x)) + (log_step + _seeded(seed, states[r], wr))
    previous = wr
    for j in 1:T-1
        t = _walk_state(r, T, j)
        k = _walk_transition(r, t)
        neighbour = t == r - 1 ? wr : previous
        log_step, yt = _chain_step(phi[t], psi[t], c[t], _curve_at(curves, t),
                                   _transition_location(frames, k, neighbour),
                                   _per_state(frames[1], k), _reference_term(frames[5], wr, t),
                                   x[states[t]], _per_state(frames[6], t))
        _record!(y, states[t], yt)
        total += log_step + _seeded(seed, states[t], yt)
        previous = yt
    end
    total
end

# Model to source: every location and the reference value are read off the model
# point `target`, so the states need no order. The inverse, and the Enzyme
# extension's inverse objective.
function _chain_unwalk!(source, seed, chain, phi, psi, c, curves, target, frames)
    states = chain.states
    T = length(states)
    r = _chain_root(chain)
    wr = target[states[r]]
    log_step, sr = _chain_unstep(phi[r], psi[r], c[r], _curve_at(curves, r), frames[4],
                                 _per_state(frames[1], r), nothing, wr, _per_state(frames[6], r))
    _record!(source, states[r], sr)
    total = zero(eltype(target)) + (log_step + _seeded(seed, states[r], sr))
    for j in 1:T-1
        t = _walk_state(r, T, j)
        k = _walk_transition(r, t)
        location = _transition_location(frames, k, target[states[_walk_neighbour(r, t)]])
        log_step, st = _chain_unstep(phi[t], psi[t], c[t], _curve_at(curves, t), location,
                                     _per_state(frames[1], k),
                                     _reference_term(frames[5], wr, t), target[states[t]],
                                     _per_state(frames[6], t))
        _record!(source, states[t], st)
        total += log_step + _seeded(seed, states[t], st)
    end
    total
end

_is_identity(chain::MarkovChain) =
    isnothing(chain.offset) && all(iszero, chain.phi) && all(isone, chain.c) &&
    all(iszero, chain.psi) && _constant_curves(chain.curves)
_constant_curves(::Nothing) = true
_constant_curves(k::ChainCurves) = all(==(Inf), k.midpoint) && all(iszero, k.kappa)

# Chains of different types come as a tuple. Every path that walks them goes
# through a tuple element by element (recursion, or `map`, unrolled at compile
# time), so each chain's code is type-stable, as AD needs; a vector of chains has
# one concrete type and is looped over.
_each_chain(f, chains::Tuple) = (map(f, chains); nothing)
_each_chain(f, chains) = foreach(f, chains)
_fold_chains(f, value, ::Tuple{}) = value
_fold_chains(f, value, chains::Tuple) = _fold_chains(f, f(value, first(chains)), Base.tail(chains))
function _fold_chains(f, value, chains)
    for chain in chains
        value = f(value, chain)
    end
    value
end

# Write the chains' states of `y` from `x` (source to model) and add their
# log-Jacobian to `ljac`.
_chains_forward!(ljac, y, chains, x) =
    _fold_chains((ljac, chain) -> _chain_forward_or_copy!(ljac, y, chain, x), ljac, chains)
function _chain_forward_or_copy!(ljac, y, chain, x)
    if _is_identity(chain)
        for idx in chain.states
            y[idx] = x[idx]
        end
        ljac
    else
        ljac + _chain_walk!(y, nothing, chain, chain.phi, chain.psi, chain.c, chain.curves, x,
                            _chain_frames(chain, x))
    end
end

# Recover the chains' states of `source` from `target` (model to source). Their
# accessors read coordinates nothing transforms, the same in either frame; they
# are read off `target`.
_chains_inverse!(ljac, source, chains, target) =
    _fold_chains((ljac, chain) -> _chain_inverse_or_copy!(ljac, source, chain, target), ljac, chains)
function _chain_inverse_or_copy!(ljac, source, chain, target)
    if _is_identity(chain)
        for idx in chain.states
            source[idx] = target[idx]
        end
        ljac
    else
        ljac + _chain_unwalk!(source, nothing, chain, chain.phi, chain.psi, chain.c, chain.curves,
                              target, _chain_frames(chain, target))
    end
end

# --- Controls --------------------------------------------------------------------
#
# Record state indices alongside phi and c, and reference and psi for a chain with a
# reference, whose `phi` is relative to the walk that starts there. Absolute
# readings carry `offset=true`; older controls without it remain unshifted.

function _chain_controls(chain::MarkovChain)
    controls = (; states=copy(chain.states), phi=copy(chain.phi), c=copy(chain.c))
    _has_reference(chain) && return (; controls..., reference=chain.reference, psi=copy(chain.psi))
    isnothing(chain.offset) || (controls = (; controls..., offset=true))
    _curve_controls(controls, chain.curves)
end
# Scale-dependent controls are recorded only where a state has one, so a chain
# that selected constants everywhere records what a chain without them does.
_curve_controls(controls, ::Nothing) = controls
_curve_controls(controls, k::ChainCurves) = _constant_curves(k) ? controls :
    (; controls..., midpoint=copy(k.midpoint), kappa=copy(k.kappa))
function _restore_chain_controls!(chain::MarkovChain, controls, n)
    controls isa NamedTuple || throw(ArgumentError("expected recorded controls for chain $n"))
    # Older standalone indexed maps recorded only the length through phi and c.
    isequal(get(controls, :states, chain.states), chain.states) || throw(ArgumentError(
        "chain $n uses different state coordinates or a different order than the checkpoint"))
    recorded = haskey(controls, :reference) ? controls.reference : 0
    recorded == chain.reference || throw(ArgumentError(
        "chain $n has " * (_has_reference(chain) ? "reference state $(chain.reference)" : "no reference") *
        " but the controls were recorded " *
        (recorded == 0 ? "without one" : "with reference state $recorded") *
        "; build the chains exactly as the run was given them"))
    get(controls, :offset, false) == !isnothing(chain.offset) || throw(ArgumentError(
        "chain $n and its recorded controls disagree on the absolute-reading `offset`; " *
        "build the chains exactly as the run was given them"))
    curved = haskey(controls, :midpoint)
    curved && !_has_curves(chain) && throw(ArgumentError(
        "chain $n's recorded controls are scale-dependent (`midpoint`, `kappa`), but the " *
        "chain was built without `midpoint`; build it with `midpoint = controls.midpoint` " *
        "and `kappa = controls.kappa` to restore them"))
    for key in (_has_reference(chain) ? (:phi, :c, :psi) : curved ? (:phi, :c, :midpoint, :kappa) : (:phi, :c))
        values = get(controls, key, nothing)
        values isa AbstractVector && length(values) == length(chain.states) ||
            throw(ArgumentError("chain $n needs one $key control per state ($(length(chain.states)))"))
    end
    if curved
        all(m -> isfinite(m) || m == Inf, controls.midpoint) && all(isfinite, controls.kappa) ||
            throw(ArgumentError("chain $n's recorded `midpoint` and `kappa` are not valid controls"))
    end
    chain.phi .= controls.phi
    chain.c .= controls.c
    _has_reference(chain) && (chain.psi .= controls.psi)
    if _has_curves(chain)
        chain.curves.midpoint .= curved ? controls.midpoint : Inf
        chain.curves.kappa .= curved ? controls.kappa : 0.0
    end
    chain
end
_snapshot_chains(chains::Tuple) = map(copy, chains)
_snapshot_chains(chains::AbstractVector) = map(copy, chains)
_restore_chains!(chains, old) = foreach(_restore_chain!, chains, old)
function _restore_chain!(chain, old)
    chain.phi .= old.phi
    chain.c .= old.c
    chain.psi .= old.psi
    _restore_curves!(chain.curves, old.curves)
    chain
end
_restore_curves!(::Nothing, ::Nothing) = nothing
_restore_curves!(k::ChainCurves, old::ChainCurves) =
    (k.midpoint .= old.midpoint; k.kappa .= old.kappa; nothing)

# `scale_centering = true` selects on a copy of the map whose chains can take
# scale-dependent controls: each chain without a reference whose log-scale is a
# callable. Chains of mixed types come back as a tuple.
function _scale_centering_chains(chains)
    chains isa AbstractVector && isempty(chains) && return copy(chains)
    widened = map(_scale_centering_chain, Tuple(chains))
    chains isa Tuple || !allequal(map(typeof, widened)) ? widened : collect(widened)
end
_scale_centering_chain(chain::MarkovChain) =
    _has_curves(chain) || _has_reference(chain) || chain.log_scale isa Real ?
        copy(chain) : _with_curves(chain)

# --- Selection ---------------------------------------------------------------------
#
# The evidence is a set of weighted source-frame columns with their gradients. For
# a column, the chain's model values `w_t`, locations `m_t` and reference values
# `R_t` follow from the current controls `(phi0, psi0, c0)`. The gradient of state
# `t`'s source coordinate is `a_t * exp((1 - c0_t) * log_scale_t)`, where `a_t` is
# the derivative in `w_t` through every state the walk reaches from `t`,
#
#     a_t = v_t + phi0_s * coefficient_s * a_s           (s the state `t` locates)
#               + [t == r] * sum(psi0_u * a_u, u != r)   (the reference's share)
#
# and `v_t` is the model's own derivative in `w_t`. Undoing that recursion gives
# `v`; redoing it with the new `(phi, psi)` gives the gradient in the new frame,
# which is what the candidates for `c` are scored on. Each column costs one pass
# over the chain per direction, so a selection is linear in the chain's length.

const CHAIN_CENTERINGS = range(0, 1, 11)

_column_weight(::Nothing, k) = 1.0
_column_weight(weights, k) = Float64(weights[k])

# A chain's controls as one bundle, `(; phi, psi, c, curves)`: the chain's own
# vectors (`_controls`) or copies of them (`_copied_controls`), which a selection
# keeps as the frame its evidence was drawn in.
_controls(chain::MarkovChain) = (; phi=chain.phi, psi=chain.psi, c=chain.c, curves=chain.curves)
_copied_controls(chain::MarkovChain) =
    (; phi=copy(chain.phi), psi=copy(chain.psi), c=copy(chain.c), curves=_copy_curves(chain.curves))

# State `t`'s rule under the controls `ctrl` at the log-scale of its transition
# in the column whose accessor values are `frames`.
@inline _rule_at(ctrl, frames, r, t) = _state_rule(ctrl.phi[t], ctrl.c[t], _curve_at(ctrl.curves, t),
                                                    _per_state(frames[1], _walk_transition(r, t)))

# A state's derivative in `w_t` under the controls `old` the column was drawn in.
@inline _column_adjoint(g, chain, old, frames, r, t) =
    g[chain.states[t]] * exp(-_rule_at(old, frames, r, t)[2])
# What the derivative in the state `t` locates contributes to `t`'s: its share of
# that state's location, through the transition's coefficient.
@inline _located_term(g, chain, old, new, a, frames, r, child) =
    (first(_rule_at(old, frames, r, child)) * _column_adjoint(g, chain, old, frames, r, child) -
     first(_rule_at(new, frames, r, child)) * a[child]) *
    _per_state(frames[2], _walk_transition(r, child))

# Model values `w`, locations `m` and reference values `R` (zero without a
# reference) of one column under the controls `old`, and the derivative `a` in
# `w` through every state the walk reaches under the shares of `new` (its `c`
# is not read). With an offset, the returned `w` and `m` are shifted into the
# reading's frame after the walk.
function _chain_column!(w, m, R, a, chain, old, new, x, g, frames)
    states = chain.states
    T = length(states)
    r = _chain_root(chain)
    m[r] = frames[4]
    R[r] = 0.0
    _, w[r] = _chain_step(old.phi[r], old.psi[r], old.c[r], _curve_at(old.curves, r), m[r],
                          _per_state(frames[1], r), nothing, x[states[r]], _per_state(frames[6], r))
    for j in 1:T-1
        t = _walk_state(r, T, j)
        k = _walk_transition(r, t)
        m[t] = _transition_location(frames, k, w[_walk_neighbour(r, t)])
        reference = _reference_term(frames[5], w[r], t)
        R[t] = something(reference, 0.0)
        _, w[t] = _chain_step(old.phi[t], old.psi[t], old.c[t], _curve_at(old.curves, t), m[t],
                              _per_state(frames[1], k), reference, x[states[t]],
                              _per_state(frames[6], t))
    end
    # The reverse of the walk: each state after the one it locates.
    shares = 0.0
    for j in T-1:-1:1
        t = _walk_state(r, T, j)
        a_old = _column_adjoint(g, chain, old, frames, r, t)
        child = _walk_child(r, T, t)
        a[t] = child == 0 ? a_old : a_old - _located_term(g, chain, old, new, a, frames, r, child)
        _has_reference(chain) && (shares += old.psi[t] * a_old - new.psi[t] * a[t])
    end
    a_root = _column_adjoint(g, chain, old, frames, r, r)
    for child in (r + 1, r - 1)
        1 <= child <= T || continue
        a_root -= _located_term(g, chain, old, new, a, frames, r, child)
    end
    a[r] = _has_reference(chain) ? a_root - shares : a_root
    _offset_column!(w, m, frames[6])
    nothing
end

# Fit and score in the reading's frame: L = w + b, M = m + b. Reconstruct
# all model states first so later transitions still read w, not L. The state
# adjoints are unchanged because the offset reads only untouched coordinates.
_offset_column!(w, m, ::Nothing) = nothing
function _offset_column!(w, m, offset)
    for t in eachindex(w, m)
        b = _per_state(offset, t)
        w[t] += b
        m[t] += b
    end
    nothing
end

# Weighted moments of `(w_t, m_t, R_t)` over a window's columns, for the
# least-squares fit of `(phi_t, psi_t)`: centred co-moments, updated as
# `WeightedReparametrizationLoss` updates its own (Welford, weighted).
mutable struct _ChainRegression
    weight::Float64
    mean_w::Float64
    mean_m::Float64
    mean_R::Float64
    mm::Float64
    RR::Float64
    mR::Float64
    wm::Float64
    wR::Float64
end
_ChainRegression() = _ChainRegression(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
function _observe_regression!(s::_ChainRegression, w, m, R, weight)
    new_weight = s.weight + weight
    fraction = weight / new_weight
    dw, dm, dR = w - s.mean_w, m - s.mean_m, R - s.mean_R
    s.mean_w += fraction * dw
    s.mean_m += fraction * dm
    s.mean_R += fraction * dR
    s.mm += weight * dm * (m - s.mean_m)
    s.RR += weight * dR * (R - s.mean_R)
    s.mR += weight * dm * (R - s.mean_R)
    s.wm += weight * dw * (m - s.mean_m)
    s.wR += weight * dw * (R - s.mean_R)
    s.weight = new_weight
    s
end

# The slope of `w_t` on `m_t`, bounded to [0, 1], between the state (0) and its
# innovation (1). A Gaussian Markov posterior's conditional slope lies there: it
# is the prior transition's share q⁻² / (q⁻² + λ_t) of the state's precision.
# Unbounded, a location that barely varies over the window gives a slope of noise
# over a vanishing variance: an Ornstein-Uhlenbeck coefficient exp(-1 / range) at
# a tiny range made m_t ≈ 1e-65 and phi 1e47–1e67, and at an ordinary range
# phi * m_t then moved every state so far that the chain never returned (snag
# non-centred-ou-s-83c75167). `phi` keeps its value where `m_t` does not vary.
function _fit_slope(s::_ChainRegression, phi0)
    slope = s.wm / s.mm
    s.mm > 0 && isfinite(slope) ? clamp(slope, 0.0, 1.0) : phi0
end

# `(phi, psi)` minimizing the residual variance of `w - phi * m - psi * R` on the
# triangle `phi, psi >= 0`, `phi + psi <= 1`. Its corners are the state `(0, 0)`,
# the state relative to the reference `(0, 1)` and the innovation `(1, 0)`. The
# variance is a convex quadratic, so its minimum is the unconstrained one when
# that lies inside, and otherwise the best of the three edges' minima. A control
# whose regressor does not vary is not identified and keeps its value (clamped
# into the triangle), the other one being fitted beside it.
function _fit_triangle(s::_ChainRegression, phi0, psi0)
    # The variance less Var(w), at (p, q).
    objective(p, q) = p * (p * s.mm - 2 * s.wm) + q * (q * s.RR - 2 * s.wR) + 2 * p * q * s.mR
    edge(numerator, denominator, upper) =
        denominator > 0 && isfinite(numerator / denominator) ?
            clamp(numerator / denominator, 0.0, upper) : nothing
    if !(s.mm > 0) && !(s.RR > 0)
        return phi0, psi0
    elseif !(s.mm > 0)
        p = clamp(phi0, 0.0, 1.0)
        return p, something(edge(s.wR, s.RR, 1 - p), clamp(psi0, 0.0, 1 - p))
    elseif !(s.RR > 0)
        q = clamp(psi0, 0.0, 1.0)
        return something(edge(s.wm, s.mm, 1 - q), clamp(phi0, 0.0, 1 - q)), q
    end
    determinant = s.mm * s.RR - s.mR^2
    if determinant > 1e-12 * s.mm * s.RR
        p = (s.RR * s.wm - s.mR * s.wR) / determinant
        q = (s.mm * s.wR - s.mR * s.wm) / determinant
        isfinite(p) && isfinite(q) && p >= 0 && q >= 0 && p + q <= 1 && return p, q
    end
    # The edges psi = 0, phi = 0 and phi + psi = 1 (where w - R = phi * (m - R)).
    candidates = Tuple{Float64,Float64}[]
    p = edge(s.wm, s.mm, 1.0)
    isnothing(p) || push!(candidates, (p, 0.0))
    q = edge(s.wR, s.RR, 1.0)
    isnothing(q) || push!(candidates, (0.0, q))
    p = edge(s.wm - s.wR - s.mR + s.RR, s.mm - 2 * s.mR + s.RR, 1.0)
    isnothing(p) || push!(candidates, (p, 1 - p))
    isempty(candidates) && return phi0, psi0
    candidates[argmin([objective(pq...) for pq in candidates])]
end
# `(phi, psi)` from the moments of state `t`: on the triangle with a reference,
# otherwise the bounded slope.
_fit_location_shares(s::_ChainRegression, chain, t, phi0, psi0) =
    _has_reference(chain) && t != _chain_root(chain) ? _fit_triangle(s, phi0, psi0) :
        (_fit_slope(s, phi0), psi0)

# The scale-dependent candidates of a chain that can take them (`ChainCurves`).
# State `t`'s midpoints are placed on the log-scales `ℓ` of its transition over
# the evidence, as a pair's `ScaleCentered` midpoints are (`_scale_grid`: eleven,
# evenly over the mean plus or minus two standard deviations and two more units;
# none where `ℓ` does not vary). For each midpoint `μ`, with
# `f = logistic(2 (μ - ℓ))` and the scale `s = exp(ℓ) sqrt(f)` of the candidate,
# the location `kappa` is the one minimizing the variance of the candidate's
# coordinate `((w - f m) - (1 - f) kappa) / s` over the evidence: the slope of
# `(w - f m) / s` on `(1 - f) / s`. For a Gaussian posterior whose observations
# put the state at `kappa` with precision `exp(-2 μ)`, that coordinate is the
# standardized conditional at every scale; without the location it would keep a
# mean `(1 - f) kappa / s` that moves with the scale. Returns the grids and the
# fitted locations, `kappa[j, t]` for midpoint `j` of state `t`.
function _chain_curve_locations(chain, old, columns, positions, gradients, weights, grids)
    T = length(chain.states)
    r = _chain_root(chain)
    w, m, R, a = zeros(T), zeros(T), zeros(T), zeros(T)
    n = maximum(length, grids)
    regression = [_ChainRegression() for _ in 1:n, _ in 1:T]
    for k in columns
        x = view(positions, :, k)
        frames = _chain_frames(chain, x)
        _chain_column!(w, m, R, a, chain, old, old, x, view(gradients, :, k), frames)
        weight = _column_weight(weights, k)
        for t in 1:T
            log_scale = _per_state(frames[1], _walk_transition(r, t))
            for (j, midpoint) in enumerate(grids[t])
                share, log_step, _ = _state_rule(1.0, 0.0, (midpoint, 0.0), log_scale)
                scale = exp(log_step)
                _observe_regression!(regression[j, t], (w[t] - share * m[t]) / scale,
                                     (1 - share) / scale, 0.0, weight)
            end
        end
    end
    [j <= length(grids[t]) ? _fitted_location(regression[j, t]) : 0.0 for j in 1:n, t in 1:T]
end
_fitted_location(s::_ChainRegression) =
    s.mm > 0 && isfinite(s.wm / s.mm) ? s.wm / s.mm : 0.0

# The fitted `(phi, psi)` of every state, and the candidates' loss accumulators for
# `c_t` in the frame of those controls. Returns `(phi, psi, losses, groups, curve)`:
# `losses[j, t]` is candidate `CHAIN_CENTERINGS[j]` of state `t`, `groups` the
# number of positive-weight columns, and `curve` either `nothing` or, for a chain
# that can take scale-dependent controls (and `curve_candidates`), its
# candidates: `(; grids, kappa, losses)`, `losses[j, t]` the candidate at
# midpoint `grids[t][j]` and location `kappa[j, t]`.
function _chain_scores(chain, positions, gradients, weights; curve_candidates=true)
    T = length(chain.states)
    r = _chain_root(chain)
    old = _controls(chain)
    w, m, R, a = zeros(T), zeros(T), zeros(T), zeros(T)
    columns = [k for k in axes(positions, 2) if _column_weight(weights, k) > 0]
    regression = [_ChainRegression() for _ in 1:T]
    moments = curve_candidates && _has_curves(chain) ? [_LogScaleMoments() for _ in 1:T] : nothing
    for k in columns
        x = view(positions, :, k)
        frames = _chain_frames(chain, x)
        _chain_column!(w, m, R, a, chain, old, old, x, view(gradients, :, k), frames)
        for t in 1:T
            _observe_regression!(regression[t], w[t], m[t], R[t], _column_weight(weights, k))
            isnothing(moments) ||
                _observe_log_scale!(moments[t], _per_state(frames[1], _walk_transition(r, t)))
        end
    end
    phi, psi = copy(old.phi), copy(old.psi)
    for t in 1:T
        phi[t], psi[t] = _fit_location_shares(regression[t], chain, t, old.phi[t], old.psi[t])
    end
    grids = isnothing(moments) ? nothing : map(_scale_grid, moments)
    curve = isnothing(grids) || all(isempty, grids) ? nothing : (; grids,
        kappa=_chain_curve_locations(chain, old, columns, positions, gradients, weights, grids),
        losses=[WeightedReparametrizationLoss() for _ in 1:maximum(length, grids), _ in 1:T])
    losses = [WeightedReparametrizationLoss() for _ in CHAIN_CENTERINGS, _ in 1:T]
    new = (; phi, psi, c=old.c, curves=nothing)
    for k in columns
        x = view(positions, :, k)
        frames = _chain_frames(chain, x)
        _chain_column!(w, m, R, a, chain, old, new, x, view(gradients, :, k), frames)
        weight = _column_weight(weights, k)
        for t in 1:T
            log_scale = _per_state(frames[1], _walk_transition(r, t))
            residual = w[t] - _shift(phi[t], m[t], psi[t], _has_reference(chain) ? R[t] : nothing)
            # The candidates' scales exp((1 - c) * log_scale) differ by one factor
            # per grid step: two `exp`s per state rather than two per candidate.
            factor = exp(step(CHAIN_CENTERINGS) * log_scale)
            scale = exp((1 - first(CHAIN_CENTERINGS)) * log_scale)
            for (j, c) in enumerate(CHAIN_CENTERINGS)
                OnlineStatsBase.fit!(losses[j, t],
                    ((1 - c) * log_scale, residual / scale, a[t] * scale); weight)
                scale /= factor
            end
            isnothing(curve) && continue
            for (j, midpoint) in enumerate(curve.grids[t])
                kappa = curve.kappa[j, t]
                share, log_step, _ = _state_rule(1.0, 0.0, (midpoint, kappa), log_scale)
                scale = exp(log_step)
                OnlineStatsBase.fit!(curve.losses[j, t],
                    (log_step, (w[t] - share * m[t] - (1 - share) * kappa) / scale, a[t] * scale);
                    weight)
            end
        end
    end
    phi, psi, losses, length(columns), curve
end

# The index of the smallest finite loss, or `nothing` if none is finite.
_finite_argmin(values) = any(isfinite, values) ?
    argmin(j -> isfinite(values[j]) ? values[j] : Inf, eachindex(values)) : nothing

# Choose the chain's new controls from the evidence, as `_minimizing_source!` does
# for a pair: only finite losses compete, a state with none keeps its centering,
# and `excluded` collects `index => kept` for `_warn_excluded_candidates`. A
# state of a chain that can take scale-dependent controls, whose log-scale
# varies over the evidence, chooses among its midpoints only, as a pair whose
# pool places `ScaleCentered` midpoints does (their ends are the constant
# endpoints over the evidence); it takes `(phi, c) = (1, 0)` with the midpoint
# and its location. Without a finite midpoint it falls back to the constants.
# `curve_candidates = false` scores the constants only. Returns whether the
# controls changed.
function _select_chain!(excluded, chain, positions, gradients, weights=nothing;
                        curve_candidates=true, loss_kwargs...)
    phi, psi, losses, groups, curve = _chain_scores(chain, positions, gradients, weights;
                                                    curve_candidates)
    groups > 2 || return false
    T = length(chain.states)
    c = copy(chain.c)
    midpoint, kappa = _has_curves(chain) ? (fill(Inf, T), zeros(T)) : (nothing, nothing)
    for t in eachindex(c)
        if !isnothing(curve) && !isempty(curve.grids[t])
            values = [reparametrization_loss(curve.losses[j, t]; loss_kwargs...)
                      for j in eachindex(curve.grids[t])]
            j = _finite_argmin(values)
            if !isnothing(j)
                any(!isfinite, values) && push!(excluded, chain.states[t] => false)
                phi[t], c[t] = 1.0, 0.0
                midpoint[t], kappa[t] = curve.grids[t][j], curve.kappa[j, t]
                continue
            end
        end
        values = [reparametrization_loss(losses[j, t]; loss_kwargs...)
                  for j in eachindex(CHAIN_CENTERINGS)]
        j = _finite_argmin(values)
        any(!isfinite, values) && push!(excluded, chain.states[t] => isnothing(j))
        isnothing(j) || (c[t] = CHAIN_CENTERINGS[j])
    end
    changed = phi != chain.phi || c != chain.c || psi != chain.psi ||
        _has_curves(chain) && (midpoint != chain.curves.midpoint || kappa != chain.curves.kappa)
    chain.phi .= phi
    chain.c .= c
    chain.psi .= psi
    if _has_curves(chain)
        chain.curves.midpoint .= midpoint
        chain.curves.kappa .= kappa
    end
    changed
end

# Move the chain's states of every pool column from the controls `old` into the
# chain's current controls, positions and gradients, so that what later pairs
# score reads them in the new frame, as `_select_on_pool!` moves its pairs'
# coordinates.
function _move_chain_columns!(chain, old::NamedTuple, positions, gradients)
    T = length(chain.states)
    r = _chain_root(chain)
    new = _controls(chain)
    w, m, R, a = zeros(T), zeros(T), zeros(T), zeros(T)
    for k in axes(positions, 2)
        x, g = view(positions, :, k), view(gradients, :, k)
        frames = _chain_frames(chain, x)
        _chain_column!(w, m, R, a, chain, old, new, x, g, frames)
        for (t, idx) in enumerate(chain.states)
            share, log_step, kappa = _rule_at(new, frames, r, t)
            reference = _has_reference(chain) ? R[t] : nothing
            x[idx] = (w[t] - _located_shift(share, m[t], chain.psi[t], reference, nothing, kappa)) *
                exp(-log_step)
            g[idx] = a[t] * exp(log_step)
        end
    end
    nothing
end
# The same from constant controls `(phi0, psi0, c0)`, for a chain without
# scale-dependent controls.
_move_chain_columns!(chain, phi0, psi0, c0, positions, gradients) =
    _move_chain_columns!(chain, (; phi=phi0, psi=psi0, c=c0, curves=_copy_curves(chain.curves)),
                         positions, gradients)

# The pool search's chain step, before the pairs: each chain is selected on the
# pool and its states are moved into the new frame.
_select_chains_on_pool!(::Tuple{}, xg...; loss_kwargs...) = nothing
function _select_chains_on_pool!(chains, positions, gradients; loss_kwargs...)
    excluded = Pair{Any,Bool}[]
    for chain in chains
        old = _copied_controls(chain)
        _select_chain!(excluded, chain, positions, gradients; loss_kwargs...) &&
            _move_chain_columns!(chain, old, positions, gradients)
    end
    _warn_excluded_candidates(excluded)
    nothing
end

# --- Streaming evidence -------------------------------------------------------------
#
# A chain's candidates are scored in the frame of the `phi` the window ends with,
# which the leaves cannot know as they stream in, so a chain keeps a weighted
# sample of the window's leaves (the evidence a `WindowSelectionPlan` gets) and is
# selected on it at the window's end. The pairs keep their running accumulators.

struct ChainEvidence{O}
    pairs::O
    sample::WeightedLeafSample
end

_observe_nonlinear!(plan::Union{DirectCandidateScoring,CandidateScoringPlan}, ir,
                    online::ChainEvidence, position, gradient, weight) = begin
    _observe_nonlinear!(plan, ir, online.pairs, position, gradient, weight)
    _observe_sample!(online.sample, position, gradient, weight)
    nothing
end
_mark_group!(online::ChainEvidence) = _mark_group!(online.pairs)
_place_scale_candidates!(online::ChainEvidence, ir, positions) =
    (_place_scale_candidates!(online.pairs, ir, positions); online)
reset!(online::ChainEvidence) = (reset!(online.pairs); reset!(online.sample); nothing)
_candidate_scoring_losses(online::ChainEvidence) = _candidate_scoring_losses(online.pairs)
_leaf_sample(online::ChainEvidence) = online.sample
_leaf_sample(online::WeightedLeafSample) = online
_leaf_sample(online) = nothing

function optimize!(ir::IndexedReparametrization, online::ChainEvidence; loss_kwargs=(;))
    excluded = Pair{Any,Bool}[]
    positions, gradients = _sample_evidence(online.sample)
    for chain in ir.chains
        _select_chain!(excluded, chain, positions, gradients; loss_kwargs...)
    end
    _warn_excluded_candidates(excluded)
    optimize!(ir, online.pairs; loss_kwargs)
end

# --- Retrospective loss rows ----------------------------------------------------------

function _chain_candidate_scoring_losses(chains, positions, gradients, weights)
    isnothing(weights) || for weight in weights
        weight >= 0 || throw(ArgumentError(
            "nonlinear observation weight must be nonnegative, got $weight"))
    end
    rows = NamedTuple[]
    row(chain_number, t, index, phi, psi, candidate, accumulator, groups) =
        (; chain_number, state_number=t, index, phi, psi, candidate,
           loss=groups > 2 ? reparametrization_loss(accumulator) : missing,
           groups,
           effective_n=iszero(accumulator.weight2) ? missing : effective_n(accumulator))
    for (chain_number, chain) in enumerate(chains)
        phi, psi, losses, groups, curve = _chain_scores(chain, positions, gradients, weights)
        for (t, index) in enumerate(chain.states)
            for (j, c) in enumerate(CHAIN_CENTERINGS)
                push!(rows, row(chain_number, t, index, phi[t], psi[t], c, losses[j, t], groups))
            end
            # A scale-dependent candidate's row: `candidate` is its midpoint and
            # location, scored at `(phi, c) = (1, 0)`.
            isnothing(curve) && continue
            for (j, midpoint) in enumerate(curve.grids[t])
                push!(rows, row(chain_number, t, index, 1.0, psi[t],
                                (; midpoint, kappa=curve.kappa[j, t]), curve.losses[j, t], groups))
            end
        end
    end
    rows
end
