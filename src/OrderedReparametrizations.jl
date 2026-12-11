# Ordered composition of adaptive maps (snag markovchain-arou-955d28b1, decision
# 0m1h9sk): native indexed stages and consumer-defined stages, each owning a
# disjoint set of coordinates, applied in order. A later stage reads earlier
# stages' coordinates at their model values. Every path is a sweep over the
# stages that reuses each stage's own map, inverse, gradient and selection.

"""
    AdaptiveStage(map; coordinates, selection_plan)

A consumer-defined adaptive map as one stage of an
[`OrderedReparametrization`](@ref). `map` implements the custom reparametrizer
protocol described under [`WindowSelectionPlan`](@ref) (`with_logabsdet_jacobian!`,
`InverseFunctions.inverse`, `reparam_controls`, `restore_reparam_controls!`,
optionally `snapshot_reparametrization`), and `selection_plan` is the
`WindowSelectionPlan` that chooses its controls.

`coordinates` lists the coordinates the stage writes. Its map must leave every
other coordinate unchanged, as an `IndexedReparametrization` leaves unlisted
coordinates. The stage may read the coordinates that earlier stages write, at
their model values, and the coordinates that no stage writes. It must not read a
coordinate that a later stage writes. Its inverse reads the model point. At
every restarting window WarmupHMC checks on the current point that the map
writes only `coordinates` and that the ordered map's round trip returns, and
refuses the adaptation otherwise.

At every restarting window, `selection_plan.select!(map, positions, gradients)`
receives evidence in this stage's source coordinates: the columns hold the
earlier stages' coordinates at their model values, and the gradients are those
of the log density in these coordinates (WarmupHMC converts the earlier stages'
frame). The columns are equally weighted states, chosen as for a
[`WindowSelectionPlan`](@ref) under each `nonlinear_evidence` mode (see its
*Evidence*). A return value other than `true` keeps the stage's previous controls.
`selection_plan.synchronize!(map)` runs when the `ReparametrizedProblem` is
built, after a selection installs controls, after a rejected update restores
them and after a checkpoint restore.
"""
struct AdaptiveStage{R<:AbstractReparametrization,P<:WindowSelectionPlan}
    map::R
    coordinates::Vector{Int}
    selection_plan::P
    function AdaptiveStage(map::R, coordinates::Vector{Int}, selection_plan::P) where
            {R<:AbstractReparametrization,P<:WindowSelectionPlan}
        allunique(coordinates) || throw(ArgumentError(
            "AdaptiveStage: `coordinates` lists a coordinate twice; got $coordinates"))
        all(>(0), coordinates) || throw(ArgumentError(
            "AdaptiveStage: `coordinates` must be positive coordinate numbers; got $coordinates"))
        applicable(reparam_controls, map) || throw(ArgumentError(
            "AdaptiveStage: a $(nameof(R)) must implement WarmupHMC.reparam_controls"))
        applicable(restore_reparam_controls!, map, reparam_controls(map)) || throw(ArgumentError(
            "AdaptiveStage: a $(nameof(R)) must implement WarmupHMC.restore_reparam_controls!"))
        InverseFunctions.inverse(map) isa AbstractReparametrization || throw(ArgumentError(
            "AdaptiveStage: InverseFunctions.inverse of a $(nameof(R)) must be a " *
            "WarmupHMC.AbstractReparametrization"))
        new{R,P}(map, coordinates, selection_plan)
    end
end
AdaptiveStage(map::AbstractReparametrization; coordinates, selection_plan::WindowSelectionPlan) =
    AdaptiveStage(map, collect(Int, coordinates), selection_plan)

"""
    OrderedReparametrization(stages...)

Apply adaptive maps in order. Each stage is an [`IndexedReparametrization`](@ref)
(pairs and Markov chains, selected by WarmupHMC's own rules) or an
[`AdaptiveStage`](@ref) (a consumer-defined map with its own
[`WindowSelectionPlan`](@ref)). Pass the result to [`ReparametrizedProblem`](@ref),
directly or as the adaptive component of a [`ComposedReparametrization`](@ref).

Each coordinate is written by at most one stage; construction refuses an
overlap. A stage may read the coordinates that earlier stages write, at their
model values, and the coordinates that no stage writes. It must not read a
coordinate that a later stage writes. Within an indexed stage the usual rules
hold: its chains read only coordinates that the stage itself does not write, its
pairs read earlier pairs at their model values. So a chain whose location
depends on a random walk that pairs adapt puts those pairs in an earlier stage:

```julia
rw_stage = IndexedReparametrization(rw_pairs)
path_stage = IndexedReparametrization(other_pairs; chains = level_chains)
A = OrderedReparametrization(rw_stage, path_stage)
```

The log-Jacobians add, the inverse reads the model point, and gradients are
one reverse sweep over the stages, each stage differentiated by its own method.
At every restarting window each stage selects its controls on evidence
expressed in its own source coordinates; the selected controls of all stages
are then installed, validated and transported together, and a rejected update
restores every stage. Do not attach a `scoring_plan` to the problem: indexed
stages use WarmupHMC's candidate rule and every `AdaptiveStage` carries its
own plan. Adaptation runs at restarting windows (`centering_schedule = :window`).

Checkpoints record every stage's controls together with the stage order and
each stage's coordinates; restore refuses a different layout before changing
any controls.

The stages are retained: `A.stages` holds them in order, and `A.coordinates[s]`
lists the coordinates stage `s` writes. These are the live components the
sampler adapts; do not change them while it runs. A single-chain run adapts the
problem's own map, other runs adapt copies: the
[transformations reference](https://nsiccha.github.io/WarmupHMC.jl/dev/reference/transformations#Reading-what-a-run-selected)
shows how to read a chain's selection from its checkpoint.
"""
struct OrderedReparametrization{S<:Tuple} <: AbstractReparametrization
    stages::S
    coordinates::Vector{Vector{Int}}
    function OrderedReparametrization(stages::S) where {S<:Tuple}
        isempty(stages) && throw(ArgumentError("an OrderedReparametrization needs at least one stage"))
        for (s, stage) in enumerate(stages)
            stage isa Union{IndexedReparametrization,AdaptiveStage} || throw(ArgumentError(
                "OrderedReparametrization: stage $s is a $(typeof(stage)); each stage is an " *
                "IndexedReparametrization or an AdaptiveStage"))
        end
        coordinates = [_stage_coordinates(stage, s) for (s, stage) in enumerate(stages)]
        owner = Dict{Int,Int}()
        for (s, owned) in enumerate(coordinates), idx in owned
            haskey(owner, idx) && throw(ArgumentError(
                "OrderedReparametrization: coordinate $idx is written by stages " *
                "$(owner[idx]) and $s; each coordinate belongs to one stage"))
            owner[idx] = s
        end
        new{S}(stages, coordinates)
    end
end
OrderedReparametrization(stages...) = OrderedReparametrization(stages)

function _stage_coordinates(stage::IndexedReparametrization, s)
    owned = Int[]
    for (idx, _) in stage.pairs
        idx isa Integer || throw(ArgumentError(
            "OrderedReparametrization: stage $s has a pair at $(repr(idx)); an ordered " *
            "stage's pairs are indexed by integer coordinates"))
        push!(owned, idx)
    end
    for chain in stage.chains
        append!(owned, chain.states)
    end
    unique!(owned)
end
_stage_coordinates(stage::AdaptiveStage, s) = copy(stage.coordinates)

_stage_map(stage::IndexedReparametrization) = stage
_stage_map(stage::AdaptiveStage) = stage.map

const _AdaptiveMap = Union{IndexedReparametrization,OrderedReparametrization}

@inline function _copy_coordinates!(dest, src, coordinates)
    for i in coordinates
        dest[i] = src[i]
    end
    dest
end

# --- The map ------------------------------------------------------------------
#
# `y` holds `x` on entry. `z` holds the stages' input, the point with the earlier
# stages mapped: each stage reads it and writes its own coordinates of `y`, which
# then holds the same point, and copying them into `z` gives the next stage its
# input. A stage writes only its own coordinates, so two vectors carry the walk.

function with_logabsdet_jacobian!(y::AbstractVector, ir::OrderedReparametrization,
                                  x::AbstractVector)
    z = copy(y)
    _forward_stages(false, y, z, ir.stages, ir.coordinates, 1), y
end
_forward_stages(ljac, y, z, ::Tuple{}, coordinates, s) = ljac
function _forward_stages(ljac, y, z, stages::Tuple, coordinates, s)
    stage_ljac, _ = with_logabsdet_jacobian!(y, _stage_map(first(stages)), z)
    length(stages) > 1 && _copy_coordinates!(z, y, coordinates[s])
    _forward_stages(ljac + stage_ljac, y, z, Base.tail(stages), coordinates, s + 1)
end

struct InverseOrderedReparametrization{R} <: AbstractReparametrization
    forward::R
end
InverseFunctions.inverse(ir::OrderedReparametrization) = InverseOrderedReparametrization(ir)
InverseFunctions.inverse(ir::InverseOrderedReparametrization) = ir.forward
with_logabsdet_jacobian!(source::AbstractVector, (;forward)::InverseOrderedReparametrization,
                         target::AbstractVector) =
    _inverse_with_logabsdet_jacobian!(source, forward, target)

# Every stage's inverse reads the model point: its own model values, the earlier
# stages' and the coordinates no stage writes, all of which the target holds. So
# the stages recover their coordinates independently, each from the target. An
# indexed stage writes its coordinates of `source` directly; a custom stage's
# inverse writes a work vector that holds the target, which is then restored at
# that stage's coordinates. Each stage costs its own work, not a full vector.
function _inverse_with_logabsdet_jacobian!(source::AbstractVector,
                                           ir::OrderedReparametrization,
                                           target::AbstractVector)
    Base.mightalias(source, target) && (target = copy(target))
    source .= target
    work = any(stage -> stage isa AdaptiveStage, ir.stages) ? copy(target) : nothing
    _inverse_stages(zero(eltype(target)), source, work, target, ir.stages, ir.coordinates, 1),
        source
end
_inverse_stages(ljac, source, work, target, ::Tuple{}, coordinates, s) = ljac
_inverse_stages(ljac, source, work, target, stages::Tuple, coordinates, s) =
    _inverse_stages(ljac + _inverse_stage!(source, work, first(stages), coordinates[s], target),
                    source, work, target, Base.tail(stages), coordinates, s + 1)
_inverse_stage!(source, work, stage::IndexedReparametrization, owned, target) =
    _inverse_owned!(source, stage, target)
function _inverse_stage!(source, work, stage::AdaptiveStage, owned, target)
    ljac, _ = with_logabsdet_jacobian!(work, InverseFunctions.inverse(stage.map), target)
    for i in owned
        source[i] = work[i]
        work[i] = target[i]
    end
    ljac
end

# --- Gradients ----------------------------------------------------------------
#
# The map is `y = A_S(… A_1(x))`. Its gradient is one reverse sweep: stage `s`
# maps `z_{s-1}` to `z_s`, and its step takes the adjoint of `z_s` to that of
# `z_{s-1}`, its own log-Jacobian included and the coordinates it does not write
# passed through. `z_{s-1}` is `z_s` with stage `s`'s coordinates at their source
# values, so two vectors carry the points: walking the stages from last to first,
# each is updated at that stage's coordinates only. `_stage_gradient!` updates the
# adjoint in place; the Enzyme extension's method for an indexed stage costs that
# stage's pairs' and chains' work, and the fallback differentiates the stage's map
# over the whole vector with the problem's backend, as for any custom map.

function _reparam_gradient(backend, ir::OrderedReparametrization, x, y, g_y)
    upper = collect(y)
    lower = copy(upper)
    g = copyto!(similar(upper), g_y)
    scratch = (; gx=zero(g), sd=similar(g))
    _stage_gradients!(g, scratch, backend, x, lower, upper, ir.stages, ir.coordinates, 1)
end
_stage_gradients!(g, scratch, backend, x, lower, upper, ::Tuple{}, coordinates, s) = g
function _stage_gradients!(g, scratch, backend, x, lower, upper, stages::Tuple, coordinates, s)
    _stage_gradients!(g, scratch, backend, x, lower, upper, Base.tail(stages), coordinates, s + 1)
    _copy_coordinates!(lower, x, coordinates[s])
    _stage_gradient!(g, scratch, backend, _stage_map(first(stages)), lower, upper)
    _copy_coordinates!(upper, x, coordinates[s])
    g
end

"""
    WarmupHMC._stage_gradient!(g, scratch, backend, map, lower, upper)

One stage of an ordered map's reverse sweep: `map` takes `lower` to `upper`, and
`g` holds the adjoint of `upper` on entry and that of `lower`, the stage's
log-Jacobian included, on return. `scratch.gx` is zero on entry and must be
zero on return; `scratch.sd` is free working space. This method differentiates
the whole map; an extension may specialize it.
"""
_stage_gradient!(g, scratch, backend, map, lower, upper) =
    copyto!(g, _reparam_gradient(backend, map, lower, upper, g))

# The inverse `x = A_1^{-1}(… A_S^{-1}(y))`. Every stage's inverse reads only the
# model point (see the map's inverse above), so its gradient is one pass at `y`
# with two accumulators: `ds`, the seed on the recovered point, which each stage
# consumes at its own coordinates, and `dm`, the derivative in `y`, to which
# each stage adds its share. What no stage consumed passes through.

function _reparam_gradient(backend, inv::InverseOrderedReparametrization, y, x, g_x)
    ir = inv.forward
    m = collect(y)
    dm = zero(m)
    ds = copyto!(similar(m), g_x)
    _accumulate_inverse_stages!(dm, ds, (; sd=similar(m)), backend, m, ir.stages, ir.coordinates, 1)
    dm .+= ds
end
_accumulate_inverse_stages!(dm, ds, scratch, backend, m, ::Tuple{}, coordinates, s) = dm
function _accumulate_inverse_stages!(dm, ds, scratch, backend, m, stages::Tuple, coordinates, s)
    _accumulate_stage_inverse!(dm, ds, scratch, backend, _stage_map(first(stages)),
                               coordinates[s], m)
    _accumulate_inverse_stages!(dm, ds, scratch, backend, m, Base.tail(stages), coordinates, s + 1)
end

"""
    WarmupHMC._accumulate_stage_inverse!(dm, ds, scratch, backend, map, owned, m)

One stage's share of an ordered map's inverse gradient at the model point `m`:
the derivative in `m` of the stage inverse's log-Jacobian plus `ds` (the seed on
the recovered point) at the stage's coordinates `owned`, added to `dm`; `ds` is
consumed (zeroed) at `owned`. This method differentiates the whole inverse; an
extension may specialize it.
"""
function _accumulate_stage_inverse!(dm, ds, scratch, backend, map, owned, m)
    seed = zero(ds)
    for i in owned
        seed[i] = ds[i]
        ds[i] = 0
    end
    dm .+= _reparam_gradient(backend, InverseFunctions.inverse(map), m, nothing, seed)
end

# The window-end transport differentiates `x -> inverse(old)(new(x))` with its
# log-Jacobians: the old inverse's adjoint at the model point `m` seeds the new
# map's sweep. Both are stage sweeps, so each stage keeps its own method.
function _transport_gradient_method(backend, new_ir::OrderedReparametrization,
                                     old_ir::OrderedReparametrization, x, g_old)
    _check_same_layout(new_ir, old_ir)
    m = similar(x)
    (g_new, x, g_old) -> begin
        _with_logabsdet_jacobian_into!(m, new_ir, x)
        dm = _reparam_gradient(backend, InverseFunctions.inverse(old_ir), m, nothing, g_old)
        g_new .= _reparam_gradient(backend, new_ir, x, m, dm)
    end
end
_check_same_layout(new_ir, old_ir) = isequal(_ordered_layout(new_ir), _ordered_layout(old_ir)) ||
    throw(ArgumentError("an ordered map's stage layout changed during adaptation"))

# --- Controls, snapshots and checkpoints ---------------------------------------

has_reparametrization(ir::OrderedReparametrization) = any(_stage_reparametrizes, ir.stages)
_stage_reparametrizes(stage::IndexedReparametrization) = has_reparametrization(stage)
_stage_reparametrizes(::AdaptiveStage) = true

_stage_layout(stage::IndexedReparametrization) = (; stage=:indexed, _composed_layout(stage)...)
_stage_layout(stage::AdaptiveStage) = (; stage=:custom, coordinates=copy(stage.coordinates))
_ordered_layout(ir::OrderedReparametrization) = map(_stage_layout, ir.stages)

_stage_controls(stage::IndexedReparametrization) = reparam_controls(stage)
_stage_controls(stage::AdaptiveStage) = reparam_controls(stage.map)
reparam_controls(ir::OrderedReparametrization) =
    (; ordered=true, layout=_ordered_layout(ir), stages=map(_stage_controls, ir.stages))

function restore_reparam_controls!(ir::OrderedReparametrization, controls)
    controls isa NamedTuple && keys(controls) == (:ordered, :layout, :stages) &&
        controls.ordered === true || throw(ArgumentError(
        "these controls were not recorded for an OrderedReparametrization"))
    isequal(controls.layout, _ordered_layout(ir)) || throw(ArgumentError(
        "the ordered stages differ from the checkpoint in their order, kind or coordinates; " *
        "build the OrderedReparametrization exactly as the run was given it"))
    # Validate in an independent copy: a late stage's mismatch cannot leave the
    # earlier stages partly restored in the caller's live map.
    trial = snapshot_reparametrization(ir)
    foreach(_restore_stage_controls!, trial.stages, controls.stages)
    _restore_reparametrization!(ir, trial)
    ir
end
_restore_stage_controls!(stage::IndexedReparametrization, controls) =
    restore_reparam_controls!(stage, controls)
_restore_stage_controls!(stage::AdaptiveStage, controls) =
    restore_reparam_controls!(stage.map, controls)

_snapshot_stage(stage::IndexedReparametrization) = snapshot_reparametrization(stage)
_snapshot_stage(stage::AdaptiveStage) = AdaptiveStage(
    snapshot_reparametrization(stage.map), copy(stage.coordinates), stage.selection_plan)
snapshot_reparametrization(ir::OrderedReparametrization) =
    OrderedReparametrization(map(_snapshot_stage, ir.stages))
_restore_reparametrization!(ir::OrderedReparametrization, old) =
    (foreach(_restore_stage!, ir.stages, old.stages); ir)
_restore_stage!(stage::IndexedReparametrization, old) = _restore_reparametrization!(stage, old)
_restore_stage!(stage::AdaptiveStage, old) = _restore_reparametrization!(stage.map, old.map)

_synchronize_stage_plans!(ir::OrderedReparametrization) = (foreach(_synchronize_stage!, ir.stages); ir)
_synchronize_stage!(::IndexedReparametrization) = nothing
_synchronize_stage!(stage::AdaptiveStage) = (stage.selection_plan.synchronize!(stage.map); nothing)

_scale_centering_reparametrizer(ir::OrderedReparametrization) = OrderedReparametrization(
    map(stage -> stage isa IndexedReparametrization ?
        _scale_centering_reparametrizer(stage) : _snapshot_stage(stage), ir.stages))

_native_components(ir::IndexedReparametrization) = (ir,)
_native_components(ir::OrderedReparametrization) =
    Tuple(stage for stage in ir.stages if stage isa IndexedReparametrization)
_native_components(ir) = ()

function _endpoints_at(ir::OrderedReparametrization, x, coordinates)
    endpoints = []
    model = nothing
    for stage in _native_components(ir), (idx, value) in stage.pairs
        idx in coordinates && value isa Reparametrization && !_is_identity(value) || continue
        isnothing(model) && (model = last(ir(x)))
        push!(endpoints, idx => _named_endpoints(map(_read_frame, value.args, _pair_frames(value, model))))
    end
    Tuple(endpoints)
end

# --- Stage frames ---------------------------------------------------------------
#
# Stage `s` sees a column `x` as `z_{s-1}`: the earlier stages' coordinates at
# their model values. Those are the same under the old and the newly selected
# controls of the earlier stages (a stage changes how its own coordinates are
# sampled, not their model values), so every stage's frame follows from the
# evidence and the map it was recorded under.
#
# A frame advances by one stage with two vectors that agree on entry, `z` and
# `out`: the stage writes its coordinates of `out` from `z`, and copying them
# into `z` makes the two agree again. A stage thus costs its own work.

@inline function _advance_frame!(z::AbstractVector, out::AbstractVector, stage, coordinates)
    with_logabsdet_jacobian!(out, _stage_map(stage), z)
    _copy_coordinates!(z, out, coordinates)
end
function _advance_frame!(frame::AbstractMatrix, stage, coordinates)
    z, out = Vector{eltype(frame)}(undef, size(frame, 1)), similar(frame, size(frame, 1))
    for k in axes(frame, 2)
        copyto!(z, view(frame, :, k))
        copyto!(out, z)
        _advance_frame!(z, out, stage, coordinates)
        for i in coordinates
            frame[i, k] = z[i]
        end
    end
    frame
end

# The columns of `positions` in each native stage's frame, in stage order.
_native_frames(ir::IndexedReparametrization, positions) = (positions,)
function _native_frames(ir::OrderedReparametrization, positions)
    frames = Matrix{eltype(positions)}[]
    frame = Matrix(positions)
    last_native = _last_native(ir)
    for (s, stage) in enumerate(ir.stages)
        stage isa IndexedReparametrization && push!(frames, copy(frame))
        s < last_native && _advance_frame!(frame, stage, ir.coordinates[s])
    end
    frames
end

# The gradient of the log density in each stage's frame, for the custom stages.
# In `z_{s-1}` it is the sampler-frame gradient pulled back through the inverse
# of stages `1:s-1`. Those inverses read only the model point (`model`, the
# column mapped by the whole map), so the pullback accumulates stage by stage
# (see the ordered inverse's gradient): after stages `1:s-1`, `dm + ds` is the
# gradient in `z_{s-1}`. A column costs one pass over the stages.
struct _FrameGradients{M}
    model::M
    dm::M
    ds::M
end
_FrameGradients(ir::OrderedReparametrization, positions, gradients) = _FrameGradients(
    last(ir(Matrix(positions))), zeros(eltype(gradients), size(gradients)), Matrix(gradients))
_frame_gradients(fg::_FrameGradients) = fg.dm .+ fg.ds
function _pull_back_stage!(fg::_FrameGradients, backend, stage, owned)
    m, dm, ds = ntuple(_ -> Vector{eltype(fg.dm)}(undef, size(fg.dm, 1)), 3)
    scratch = (; sd=similar(dm))
    for k in axes(fg.dm, 2)
        copyto!(m, view(fg.model, :, k))
        copyto!(dm, view(fg.dm, :, k))
        copyto!(ds, view(fg.ds, :, k))
        _accumulate_stage_inverse!(dm, ds, scratch, backend, _stage_map(stage), owned, m)
        fg.dm[:, k] .= dm
        fg.ds[:, k] .= ds
    end
    fg
end

# Contract checks at a restarting window, on the chain's current point. A
# custom stage that writes outside its coordinates, or a stage that reads a
# coordinate a later stage writes, makes the summed log-Jacobian wrong, so the
# sampled density would be wrong: fail rather than adapt it. A stage that reads
# a later stage's coordinate shows as a round trip that does not return, once
# that later stage moves its coordinates.
function _check_ordered_stages(ir::OrderedReparametrization, position)
    x = collect(Float64, position)
    all(isfinite, x) || return nothing
    z, out = copy(x), copy(x)
    for (s, stage) in enumerate(ir.stages)
        copyto!(out, z)
        with_logabsdet_jacobian!(out, _stage_map(stage), z)
        if stage isa AdaptiveStage
            owned = Set(ir.coordinates[s])
            for i in eachindex(z, out)
                i in owned || isequal(out[i], z[i]) || throw(ArgumentError(
                    "OrderedReparametrization: stage $s, an AdaptiveStage, changed coordinate " *
                    "$i, which is not among its coordinates; list every coordinate its map writes"))
            end
        end
        _copy_coordinates!(z, out, ir.coordinates[s])
    end
    all(isfinite, z) || return nothing
    _, back = _inverse_with_logabsdet_jacobian(ir, z)
    tol = sqrt(eps(Float64))
    for (s, owned) in enumerate(ir.coordinates), i in owned
        isfinite(back[i]) && isapprox(back[i], x[i]; atol=tol, rtol=tol) || throw(ArgumentError(
            "OrderedReparametrization: coordinate $i of stage $s does not return through the " *
            "inverse ($(x[i]) became $(back[i])). A stage reads a coordinate that a later " *
            "stage writes, or a custom stage's inverse disagrees with its map"))
    end
    nothing
end

# --- Streaming evidence ---------------------------------------------------------
#
# Each indexed stage keeps its pairs' running accumulators, fed with every leaf in
# that stage's frame. Chains and custom stages are selected at the window's end on
# one shared weighted sample of the leaves in sampler coordinates, which is moved
# into each stage's frame then. `z` and `out` are the per-leaf frame walk's two
# vectors.

struct OrderedEvidence{P<:Tuple,S<:Union{Nothing,WeightedLeafSample}}
    pairs::P
    sample::S
    z::Vector{Float64}
    out::Vector{Float64}
end
_needs_leaf_sample(ir::OrderedReparametrization) =
    any(stage -> stage isa AdaptiveStage || !isempty(stage.chains), ir.stages)
_ordered_evidence(ir::OrderedReparametrization, dimension, capacity) = OrderedEvidence(
    map(stage -> stage isa IndexedReparametrization ?
        OnlineReparametrizer(stage; accumulator=WeightedReparametrizationLoss) : nothing, ir.stages),
    _needs_leaf_sample(ir) ? WeightedLeafSample(dimension, capacity) : nothing,
    zeros(dimension), zeros(dimension))

# Each indexed stage scores the leaf on its frame by the direct scorer's walk,
# whose partly mapped vector is the frame walk's `out`; the stage's map then
# completes `out`, which the next stage reads.
function _observe_nonlinear!(plan::DirectCandidateScoring, ir, online::OrderedEvidence,
                             position, gradient, weight)
    ordered = _indexed_map(ir)
    z, out = online.z, online.out
    copyto!(z, position)
    copyto!(out, position)
    last_native = _last_native(ordered)
    _observe_stages!(z, out, gradient, weight, ordered.stages, online.pairs, ordered.coordinates,
                     1, last_native)
    isnothing(online.sample) || _observe_sample!(online.sample, position, gradient, weight)
    nothing
end
_last_native(ir::OrderedReparametrization) =
    something(findlast(stage -> stage isa IndexedReparametrization, ir.stages), 0)
_observe_stages!(z, out, gradient, weight, ::Tuple{}, ::Tuple{}, coordinates, s, last_native) = nothing
function _observe_stages!(z, out, gradient, weight, stages::Tuple, accumulators::Tuple,
                          coordinates, s, last_native)
    s > last_native && return nothing
    stage = first(stages)
    isnothing(first(accumulators)) ||
        _fit_direct!(stage, first(accumulators), z, gradient, out; weight, count=false)
    s < last_native && _advance_frame!(z, out, stage, coordinates[s])
    _observe_stages!(z, out, gradient, weight, Base.tail(stages), Base.tail(accumulators),
                     coordinates, s + 1, last_native)
end
_mark_group!(online::OrderedEvidence) =
    foreach(p -> isnothing(p) || _mark_group!(p), online.pairs)
reset!(online::OrderedEvidence) = begin
    foreach(p -> isnothing(p) || reset!(p), online.pairs)
    isnothing(online.sample) || reset!(online.sample)
    nothing
end
_leaf_sample(online::OrderedEvidence) = online.sample
function _merge_nonlinear!(a::OrderedEvidence, b::OrderedEvidence, rng)
    foreach(a.pairs, b.pairs) do x, y
        isnothing(x) || _merge_nonlinear!(x, y, rng)
    end
    isnothing(a.sample) || _merge_nonlinear!(a.sample, b.sample, rng)
    a
end
_candidate_scoring_losses(online::OrderedEvidence) = NamedTuple[
    merge((; stage_number=s), row)
    for (s, accumulators) in enumerate(online.pairs) if !isnothing(accumulators)
    for row in _candidate_scoring_losses(accumulators)]

function _ordered_sample_evidence(online::OrderedEvidence, dimension)
    isnothing(online.sample) && return zeros(dimension, 0), zeros(dimension, 0)
    _sample_evidence(online.sample)
end

# --- Selection ------------------------------------------------------------------

# Stage `s`'s selection on its frame. Indexed stages run WarmupHMC's own rules:
# on the pool, the chains' and pairs' pool search; streaming, the chains on the
# leaf sample and the pairs on their accumulators. The sampler-frame gradient is
# the frame's gradient at a stage's own coordinates, all that indexed selection
# reads of it: the earlier stages neither write nor read them. A custom stage
# runs its plan with its frame's full gradient.
function _select_stage!(stage::IndexedReparametrization, old_stage, s, online, frame,
                        gradients, frame_gradients)
    if isnothing(online)
        optimize!(stage, copy(frame), copy(gradients))
    else
        if !isempty(stage.chains)
            excluded = Pair{Any,Bool}[]
            for chain in stage.chains
                _select_chain!(excluded, chain, frame, gradients)
            end
            _warn_excluded_candidates(excluded)
        end
        optimize!(stage, online.pairs[s])
    end
    nothing
end
function _select_stage!(stage::AdaptiveStage, old_stage, s, online, frame,
                        gradients, frame_gradients)
    changed = stage.selection_plan.select!(stage.map, copy(frame),
                                           _frame_gradients(frame_gradients)) === true
    changed || _restore_reparametrization!(stage.map, old_stage.map)
    nothing
end

# The restarting-window transaction for an ordered map: every stage selects on
# its own frame of the window's evidence, block arbitration re-decides indexed
# stages' blocks against the whole map, then the new controls of every stage are
# synchronized, transported and validated together, or all rolled back.
function _find_ordered_reparametrization!(lpdf, recorder, halo_position, halo_gradient,
                                          position_and_gradient)
    ir = reparametrizer(lpdf)
    has_reparametrization(ir) || return position_and_gradient
    ordered = _indexed_map(ir)
    old_ir = snapshot_reparametrization(ir)
    old_ordered = _indexed_map(old_ir)
    _check_ordered_stages(old_ordered, position_and_gradient.q)
    old_position = copy(halo_position)
    old_gradient = copy(halo_gradient)
    streaming = !isnothing(recorder) && _effective_nonlinear_evidence(recorder, lpdf) !== :linear_pool
    online = streaming ? recorder.online : nothing
    positions, gradients = streaming ?
        _ordered_sample_evidence(online, size(halo_position, 1)) : (old_position, old_gradient)
    backend = _reparametrization_ad_backend(lpdf)
    frame = Matrix(positions)
    last_custom = something(findlast(stage -> stage isa AdaptiveStage, ordered.stages), 0)
    frame_gradients = last_custom > 0 ? _FrameGradients(old_ordered, positions, gradients) : nothing
    last_stage = length(ordered.stages)
    for s in 1:last_stage
        old_stage = old_ordered.stages[s]
        _select_stage!(ordered.stages[s], old_stage, s, online, frame, gradients, frame_gradients)
        if s < last_stage
            _advance_frame!(frame, old_stage, old_ordered.coordinates[s])
            s < last_custom &&
                _pull_back_stage!(frame_gradients, backend, old_stage, old_ordered.coordinates[s])
        end
    end
    _arbitrate_blocks!(lpdf, old_ir, old_position, old_gradient)
    _synchronize_scoring!(lpdf)
    point = _validated_transport!(lpdf, old_ir, old_position, old_gradient,
                                  halo_position, halo_gradient, position_and_gradient)
    streaming && reset!(recorder)
    point
end

# The retrospective loss rows of every indexed stage on its own frame of the
# columns, each with its `stage_number`.
function _ordered_candidate_scoring_losses(ir::OrderedReparametrization, plan, positions,
                                           gradients, weights)
    rows = NamedTuple[]
    frame = Matrix(positions)
    last_native = _last_native(ir)
    for (s, stage) in enumerate(ir.stages)
        if stage isa IndexedReparametrization
            for row in _indexed_candidate_scoring_losses(stage, plan, frame, gradients, weights)
                push!(rows, merge((; stage_number=s), row))
            end
        end
        s < last_native && _advance_frame!(frame, stage, ir.coordinates[s])
    end
    rows
end
