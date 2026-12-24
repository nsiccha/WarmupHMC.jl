module WarmupHMCEnzymeExt

# Reverse-mode Enzyme gradients of an `IndexedReparametrization`, run by run.
#
# Differentiating the whole transform in one `autodiff` call made Enzyme
# allocate a tape for every accessor call it reached through the loop over
# pairs: 19.4 MiB per gradient on a BRM-shaped correlated block of 26,400 pairs,
# against 0.2 MiB for evaluating the map (snag `find-reparametri-e2a5b2a7`). One
# `autodiff` call per pair allocates nothing. Its tape is that pair's alone.
# The map that evaluates accessors once per run of pairs (snag
# `use-the-public-i-0660224b`) no longer allocates per pair in one pass on that
# block either: three working vectors instead of 548 bytes per pair, measured
# with `test/pairwise_enzyme_gradient.jl`'s correlated block.
#
# Pairs that share accessor work (a run, `WarmupHMC._run_end`) are differentiated
# together, one `autodiff` per run, so their shared location or log-scale is
# evaluated and differentiated once rather than once per pair (snag
# `use-the-public-i-0660224b`). A run's indices increase, so each of its pairs
# takes its own coordinate's seed. A run of one pair is the pair-by-pair call.
# A pair whose source and target centerings are equal is the identity on its
# coordinate: it takes no call, its derivative is its seed, and a run of such
# pairs evaluates no accessor (snag `centering-evalua-54d5e611`).
#
# The map reads each run's shared values ("frames") off its partly mapped output:
# earlier runs at their model values, everything else at the sampler's (snag
# `indexedreparamet-1e1f6ef7`). A run's frames read no coordinate of their own run
# or of a later one, which is the order rule the inverse also needs, so they read
# the same values off the finished model point `y`. The map's gradient is
# therefore a reverse sweep over the runs that carries `ybar`, the running
# adjoint of `y`, and reads `y` itself, which it never writes:
#
#   * `ybar` starts as `g_y`, the seed of the model point;
#   * runs are visited last to first. A pair's output coordinate takes that
#     coordinate's remaining seed and zeroes it, which is what the reverse of
#     `y[idx] = …` does, so with a repeated index only its last writer is seeded;
#   * a run's own coordinates are read from `x`, with `gradient` as their shadow;
#     its frames are read from `y`, with `ybar` as its shadow. What a frame reads
#     of an earlier run adds to that run's seed; what it reads of a coordinate no
#     pair transforms is added to the gradient with the rest of `ybar` once every
#     run is done, as the reverse of `copy(x)`.
#
# The inverse reads every run's frames off the model point too, so its gradient
# takes one call per run with no state to restore.
#
# This replays the one-pass reverse sweep in its order, so the gradient agrees
# with it to rounding. Only the order in which a coordinate that several pairs
# read sums their contributions can differ, which the one-pass code leaves to
# the compiler.

#
# A Markov chain (`WarmupHMC.MarkovChain`) is differentiated in one `autodiff`
# call per chain: one reverse sweep over its states, whose tape holds a few
# numbers per state. Its accessors are evaluated once per chain, and accessors
# that compute the same thing (`SharedAccessor`s over one `f`) once between them,
# by a sharing pattern decided outside the objective, as for a run. The map writes
# the chains before the pairs, so their reverse comes after the pairs' sweep and
# takes whatever `ybar` holds at their states, before the rest of `ybar` goes to
# the gradient. Their accessors read coordinates nothing transforms.

using WarmupHMC, Enzyme
using WarmupHMC: IndexedReparametrization, reparam, _reparam_framed, _run_start,
    _is_identity, _first_moved, _share_pattern, _patterned_frames,
    _chain_frames, _chain_share_pattern, _chain_walk!, _chain_unwalk!, _each_chain
using DifferentiationInterface: AutoEnzyme

# One pair's share of `_reparam_objective`: its log-Jacobian plus `seed` times
# the coordinate it writes, its accessors read off the model point `y`.
_pair_objective(value, idx, seed, x, y) = begin
    ljac, out = reparam(value, x[idx], y)
    ljac + seed * out
end

# A run's share: pairs `i:j` from one evaluation of their shared values, each
# seeded by its coordinate's entry of `seed`.
_run_objective(pairs, i, j, seed, x, y, pattern) = begin
    frames = _patterned_frames(last(pairs[i]), y, pattern)
    total = zero(eltype(x))
    for k in i:j
        idx, value = pairs[k]
        ljac, out = _reparam_framed(value, x[idx], frames)
        total += ljac + seed[idx] * out
    end
    total
end
# The same for a run that holds identity pairs, which it leaves out. Runs without
# them keep the objective above, with no branch per pair for the reverse pass.
_moved_run_objective(pairs, i, j, seed, x, y, pattern) = begin
    frames = _patterned_frames(last(pairs[_first_moved(pairs, i, j)]), y, pattern)
    total = zero(eltype(x))
    for k in i:j
        idx, value = pairs[k]
        _is_identity(value) && continue
        ljac, out = _reparam_framed(value, x[idx], frames)
        total += ljac + seed[idx] * out
    end
    total
end
_has_identity(pairs, i, j) = any(k -> _is_identity(last(pairs[k])), i:j)
# Which accessor positions of a run share a frame, as a type (see
# `WarmupHMC._frames_by`): a pattern of all zeros has one type per rule type, so
# a run whose positions share nothing dispatches statically.
_pattern(pairs, i) = (p = _share_pattern(last(pairs[i])); all(iszero, p) ? Val(map(zero, p)) : Val(p))

_autodiff_run(mode, objective, pairs, i, j, seed, x, gradient, y, ybar, pattern) =
    Enzyme.autodiff(mode, objective, Enzyme.Active, Enzyme.Const(pairs),
                    Enzyme.Const(i), Enzyme.Const(j), Enzyme.Const(seed),
                    Enzyme.Duplicated(x, gradient), Enzyme.Duplicated(y, ybar),
                    Enzyme.Const(pattern))

_reverse_mode(::AutoEnzyme{Nothing}) = Enzyme.Reverse
_reverse_mode(backend::AutoEnzyme{<:Enzyme.ReverseMode}) = backend.mode
_reverse_mode(::AutoEnzyme) = nothing

# Whether Enzyme carries its concurrent-GC repair (`src/concurrent_gradients.jl`).
# The pass has one name on dogfood, from `72d5d25`, and another in registered
# Enzyme, from 0.13.228. Ask for the pass, not the version: dogfood has numbered
# itself 0.13.228 too. The defect is in how Enzyme compiles a gradient, not in one
# mode, so every Enzyme backend asks.
_has_safepoint_repair(compiler) = isdefined(compiler, :RestoreSafepointEffectsPass) ||
    isdefined(compiler, :PreserveSafepointEffectsPass)
WarmupHMC._unsafe_concurrent_gradients(::AutoEnzyme) =
    _has_safepoint_repair(Enzyme.Compiler) ? nothing :
    "This Enzyme ($(pkgversion(Enzyme)), loaded from $(pkgdir(Enzyme))) lacks the " *
    "concurrent-GC repair: neither `Enzyme.Compiler.RestoreSafepointEffectsPass` nor " *
    "`Enzyme.Compiler.PreserveSafepointEffectsPass` is defined."

# Enzyme's own check of the repair that a chain with scale-dependent controls needs.
# On Julia 1.10 the sweep below reaches `chain.curves` through a call dispatched at
# run time, and Reverse added derivatives into the arrays of that field although
# the chain is `Const` (Enzyme snag `reverse-writes-i-948aad77`). Dogfood carries the
# repair from `5296a321`. Julia 1.13 does not compile that shape, but there the
# registered Enzyme 0.13.224 returned a NaN derivative in the log-scale of a widened
# chain and failed the scale-dependent items with `EnzymeRuntimeActivityError`
# (test.yml run 49840588145, macOS and Windows), so every Julia asks for the repair.
WarmupHMC._unsafe_scale_dependent_chains(::AutoEnzyme) =
    _has_enzyme_repair(:boxed_constant_argument_slot) ? nothing :
    "This Enzyme ($(pkgversion(Enzyme)), loaded from $(pkgdir(Enzyme))) " *
    "lacks the repair `boxed_constant_argument_slot`."
_has_enzyme_repair(name) =
    isdefined(Enzyme, :has_dogfood_repair) && Enzyme.has_dogfood_repair(name)

# Add into `gradient` the pairs' terms of the gradient in `x` of
# `ljac(x) + dot(ybar, y(x))`, where `y` is `y(x)`, read and never written. `ybar`
# is consumed at the pairs' coordinates, and what their frames read is added to it;
# the caller passes the rest on (the chains', then `copy(x)`'s). `sd` holds the
# seeds of a run while it is differentiated. One bookkeeping pass per run, and
# none at all for a run of one pair, keeps the sweep's cost that of the one-pass
# sweep it replays.
function _accumulate_pairs!(gradient, ybar, sd, y, mode, pairs, x)
    j = lastindex(pairs)
    while j >= firstindex(pairs)
        i = _run_start(pairs, j)
        if i == j
            idx, value = pairs[j]
            s = ybar[idx]
            ybar[idx] = 0
            if _is_identity(value)
                # an identity pair writes its own coordinate: its derivative is its seed
                gradient[idx] += s
            else
                Enzyme.autodiff(mode, _pair_objective, Enzyme.Active, Enzyme.Const(value),
                                Enzyme.Const(idx), Enzyme.Const(s),
                                Enzyme.Duplicated(x, gradient), Enzyme.Duplicated(y, ybar))
            end
        else
            moved = false
            for k in i:j
                idx, value = pairs[k]
                if _is_identity(value)
                    gradient[idx] += ybar[idx]
                else
                    moved = true
                    sd[idx] = ybar[idx]
                end
                ybar[idx] = 0
            end
            if moved
                objective = _has_identity(pairs, i, j) ? _moved_run_objective : _run_objective
                _autodiff_run(mode, objective, pairs, i, j, sd, x, gradient, y, ybar,
                              _pattern(pairs, i))
            end
        end
        j = i - 1
    end
    gradient
end

function WarmupHMC._reparam_gradient(backend::AutoEnzyme, ir::IndexedReparametrization,
                                     x::Vector{<:AbstractFloat}, y::Vector{<:AbstractFloat}, g_y)
    mode = _reverse_mode(backend)
    mode === nothing && return invoke(WarmupHMC._reparam_gradient,
                                      Tuple{Any,Any,Any,Any,Any}, backend, ir, x, y, g_y)
    gradient = zero(x)
    ybar = copyto!(similar(x), g_y)
    _accumulate_pairs!(gradient, ybar, similar(x), y, mode, ir.pairs, x)
    _accumulate_chains!(gradient, ybar, mode, ir.chains, x)
    gradient .+= ybar
end

# --- Markov chains -----------------------------------------------------------------

# One chain's share of `_reparam_objective`: its log-Jacobian plus each state's
# seed times its model value, by the map's own walk.
_chain_objective(chain, seed, x, pattern) =
    _chain_walk!(nothing, seed, chain, chain.phi, chain.psi, chain.c, chain.curves, x,
                 _chain_frames(chain, x, pattern))

# Accumulate into `gradient` the chains' terms of the gradient of
# `ljac(x) + dot(seed, y(x))`, consuming `seed` at their states.
_accumulate_chains!(gradient, seed, mode, chains, x) =
    (_each_chain(chain -> _accumulate_chain!(gradient, seed, mode, chain, x), chains); gradient)
function _accumulate_chain!(gradient, seed, mode, chain, x)
    if _is_identity(chain)
        for idx in chain.states
            gradient[idx] += seed[idx]
        end
    else
        Enzyme.autodiff(mode, _chain_objective, Enzyme.Active, Enzyme.Const(chain),
                        Enzyme.Const(seed), Enzyme.Duplicated(x, gradient),
                        Enzyme.Const(_chain_share_pattern(chain)))
    end
    for idx in chain.states
        seed[idx] = 0
    end
    nothing
end

# One chain's share of the inverse: its log-Jacobian plus each state's seed times
# its recovered source value, by the inverse's own walk. It reads only the model
# point `m`.
_chain_inverse_objective(chain, seed, m, pattern) =
    _chain_unwalk!(nothing, seed, chain, chain.phi, chain.psi, chain.c, chain.curves, m,
                   _chain_frames(chain, m, pattern))

# The inverse reads the chains' frames and previous states off the model point
# `m`, as the pairs' runs, so their reverse needs no order with the pairs': each
# takes its states' seeds from `ds`.
_accumulate_inverse_chains!(dm, ds, sd, mode, chains, m) =
    (_each_chain(chain -> _accumulate_inverse_chain!(dm, ds, sd, mode, chain, m), chains); dm)
function _accumulate_inverse_chain!(dm, ds, sd, mode, chain, m)
    if _is_identity(chain)
        for idx in chain.states
            dm[idx] += ds[idx]
            ds[idx] = 0
        end
    else
        for idx in chain.states
            sd[idx] = ds[idx]
            ds[idx] = 0
        end
        Enzyme.autodiff(mode, _chain_inverse_objective, Enzyme.Active,
                        Enzyme.Const(chain), Enzyme.Const(sd), Enzyme.Duplicated(m, dm),
                        Enzyme.Const(_chain_share_pattern(chain)))
    end
    nothing
end

# --- window-end halo transport ---------------------------------------------------
#
# `_transport_objective!` maps `x` forward through `new_ir` to the model point `m`
# and back through `old_ir`'s inverse to the old point `s`. The inverse reads
# every run's frames off `m`, so its derivative in `m` takes one call per run,
# seeded by `g_old` at the coordinates the run recovers. Visiting the runs last
# to first lets a repeated index seed only its last writer, as for the map. An
# identity pair recovers its target value, so its seed passes to `m` unchanged.
# The derivative in `m` then seeds the map's reverse sweep from `x`, which reads
# `m` as the map's model point.

# One inverse pair's share: its log-Jacobian plus `seed` times the coordinate it
# recovers.
_inverse_pair_objective(value, idx, seed, m) = begin
    ljac, s = reparam(WarmupHMC.inverse(value), m[idx], m)
    ljac + seed * s
end

# A run's share of the inverse: pairs `i:j` recovered from one evaluation of
# their shared values at `m`, each seeded by its coordinate's entry of `seed`.
_inverse_run_objective(pairs, i, j, seed, m, pattern) = begin
    frames = _patterned_frames(last(pairs[i]), m, pattern)
    total = zero(eltype(m))
    for k in i:j
        idx, value = pairs[k]
        ljac, s = _reparam_framed(WarmupHMC.inverse(value), m[idx], frames)
        total += ljac + seed[idx] * s
    end
    total
end
# The same for a run that holds identity pairs, which it leaves out.
_inverse_moved_run_objective(pairs, i, j, seed, m, pattern) = begin
    frames = _patterned_frames(last(pairs[_first_moved(pairs, i, j)]), m, pattern)
    total = zero(eltype(m))
    for k in i:j
        idx, value = pairs[k]
        _is_identity(value) && continue
        ljac, s = _reparam_framed(WarmupHMC.inverse(value), m[idx], frames)
        total += ljac + seed[idx] * s
    end
    total
end

_autodiff_inverse_run(mode, objective, pairs, i, j, sd, m, dm, pattern) =
    Enzyme.autodiff(mode, objective, Enzyme.Active, Enzyme.Const(pairs),
                    Enzyme.Const(i), Enzyme.Const(j), Enzyme.Const(sd),
                    Enzyme.Duplicated(m, dm), Enzyme.Const(pattern))

# Add into `dm` the old map's pairs' terms of the inverse's gradient in the model
# point `m`, seeded by `ds` at the coordinates they recover (consumed there); what
# their frames read of `m` is added to `dm`.
function _accumulate_inverse_pairs!(dm, ds, sd, mode, pairs, m)
    j = lastindex(pairs)
    while j >= firstindex(pairs)
        i = _run_start(pairs, j)
        if i == j
            idx, value = pairs[j]
            s = ds[idx]
            ds[idx] = 0
            if _is_identity(value)
                # an identity pair's coordinate is its target value
                dm[idx] += s
            else
                Enzyme.autodiff(mode, _inverse_pair_objective, Enzyme.Active,
                                Enzyme.Const(value), Enzyme.Const(idx),
                                Enzyme.Const(s), Enzyme.Duplicated(m, dm))
            end
        else
            moved = false
            for k in i:j
                idx, value = pairs[k]
                if _is_identity(value)
                    dm[idx] += ds[idx]
                else
                    moved = true
                    sd[idx] = ds[idx]
                end
                ds[idx] = 0
            end
            if moved
                objective = _has_identity(pairs, i, j) ? _inverse_moved_run_objective :
                                                         _inverse_run_objective
                _autodiff_inverse_run(mode, objective, pairs, i, j, sd, m, dm,
                                      _pattern(pairs, i))
            end
        end
        j = i - 1
    end
    dm
end

# The gradient in `m` of `ljac(m) + dot(ds, inverse(ir)(m))`, the inverse's
# share: the pairs' runs and the chains, each reading the model point, then the
# rest of the seed passed through as the coordinates the inverse leaves alone.
function _inverse_gradient!(dm, ds, sd, mode, ir, m)
    fill!(dm, 0)
    _accumulate_inverse_pairs!(dm, ds, sd, mode, ir.pairs, m)
    _accumulate_inverse_chains!(dm, ds, sd, mode, ir.chains, m)
    dm .+= ds
end

# --- stages of an `OrderedReparametrization` ----------------------------------------
#
# An indexed stage's step of the ordered map's reverse sweep, in place on the
# running adjoint `g`, at the cost of the stage's own pairs and chains. It is the
# sweep above with `g` as `ybar`: the pairs' own-coordinate terms go to
# `scratch.gx` (zero outside the call) and join `g` at the pairs' coordinates at
# the end, which the sweep has consumed. A chain's seeds are moved to `sd` first,
# so its derivative in the stage's input, at its states and wherever its
# accessors read, is added to `g` itself.
function WarmupHMC._stage_gradient!(g::Vector{<:AbstractFloat}, scratch, backend::AutoEnzyme,
                                    ir::IndexedReparametrization,
                                    lower::Vector{<:AbstractFloat}, upper::Vector{<:AbstractFloat})
    mode = _reverse_mode(backend)
    mode === nothing && return invoke(WarmupHMC._stage_gradient!, NTuple{6,Any},
                                      g, scratch, backend, ir, lower, upper)
    (; gx, sd) = scratch
    _accumulate_pairs!(gx, g, sd, upper, mode, ir.pairs, lower)
    _each_chain(chain -> _consume_chain!(g, sd, mode, chain, lower), ir.chains)
    for (idx, _) in ir.pairs
        g[idx] += gx[idx]
        gx[idx] = 0
    end
    g
end
function _consume_chain!(g, sd, mode, chain, x)
    # an identity chain's derivative at its states is their seed: `g` is unchanged
    _is_identity(chain) && return nothing
    for idx in chain.states
        sd[idx] = g[idx]
        g[idx] = 0
    end
    Enzyme.autodiff(mode, _chain_objective, Enzyme.Active, Enzyme.Const(chain),
                    Enzyme.Const(sd), Enzyme.Duplicated(x, g),
                    Enzyme.Const(_chain_share_pattern(chain)))
    nothing
end

# An indexed stage's share of the ordered inverse's gradient: its pairs' and
# chains' terms, each reading the model point.
function WarmupHMC._accumulate_stage_inverse!(dm::Vector{<:AbstractFloat}, ds, scratch,
                                              backend::AutoEnzyme, ir::IndexedReparametrization,
                                              owned, m::Vector{<:AbstractFloat})
    mode = _reverse_mode(backend)
    mode === nothing && return invoke(WarmupHMC._accumulate_stage_inverse!, NTuple{7,Any},
                                      dm, ds, scratch, backend, ir, owned, m)
    _accumulate_inverse_pairs!(dm, ds, scratch.sd, mode, ir.pairs, m)
    _accumulate_inverse_chains!(dm, ds, scratch.sd, mode, ir.chains, m)
    dm
end

function _transport_gradient!(g_new, m, dm, ds, sd, mode, new_ir, old_ir, x, g_old)
    WarmupHMC._with_logabsdet_jacobian_into!(m, new_ir, x)
    copyto!(ds, g_old)
    _inverse_gradient!(dm, ds, sd, mode, old_ir, m)
    fill!(g_new, 0)
    _accumulate_pairs!(g_new, dm, sd, m, mode, new_ir.pairs, x)
    _accumulate_chains!(g_new, dm, mode, new_ir.chains, x)
    g_new .+= dm
end

function WarmupHMC._transport_gradient_method(backend::AutoEnzyme,
                                              new_ir::IndexedReparametrization,
                                              old_ir::IndexedReparametrization,
                                              x::Vector{<:AbstractFloat}, g_old)
    mode = _reverse_mode(backend)
    mode === nothing && return invoke(WarmupHMC._transport_gradient_method,
                                      Tuple{Any,Any,Any,Any,Any},
                                      backend, new_ir, old_ir, x, g_old)
    m, dm, ds, sd = ntuple(_ -> similar(x), 4)
    (g_new, x, g_old) -> _transport_gradient!(g_new, m, dm, ds, sd, mode, new_ir, old_ir, x, g_old)
end

end
