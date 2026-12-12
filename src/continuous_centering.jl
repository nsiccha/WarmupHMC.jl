# One summary per live NUTS prefix or speculative doubling. The metric sees
# the installed coordinates. Each centering candidate sees the same nodes
# and weights in its own coordinates, independent of the current control.
struct _JointTree{C}
    moments::WeightedScaleAdaptation{Float64}
    candidates::C
end

# Positions drawn by NUTS itself are representatives of the proposal group.
# Keep a bounded set of these alongside initializer representatives. They let
# us compare the *same model points* on either side of a chart change.
const _JOINT_ANCHORS = 16
mutable struct _FrameAnchors
    q::Matrix{Float64}
    g::Matrix{Float64}
    weights::Vector{Float64}
    live_weight::Float64
    seeds::Int
    seen::Int
end
_FrameAnchors(d, n) = _FrameAnchors(zeros(d,n), zeros(d,n), zeros(n), 0., 0, 0)

function _anchor_point!(a, point, weight)
    a.seen += 1
    j = a.seeds + mod1(a.seen, _JOINT_ANCHORS)
    a.weights[j] = weight
    a.live_weight += weight
    a.q[:,j] .= point.q
    a.g[:,j] .= point.∇ℓq
end

_occupied_anchors(a) = 1:(a.seeds + min(a.seen, _JOINT_ANCHORS))

function _anchor_sample(a)
    cols = _occupied_anchors(a)
    # The seed and trajectory strata retain their own total weights; neither
    # a large ensemble nor a long chain acquires an extra vote from thinning.
    w = copy(view(a.weights,cols))
    if a.seen > 0
        retained = view(w,a.seeds+1:length(w))
        retained .*= a.live_weight / sum(retained)
    end
    view(a.q,:,cols), view(a.g,:,cols), w
end

mutable struct _JointCentering{C}
    candidates::C
    moments::WeightedScaleAdaptation{Float64}
    initial_scale::Vector{Float64}
    anchors::_FrameAnchors
    adapt_controls::Bool
    trees::Int
    supplied::Int
    installations::Vector{Int}
    frozen_after::Union{Nothing,Int}
end
const _JointLeaves = _CenteringLeaves{<:_JointCentering}
_continuous_schedule(leaves) = false
_continuous_schedule(::_JointLeaves) = true

function _check_continuous_input(lpdf, schedule, adapt, evidence, ensemble)
    if schedule !== :continuous
        isnothing(ensemble) || throw(ArgumentError("centering_initial_ensemble requires centering_schedule=:continuous"))
        return
    end
    isnothing(evidence) || evidence === :nuts_weighted || throw(ArgumentError(
        "continuous adaptation uses NUTS proposal weights"))
    ir = reparametrizer(lpdf)
    if adapt && has_reparametrization(ir)
        _has_ordered_stages(ir) && throw(ArgumentError(
            "an OrderedReparametrization selects its stages at restarting windows; use " *
            "centering_schedule=:window"))
        _indexed_map(ir) isa IndexedReparametrization && isempty(_indexed_map(ir).chains) &&
            all(p -> first(p) isa Integer && last(p) isa Reparametrization &&
                     last(p).source isa PartiallyCentered, _indexed_map(ir).pairs) || throw(ArgumentError(
                "continuous centering adapts indexed scalar constant controls; use nonlinear_adapt=false for a fixed frame"))
        all(p -> last(p).source.c isa AbstractFloat && 0 <= last(p).source.c <= 1, _indexed_map(ir).pairs) ||
            throw(ArgumentError("continuous centering needs floating-point source controls in [0, 1]"))
        candidate_scoring_plan(lpdf) isa WindowSelectionPlan && throw(ArgumentError(
            "continuous centering requires a per-node scorer"))
    end
    isnothing(ensemble) && return
    all(k -> hasproperty(ensemble, k), (:positions, :gradients, :source_controls)) ||
        throw(ArgumentError("centering_initial_ensemble needs positions, gradients and source_controls"))
    d = LogDensityProblems.dimension(lpdf)
    P, G = ensemble.positions, ensemble.gradients
    P isa AbstractMatrix{<:Real} && G isa AbstractMatrix{<:Real} &&
        size(P) == size(G) && size(P, 1) == d && size(P, 2) > 0 ||
        throw(DimensionMismatch("initializer positions and gradients must be matching dimension × draws matrices"))
    all(isfinite, P) && all(isfinite, G) || throw(ArgumentError("nonfinite initializer ensemble"))
    _indexed_map(ir) isa IndexedReparametrization && isempty(_indexed_map(ir).chains) &&
        all(p -> last(p) isa Reparametrization && last(p).source isa PartiallyCentered, _indexed_map(ir).pairs) ||
        throw(ArgumentError("supply cached rows for a plain or indexed constant source frame"))
    collect(ensemble.source_controls) == [last(p).source.c for p in _indexed_map(ir).pairs] ||
        throw(ArgumentError("initializer ensemble source_controls differ from the target's starting source frame"))
    if hasproperty(ensemble, :source_indices)
        collect(ensemble.source_indices) == first.(_indexed_map(ir).pairs) ||
            throw(ArgumentError("initializer ensemble source_indices differ from the target's ordered coordinate indices"))
    end
end

function _continuous_leaves(lpdf, adapt, linear_source, saved)
    d = LogDensityProblems.dimension(lpdf)
    ir = reparametrizer(lpdf)
    n = adapt && has_reparametrization(ir) ? length(_indexed_map(ir).pairs) : 0
    candidates() = n == 0 ? OnlineReparametrizer(()) : OnlineReparametrizer(_indexed_map(ir))
    policy = if isnothing(saved)
        _JointCentering(candidates(), WeightedScaleAdaptation(d), ones(d),
            _FrameAnchors(d, n == 0 ? 0 : _JOINT_ANCHORS), adapt, 0, 0, Int[], nothing)
    else
        # The sampler has already restored the installed sources. Older
        # checkpoints have metric moments but no fixed-candidate observations.
        legacy = !hasproperty(saved, :candidates)
        count = legacy ? size(saved.parameters, 2) : length(saved.candidates.pairs)
        saved.adapt_controls == adapt && count == n || throw(ArgumentError(
            "resume continuous centering with the saved nonlinear_adapt and source pairs"))
        _JointCentering(legacy ? candidates() : saved.candidates, saved.moments, saved.initial_scale,
            saved.anchors, adapt, saved.trees, saved.supplied, saved.installations, saved.frozen_after)
    end
    tree() = _JointTree(WeightedScaleAdaptation(d), candidates())
    linear = linear_source === :halo ? nothing : NUTSLeaves(d)
    _CenteringLeaves(policy, tree(), tree(), linear, 0, 1, -Inf, -Inf)
end

function reset!(x::_JointTree)
    reset!(x.moments)
    reset!(x.candidates)
    x
end
function _scale_mass!(x::_JointTree, w)
    iszero(w) && return reset!(x)
    x.moments.weight *= w
    x.moments.weight2 *= w^2
    x.moments.position_m2 .*= w
    x.moments.gradient_m2 .*= w
    _scale_mass!(x.candidates, w)
    x
end

function _merge_scale_moments!(a, b)
    iszero(b.weight) && return a
    total = a.weight + b.weight
    f = b.weight / total
    for (m, v, mb, vb) in ((a.position_mean, a.position_m2, b.position_mean, b.position_m2),
                           (a.gradient_mean, a.gradient_m2, b.gradient_mean, b.gradient_m2))
        for i in eachindex(m)
            diff = mb[i] - m[i]
            v[i] += vb[i] + (a.weight * f) * diff^2
            m[i] += f * diff
        end
    end
    a.weight = total
    a.weight2 += b.weight2
    a
end
function _merge_nonlinear!(a::_JointTree, b::_JointTree, rng)
    _merge_scale_moments!(a.moments, b.moments)
    _merge_nonlinear!(a.candidates, b.candidates, rng)
    a
end

# The public plan may supply its own score for any real c, or defer to the
# indexed map. Read the parent accessors in model coordinates for direct scores.
_joint_frame(::DirectCandidateScoring, ir, q, g) = nothing
_joint_frame(plan::CandidateScoringPlan, ir, q, g) = plan.prepare(_indexed_map(ir), q, g)
function _direct_joint_args(ir, model, rule, idx, q, g)
    isnothing(model[]) && (model[] = last(_indexed_map(ir)(q)))
    _framed_rargs(rule, q[idx], g[idx], _pair_frames(rule, model[]))
end

function _joint_observation(::DirectCandidateScoring, frame, j, idx, rule, c, q, g, ir, model)
    reparam(PartiallyCentered(c), _direct_joint_args(ir, model, rule, idx, q, g)...)
end
function _joint_observation(plan::CandidateScoringPlan, frame, j, idx, rule, c, q, g, ir, model)
    obs = plan.score(frame, j, idx, rule, PartiallyCentered(c))
    isnothing(obs) ? _joint_observation(DIRECT_CANDIDATE_SCORING, frame, j, idx, rule, c, q, g, ir, model) : obs
end

function _observe_tree_summary!(tree::_JointTree, ::_JointCentering, lpdf, q, g, w)
    OnlineStatsBase.fit!(tree.moments, q, g; dw=w)
    isempty(tree.candidates.pairs) && return
    _observe_nonlinear!(candidate_scoring_plan(lpdf), reparametrizer(lpdf), tree.candidates, q, g, w)
end

# Re-evaluate the same fixed candidates on both sides of a chart change.
# Custom plans can read any other installed control. Prepare their transient
# frame once per anchor, before synchronizing the plan to the next chart.
_batch_model_positions(::CandidateScoringPlan, ir, P) = nothing
_batch_model_positions(::DirectCandidateScoring, ir, P) =
    [convert(Vector{Float64}, last(_indexed_map(ir)(q))) for q in eachcol(P)]

function _anchor_scores(candidates, lpdf, Q, G)
    ir, plan = reparametrizer(lpdf), candidate_scoring_plan(lpdf)
    pairs = _indexed_map(ir).pairs
    rows = _batch_model_positions(plan, ir, Q)
    n = length(last(first(candidates.pairs)).pairs)
    x = Array{Float64}(undef, size(Q,2), n, length(pairs))
    score = similar(x)
    for k in axes(Q,2)
        q, g = view(Q,:,k), view(G,:,k)
        frame = _joint_frame(plan, ir, q, g)
        model = Ref{Union{Nothing,Vector{Float64}}}(isnothing(rows) ? nothing : rows[k])
        for (j, (idx, rule)) in enumerate(pairs)
            grid = last(candidates.pairs[j]).pairs
            if plan isa DirectCandidateScoring
                args = _direct_joint_args(ir, model, rule, idx, q, g)
                for (i, (candidate, _)) in enumerate(grid)
                    _, x[k,i,j], score[k,i,j] = reparam(candidate, args...)
                end
            else
                for (i, (candidate, _)) in enumerate(grid)
                    _, x[k,i,j], score[k,i,j] = _joint_observation(
                        plan, frame, j, idx, rule, candidate.c, q, g, ir, model)
                end
            end
        end
    end
    (; x, score)
end

_same_proxy(x, y) = isapprox(x, y; rtol=1e-8, atol=1e-9)
_same_frame_value(x,y) = isapprox(x,y; rtol=32eps(Float64), atol=32eps(Float64))

function _map_joint_marginal(before, after, weights, history_mean, history_m2, exact)
    paired = WeightedReparametrizationLoss()
    for k in eachindex(weights)
        OnlineStatsBase.fit!(paired, (0.,before[k],after[k]); weight=weights[k], count=false)
    end
    # A positive spread cannot be estimated from one anchor or a constant
    # marginal. Preserve the historical spread and apply the observed shift.
    ratio = sqrt(max(0., paired.m2_gradient) / max(0., paired.m2_position))
    scale = isfinite(ratio) && ratio > 0 ? copysign(ratio, paired.co_position_gradient) : 1.
    exact && return (; mean=paired.mean_gradient, m2=paired.m2_gradient, scale)
    (; mean=paired.mean_gradient + scale*(history_mean-paired.mean_position),
       m2=scale^2*history_m2, scale)
end

# An initializer is still available in full. Live trees have already been
# reduced, so only their paired representatives can calibrate a changed proxy.
function _seed_candidates!(candidates, lpdf, P, G)
    plan, ir = candidate_scoring_plan(lpdf), reparametrizer(lpdf)
    for (q, g) in zip(eachcol(P), eachcol(G))
        _observe_nonlinear!(plan, ir, candidates, q, g, 1.)
        _mark_group!(candidates)
    end
end

function _transport_candidates!(candidates, before, after, weights)
    for (j, (_, curve)) in enumerate(candidates.pairs)
        for (i, (_, fit)) in enumerate(curve.pairs)
            x, xnew = view(before.x,:,i,j), view(after.x,:,i,j)
            g, gnew = view(before.score,:,i,j), view(after.score,:,i,j)
            all(k -> _same_proxy(x[k], xnew[k]) && _same_proxy(g[k], gnew[k]),
                eachindex(weights)) && continue
            a = _map_joint_marginal(x, xnew, weights, fit.mean_position, fit.m2_position, false)
            b = _map_joint_marginal(g, gnew, weights, fit.mean_gradient, fit.m2_gradient, false)
            fit.mean_position, fit.m2_position = a.mean, a.m2
            fit.mean_gradient, fit.m2_gradient = b.mean, b.m2
            fit.co_position_gradient *= a.scale * b.scale
        end
    end
end

function _transport_joint_history!(s, lpdf, old, previous_scores, q, g, weights)
    qnew, gnew = similar(q), similar(g)
    _jointly_transport_halo!(lpdf, old, q, g, qnew, gnew)
    all(isfinite, qnew) && all(isfinite, gnew) || return false
    isnothing(_pool_roundtrip_rejection(old, reparametrizer(lpdf), q, qnew)) || return false
    # At initialization the paired samples cover every row. Later they calibrate
    # an affine marginal map for the full discounted history, including old
    # trees whose individual positions and gradients are no longer stored.
    exact = iszero(s.anchors.seen)
    moments = deepcopy(s.moments)
    for (before, after, means, m2s) in
        ((q, qnew, moments.position_mean, moments.position_m2),
         (g, gnew, moments.gradient_mean, moments.gradient_m2))
        for i in axes(before,1)
            source, target = view(before,i,:), view(after,i,:)
            all(k -> _same_frame_value(source[k], target[k]), eachindex(weights)) && continue
            mapped = _map_joint_marginal(source, target, weights, means[i], m2s[i], exact)
            means[i], m2s[i] = mapped.mean, mapped.m2
            isfinite(mapped.mean) && isfinite(mapped.m2) || return false
        end
    end
    if exact
        candidates = OnlineReparametrizer(_indexed_map(reparametrizer(lpdf)))
        _seed_candidates!(candidates, lpdf, qnew, gnew)
        s.candidates = candidates
    else
        scores = _anchor_scores(s.candidates, lpdf, qnew, gnew)
        _transport_candidates!(s.candidates, previous_scores, scores, weights)
    end
    s.moments = moments
    copyto!(q,qnew)
    copyto!(g,gnew)
    true
end

# The denominator of the two variances is common to all candidates. Do
# not let a collapsed coordinate, underflow or a nonfinite score win.
function _continuous_loss(fit)
    a, b = fit.m2_position, fit.m2_gradient
    isfinite(fit.mean_position) && isfinite(fit.mean_gradient) && a > 0 && b > 0 || return Inf
    sqrt(a) * sqrt(b)
end

# History alone must not move a control on a tree whose scorer reports
# identical positions and gradients at every c (e.g. at a scale floor).
function _distinguishes_candidates(tree)
    reference = nothing
    for (_, f) in tree.pairs
        all(isfinite, (f.mean_position, f.mean_gradient, f.m2_position, f.m2_gradient)) || continue
        if isnothing(reference)
            reference = f
        elseif !(_same_proxy(f.mean_position, reference.mean_position) &&
                 _same_proxy(f.mean_gradient, reference.mean_gradient) &&
                 _same_proxy(f.m2_position, reference.m2_position) &&
                 _same_proxy(f.m2_gradient, reference.m2_gradient))
            return true
        end
    end
    false
end

function _continuous_control(curve, tree, current)
    OnlineStatsBase.nobs(curve) >= 3 && _distinguishes_candidates(tree) || return current
    grid = curve.pairs
    best, second, winner = Inf, Inf, 0
    for (i, (_, fit)) in enumerate(grid)
        value = _continuous_loss(fit)
        if value < best
            second, best, winner = best, value, i
        elseif value < second
            second = value
        end
    end
    # A single usable point or a tied minimum gives no unique preference.
    isfinite(second) && !isapprox(best, second; rtol=32eps(Float64)) || return current
    c = first(grid[winner]).c
    1 < winner < length(grid) || return c
    left = _continuous_loss(last(grid[winner-1])) - best
    right = _continuous_loss(last(grid[winner+1])) - best
    isfinite(left) && isfinite(right) || return c
    # Vertex of the parabola through the winner and its two neighbours.
    # Normalize first so even two large finite differences cannot overflow.
    m = max(left, right)
    offset = (left/m - right/m) / (left/m + right/m)
    c + offset / (2 * (length(grid) - 1))
end

function _limited_control(c, target, rate)
    isfinite(rate) || return c
    proposal = oftype(c, target)
    abs(proposal - c) * rate <= 1 && return proposal
    proposal = oftype(c, c + copysign(inv(rate), target - c))
    # Rounding to the stored control type can cross the chart limit.
    abs(proposal - c) * rate <= 1 && return proposal
    proposal > c ? prevfloat(proposal) : nextfloat(proposal)
end

# The current point and history change frame together. A rejection still
# counts the completed tree, including its candidate evidence in the old frame.
function _joint_fit!(s, current, lpdf, point, scale; initializing=false)
    ir = reparametrizer(lpdf)
    prior_weight = initializing ? 0. : 1.
    moved = false
    if !isempty(s.candidates.pairs)
        model = Ref{Union{Nothing,Vector{Float64}}}(nothing)
        next = copy(_indexed_map(ir).pairs)
        for (j, (idx, rule)) in enumerate(next)
            curve = last(s.candidates.pairs[j])
            tree = last(current.pairs[j])
            c = rule.source.c
            target = _continuous_control(curve, tree, c)
            target == c && continue
            rate = abs(Float64(last(_direct_joint_args(ir, model, rule, idx, point.q, point.∇ℓq))))
            proposal = _limited_control(c, target, rate)
            proposal == c && continue
            next[j] = idx => Reparametrization(rule.target, PartiallyCentered(proposal), rule.args...)
            moved = true
        end
    end
    if moved
        old = snapshot_reparametrization(ir)
        q, g, weights = _anchor_sample(s.anchors)
        previous_scores = initializing ? nothing : _anchor_scores(s.candidates, lpdf, q, g)
        try
            copyto!(_indexed_map(ir).pairs, next)
            _synchronize_scoring!(lpdf)
            proposed_point, failure = _checked_centering_point(lpdf, old, point)
            if isnothing(failure) && !_transport_joint_history!(s, lpdf, old, previous_scores, q, g, weights)
                failure = (; reason="a historical anchor could not be transported", fields=(;))
            end
            if !isnothing(failure)
                _restore_reparametrization!(ir, old)
                _synchronize_scoring!(lpdf)
                @warn "Rejected continuous centering update: $(failure.reason)" failure.fields...
                moved = false
            else
                point = proposed_point
            end
        catch
            _restore_reparametrization!(ir, old)
            _synchronize_scoring!(lpdf)
            rethrow()
        end
    end
    # Even a custom proxy only selects c. The diagonal always belongs to
    # the actual source coordinates and gradients seen by the integrator.
    _continuous_scales!(scale, s.moments, s.initial_scale, prior_weight, scale)
    point, moved
end

function _initialize_continuous!(leaves, lpdf, point, scale, ensemble)
    s = leaves.schedule
    s.initial_scale .= scale
    isnothing(ensemble) && return point
    P, G = ensemble.positions, ensemble.gradients
    s.supplied = size(P,2)
    for (q, g) in zip(eachcol(P), eachcol(G))
        OnlineStatsBase.fit!(s.moments, q, g)
    end
    if isempty(s.candidates.pairs)
        _continuous_scales!(scale, s.moments, s.initial_scale, 0., scale)
        s.initial_scale .= scale
        return point
    end
    _seed_candidates!(s.candidates, lpdf, P, G)
    s.anchors = _FrameAnchors(Matrix{Float64}(P), Matrix{Float64}(G), ones(s.supplied), 0., s.supplied, 0)
    point, _ = _joint_fit!(s, s.candidates, lpdf, point, scale; initializing=true)
    s.initial_scale .= scale
    n = min(_JOINT_ANCHORS, s.supplied)
    cols = n == 1 ? [1] : round.(Int, range(1, s.supplied; length=n))
    a = _FrameAnchors(length(scale), n + _JOINT_ANCHORS)
    a.seeds = n
    a.weights[1:n] .= s.supplied/n
    a.q[:,1:n] .= view(s.anchors.q,:,cols)
    a.g[:,1:n] .= view(s.anchors.g,:,cols)
    s.anchors = a
    point
end

function _begin_centering_tree!(leaves::_JointLeaves, state)
    if isnothing(leaves.schedule.frozen_after) && state.current_transition_counter >= state.stepsize_adaptation_limit
        leaves.schedule.frozen_after = state.total_transition_counter - 1
    end
    reset!(leaves)
end
# No stale halo survives an installation. Collect the diagnostic halo once
# the chain is sampling in its final frame; continuous fitting needs no replay.
_record_halo(leaves) = true
_record_halo(leaves::_JointLeaves) = !isnothing(leaves.schedule.frozen_after)
record_nonlinear!(::NonlinearRecorder, lpdf, ::_JointLeaves, stepsize) = nothing

function _update_centering!(state, leaves::_JointLeaves, trajectory_stepsize)
    s = leaves.schedule
    scale = state.scale_options.diagonal.diag
    weight = _trajectory_weight(state.nonlinear_recorder.trajectory_weighting, trajectory_stepsize)
    # With unit tree weights and no initializer, tree i has mass i/t
    # after tree t. The horizon grows while early transients lose influence.
    n = s.trees + s.supplied
    if n > 0
        decay = n / (n + 1)
        _forget!(s.moments, decay)
        _scale_mass!(s.candidates, decay)
        s.anchors.weights .*= decay
        s.anchors.live_weight *= decay
    end
    tree = leaves.prefix
    weight == 1 || _scale_mass!(tree, weight)
    _mark_group!(tree.candidates)
    _merge_scale_moments!(s.moments, tree.moments)
    _merge_nonlinear!(s.candidates, tree.candidates, nothing)
    isempty(s.candidates.pairs) || _anchor_point!(s.anchors, state.position_and_gradient, weight)
    old_log_scale = sum(log, scale)
    state.position_and_gradient, moved = _joint_fit!(s, tree.candidates, parent(state.recording_lpdf),
                                                     state.position_and_gradient, scale)
    s.trees += 1
    moved && push!(s.installations, state.total_transition_counter)
    # Rescale dual averaging's anchor and both log steps. Its count and
    # acceptance-error history continue across changes to the Hamiltonian.
    shift = (old_log_scale - sum(log, scale)) / length(scale)
    a = state.stepsize_state
    state.stepsize_state = DynamicHMC.DualAveragingState(
        a.μ+shift, a.m, a.H̄, a.logϵ+shift, a.logϵ̄+shift)
    state.stepsize = DynamicHMC.current_ϵ(state.stepsize_state)
end
function _centering_checkpoint(leaves::_JointLeaves)
    s = leaves.schedule
    (; continuous_centering=(; s.candidates, s.moments, s.initial_scale, s.anchors,
        s.adapt_controls, s.trees, s.supplied, s.installations, s.frozen_after))
end
function _centering_result(leaves::_JointLeaves)
    s = leaves.schedule
    (; centering_schedule=:continuous, centering_installations=copy(s.installations),
       centering_frozen_after=s.frozen_after, adaptation_trees=s.trees, initializer_rows=s.supplied)
end

# Capture paired source-frame positions and gradients before finalization maps
# the public posterior positions to model coordinates. An interrupted warm-up
# with no retained draws can still hand its current point to an initializer.
_centering_handoff(leaves, state) = (;)
function _centering_handoff(::_JointLeaves, state)
    ir = reparametrizer(state.lpdf)
    point = state.position_and_gradient
    recorder = state.recording_lpdf
    frozen = !isnothing(recorder.leaves.schedule.frozen_after)
    ensemble = if _indexed_map(ir) isa IndexedReparametrization && isempty(_indexed_map(ir).chains) &&
                  all(p -> first(p) isa Integer && last(p) isa Reparametrization && last(p).source isa PartiallyCentered, _indexed_map(ir).pairs)
        retained = !isempty(recorder.posterior_position)
        positions = retained ? Matrix(recorder.posterior_position) : reshape(copy(point.q),:,1)
        gradients = retained ? Matrix(recorder.posterior_gradient) : reshape(copy(point.∇ℓq),:,1)
        (; positions, gradients, source_indices=Int[first(p) for p in _indexed_map(ir).pairs],
           source_controls=[last(p).source.c for p in _indexed_map(ir).pairs])
    end
    init = (; position=copy(point.q), squared_scale=abs2.(state.scale_options.diagonal.diag))
    (; centering_handoff=(; init, ensemble, stepsize=state.stepsize, frozen,
                           reparam_sources=reparam_sources(state.lpdf)))
end
