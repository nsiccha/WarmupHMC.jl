@testitem "Continuous centering carries frame-dependent history, uses cached gradients, and replays" begin
    using WarmupHMC, Random, Enzyme, DifferentiationInterface, LogDensityProblems, Statistics, LinearAlgebra
    include(joinpath(@__DIR__, "checkpoint_cases.jl"))
    using .AdaptiveCheckpointCases: latest, stop_after
    const W = WarmupHMC
    const LDP = LogDensityProblems
    struct JointFunnel
        calls::Base.RefValue{Int}
        reject::Base.RefValue{Bool}
    end
    Base.deepcopy_internal(p::JointFunnel, ::IdDict) = p
    LDP.dimension(::JointFunnel) = 4
    LDP.capabilities(::Type{JointFunnel}) = LDP.LogDensityOrder{1}()
    function LDP.logdensity_and_gradient(p::JointFunnel, q)
        p.calls[] += 1
        p.reject[] && return (-Inf, fill(NaN, 4))
        v, x, y, spectator = q
        s = exp(-v)
        t = (x^2 + y^2)*s
        -v^2/2 - t/2 - v - spectator^2/18, [-v + t/2 - 1, -x*s, -y*s, -spectator/9]
    end
    make_rules() = IndexedReparametrization([i => Reparametrization(
        PartiallyCentered(1.), PartiallyCentered(0.45), 0., q -> q[1]/2) for i in 2:3])
    # The second cell's score also depends on the first cell's installed
    # source. First cell defers to the generic scalar map.
    plan(sync!) = CandidateScoringPlan((ir,q,g) -> (ir.pairs[1].second.source.c,q,g),
        (f,j,i,r,c) -> j == 1 ? nothing : (0., f[2][i] + c.c*f[1]*f[2][1],
                                                   f[3][i] + c.c*f[1]*f[3][1]); synchronize! = sync!)
    function problem(; reject_moves=false)
        model = JointFunnel(Ref(0), Ref(false))
        sync! = ir -> model.reject[] = reject_moves && any(p -> last(p).source.c != 0.45, ir.pairs)
        ReparametrizedProblem(make_rules(), model, AutoEnzyme(); scoring_plan=plan(sync!))
    end
    p = problem()
    rng = Xoshiro(719)
    P = randn(rng,4,64)
    P[4,:] .*= 3
    G = reduce(hcat, [last(LDP.logdensity_and_gradient(p, collect(q))) for q in eachcol(P)])
    ensemble = (; positions=P, gradients=G, source_controls=[0.45,0.45])
    savedP, savedG = copy(P), copy(G)
    cfg = (; init=(; position=[0.3,-0.4,0.2,0.1], squared_scale=ones(4)),
            n_draws=18, stepsize_adaptation_limit=24, n_evaluations=30,
            max_tree_depth=5, max_divergent_fraction=1., recording_target=8)
    mktempdir() do root
        full, partial = joinpath(root,"full"), joinpath(root,"partial")
        live = problem()
        result = completion_warmup_mcmc([Xoshiro(3)], live; cfg..., centering_schedule=:continuous,
                    centering_initial_ensemble=ensemble, checkpoint_dir=full)
        r = only(result.results)
        @test r.initializer_rows == size(P,2)
        @test r.adaptation_trees == r.centering_frozen_after == 23
        counter = only(result.completion.chains)
        @test counter.gradient_calls == live.problem.calls[]
        @test counter.gradient_calls == counter.initialization_gradient_calls + counter.total_evaluation_counter +
                                       length(r.centering_installations) + counter.n_warmup_windows
        @test P == savedP && G == savedG
        # At initialization every cached row was available for exact transport.
        dir = joinpath(full,"chain_1")
        cp0 = W.deserialize(joinpath(dir,"cp_init.jls"))
        h = cp0.continuous_centering
        @test h.trees == 0 && h.supplied == size(P,2)
        controls = [last(pair).c for pair in cp0.reparam_sources]
        # The seed already selects the first effect's noncentred endpoint.
        # At that endpoint the second scorer is identical at every c. No
        # adapting tree should install another chart on this trajectory.
        @test controls[1] == 0.
        @test isempty(r.centering_installations)
        @test r.centering_handoff.ensemble.source_controls == controls
        @test all(0 .<= controls .<= 1)
        @test !hasproperty(h, :information)
        newp = problem()
        W.restore_reparam_sources!(newp, cp0.reparam_sources)
        qnew, gnew = similar(P), similar(G)
        W._jointly_transport_halo!(newp, W.reparametrizer(p), P, G, qnew, gnew)
        @test gnew[1,:] != G[1,:]  # gradient of the unchanged shared parent
        @test h.moments.gradient_m2[1] ≈ var(gnew[1,:]) * (size(P,2)-1)
        @test h.moments.gradient_m2[4] ≈ var(G[4,:]) * (size(P,2)-1)
        @test h.moments.position_m2[4] ≈ var(P[4,:]) * (size(P,2)-1)
        # The second scorer reads the first child's installed control.
        # All candidate moments must match a replay in that frame. Its
        # proxy must never replace the actual diagonal metric evidence.
        for (candidate, f) in last(h.candidates.pairs[2]).pairs
            x = qnew[3,:] .+ candidate.c*controls[1] .* qnew[1,:]
            g = gnew[3,:] .+ candidate.c*controls[1] .* gnew[1,:]
            @test f.groups == h.supplied
            @test f.mean_position ≈ mean(x)
            @test f.mean_gradient ≈ mean(g)
            @test W._continuous_loss(f) ≈ std(x)*std(g)*(h.supplied-1)
        end
        @test cp0.scale_options.diagonal.diag[3] ≈ sqrt(std(qnew[3,:]) / std(gnew[3,:]))
        expected = sqrt(std(P[4,:]) / std(G[4,:]))
        @test cp0.scale_options.diagonal.diag[4] ≈ expected
        @test last(LDP.logdensity_and_gradient(newp, cp0.position_and_gradient.q)) ≈ cp0.position_and_gradient.∇ℓq
        transferred = r.centering_handoff
        @test transferred.frozen && transferred.stepsize == r.stepsize
        @test transferred.ensemble.source_indices == [2,3]
        next_problem = problem()
        W.restore_reparam_sources!(next_problem, transferred.reparam_sources)
        for (i,(q,g)) in enumerate(zip(eachcol(transferred.ensemble.positions), eachcol(transferred.ensemble.gradients)))
            @test last(W.reparametrizer(next_problem)(collect(q))) ≈ r.posterior_position[:,i]
            @test last(LDP.logdensity_and_gradient(next_problem, collect(q))) ≈ g
        end
        restarted = adaptive_warmup_mcmc(Xoshiro(27), next_problem; cfg..., init=transferred.init,
            centering_schedule=:continuous, centering_initial_ensemble=transferred.ensemble,
            stepsize_adaptation_limit=4, n_draws=2)
        @test restarted.initializer_rows == cfg.n_draws
        # Interrupt before the freeze and resume without re-supplying rows.
        adaptive_warmup_mcmc(Xoshiro(3), problem(); cfg..., centering_schedule=:continuous,
            centering_initial_ensemble=ensemble, checkpoint_dir=partial, stop_requested=stop_after(10))
        cp = latest(partial)
        @test 0 < cp.continuous_centering.trees < cfg.stepsize_adaptation_limit
        @test cp.stepsize_state.m == cp.current_transition_counter + 1
        nt = cp.continuous_centering.trees
        rows = size(P,2)
        retained_seed_mass = rows^2/(rows+nt)
        expected_weight = retained_seed_mass + sum(rows+1:rows+nt)/(rows+nt)
        history = cp.continuous_centering
        @test history.moments.weight ≈ expected_weight
        @test sum(history.anchors.weights[1:history.anchors.seeds]) ≈ retained_seed_mass
        for (_, curve) in history.candidates.pairs, (_, fit) in curve.pairs
            @test fit.weight ≈ expected_weight
            @test fit.weight2 ≈ history.moments.weight2
            @test fit.groups == rows+nt
        end
        # Legacy checkpoints had the installed controls in reparam_sources
        # and a normal-equation matrix, without any candidate observations.
        legacy = merge(Base.structdiff(history, NamedTuple{(:candidates,)}),
            (; parameters=zeros(4,2), information=zeros(4,4,2)))
        prior = problem()
        W.restore_reparam_sources!(prior, cp.reparam_sources)
        recovered = W._continuous_leaves(prior, true, :halo, legacy).schedule
        @test W.reparam_sources(prior) == cp.reparam_sources
        @test recovered.moments.weight == history.moments.weight
        @test recovered.trees == nt
        @test W.OnlineStatsBase.nobs(recovered.candidates) == 0
        # Identical anchors, different historical sufficient statistics.
        # Shared-parent moments and the dependent cell must still distinguish
        # the two histories after an installation. The spectator is invariant.
        function transport_history(factor)
            oldp = problem()
            W.restore_reparam_sources!(oldp, cp.reparam_sources)
            s = W._continuous_leaves(oldp, true, :halo, deepcopy(cp.continuous_centering)).schedule
            s.moments.gradient_m2[1] *= factor
            f = last(last(s.candidates.pairs[2]).pairs[6])
            f.m2_position *= factor
            q, g, w = W._anchor_sample(s.anchors)
            previous = W._anchor_scores(s.candidates, oldp, q, g)
            newp = problem()
            next = (0.73, 0.26)
            W.restore_reparam_sources!(newp, [i=>PartiallyCentered(next[j]) for (j,(i,_)) in enumerate(cp.reparam_sources)])
            @test W._transport_joint_history!(s, newp, W.reparametrizer(oldp), previous, q, g, w)
            @test s.moments.gradient_m2[4] == cp.continuous_centering.moments.gradient_m2[4]
            s.moments.gradient_m2[1], f.m2_position
        end
        v1, m1 = transport_history(1.)
        v3, m3 = transport_history(3.)
        @test v3 ≈ 3v1
        @test m3 ≈ 3m1
        @test !isapprox(m1, last(last(history.candidates.pairs[2]).pairs[6]).m2_position)
        @test_throws ArgumentError adaptive_warmup_mcmc(Xoshiro(8), problem(); cfg...,
            checkpoint_dir=partial, resume=true, nonlinear_evidence=:linear_pool)
        resumed = adaptive_warmup_mcmc(Xoshiro(8), problem(); cfg..., checkpoint_dir=partial, resume=true)
        uninterrupted = adaptive_warmup_mcmc(Xoshiro(3), problem(); cfg..., centering_schedule=:continuous,
                                              centering_initial_ensemble=ensemble)
        @test resumed.posterior_position == uninterrupted.posterior_position
        @test resumed.stepsize == uninterrupted.stepsize
        @test resumed.scale_options.diagonal.diag == uninterrupted.scale_options.diagonal.diag
        @test resumed.centering_installations == uninterrupted.centering_installations
        @test resumed.initializer_rows == size(P,2)
        @test_throws ArgumentError adaptive_warmup_mcmc(Xoshiro(1), problem(); cfg...,
            centering_schedule=:continuous, centering_initial_ensemble=merge(ensemble,(;source_controls=[0.,0.])),
            checkpoint_dir=partial, overwrite=true)
        @test latest(partial).total_transition_counter == cfg.stepsize_adaptation_limit + cfg.n_draws
        fixed = joinpath(root,"fixed")
        fixedkw = (; centering_schedule=:continuous, nonlinear_adapt=false,
                     nonlinear_trajectory_weighting=:stepsize, centering_initial_ensemble=ensemble)
        fixed_full = adaptive_warmup_mcmc(Xoshiro(11), problem(); cfg..., fixedkw...)
        adaptive_warmup_mcmc(Xoshiro(11), problem(); cfg..., fixedkw..., checkpoint_dir=fixed,
                             stop_requested=stop_after(10))
        cp = latest(fixed)
        fixed_nt = cp.continuous_centering.trees
        seed_mass = rows^2/(rows+fixed_nt)
        @test cp.continuous_centering.moments.weight > seed_mass
        @test cp.continuous_centering.moments.weight != seed_mass + sum(rows+1:rows+fixed_nt)/(rows+fixed_nt)
        fixed_resumed = adaptive_warmup_mcmc(Xoshiro(10), problem(); cfg..., checkpoint_dir=fixed, resume=true)
        @test isempty(fixed_resumed.centering_installations)
        @test fixed_resumed.posterior_position == fixed_full.posterior_position
        @test fixed_resumed.scale_options.diagonal.diag == fixed_full.scale_options.diagonal.diag
        rejecting = problem(; reject_moves=true)
        rejectdir = joinpath(root,"rejection")
        rejected = adaptive_warmup_mcmc(Xoshiro(31), rejecting; cfg..., centering_schedule=:continuous,
            centering_initial_ensemble=ensemble, checkpoint_dir=rejectdir, stop_requested=stop_after(4))
        cp = latest(rejectdir)
        @test isempty(rejected.centering_installations) && !rejecting.problem.reject[]
        @test [last(pair).c for pair in cp.reparam_sources] == ensemble.source_controls
        @test W.OnlineStatsBase.nobs(cp.continuous_centering.candidates) == rows + cp.continuous_centering.trees
        @test cp.position_and_gradient.∇ℓq ≈ last(LDP.logdensity_and_gradient(rejecting, cp.position_and_gradient.q))
        approx = W._map_joint_marginal([1.,2.,3.], [-1.,-3.,-5.], ones(3), 12., 17., false)
        @test approx.mean ≈ -23. && approx.m2 ≈ 68.
        # The direct scorer sees the actual source position and score at the
        # installed control. A single-start chain must fit the means and
        # inverse mass to that evidence, even when both children share a parent.
        function fits_installed_moments(target, name)
            dir = joinpath(root, name)
            adaptive_warmup_mcmc(Xoshiro(31), target; cfg..., centering_schedule=:continuous,
                checkpoint_dir=dir, stop_requested=stop_after(10))
            saved = latest(dir)
            live = saved.continuous_centering
            @test live.trees > 0 && live.supplied == 0 && !isempty(live.installations)
            for (j, (idx, _)) in enumerate(make_rules().pairs)
                m = live.moments
                prior = live.initial_scale[idx]^2
                mass = sqrt((m.position_m2[idx] + prior) / (m.gradient_m2[idx] + inv(prior)))
                @test first(live.installations) >= 3
                @test saved.scale_options.diagonal.diag[idx]^2 ≈ mass
            end
        end
        direct = ReparametrizedProblem(make_rules(), JointFunnel(Ref(0), Ref(false)), AutoEnzyme())
        fits_installed_moments(direct, "direct")
        # A custom scorer that reports the chart's own coordinate and gradient at
        # the installed control is the same evidence, so it gets the same fit.
        # Its four-parameter log mass grew without bound on a 935-coordinate
        # hierarchical model and took the step size with it.
        passthrough = CandidateScoringPlan((ir,q,g) -> nothing, (f,j,i,r,c) -> nothing)
        fits_installed_moments(ReparametrizedProblem(make_rules(), JointFunnel(Ref(0), Ref(false)), AutoEnzyme();
            scoring_plan=passthrough), "passthrough")
        fits_installed_moments(problem(), "proxy")
    end
end

@testitem "Continuous control selection interpolates finite evidence and limits chart changes" begin
    using WarmupHMC
    const W = WarmupHMC
    function curve(loss, groups=3)
        grid = W.OnlineReparametrizer(PartiallyCentered(0.45))
        for (c, f) in grid.pairs
            f.groups = groups
            f.weight = f.weight2 = groups
            f.m2_position = loss(c.c)^2
            f.m2_gradient = 1.
        end
        grid
    end
    parabola(c) = 1 + (c - .37)^2
    fit = curve(parabola)
    choose(a, b=a) = W._continuous_control(a, b, .45)
    @test choose(fit) ≈ .37
    @test choose(curve(parabola, 2)) == .45
    @test choose(curve(c -> 1+c)) == 0.
    @test choose(curve(c -> 2-c)) == 1.
    @test choose(curve(c -> 1.)) == .45
    @test choose(curve(c -> 1+min(c, 1-c))) == .45
    @test choose(curve(c -> NaN)) == .45
    @test choose(curve(c -> c == .5 ? 1. : Inf)) == .45
    @test choose(curve(c -> c == 0. ? NaN : parabola(c))) ≈ .37
    @test choose(curve(c -> c == .3 ? Inf : parabola(c))) == .4
    @test choose(curve(c -> c == 0. ? 0. : parabola(c))) ≈ .37
    # A floored scorer cannot distinguish the candidates on the current
    # tree. Earlier evidence must not carry a control across a steep chart.
    @test choose(fit, curve(c -> 1. + 1e-12c, 1)) == .45
    # Rounding an admissible Float64 target to Float32 can overshoot.
    @test W._limited_control(0f0, .1, 10.) == prevfloat(.1f0)
    rate = 122.17775996561852
    for T in (Float32, Float64), (a,b) in ((0.,.8),(.95,.1))
        limited = W._limited_control(T(a), b, rate)
        @test limited isa T
        @test abs(limited - T(a))*rate <= 1
        @test abs(limited - T(a))*rate ≈ 1 atol=1e-5
        @test W._limited_control(T(a), b, 0.) == T(b)
        @test W._limited_control(T(a), b, Inf) == T(a)
    end
end

@testitem "Continuous moments match a weighted replay and the constant-scale covariance identity" begin
    using WarmupHMC, Random, Statistics, LogDensityProblems
    const W = WarmupHMC
    struct Uncalled end
    LogDensityProblems.dimension(::Uncalled) = 2
    ir = IndexedReparametrization([2 => Reparametrization(
        PartiallyCentered(1.), PartiallyCentered(0.), q -> q[1], 0.)])
    p = ReparametrizedProblem(ir, Uncalled())
    live = W._continuous_leaves(p, true, :halo, nothing)
    acc = live.schedule.candidates
    # Two equal-energy leaves per tree, followed by a failed doubling
    # that must contribute neither its points nor its group count.
    rng = Xoshiro(19)
    m, noise, g = randn(rng, 12), randn(rng, 12), randn(rng, 12)
    z = noise .- .34 .* m
    for t in 1:6
        W.reset!(live)
        for k in (2t-1, 2t, 1, 2)
            node = (; Q=(; q=[m[k],z[k]], ∇ℓq=[0.,g[k]]))
            W._observe_trajectory_leaf!(live, p, node, 0.)
        end
        W.finalize_leaf_weights!(live, 1)
        t > 1 && W._scale_mass!(acc, (t-1)/t)
        W._mark_group!(live.prefix.candidates)
        W._merge_nonlinear!(acc, live.prefix.candidates, nothing)
    end
    # DynamicHMC always switches to the second leaf at equal energies.
    w = collect(1:6) ./ 6
    m, z, g = m[2:2:end], z[2:2:end], g[2:2:end]
    center(x) = x .- sum(w .* x)/sum(w)
    scatter(x, y=x) = sum(w .* center(x) .* center(y))
    for (c,f) in last(only(acc.pairs)).pairs
        @test f.groups == 6
        @test f.weight ≈ sum(w)
        @test f.weight2 ≈ sum(abs2,w)
        @test f.m2_position ≈ scatter(z) + 2 * c.c * scatter(z,m) + c.c^2*scatter(m)
        @test f.m2_gradient ≈ scatter(g)
        @test W._continuous_loss(f) ≈ sqrt(scatter(z .+ c.c .* m)*scatter(g))
    end
    # Unit scale, noise orthogonal to the location. The continuous minimum
    # is exactly -cov(z,m)/var(m). Interpolation is applied to L, not L².
    m0 = [-1., -1., 1., 1.]
    e = [-1., 1., -1., 1.]
    z0 = e .- .37 .* m0
    P, G = stack([m0,z0]; dims=1), stack([zeros(4),e]; dims=1)
    W.reset!(acc)
    W._seed_candidates!(acc, p, P, G)
    grid = last(only(acc.pairs))
    optimum = -cov(z0,m0)/var(m0)
    @test optimum ≈ .37
    @test W._continuous_control(grid, grid, 0.) ≈ optimum atol=1e-4
end

@testitem "Continuous anchors score nested direct candidates in the model frame" begin
    using WarmupHMC, Random
    const W = WarmupHMC
    location(i) = q -> q[i]
    ir = IndexedReparametrization([
        2 => Reparametrization(PartiallyCentered(1.), PartiallyCentered(.25), location(1), 0.35),
        3 => Reparametrization(PartiallyCentered(1.), PartiallyCentered(.7), location(2), -0.2)])
    problem = ReparametrizedProblem(ir, nothing)
    rng = Xoshiro(19)
    for T in (Float32, Float64)
        P, G = randn(rng, T, 3, 9), randn(rng, T, 3, 9)
        curves = W.OnlineReparametrizer(ir)
        scores = W._anchor_scores(curves, problem, P, G)
        for (j,(idx, rule)) in enumerate(ir.pairs), k in axes(P,2)
            q, g = P[:,k], G[:,k]
            parents = last(ir(q))
            for (i,(c,_)) in enumerate(last(curves.pairs[j]).pairs)
                _, x, s = W.reparam(c, rule.source, q[idx], g[idx], parents[idx-1], last(rule.args))
                @test scores.x[k,i,j] ≈ x
                @test scores.score[k,i,j] ≈ s
            end
        end
    end
end

@testitem "Inactive continuous adaptation uses the diagonal algorithm for plain and fixed targets" begin
    using WarmupHMC, Random, LogDensityProblems
    include(joinpath(@__DIR__, "checkpoint_cases.jl"))
    using .AdaptiveCheckpointCases: Banana, CONFIG
    cfg = merge(CONFIG,(;centering_schedule=:continuous, max_divergent_fraction=1.))
    plain(flag) = adaptive_warmup_mcmc(Xoshiro(450), Banana(); cfg..., nonlinear_adapt=flag)
    a, b = plain(true), plain(false)
    @test a.posterior_position == b.posterior_position
    @test a.stepsize == b.stepsize
    @test a.active_transformation == :diagonal
    @test a.scale_options.diagonal.diag != ones(2)
    @test isempty(a.centering_installations) && a.initializer_rows == 0
end
