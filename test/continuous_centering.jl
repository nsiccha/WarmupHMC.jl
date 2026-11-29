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
        @test !isempty(r.centering_installations)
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
        @test h.parameters[1,:] != ensemble.source_controls
        @test all(0 .<= h.parameters[1,:] .<= 1)
        newp = problem()
        W.restore_reparam_sources!(newp, cp0.reparam_sources)
        qnew, gnew = similar(P), similar(G)
        W._jointly_transport_halo!(newp, W.reparametrizer(p), P, G, qnew, gnew)
        @test gnew[1,:] != G[1,:]  # gradient of the unchanged shared parent
        @test h.moments.gradient_m2[1] ≈ var(gnew[1,:]) * (size(P,2)-1)
        @test h.moments.gradient_m2[4] ≈ var(G[4,:]) * (size(P,2)-1)
        @test h.moments.position_m2[4] ≈ var(P[4,:]) * (size(P,2)-1)
        # The second scorer reads the first child's installed control. Check its
        # offsets and GN matrix against a batch calculation in the new chart.
        c1, c2 = h.parameters[1,:]
        x = qnew[3,:] .+ c2*c1 .* qnew[1,:]
        g = gnew[3,:] .+ c2*c1 .* gnew[1,:]
        x̄, ḡ = mean(x), mean(g)
        @test h.parameters[2:3,2] ≈ [x̄, ḡ]
        k = exp(-h.parameters[4,2]/2)
        H = Matrix{Float64}(I,4,4)
        for i in eachindex(x)
            jx = [c1*qnew[1,i]*k, -k, 0., -(x[i]-x̄)*k/2]
            jg = [c1*gnew[1,i]/k, 0., -1/k, (g[i]-ḡ)/(2k)]
            H .+= jx*jx' + jg*jg'
        end
        @test h.information[:,:,2] ≈ H
        expected = sqrt(std(P[4,:]) / std(G[4,:]))
        @test cp0.scale_options.diagonal.diag[4] ≈ expected
        @test last(LDP.logdensity_and_gradient(newp, cp0.position_and_gradient.q)) ≈ cp0.position_and_gradient.∇ℓq
        @test all(j -> isposdef(Symmetric(h.information[:,:,j])), 1:2)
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
        decay = exp2(-1/W._DEFAULT_CONTINUOUS_HALF_LIFE)
        nt = cp.continuous_centering.trees
        @test cp.continuous_centering.moments.weight ≈ size(P,2)*decay^nt + sum(decay^i for i in 0:nt-1)
        @test sum(cp.continuous_centering.anchors.weights[1:cp.continuous_centering.anchors.seeds]) ≈ size(P,2)*decay^nt
        # Identical anchors, different historical sufficient statistics.
        # Shared-parent moments and the dependent cell must still distinguish
        # the two histories after an installation. The spectator is invariant.
        function transport_history(factor)
            oldp = problem()
            W.restore_reparam_sources!(oldp, cp.reparam_sources)
            s = W._continuous_leaves(oldp, true, :halo, deepcopy(cp.continuous_centering)).schedule
            s.moments.gradient_m2[1] *= factor
            info = copy(s.information)
            info[:,:,2] .*= factor
            next = copy(s.parameters)
            next[1,:] .= (0.73, 0.26)
            q, g, w = W._anchor_sample(s.anchors)
            previous = W._anchor_scores(next, oldp, q, g)
            newp = problem()
            W.restore_reparam_sources!(newp, [i=>PartiallyCentered(next[1,j]) for (j,(i,_)) in enumerate(cp.reparam_sources)])
            @test W._transport_joint_history!(s, next, info, newp, W.reparametrizer(oldp), previous, q, g, w)
            @test s.moments.gradient_m2[4] == cp.continuous_centering.moments.gradient_m2[4]
            s.moments.gradient_m2[1], info[:,:,2]
        end
        v1, H1 = transport_history(1.)
        v3, H3 = transport_history(3.)
        @test v3 ≈ 3v1
        @test H3 ≈ 3H1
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
        @test cp.continuous_centering.moments.weight > size(P,2)*decay^fixed_nt
        @test cp.continuous_centering.moments.weight != size(P,2)*decay^fixed_nt + sum(decay^i for i in 0:fixed_nt-1)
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
        @test cp.continuous_centering.parameters[1,:] == ensemble.source_controls
        @test cp.position_and_gradient.∇ℓq ≈ last(LDP.logdensity_and_gradient(rejecting, cp.position_and_gradient.q))
        approx = W._map_joint_marginal([1.,2.,3.], [-1.,-3.,-5.], ones(3), 12., 17., false)
        @test approx.mean ≈ -23. && approx.m2 ≈ 68.
        # The direct scorer sees the actual source position and score at the
        # installed control. A single-start chain must fit the offsets and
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
                @test live.parameters[2:3,j] ≈ [m.position_mean[idx], m.gradient_mean[idx]]
                @test exp(live.parameters[4,j]) ≈ mass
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
        # A scorer that supplies another proxy for a cell keeps the
        # four-parameter fit for that cell, and the generic map for the others.
        proxy = problem()
        at = (; q=cfg.init.position, ∇ℓq=last(LDP.logdensity_and_gradient(proxy, cfg.init.position)))
        scorer = W.candidate_scoring_plan(proxy)
        @test W._installed_frame_cells(scorer, proxy, at, trues(2)) == [true, false]
        @test W._installed_frame_cells(scorer, proxy, at, [false, true]) == [false, false]
        @test W._installed_frame_cells(W.candidate_scoring_plan(direct), direct, at, trues(2)) == trues(2)
        # The control's bound cuts its step. The offsets and log mass then take
        # the step that belongs to the control change actually made: they
        # minimize the same quadratic model with the control held at the bound.
        H = [4.0 1.5 -0.5 2.0; 1.5 3.0 0.2 0.4; -0.5 0.2 2.0 0.3; 2.0 0.4 0.3 5.0]
        θ, slope = [0.1, 0.3, -0.2, 0.5], [3.0, 0.5, -0.4, 1.0]
        model(d) = dot(slope, d) + dot(d, H*d)/2
        uncut = -(H \ slope)
        @test isposdef(H) && uncut[1] < -θ[1] && abs(uncut[4]) < 1
        step = W._joint_step(θ, H, slope) .- θ
        @test step[1] == -θ[1]
        @test step[2:4] ≈ -(H[2:4,2:4] \ (slope[2:4] .+ H[2:4,1] .* step[1]))
        # The rule before 0.3.29 kept the uncut step's offsets and log mass.
        @test model(step) < model(vcat(step[1], uncut[2:4]))
        @test W._joint_step([0.5, 0.3, -0.2, 0.5], H, 0.1 .* slope) ≈ [0.5, 0.3, -0.2, 0.5] .- H \ (0.1 .* slope)
    end
end

@testitem "A continuous control moves only on evidence about it, by at most a unit chart change" begin
    using WarmupHMC, LinearAlgebra
    const W = WarmupHMC
    # Recorded on a 935-coordinate hierarchical model (BayesianRegressionModels,
    # three HSGP terms): one high-frequency HSGP weight at tree 4 of a chain.
    # Its log scale is ℓ = −122.18, at or below the scorer's floor, so the scorer
    # scores every candidate in the non-centred frame. Trees 1 and 2, at a
    # shorter length scale, left information that couples the control to the
    # position offset. This tree's information on the control is 7e-20.
    θ = [0.0, -0.16862013256192016, 0.1686201325619186, -4.464054451868629]
    H = [171.59172111000044 -592.5821166501187 -0.0005464856281937407 1.1224110985806013;
         -592.5821166501187 3148.708778213103 0.0 -257.8008643991172;
         -0.0005464856281937407 0.0 1.0026698858481276 -0.00021810627309361833;
         1.1224110985806013 -257.8008643991172 -0.00021810627309361833 60.45594952689142]
    h = [7.041086270368066e-20 -5.226270500207542e-22 -6.934853296174165e-26 2.941810190145612e-22;
         -5.226270500207542e-22 86.83888036681357 0.0 28.822753235488666;
         -6.934853296174165e-26 0.0 0.01151557914814122 0.0038221438916369956;
         2.941810190145612e-22 28.822753235488666 0.0038221438916369956 9.567848701808161]
    grad = [-5.882059166473781e-22, -57.64550647097733, 0.007644287783273991, -19.130622961856876]
    ℓ = -122.17775996561852
    fitted = H + h
    # Before 0.3.30 the fit took this step: the coupling moved the control by
    # 0.80, a rescaling of the chart by e^−98, and the chain's step size fell
    # to 1e-16 within 16 transitions.
    unbounded = W._joint_step(θ, fitted, grad) .- θ
    @test unbounded[1] ≈ 0.80 atol=1e-3
    # The tree carries no evidence on the control, so the cell is left as it is.
    @test W._uninformative_control(h, H)
    @test W._uninformative_control(zero(h), H)
    @test !W._uninformative_control(1e-6 .* H, H)
    @test !W._uninformative_control(h, zero(H))
    # A step on evidence rescales the chart by at most a factor e, along the
    # same direction, and its log-mass change stays within the unit bound.
    bounded = W._joint_step(θ, fitted, grad; chart_rate=abs(ℓ)) .- θ
    @test abs(bounded[1] * ℓ) ≈ 1
    @test bounded ≈ unbounded .* (bounded[1] / unbounded[1])
    @test abs(bounded[4]) < 1
    # A step inside both bounds is unchanged.
    small = 1e-3 .* grad
    @test abs((W._joint_step(θ, fitted, small) .- θ)[1] * ℓ) < 1
    @test W._joint_step(θ, fitted, small; chart_rate=abs(ℓ)) == W._joint_step(θ, fitted, small)
end

@testitem "A cached direct batch evaluates each candidate in the original source frame" begin
    using WarmupHMC, Random
    const W = WarmupHMC
    # The second cell reads the first cell after it has been mapped to model space.
    calls = Ref(0)
    location(i) = q -> (calls[] += 1; q[i])
    ir = IndexedReparametrization([
        2 => Reparametrization(PartiallyCentered(1.), PartiallyCentered(.25), location(1), 0.35),
        3 => Reparametrization(PartiallyCentered(1.), PartiallyCentered(.7), location(2), -0.2)])
    problem = ReparametrizedProblem(ir, nothing)
    rng = Xoshiro(19)
    for T in (Float32, Float64)
        P, G = randn(rng, T, 3, 9), randn(rng, T, 3, 9)
        rows = W._batch_model_positions(W.candidate_scoring_plan(problem), ir, P)
        for j in eachindex(ir.pairs)
            profile = W._batch_cell_profile(rows, problem, j, P, G)
            for c in (0., .38, 1.)
                reads = calls[]
                cached = profile(c)
                @test calls[] == reads
                reference = W._batch_profile(problem, j, P, G, c)
                @test all(k -> isequal(getfield(cached,k), getfield(reference,k)), fieldnames(typeof(cached)))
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
