@testitem "Checkpoints map dropped draws with the centering they were sampled under" setup=[WarmupHMCSharedFixtures] begin
    using Test, WarmupHMC, Random, Serialization, LogDensityProblems
    using DifferentiationInterface, Enzyme
    const W = WarmupHMC

    # A restart drops its draws and THEN refits the centering, and the checkpoint is
    # written after both. So a payload's `dropped_posterior_position` was sampled
    # under the controls in force BEFORE the restart, while its `reparam_sources`
    # holds the ones the restart installed. Mapping the dropped draws with
    # `reparam_sources` raises nothing and returns plausible, wrong model
    # coordinates (snag dropped-draws-ba-c26572c6). The payload therefore records
    # their own controls, `dropped_reparam_sources`, and `back_transform` uses them.
    #
    # GROUND TRUTH WITHOUT A THRESHOLD TO TUNE. The inner densities below log every
    # MODEL-frame point they are evaluated at. A retained draw is always one of
    # those points, so a dropped draw mapped with the right controls is a logged
    # point to rounding, and one mapped with the wrong controls is not.
    SEEN::Vector{Vector{Float64}} = Vector{Float64}[]
    seen!(y) = (push!(SEEN, collect(Float64, y)); nothing)
    # Largest max-norm distance from a column of `draws` to its nearest logged point.
    worst_miss(draws::AbstractMatrix) = maximum(eachcol(draws)) do column
        minimum(point -> maximum(abs, point .- column), SEEN)
    end
    worst_miss(position::AbstractVector) = worst_miss(reshape(position, :, 1))
    # What a reader gets by applying a payload's `reparam_sources` to positions
    # itself, the mapping `back_transform` made for dropped draws before the key.
    with_current_controls(p, lpdf, positions) = begin
        ir = W._back_transform_reparametrizer(p, lpdf, size(positions, 1))
        reduce(hcat, [last(ir(collect(column))) for column in eachcol(positions)])
    end
    without_key(p) = Base.structdiff(p, (; dropped_reparam_sources=nothing))

    # Neal's funnel in MODEL coordinates: v ~ N(0, 3²), x_i ~ N(0, exp(v)).
    struct LoggedFunnel end
    LogDensityProblems.dimension(::LoggedFunnel) = 3
    LogDensityProblems.capabilities(::Type{LoggedFunnel}) = LogDensityProblems.LogDensityOrder{1}()
    LogDensityProblems.logdensity(p::LoggedFunnel, y) = first(LogDensityProblems.logdensity_and_gradient(p, y))
    function LogDensityProblems.logdensity_and_gradient(::LoggedFunnel, y)
        seen!(y)
        v = y[1]; x = @view y[2:end]; e = exp(-v)
        (-v^2 / 18 - sum(abs2, x) * e / 2 - v, [-v / 9 + sum(abs2, x) * e / 2 - 1; -x .* e])
    end
    half_v(y) = y[1] / 2
    # Each x_i has location 0 and log-scale v/2; `c` is the source centering.
    funnel(c) = ReparametrizedProblem(
        IndexedReparametrization([i => Reparametrization(
            PartiallyCentered(1.0), PartiallyCentered(c), 0.0, half_v) for i in 2:3]),
        LoggedFunnel(), AutoEnzyme())
    funnel_config = (; n_evaluations=64, stepsize_adaptation_limit=8, recording_target=64,
        max_tree_depth=6, monitor_ess=false, progress=nothing,
        init=(; position=[0.3, -0.2, 0.4], squared_scale=ones(3)))
    adaptive_payloads(dir) = [deserialize(joinpath(dir, "cp_init.jls"));
        [deserialize(joinpath(dir, "cp_window_$n.jls")) for n in 1:count(startswith("cp_window_"), readdir(dir))]]


    # Standard normal in MODEL coordinates; coordinate 2 has log-scale x[1].
    struct LoggedGaussian end
    LogDensityProblems.dimension(::LoggedGaussian) = 2
    LogDensityProblems.capabilities(::Type{LoggedGaussian}) = LogDensityProblems.LogDensityOrder{1}()
    LogDensityProblems.logdensity(p::LoggedGaussian, y) = first(LogDensityProblems.logdensity_and_gradient(p, y))
    function LogDensityProblems.logdensity_and_gradient(::LoggedGaussian, y)
        seen!(y)
        (-sum(abs2, y) / 2, -collect(Float64, y))
    end
    # Keep the first fit so that the later joint batch restart actually
    # drops production draws sampled under the constructed c = 0.
    function scorer()
        calls = Ref(0)
        WindowSelectionPlan() do ir, q, g
            calls[] += 1
            calls[] == 2 || return false
            W.restore_reparam_controls!(ir, [2 => PartiallyCentered(0.3)])
            true
        end
    end
    first_coordinate(x) = x[1]
    gaussian() = ReparametrizedProblem(
        IndexedReparametrization([2 => Reparametrization(
            PartiallyCentered(0.0), PartiallyCentered(0.0), 0.0, first_coordinate)]),
        LoggedGaussian(), AutoEnzyme(); scoring_plan=scorer())

    @test !isnothing(Base.get_extension(WarmupHMC, :WarmupHMCEnzymeExt))

    @testset "adaptive: a restart that refits the centering" begin
        empty!(SEEN)
        dir = mktempdir()
        adaptive_warmup_mcmc(Xoshiro(17), funnel(1.0); funnel_config..., n_draws=400, checkpoint_dir=dir)
        payloads = adaptive_payloads(dir)
        # Every checkpoint, whatever it has been through: both of its draw
        # matrices map onto points the model was evaluated at.
        for p in payloads
            isempty(p.dropped_posterior_position) ||
                @test worst_miss(W.back_transform(p, funnel(1.0), p.dropped_posterior_position)) < 1e-9
            isempty(p.posterior_position) ||
                @test worst_miss(W.back_transform(p, funnel(1.0), p.posterior_position)) < 1e-9
            @test worst_miss(W.back_transform(p, funnel(1.0), p.position_and_gradient.q)) < 1e-9
        end
        # The windows whose restart dropped draws AND moved the centering. Without
        # one, nothing below would tell the two sets of controls apart.
        refits = [n for n in 2:length(payloads) if
            size(payloads[n].dropped_posterior_position, 2) > 1 &&
            payloads[n].dropped_posterior_position != payloads[n-1].dropped_posterior_position &&
            payloads[n].reparam_sources != payloads[n-1].reparam_sources]
        @test !isempty(refits)
        for n in refits
            p, before = payloads[n], payloads[n-1]
            dropped, q = p.dropped_posterior_position, p.position_and_gradient.q
            @test isempty(p.posterior_position)
            @test p.dropped_reparam_sources == before.reparam_sources
            @test p.dropped_reparam_sources != p.reparam_sources
            # The hazard itself: the payload's current controls are not these draws'.
            @test worst_miss(with_current_controls(p, funnel(1.0), dropped)) > 1e-3
            mapped = W.back_transform(p, funnel(1.0), dropped)
            # A selection of columns, a view and a single column are recognized too.
            columns = unique(round.(Int, range(1, size(dropped, 2); length=5)))
            @test W.back_transform(p, funnel(1.0), dropped[:, columns]) == mapped[:, columns]
            @test W.back_transform(p, funnel(1.0), view(dropped, :, columns)) == mapped[:, columns]
            @test W.back_transform(p, funnel(1.0), dropped[:, 1]) == mapped[:, 1]
            # The current point was moved into the new coordinates: the same model
            # point as the last dropped draw, under the other controls.
            @test q != dropped[:, end]
            @test W.back_transform(p, funnel(1.0), q) ≈ mapped[:, end]
            # No single mapping fits dropped draws together with the current point.
            @test_throws ArgumentError W.back_transform(p, funnel(1.0), hcat(dropped[:, 1], q))
            # The controls stay with the draws: in every later checkpoint that still
            # carries them, and through a resume.
            for later in payloads[n+1:end]
                later.dropped_posterior_position == dropped || break
                @test later.dropped_reparam_sources == p.dropped_reparam_sources
                @test W.back_transform(later, funnel(1.0), later.dropped_posterior_position) == mapped
            end
            resumed = W.checkpoint_payload(W.restore_state(p, funnel(1.0), nothing; n_draws=400))
            @test resumed.dropped_reparam_sources == p.dropped_reparam_sources
            @test resumed.dropped_posterior_position == dropped

            # A checkpoint written before the key existed cannot say which controls
            # its dropped draws were sampled under, and its current point has moved:
            # refused, never mapped with the controls that happen to be there.
            legacy = without_key(p)
            @test_throws ArgumentError W.back_transform(legacy, funnel(1.0), dropped)
            @test_throws ArgumentError W.back_transform(legacy, funnel(1.0), dropped[:, columns])
            @test W.back_transform(legacy, funnel(1.0), q) == W.back_transform(p, funnel(1.0), q)
            # The checkpoint written before the restart does hold their controls.
            @test W.back_transform(without_key(before), funnel(1.0), dropped) == mapped
            # A resume from such a checkpoint keeps them unmappable instead of
            # recording controls it never saw.
            relic = W.checkpoint_payload(W.restore_state(legacy, funnel(1.0), nothing; n_draws=400))
            @test isnothing(relic.dropped_reparam_sources)
            @test_throws ArgumentError W.back_transform(relic, funnel(1.0), relic.dropped_posterior_position)
        end
    end

    @testset "adaptive: restarts that leave the centering alone" begin
        # `nonlinear_adapt=false` pins the centering at the constructed c = 0.3, so
        # every restart keeps it and the two sets of controls are the same.
        empty!(SEEN)
        dir = mktempdir()
        adaptive_warmup_mcmc(Xoshiro(5), funnel(0.3); funnel_config..., n_draws=120,
            variance_cond_target=1.0, nonlinear_adapt=false, checkpoint_dir=dir)
        payloads = adaptive_payloads(dir)
        restarts = [p for p in payloads if !isempty(p.dropped_posterior_position) && isempty(p.posterior_position)]
        @test !isempty(restarts)
        for p in restarts
            dropped = p.dropped_posterior_position
            @test p.dropped_reparam_sources == p.reparam_sources
            mapped = W.back_transform(p, funnel(0.3), dropped)
            @test worst_miss(mapped) < 1e-9
            @test mapped == with_current_controls(p, funnel(0.3), dropped)
            # Without the key, the unmoved current point is what shows that this
            # restart kept the controls, so an earlier checkpoint still reads.
            @test p.position_and_gradient.q == dropped[:, end]
            @test W.back_transform(without_key(p), funnel(0.3), dropped) == mapped
        end
        # Once the chain has moved on, a checkpoint without the key no longer shows
        # that, and its dropped draws are refused; its own draws still map.
        final = last(payloads)
        @test !isempty(final.posterior_position) && !isempty(final.dropped_posterior_position)
        @test worst_miss(W.back_transform(final, funnel(0.3), final.dropped_posterior_position)) < 1e-9
        @test_throws ArgumentError W.back_transform(without_key(final), funnel(0.3), final.dropped_posterior_position)
        @test worst_miss(W.back_transform(without_key(final), funnel(0.3), final.posterior_position)) < 1e-9
    end

    @testset "cooperative: the pooled refit runs before the restart drops the draws" begin
        empty!(SEEN)
        dir = mktempdir()
        out = cooperative_warmup_mcmc(Xoshiro(21), gaussian(); n_chains=2, n_cores=1, n_evaluations=128,
            n_draws=200, recording_target=19, max_tree_depth=3, restart_threshold=0.0,
            stepsize_adaptation_limit=2, init=(; position=[0.1, -0.1], squared_scale=ones(2)),
            nonlinear_evidence=:linear_pool, nonlinear_trajectory_weighting=:stepsize,
            nonlinear_good_leaf_threshold=-2.0, checkpoint_dir=dir)
        @test out.stop_reason === :n_draws
        @test all(r -> r.accounting.centering_check === :kept, out.results)
        constructed = W.reparam_sources(gaussian())
        refits = 0
        for chain in 1:2
            chain_dir = joinpath(dir, "chain_$chain")
            for n in 1:count(startswith("cp_window_"), readdir(chain_dir))
                p = deserialize(joinpath(chain_dir, "cp_window_$n.jls"))
                dropped = p.dropped_posterior_position
                isempty(dropped) && continue
                @test worst_miss(W.back_transform(p, gaussian(), dropped)) < 1e-9
                p.dropped_reparam_sources == p.reparam_sources && continue
                # Dropped at the batch end whose refit left the constructed controls.
                refits += 1
                @test p.dropped_reparam_sources == constructed
                @test worst_miss(with_current_controls(p, gaussian(), dropped)) > 1e-3
                @test_throws ArgumentError W.back_transform(without_key(p), gaussian(), dropped)
            end
        end
        @test refits > 0
        # The whole-run file `resume=true` reads carries the key for every chain.
        saved = deserialize(joinpath(dir, "run_latest.jls"))
        @test all(p -> haskey(p, :dropped_reparam_sources), saved.chains)
    end
end
