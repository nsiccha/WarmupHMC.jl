@testitem "Fixed geometry with step-size calibration" setup=[WarmupHMCSharedFixtures] begin
    using Test, WarmupHMC, Random, LinearAlgebra, Serialization, LogDensityProblems
    include(joinpath(@__DIR__, "checkpoint_cases.jl"))
    using .AdaptiveCheckpointCases: Banana, stop_after, latest, same
    const WH = WarmupHMC
    config = (; n_draws=60, n_evaluations=16, recording_target=32,
        stepsize_adaptation_limit=12, max_tree_depth=5, monitor_ess=true)
    reflections = WH.SuccessiveReflections(2)
    push!(reflections.idxs, [1, 2])
    push!(reflections.reflections, normalize([1.0, 2.0]))
    structured = WH.MatrixFactorization(reflections, Diagonal([0.6, 1.4]))
    @testset "factor $(typeof(L))" for L in (structured, [0.6 0.2; -0.1 1.4])
    initial = (; position=[0.4, -0.2], scale=L)
    # Native expressions deliberately have no element indexing. These runs
    # would fail if initialization formed a dense factor or covariance.
    action(A) = [A * [1.0, 0.0] A * [0.0, 1.0]]
    active(s) = s.scale_options[s.active_transformation]
    snapshot(p) = merge(Base.structdiff(p, (; scale_options=nothing)), (; active_scale=action(active(p))))
    expected = action(L)
    original_position = copy(initial.position)
    original_reflections = deepcopy(reflections.reflections)

    @testset "structure, ownership, windows and retained epoch" begin
        for scale in (Diagonal([0.6, 1.4]), L,
                WH.MatrixFactorization(WH._initial_supplied_scale(L, 2), Diagonal([0.8, 1.2])))
            seen = NamedTuple[]
            result = adaptive_warmup_mcmc(Xoshiro(123), Banana(); config...,
                adaptation=:stepsize, init=(; initial.position, scale), variance_cond_target=1.0,
                callback=(s, stage) -> begin
                    push!(seen, (; stage, factor=action(active(s)), s.current_transition_counter, s.stepsize))
                    @test !s.nonlinear_adapt
                    false
                end)
            @test length(seen) > 2
            @test all(x -> x.factor == action(scale), seen)
            @test issorted(getproperty.(seen, :current_transition_counter))
            @test result.adaptation === :stepsize
            @test size(result.posterior_position, 2) == config.n_draws
            @test result.sampling_evaluation_counter < result.total_evaluation_counter
            @test isempty(result.scale_changes)
            @test result.linear_metric_fallbacks == 0
            @test all(x -> x.stepsize == result.stepsize,
                filter(x -> x.current_transition_counter >= config.stepsize_adaptation_limit, seen))
            @test active(result).m1 !== scale
        end
        @test initial.position == original_position
        @test reflections.reflections == original_reflections
        @test action(L) == expected
        @test structured.m2.diag == [0.6, 1.4]
        @test_throws DimensionMismatch WH.initialize_mcmc(Banana(), (; initial.position, scale=ones(3)))
        @test_throws ArgumentError WH.initialize_mcmc(Banana(), (; initial.position, scale=[1.0, 0.0]))
    end

    @testset "interrupted replay and immutable resume policy" begin
        mktempdir() do root
            full, sliced = joinpath(root, "full"), joinpath(root, "sliced")
            reference = adaptive_warmup_mcmc(Xoshiro(123), Banana(); config..., init=initial,
                adaptation=:stepsize, checkpoint_dir=full)
            result = adaptive_warmup_mcmc(Xoshiro(123), Banana(); config..., init=initial,
                adaptation=:stepsize, checkpoint_dir=sliced, stop_requested=stop_after(3))
            @test latest(sliced).window_in_progress
            @test deserialize(joinpath(sliced, "cp_init.jls")).schema_version == 6
            @test latest(sliced).schema_version == 7
            before = read(joinpath(sliced, "cp_latest.jls"))
            @test_throws ArgumentError adaptive_warmup_mcmc(Xoshiro(1), Banana(); config...,
                checkpoint_dir=sliced, resume=true, adaptation=:all)
            @test read(joinpath(sliced, "cp_latest.jls")) == before
            attempts = 0
            while latest(sliced).n_samples < config.n_draws && attempts < 100
                result = adaptive_warmup_mcmc(Xoshiro(999), Banana(); config...,
                    checkpoint_dir=sliced, resume=true, stop_requested=stop_after(3))
                attempts += 1
            end
            @test 1 < attempts < 100
            @test result.posterior_position == reference.posterior_position
            @test result.posterior_gradient == reference.posterior_gradient
            @test same(snapshot(latest(sliced)), snapshot(latest(full)))
            @test result.adaptation === :stepsize
        end
    end

    @testset "health restarts and halving keep the factor" begin
        mktempdir() do dir
            adaptive_warmup_mcmc(Xoshiro(123), Banana(); config..., init=initial,
                adaptation=:stepsize, checkpoint_dir=dir)
            payload = latest(dir)
            for gate in (:divergence, :rise, :halving)
                state = WH.restore_state(deepcopy(payload), Banana(), nothing;
                    n_draws=config.n_draws, stepsize_adaptation_limit=config.stepsize_adaptation_limit,
                    max_divergent_fraction=gate === :divergence ? 0.0 : 1.0,
                    max_log_density_rise=gate === :rise ? 1.0 : Inf,
                    divergence_tolerance=gate === :halving ? 0.0 : 1.0)
                old_energy = state.kinetic_energy
                old_factor = active(state)
                old_step = state.stepsize
                state.n_divergent_samples = state.n_samples
                gate === :rise && (state.posterior_log_density .= range(-100.0, 0.0; length=state.n_samples))
                WH._finish_outer_iteration!(state)
                @test state.n_samples == 0
                @test active(state) === old_factor
                @test state.kinetic_energy === old_energy
                @test action(active(state)) == expected
                @test size(state.dropped_posterior_position, 2) == config.n_draws
                @test state.sampling_evaluation_counter == 0
                if gate === :halving
                    @test state.stepsize == old_step / 2
                    @test state.stepsize_halvings == 1
                    @test state.current_transition_counter == config.stepsize_adaptation_limit
                else
                    @test state.current_transition_counter == 0
                    @test state.divergence_gate_restarts + state.rising_gate_restarts == 1
                end
                restored = WH.restore_state(deepcopy(WH.checkpoint_payload(state)), Banana(), nothing;
                    n_draws=config.n_draws, stepsize_adaptation_limit=config.stepsize_adaptation_limit)
                @test restored.adaptation === :stepsize
                @test action(active(restored)) == expected
                while restored.n_samples < config.n_draws
                    WH.run_outer_iteration!(restored)
                end
                @test action(active(restored)) == expected
                @test restored.current_transition_counter > config.stepsize_adaptation_limit
            end
        end
    end

    @testset "completion, admission, unfinished and terminal resume" begin
        mktempdir() do dir
            rngs() = [Xoshiro(123), Xoshiro(124)]
            inits = [initial, (; initial.position, scale=Diagonal([0.9, 1.1]))]
            err = try
                completion_warmup_mcmc(rngs(), Banana(); config..., init=inits,
                    adaptation=:stepsize, checkpoint_dir=dir, callback=(s, stage) -> stage === :init)
            catch e
                e
            end
            @test err isa WH.CompletionQuorumError
            files = readdir(joinpath(dir, "completion_attempts"))
            @test_throws ArgumentError completion_warmup_mcmc(rngs(), Banana(); config...,
                checkpoint_dir=dir, resume=true, adaptation=:all)
            @test readdir(joinpath(dir, "completion_attempts")) == files
            # A slot with no saved state inherits the run's fixed policy too.
            rm(joinpath(dir, "chain_2"); recursive=true)
            out = completion_warmup_mcmc(rngs(), Banana(); config..., init=inits, checkpoint_dir=dir, resume=true)
            @test out.completion.quorum_met
            @test out.completion.completed_chain_indices == [1, 2]
            @test out.completion.adaptation === :stepsize
            @test action(active(out.results[1])) == expected
            @test action(active(out.results[2])) == action(inits[2].scale)
            @test out.completion.gradient_calls > 0
            terminal = read(joinpath(dir, "completion_terminal.jls"))
            reopened = completion_warmup_mcmc(rngs(), Banana(); config..., checkpoint_dir=dir, resume=true)
            @test reopened.results[1].posterior_position == out.results[1].posterior_position
            @test read(joinpath(dir, "completion_terminal.jls")) == terminal
            for conflict in ((; adaptation=:all), (; nonlinear_adapt=true), (; centering_schedule=:continuous))
                @test_throws ArgumentError completion_warmup_mcmc(rngs(), Banana(); config...,
                    checkpoint_dir=dir, resume=true, conflict...)
            end
            @test read(joinpath(dir, "completion_terminal.jls")) == terminal
        end
    end

    @testset "all completion admission checks still apply" begin
        @testset "$gate" for gate in (:stepsize, :divergence, :mass)
            inits = [initial, (; position=[0.5, -0.2], scale=L)]
            # Mass admission requires a reference with at least eight blocks
            # long enough to account for autocorrelation. Sixty draws cannot
            # supply eight sqrt(n)-sized blocks even if they are independent.
            gate_config = merge(config, (; n_draws=gate === :mass ? 1024 : config.n_draws))
            # Inject a finished-chain diagnostic at its observational boundary
            # to exercise admission deterministically, without an expensive
            # rare collapse. The other chain remains the healthy reference.
            callback = (s, stage) -> begin
                if stage === :window && s.n_samples >= gate_config.n_draws && s.position[1] == 0.5
                    gate === :stepsize && (s.stepsize *= 1e-10)
                    gate === :divergence && (s.n_divergent_samples = s.n_samples)
                    gate === :mass && (s.posterior_log_density .-= 10_000)
                end
                false
            end
            err = try
                completion_warmup_mcmc([Xoshiro(123), Xoshiro(124)], Banana(); gate_config...,
                    adaptation=:stepsize, init=inits, callback)
            catch e
                e
            end
            @test err isa WH.CompletionQuorumError
            if err isa WH.CompletionQuorumError
                @test !err.outcome.completion.quorum_met
                @test 2 in err.outcome.completion.stuck_chain_indices
                gate === :mass && @test !isnothing(err.outcome.completion.chains[1].log_mass_se)
            end
        end
    end

    @testset "preflight and adaptive compatibility" begin
        mktempdir() do dir
            sentinel = joinpath(dir, "cp_latest.jls")
            write(sentinel, "untouched")
            for conflict in ((; nonlinear_adapt=true), (; centering_schedule=:continuous),
                             (; centering_schedule=:online), (; scale_centering=true))
                @test_throws ArgumentError adaptive_warmup_mcmc(Xoshiro(1), Banana();
                    adaptation=:stepsize, checkpoint_dir=dir, overwrite=true, conflict...)
                @test read(sentinel, String) == "untouched"
                @test_throws ArgumentError completion_warmup_mcmc([Xoshiro(1)], Banana();
                    adaptation=:stepsize, checkpoint_dir=dir, overwrite=true, conflict...)
                @test read(sentinel, String) == "untouched"
            end
        end
        covariance_init = (; initial.position, squared_scale=[0.36, 1.96])
        a = adaptive_warmup_mcmc(Xoshiro(11), Banana(); config..., init=covariance_init)
        b = adaptive_warmup_mcmc(Xoshiro(11), Banana(); config..., init=covariance_init, adaptation=:all)
        @test a.posterior_position == b.posterior_position
        @test a.stepsize == b.stepsize
        mktempdir() do dir
            adaptive_warmup_mcmc(Xoshiro(11), Banana(); config..., init=covariance_init,
                checkpoint_dir=dir, callback=(s, stage) -> stage === :init)
            old = Base.structdiff(latest(dir), NamedTuple{(:adaptation,)})
            @test WH.restore_state(old, Banana(), nothing).adaptation === :all
            @test_throws ArgumentError WH.restore_state(old, Banana(), nothing; adaptation=:stepsize)
        end
    end
    end # initial factor testset
end

@testitem "Portable dense factors in completion warm-up" setup=[WarmupHMCSharedFixtures] begin
    using Test, WarmupHMC, Random, LinearAlgebra, LogDensityProblems
    struct DenseGaussian end
    LogDensityProblems.dimension(::DenseGaussian) = 3
    LogDensityProblems.capabilities(::Type{DenseGaussian}) = LogDensityProblems.LogDensityOrder{1}()
    LogDensityProblems.logdensity(::DenseGaussian, x) = -sum(abs2, x) / 2
    LogDensityProblems.logdensity_and_gradient(p::DenseGaussian, x) =
        (LogDensityProblems.logdensity(p, x), -x)
    # The portable representation stores columns, including both triangles.
    columns = [[-1.0, 0.4, 0.6], [0.2, 2.0, 0.7], [0.3, 0.5, 3.0]]
    L = hcat(columns...)
    q = [0.3, -0.2, 0.4]
    initial = (; position=q, scale=L)
    owned = WarmupHMC.initialize_mcmc(DenseGaussian(), initial)
    @test owned.position == q && owned.position !== q
    @test owned.scale * [0.7, -0.2, 0.5] == L * [0.7, -0.2, 0.5]
    # The historical covariance choice is still authoritative with both keys.
    both = WarmupHMC.initialize_mcmc(DenseGaussian(), merge(initial, (; squared_scale=ones(3))))
    @test both.squared_scale == Diagonal(ones(3))
    basis = Matrix{Float64}(I, 3, 3)
    action(A) = hcat((A * e for e in eachcol(basis))...)
    seen = Matrix{Float64}[]
    # Completion invokes callbacks concurrently, so keep observations protected.
    guard = ReentrantLock()
    callback = (s, stage) -> begin
        lock(guard) do
            push!(seen, action(s.scale_options[s.active_transformation]))
        end
        false
    end
    result = completion_warmup_mcmc([Xoshiro(123), Xoshiro(124)], DenseGaussian();
        init=[initial, initial], adaptation=:stepsize, n_draws=60, n_evaluations=16,
        recording_target=32, stepsize_adaptation_limit=12, max_tree_depth=5,
        monitor_ess=true, callback)
    @test result.completion.quorum_met
    @test result.completion.completed_chain_indices == [1, 2]
    @test result.completion.gradient_calls > 0
    @test length(seen) > 2
    @test all(==(L), seen)
    for chain in result.results
        @test size(chain.posterior_position, 2) == 60
        @test any(x -> x != q, eachcol(chain.posterior_position))
        @test isempty(chain.scale_changes)
        @test action(chain.scale_options[chain.active_transformation]) == L
    end
    @test L == hcat(columns...)
    @test q == [0.3, -0.2, 0.4]
end

@testitem "Step-size-only warm-up freezes nonlinear controls" setup=[WarmupHMCSharedFixtures] begin
    using Test, WarmupHMC, Random, Serialization, LogDensityProblems
    using DifferentiationInterface, Enzyme
    struct FixedFrameFunnel end
    LogDensityProblems.dimension(::FixedFrameFunnel) = 3
    LogDensityProblems.capabilities(::Type{FixedFrameFunnel}) = LogDensityProblems.LogDensityOrder{1}()
    function LogDensityProblems.logdensity_and_gradient(::FixedFrameFunnel, y)
        v = y[1]; x = @view y[2:end]; e = exp(-v)
        (-v^2 / 18 - sum(abs2, x) * e / 2 - v,
            [-v / 9 + sum(abs2, x) * e / 2 - 1; -x .* e])
    end
    LogDensityProblems.logdensity(p::FixedFrameFunnel, y) = first(LogDensityProblems.logdensity_and_gradient(p, y))
    problem() = ReparametrizedProblem(
        IndexedReparametrization([i => Reparametrization(
            PartiallyCentered(0.4), PartiallyCentered(1.0), 0.0, y -> y[1] / 2) for i in 2:3]),
        FixedFrameFunnel(), AutoEnzyme())
    p = problem()
    sources = deepcopy(WarmupHMC.reparam_sources(p))
    mktempdir() do dir
        result = adaptive_warmup_mcmc(Xoshiro(18), p; n_draws=40, n_evaluations=16,
            stepsize_adaptation_limit=12, recording_target=32, variance_cond_target=1.0,
            init=(; position=[0.3, -0.2, 0.4], scale=ones(3)), adaptation=:stepsize,
            checkpoint_dir=dir, callback=(s, stage) -> begin
                @test WarmupHMC.reparam_sources(s.lpdf) == sources
                false
            end)
        cp = deserialize(joinpath(dir, "cp_latest.jls"))
        @test cp.reparam_sources == sources
        @test WarmupHMC.reparam_sources(p) == sources
        @test result.posterior_position ≈ WarmupHMC.back_transform(cp, problem(), cp.posterior_position)
    end
end
