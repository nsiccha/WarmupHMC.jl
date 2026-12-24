@testitem "progress labels stay compact" setup=[WarmupHMCSharedFixtures] begin
    using Test, WarmupHMC, LinearAlgebra, Random
    using LogDensityProblems
    const DynamicHMC = WarmupHMC.DynamicHMC
    const Pathfinder = WarmupHMC.Pathfinder

# Focused invocation from the package root (test environment instantiates per
# .github/workflows/test.yml; `@run_package_tests` from `-e` mis-discovers, so
# pass the root explicitly):
# julia --startup-file=no --project=test -e 'using TestItemRunner;
# TestItemRunner.run_tests(pwd(); filter=ti->endswith(ti.filename, "progress_rendering.jl"))'

# The "active transformation" progress label renders the active scale through
# `short_string`. A factor type with no method fell through to `string` of the
# whole d×d matrix — after `f210206` switched the Pathfinder scale to a dense
# Cholesky factor, that was ~2.7M characters at d = 400, on every render.
label(L) = string(WarmupHMC.ActiveTransformation(
    DynamicHMC.GaussianKineticEnergy(WarmupHMC.MatrixFactorization(L, L'),
                                     WarmupHMC.MatrixInverse(L')),
    [1.0, 2.0]))

@testset "every init scale renders in O(1) characters" begin
    d = 200
    target = DiagGaussian(zeros(d), exp.(range(-1, 1, length = d)))
    fit = Pathfinder.pathfinder(target; rng = Xoshiro(1), ndraws = 10, progress = false)
    Σ = fit.fit_distribution.Σ
    @test Σ isa Pathfinder.WoodburyPDMat
    dense = Matrix(Σ)
    for (name, sq) in (("Pathfinder Woodbury", Σ), ("dense matrix", dense),
                       ("diagonal", Diagonal(diag(dense))))
        s = label(WarmupHMC._initial_pathfinder_scale(sq, d))
        @test length(s) < 200
        @test !occursin("0.0 0.0", s)
    end
    # A Pathfinder init keeps the low-rank factor and its `Pathfinder(k)` label;
    # only a caller-supplied dense matrix gets the dense Cholesky label.
    @test startswith(label(WarmupHMC._initial_pathfinder_scale(Σ, d)), "Pathfinder(")
    @test !occursin("dense", label(WarmupHMC._initial_pathfinder_scale(Σ, d)))
    @test startswith(label(WarmupHMC._initial_pathfinder_scale(dense, d)), "Pathfinder(dense, d = $d)")
    # The adaptive and diagonal options keep their existing labels.
    adaptive = WarmupHMC.MatrixFactorization(WarmupHMC.SuccessiveReflections(d), Diagonal(ones(d)))
    @test startswith(label(adaptive), "Adaptive(")
end
end

@testitem "warm-up restarts are visible on the chain progress bar" setup=[WarmupHMCSharedFixtures] begin
    using WarmupHMC, Random, Test

    target = DiagGaussian(zeros(3), [0.5, 1.0, 2.0])
    start = (; position=zeros(3), squared_scale=ones(3))
    settings = (; n_draws=100, stepsize_adaptation_limit=10, n_evaluations=40,
                 variance_cond_target=1.0, max_divergent_fraction=1.0)
    for mode in (:single, :multi, :completion)
        snapshots = Channel{Tuple{Int,String}}(128)
        function inspect_window(state, stage)
            if stage === :window && state.current_transition_counter == 0
                put!(snapshots, (state.outer_counter, _Treebars.render_text(state.progress)))
            end
            return false
        end
        root = _Treebars.with_progress(:state; description="probe") do progress
            kwargs = (; settings..., progress, callback=inspect_window)
            if mode === :single
                adaptive_warmup_mcmc(Xoshiro(1), target; init=start, kwargs...)
            elseif mode === :multi
                adaptive_warmup_mcmc(Xoshiro.(1:2), target; init=fill(start, 2), kwargs...)
            else
                completion_warmup_mcmc(Xoshiro.(1:2), target; init=fill(start, 2),
                    stuck_stepsize_ratio=Inf, max_admitted_divergent_fraction=1.0,
                    max_admitted_log_mass_gap=Inf, kwargs...)
            end
            progress
        end
        close(snapshots)
        chains = mode === :single ? ["MCMC"] : ["MCMC.1", "MCMC.2"]
        seen = Set{String}()
        for (window, tree) in snapshots
            chain_line = first(split(tree, '\n'))
            names = filter(name -> occursin("$name (0/110)", chain_line), chains)
            @test length(names) == 1
            union!(seen, names)
            @test occursin("warm-up restarted after window $window", chain_line)
            @test count("metric refit:", tree) == 1
            @test occursin("window $window,", tree)
            @test occursin("losses diagonal ", tree)
            @test occursin("one-sided limits", tree)
            @test occursin("awaiting tuning transition", tree)
        end
        @test seen == Set(chains)
        final_tree = _Treebars.render_text(root)
        for name in chains
            @test count("$name (110/110)", final_tree) == 1
        end
        @test occursin("divergent:", final_tree)
        @test occursin("steps per retained draw", final_tree)
        @test !occursin("warm-up restarted", final_tree)
        @test !occursin("✗", final_tree)
    end
end

@testitem "refit reporting preserves transitions and retained costs" setup=[WarmupHMCSharedFixtures] begin
    using Random, Test, WarmupHMC

    target = KinkedGaussian([0.5, 2.0], [1.0 0.0; -1.0 0.0], zeros(2), 0.2)
    settings = (; init=(; position=zeros(2), squared_scale=ones(2)), n_draws=20,
        stepsize_adaptation_limit=4, n_evaluations=24, variance_cond_target=1.0,
        max_divergent_fraction=1.0, monitor_ess=false, max_reflections=0)
    silent = adaptive_warmup_mcmc(Xoshiro(91), target; settings...)
    shown = _Treebars.with_progress(:state; description="cost probe") do progress
        result = adaptive_warmup_mcmc(Xoshiro(91), target; progress, settings...)
        tree = _Treebars.render_text(progress)
        @test count("metric refit:", tree) == 1
        @test occursin("(0 reflections)", tree)
        n = size(result.posterior_position, 2)
        rate = _Treebars.short_string(result.sampling_evaluation_counter / n)
        @test occursin("$rate steps per retained draw", tree)
        result
    end
    @test shown.posterior_position == silent.posterior_position
    @test shown.total_evaluation_counter == silent.total_evaluation_counter
    @test shown.sampling_evaluation_counter == silent.sampling_evaluation_counter
    @test shown.active_transformation == silent.active_transformation
    @test shown.stepsize == silent.stepsize
end

@testitem "progress rates count from a resume" setup=[WarmupHMCSharedFixtures] begin
    using Test, WarmupHMC, Random, Serialization

    target = DiagGaussian(zeros(2), [1.0, 2.0])
    # `chain` as it stands `seconds` after its start, with `n` transitions and
    # `10n` evaluations since then. The label reads the clock, so compiling it
    # counts too: `seconds` is long enough for that not to show in two digits.
    function labels(chain, n, seconds)
        chain.total_transition_counter += n
        chain.total_evaluation_counter += 10n
        progress = CaptureProgress()
        shown = (; (k => getproperty(chain, k) for k in propertynames(chain))...,
            start_time=time_ns() - round(UInt64, 1e9 * seconds))
        WarmupHMC._transition_progress!(progress, nothing, shown)
        seen = Dict(p for p in progress.seen if p isa Pair)
        string(seen[:total_transition_counter]), string(seen[:total_evaluation_counter])
    end
    rate(n) = "($(_Treebars.short_string(n)) / s)"
    init = (; position=zeros(2), squared_scale=ones(2))

    @testset "adaptive" begin
        mktempdir() do dir
            result = adaptive_warmup_mcmc(Xoshiro(1), target; init, n_draws=100, checkpoint_dir=dir)
            payload = deserialize(joinpath(dir, "cp_latest.jls"))
            state = WarmupHMC.restore_state(payload, target, nothing; n_draws=200)
            before = state.total_transition_counter
            @test before > 100
            transitions, evaluations = labels(state, 50_000, 10_000)
            # The total is the whole run's; the rate is this call's.
            @test startswith(transitions, "$(before + 50_000),")
            @test occursin(" 50000 since the resume", transitions)
            @test occursin(rate(5.0), transitions)
            @test occursin(rate(50.0), evaluations)
        end
    end

    @testset "cooperative" begin
        mktempdir() do dir
            cooperative_warmup_mcmc(Xoshiro(3), target; init, n_chains=2, n_draws=60, checkpoint_dir=dir)
            # The whole-run file is older here: it was last written at initialization.
            payload = deserialize(joinpath(dir, "chain_1", "cp_latest.jls"))
            chain = WarmupHMC._restore_coop_chain(payload, target,
                (; n_draws=60, stepsize_adaptation_limit=50, monitor_ess=false);
                progress=nothing, adapt_centering=false, geometry_current=true)
            @test payload.total_transition_counter > 60
            transitions, evaluations = labels(chain, 50_000, 10_000)
            @test occursin(rate(5.0), transitions)
            @test occursin(rate(50.0), evaluations)
        end
    end

    @testset "a fresh run's label is unchanged" begin
        @test string(WarmupHMC.Speed(100, UInt64(10^10))) == "100 in 10 seconds (10 / s)"
    end
end
