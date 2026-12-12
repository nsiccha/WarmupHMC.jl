@testitem "cooperative preflight preserves an overwritten run on invalid configuration" begin
    using Random, LogDensityProblems

    # No initialization or transition should run in any of these cases.
    struct UnevaluatedCheckpointTarget end
    LogDensityProblems.dimension(::UnevaluatedCheckpointTarget) = 1
    LogDensityProblems.capabilities(::Type{UnevaluatedCheckpointTarget}) =
        LogDensityProblems.LogDensityOrder{1}()
    LogDensityProblems.logdensity_and_gradient(::UnevaluatedCheckpointTarget, x) =
        error("unexpected density evaluation during preflight")

    invalid = (
        (; max_reflections=-1),
        (; recording_target=0),
        (; n_evaluations=0),
        (; n_chains=0),
        (; rhat_threshold=1.0),
        (; monitor_ess=false, target_ess=10),
        (; init=[[0.0], [1.0]]),
        (; nonlinear_evidence=:invalid),
    )
    for settings in invalid
        mktempdir() do dir
            chain = joinpath(dir, "chain_1")
            mkpath(chain)
            previous = joinpath(chain, "cp_latest.jls")
            manifest = joinpath(dir, "run_manifest.json")
            write(previous, "previous checkpoint")
            write(manifest, "previous manifest")
            kwargs = merge((; n_chains=1, n_draws=1), settings)
            @test_throws ArgumentError cooperative_warmup_mcmc(
                Xoshiro(1), UnevaluatedCheckpointTarget(); checkpoint_dir=dir,
                overwrite=true, kwargs...)
            @test isfile(previous)
            @test isfile(manifest)
            if isfile(previous) && isfile(manifest)
                @test read(previous, String) == "previous checkpoint"
                @test read(manifest, String) == "previous manifest"
            end
        end
    end

    # Positive control for the directory guard: valid settings still refuse an
    # occupied directory unless the caller explicitly requests resume/overwrite.
    mktempdir() do dir
        manifest = joinpath(dir, "run_manifest.json")
        write(manifest, "previous manifest")
        @test_throws "already contains a run" cooperative_warmup_mcmc(
            Xoshiro(1), UnevaluatedCheckpointTarget(); n_chains=1, n_draws=1,
            checkpoint_dir=dir)
        @test read(manifest, String) == "previous manifest"
    end
end

@testitem "adaptive overwrite preserves checkpoints when initialization fails" begin
    using Random, LogDensityProblems

    struct FailingCheckpointTarget end
    LogDensityProblems.dimension(::FailingCheckpointTarget) = 1
    LogDensityProblems.capabilities(::Type{FailingCheckpointTarget}) =
        LogDensityProblems.LogDensityOrder{1}()
    LogDensityProblems.logdensity_and_gradient(::FailingCheckpointTarget, x) =
        error("controlled initialization failure")

    invalid = (
        (; max_divergent_fraction=2.0),
        (; divergence_tolerance=-1.0),
        (; max_log_density_rise=0.0),
        (; linear_restart_source=:invalid),
        (; linear_trajectory_weighting=:invalid),
        (; nonlinear_evidence=:invalid),
        (; init=(; position=[0.0, 0.0], squared_scale=ones(2))),
    )
    for settings in invalid
        mktempdir() do dir
            paths = [joinpath(dir, name) for name in ("cp_init.jls", "cp_latest.jls")]
            foreach(path -> write(path, "previous checkpoint"), paths)
            @test_throws ArgumentError adaptive_warmup_mcmc(
                Xoshiro(1), FailingCheckpointTarget(); checkpoint_dir=dir,
                overwrite=true, settings...)
            @test all(isfile, paths)
            if all(isfile, paths)
                @test all(path -> read(path, String) == "previous checkpoint", paths)
            end
        end
    end

    # A fully configured call can still fail while evaluating its initial
    # position. It must not destroy the previous run either; no transition runs.
    mktempdir() do dir
        path = joinpath(dir, "cp_latest.jls")
        write(path, "previous checkpoint")
        @test_throws "controlled initialization failure" adaptive_warmup_mcmc(
            Xoshiro(1), FailingCheckpointTarget(); checkpoint_dir=dir,
            overwrite=true, init=(; position=[0.0], squared_scale=ones(1)))
        @test isfile(path)
        if isfile(path)
            @test read(path, String) == "previous checkpoint"
        end
        # Without overwrite, the same occupied directory is refused before
        # reaching that deliberately failing initializer.
        @test_throws "already contains" adaptive_warmup_mcmc(
            Xoshiro(1), FailingCheckpointTarget(); checkpoint_dir=dir)
    end
end

@testitem "Checkpoint readers reject a different frame before using retained draws" begin
    using Random, DifferentiationInterface, Enzyme, LogDensityProblems
    include(joinpath(@__DIR__, "checkpoint_cases.jl"))
    using .AdaptiveCheckpointCases: Banana, CONFIG, latest, stop_after
    const W = WarmupHMC

    # Both maps shift every first coordinate by four, leaving the saved
    # densities plausible but wrong if a plain checkpoint passes the guard.
    struct Shift <: W.AbstractReparametrization
        delta::Float64
    end
    W.reparam_controls(s::Shift) = (; delta=s.delta)
    W.InverseFunctions.inverse(s::Shift) = Shift(-s.delta)
    function W.with_logabsdet_jacobian!(y::AbstractVector, s::Shift, x::AbstractVector)
        y[1] = x[1] + s.delta
        (0., y)
    end
    problem(ir) = ReparametrizedProblem(ir, Banana(), AutoEnzyme())
    composed() = problem(ComposedReparametrization(Shift(4.), IndexedReparametrization([])))
    ordered() = problem(OrderedReparametrization(IndexedReparametrization([];
        chains=[MarkovChain(1:1; log_scale=0., offset=-4.)])))
    files(dir) = Dict(joinpath(root, f) => read(joinpath(root, f))
        for (root, _, names) in walkdir(dir) for f in names)
    cfg = merge(CONFIG, (; n_draws=12, monitor_ess=false, nonlinear_adapt=false,
        max_divergent_fraction=1.))
    full = adaptive_warmup_mcmc(Xoshiro(123), Banana(); cfg...)
    @test size(full.posterior_position) == (2, 12)
    @test full.posterior_log_density ≈
        [LogDensityProblems.logdensity(Banana(), q) for q in eachcol(full.posterior_position)]
    checkpoint_dir = mktempdir() do dir
        adaptive_warmup_mcmc(Xoshiro(123), Banana(); cfg..., checkpoint_dir=dir,
            stop_requested=stop_after(5))
        resume(p) = adaptive_warmup_mcmc(Xoshiro(222), p; cfg..., checkpoint_dir=dir, resume=true)
        for complete in (false, true)
            cp = latest(dir)
            @test isempty(cp.reparam_sources)
            @test (size(cp.posterior_position, 2) == 12) == complete
            before = files(dir)
            for p in (composed(), ordered())
                controls = W.reparam_sources(p)
                @test_throws ArgumentError resume(p)
                @test_throws ArgumentError W.back_transform(cp, p, cp.position_and_gradient.q)
                @test_throws ArgumentError W.rescore_warmup_checkpoint(p, cp)
                @test W.reparam_sources(p) == controls
                @test files(dir) == before
            end
            replay = resume(Banana())
            @test replay.posterior_position == full.posterior_position
            @test replay.posterior_log_density == full.posterior_log_density
            @test replay.total_evaluation_counter == full.total_evaluation_counter
        end
        cp = latest(dir)
        empty_map = problem(IndexedReparametrization([]))
        @test W.back_transform(cp, empty_map, cp.posterior_position) == full.posterior_position
        @test resume(empty_map).posterior_position == full.posterior_position
        for p in (ordered(), composed())
            @test_throws ArgumentError W.restore_reparam_sources!(Banana(), W.reparam_sources(p))
        end
        # The streaming reader also accepts older plain payloads with no key.
        legacy = Base.structdiff(cp, (; reparam_sources=nothing))
        p = problem(IndexedReparametrization([2 =>
            Reparametrization(PartiallyCentered(1.), PartiallyCentered(0.), 0., 0.1)]))
        for saved in (cp, legacy)
            before = files(dir)
            @test_throws ArgumentError stream_mcmc(saved, p; path=joinpath(dir, "bad"), n_draws=1)
            @test_throws ArgumentError fixed_kernel_nuts_step(FixedKernelNUTSState(saved), p)
            @test files(dir) == before
        end
        step = fixed_kernel_nuts_step(FixedKernelNUTSState(cp), Banana())
        streamed = stream_mcmc(legacy, Banana(); path=joinpath(dir, "good"), n_draws=1)
        try
            @test step.state.position == streamed.position
        finally
            close_stream(streamed)
        end
        manual = FixedKernelNUTSState(Xoshiro(12), zeros(2); metric=ones(2), stepsize=0.1)
        @test all(isfinite, fixed_kernel_nuts_step(manual, p).state.position)
        dir
    end
    # A live mapping can prevent deletion on Windows. mktempdir only logs that failure.
    @test !ispath(checkpoint_dir)

    mktempdir() do dir
        opts = (; n_chains=2, n_cores=1, n_draws=12, monitor_ess=false, init=cfg.init,
            nonlinear_adapt=false, progress=nothing, checkpoint_dir=dir)
        reference = cooperative_warmup_mcmc(Xoshiro(3), Banana(); opts...)
        # Simulate interruption after the last replay boundary.
        rm(joinpath(dir, "run_summary.json"))
        before = files(dir)
        p = composed()
        controls = W.reparam_sources(p)
        @test_throws ArgumentError cooperative_warmup_mcmc(Xoshiro(4), p; opts..., resume=true)
        @test W.reparam_sources(p) == controls
        @test files(dir) == before
        replay = cooperative_warmup_mcmc(Xoshiro(4), Banana(); opts..., resume=true)
        @test replay.total_evaluation_counter == reference.total_evaluation_counter
        @test [r.posterior_position for r in replay.results] ==
            [r.posterior_position for r in reference.results]
    end
end

@testitem "Indexed controls check every pair and chain before installation" begin
    using DifferentiationInterface
    include(joinpath(@__DIR__, "checkpoint_cases.jl"))
    using .AdaptiveCheckpointCases: Banana
    const W = WarmupHMC
    rules(c) = [i => Reparametrization(PartiallyCentered(1.), PartiallyCentered(c),
        0., 0.1) for i in 1:2]
    p = ReparametrizedProblem(IndexedReparametrization(rules(0.)), Banana(), AutoEnzyme())
    original = W.reparam_sources(p)
    saved = W.reparam_controls(IndexedReparametrization(rules(0.5)))
    for bad in (Pair[], saved[1:1], reverse(saved), [saved; saved], [saved[1], saved[1]])
        @test_throws ArgumentError W.restore_reparam_sources!(p, bad)
        @test_throws ArgumentError W.back_transform((; dimension=2, reparam_sources=bad), p, zeros(2))
        @test W.reparam_sources(p) == original
    end
    W.restore_reparam_sources!(p, saved)
    @test W.reparam_sources(p) == saved

    build(c) = IndexedReparametrization(rules(c); chains=(
        MarkovChain(3:4; log_scale=0., c), MarkovChain(5:7; log_scale=0., c, reference=2)))
    source = build(0.5)
    controls = W.reparam_controls(source)
    first_chain, last_chain = controls.chains
    @test last_chain.states == [5, 6, 7]
    @test last_chain.states !== source.chains[2].states
    live = build(0.)
    before = W.reparam_controls(live)
    for wrong in ((; states=[7, 6, 5]), (; states=[5, 6, 8]), (; reference=1),
                  (; phi=[0.]), (; c=[1.]), (; psi=[0.]), (; offset=true))
        bad = merge(controls, (; chains=[first_chain, merge(last_chain, wrong)]))
        @test_throws ArgumentError W.restore_reparam_controls!(live, bad)
        @test W.reparam_controls(live) == before
    end
    legacy = merge(controls, (; chains=[Base.structdiff(c, (; states=nothing)) for c in controls.chains]))
    W.restore_reparam_controls!(live, legacy)
    @test W.reparam_controls(live) == controls
end
