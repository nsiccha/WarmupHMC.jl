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
