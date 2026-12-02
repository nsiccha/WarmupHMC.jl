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
