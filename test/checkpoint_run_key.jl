# `run_key` names the model and data a run belongs to. A resume under another key is
# refused, so draws of one model are never continued, or returned, for another.
@testitem "run_key refuses a checkpoint of another model or data set" setup=[WarmupHMCSharedFixtures] begin
    using Test, WarmupHMC, Random, Serialization

    target = DiagGaussian(zeros(2), [1.0, 2.0])
    init = (; position=zeros(2), squared_scale=ones(2))
    files(dir) = Dict(joinpath(root, f) => read(joinpath(root, f)) for (root, _, fs) in walkdir(dir) for f in fs)
    # A refusal names both keys and leaves the run as it was.
    function refused(f, dir, words...)
        before = files(dir)
        err = try f(); nothing catch err; err end
        @test err isa ArgumentError
        err isa ArgumentError && @test all(w -> occursin(w, err.msg), words)
        @test files(dir) == before
    end
    # Before the first draw: a chain can reach its 100 draws in the first window.
    stop_early = (state, stage) -> stage === :init

    # Older checkpoints lack the field. Newer ones store nothing when the caller omits it.
    @testset "no saved key: $saved" for saved in ((;), (; run_key=nothing))
        key = @test_logs WarmupHMC._check_run_key(saved, nothing, "checkpoint")
        @test isnothing(key)
        key = @test_logs (:warn, r"saved without a `run_key`") WarmupHMC._check_run_key(
            saved, "b", "checkpoint")
        @test isnothing(key)
    end

    @testset "adaptive" begin
        mktempdir() do dir
            run(; kw...) = adaptive_warmup_mcmc(Xoshiro(1), target; init, checkpoint_dir=dir, kw...)
            run(; n_draws=100, run_key="model 1, data a")
            @test deserialize(joinpath(dir, "cp_latest.jls")).run_key == "model 1, data a"
            refused(() -> run(; n_draws=200, resume=true, run_key="model 2, data a"), dir,
                "model 1, data a", "model 2, data a")
            refused(() -> run(; n_draws=200, resume=true), dir, "model 1, data a")
            refused(() -> resume_warmup_mcmc(target, joinpath(dir, "cp_latest.jls"); n_draws=200), dir, "model 1, data a")
            result = run(; n_draws=200, resume=true, run_key="model 1, data a")
            @test size(result.posterior_position, 2) >= 200
            # The key changes no draw.
            plain = mktempdir() do other
                adaptive_warmup_mcmc(Xoshiro(1), target; init, checkpoint_dir=other, n_draws=100)
                adaptive_warmup_mcmc(Xoshiro(1), target; init, checkpoint_dir=other, n_draws=200, resume=true)
            end
            @test result.posterior_position == plain.posterior_position
        end
        mktempdir() do dir
            run(; kw...) = adaptive_warmup_mcmc(Xoshiro(1), target; init, checkpoint_dir=dir, kw...)
            run(; n_draws=100)
            # Supplying a key on resume warns and leaves the next checkpoint unkeyed.
            result = @test_logs (:warn, r"without a `run_key`") match_mode=:any run(; n_draws=200, resume=true, run_key="b")
            @test size(result.posterior_position, 2) >= 200
            @test isnothing(deserialize(joinpath(dir, "cp_latest.jls")).run_key)
            refused(() -> run(; n_draws=100, overwrite=true, run_key=3), dir, "run_key")
            refused(() -> run(; n_draws=100, overwrite=true, run_key=""), dir, "run_key")
        end
        # A payload written before the key existed.
        mktempdir() do dir
            adaptive_warmup_mcmc(Xoshiro(1), target; init, checkpoint_dir=dir, n_draws=100)
            latest = joinpath(dir, "cp_latest.jls")
            payload = deserialize(latest)
            serialize(latest, Base.structdiff(payload, NamedTuple{(:run_key,)}))
            @test_logs (:warn, r"without a `run_key`") match_mode=:any adaptive_warmup_mcmc(
                Xoshiro(1), target; checkpoint_dir=dir, n_draws=200, resume=true, run_key="b")
        end
    end

    # One directory can hold chains of two runs. No chain may write before every
    # chain's key is compared.
    @testset "adaptive, several chains, parallel=$parallel" for parallel in (true, false)
        mktempdir() do dir
            run(n; kw...) = adaptive_warmup_mcmc([Xoshiro(i) for i in 1:n], target; init, checkpoint_dir=dir,
                parallel, kw...)
            run(3; n_draws=100, run_key="a")
            run(2; n_draws=100, run_key="b", overwrite=true)
            refused(() -> run(3; n_draws=200, resume=true, run_key="b"), dir, "chain_3", "\"a\"", "\"b\"")
            refused(() -> resume_warmup_mcmc(fill(target, 3), dir; checkpoint_dir=dir, parallel, run_key="b"),
                dir, "chain_3", "\"a\"", "\"b\"")
            refused(() -> run(2; n_draws=200, resume=true), dir, "chain_1", "\"b\"")
            @test all(r -> size(r.posterior_position, 2) >= 200, run(2; n_draws=200, resume=true, run_key="b"))
        end
    end

    @testset "completion, $kind" for (kind, stop) in ("unfinished" => stop_early, "finished" => nothing)
        mktempdir() do dir
            run(; kw...) = try
                completion_warmup_mcmc([Xoshiro(1), Xoshiro(2)], target; n_draws=100, min_completed=2,
                    init, checkpoint_dir=dir, kw...)
            catch err
                err isa WarmupHMC.CompletionQuorumError || rethrow()
                err.outcome
            end
            first_run = run(; run_key="a", callback=stop)
            @test isfile(joinpath(dir, "completion_terminal.jls")) == isnothing(stop)
            refused(() -> run(; resume=true, run_key="b"), dir, "\"a\"", "\"b\"")
            refused(() -> run(; resume=true), dir, "\"a\"")
            result = run(; resume=true, run_key="a")
            @test result.completion.quorum_met
            isnothing(stop) &&
                @test result.results[1].posterior_position == first_run.results[1].posterior_position
        end
        mktempdir() do dir
            run(; kw...) = try
                completion_warmup_mcmc([Xoshiro(1), Xoshiro(2)], target; n_draws=100, min_completed=2,
                    init, checkpoint_dir=dir, kw...)
            catch err
                err isa WarmupHMC.CompletionQuorumError || rethrow()
                err.outcome
            end
            run(; callback=stop)
            result = @test_logs (:warn, r"without a `run_key`") match_mode=:any run(; resume=true, run_key="b")
            @test result.completion.quorum_met
        end
    end

    @testset "cooperative" begin
        mktempdir() do dir
            run(; kw...) = cooperative_warmup_mcmc(Xoshiro(3), target; init, n_chains=2, checkpoint_dir=dir, kw...)
            run(; n_draws=typemax(Int), n_evaluations_budget=3000, run_key="a")
            rm(joinpath(dir, "run_summary.json"))    # as a run that was cut off
            @test occursin("\"a\"", read(joinpath(dir, "run_manifest.json"), String))
            refused(() -> run(; n_draws=60, resume=true, run_key="b"), dir, "\"a\"", "\"b\"")
            refused(() -> run(; n_draws=60, resume=true), dir, "\"a\"")
            @test run(; n_draws=60, resume=true, run_key="a").stop_reason === :n_draws
        end
    end
end
