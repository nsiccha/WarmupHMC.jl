@testitem "Cooperative terminal rounds publish current checkpoints" begin
    using Test, WarmupHMC, Random, LogDensityProblems, Serialization, JSON
    const W = WarmupHMC

    # Supply a fixed round barrier without taking any NUTS transitions. The
    # public driver still initializes, checks stopping, publishes and finalizes.
    struct TerminalCheckpointTarget end
    LogDensityProblems.dimension(::TerminalCheckpointTarget) = 2
    LogDensityProblems.capabilities(::Type{TerminalCheckpointTarget}) =
        LogDensityProblems.LogDensityOrder{1}()
    LogDensityProblems.logdensity(::TerminalCheckpointTarget, x) = -sum(abs2, x) / 2
    LogDensityProblems.logdensity_and_gradient(p::TerminalCheckpointTarget, x) =
        (LogDensityProblems.logdensity(p, x), -x)

    # Distinguish the published working frame from the returned model frame.
    W.reparametrize!(::TerminalCheckpointTarget, draws) = (draws .+= 100; nothing)
    function W._run_round!(run::W.CoopRun{S,TerminalCheckpointTarget}) where {S}
        @assert run.round == 1
        for chain in run.chains
            draws = [1.0 2.0; 3.0 4.0] .+ chain.chain_index
            append!(chain.recording_lpdf.posterior_position, draws)
            append!(chain.recording_lpdf.posterior_gradient, -draws)
            chain.position_and_gradient = W.DynamicHMC.evaluate_ℓ(
                chain.lpdf, draws[:, end]; strict=true)
            chain.n_samples = 2
            chain.total_transition_counter = 2
            chain.total_evaluation_counter = 7
            chain.status = run.cfg.n_evaluations_budget == typemax(Int) &&
                isinf(run.cfg.time_budget) ? :done : :sampling
        end
        run.total_evaluations[] = 7 * length(run.chains)
        nothing
    end

    init = (; position=zeros(2), squared_scale=ones(2))
    for reason in (:n_draws, :eval_budget, :time_budget)
        @testset "$reason on the first round" begin
            target = TerminalCheckpointTarget()
            kwargs = (; init, n_chains=2, n_cores=1, n_draws=2, monitor_ess=false,
                n_evaluations_budget=reason === :eval_budget ? 14 : typemax(Int),
                time_budget=reason === :time_budget ? 0.0 : Inf, progress=nothing)
            mktempdir() do dir
                out = cooperative_warmup_mcmc(Xoshiro(91), target;
                    kwargs..., checkpoint_dir=dir)
                @test out.stop_reason === reason
                @test out.total_evaluation_counter == 14
                @test out.n_batches == 0
                summary = JSON.parsefile(joinpath(dir, "run_summary.json"))
                @test summary["is_final"] === true
                @test summary["stop_reason"] == string(reason)
                @test summary["total_evaluation_counter"] == 14
                @test_throws ArgumentError cooperative_warmup_mcmc(Xoshiro(91), target;
                    kwargs..., checkpoint_dir=dir, resume=true)

                run_path = joinpath(dir, "run_latest.jls")
                @test isfile(run_path)
                for i in 1:2
                    @test isfile(joinpath(dir, "chain_$i", "cp_latest.jls"))
                end
                if isfile(run_path)
                    saved = deserialize(run_path)
                    @test saved.sampler === :cooperative
                    # The reader files are terminal; the whole-run snapshot is
                    # the preceding replayable boundary, here initialization.
                    @test saved.round == 0 && saved.batch == 1
                    @test saved.total_evaluations == 0
                    @test length(saved.chains) == 2
                    for i in 1:2
                        chain_dir = joinpath(dir, "chain_$i")
                        payload = deserialize(joinpath(chain_dir, "cp_latest.jls"))
                        expected = [1.0 2.0; 3.0 4.0] .+ i
                        @test payload.posterior_position == expected
                        @test payload.posterior_gradient == -expected
                        @test payload.n_samples == size(payload.posterior_position, 2) == 2
                        @test payload.round == saved.round + 1
                        @test payload.total_evaluation_counter == 7
                        @test payload.total_transition_counter == 2
                        @test payload.is_final === (reason === :n_draws)
                        @test payload.status === (reason === :n_draws ? :done : :sampling)
                        @test payload.stop_reason === (reason === :n_draws ? :n_draws : :running)
                        @test isempty(saved.chains[i].posterior_position)
                        @test saved.chains[i].n_samples == 0
                        @test saved.chains[i].rng == payload.rng
                        @test out.results[i].posterior_position == expected .+ 100
                        # Stopping does not finish a batch or adapt its kernel.
                        @test !any(startswith("cp_window_"), readdir(chain_dir))
                    end
                end

                without_files = cooperative_warmup_mcmc(Xoshiro(91), target; kwargs...)
                @test without_files.stop_reason === out.stop_reason
                for (a, b) in zip(without_files.results, out.results)
                    @test a.posterior_position == b.posterior_position
                    @test a.stepsize == b.stepsize
                    @test a.total_evaluation_counter == b.total_evaluation_counter
                end

                # Simulate a crash after the reader payloads but before the
                # summary. Resume replays round one with the raised budget;
                # entering round two would fail the fixture's round assertion.
                saved_bytes = read(run_path)
                rm(joinpath(dir, "run_summary.json"))
                resumed = cooperative_warmup_mcmc(Xoshiro(123), target;
                    kwargs..., n_evaluations_budget=typemax(Int), time_budget=Inf,
                    checkpoint_dir=dir, resume=true)
                @test resumed.stop_reason === :n_draws
                @test resumed.total_evaluation_counter == out.total_evaluation_counter
                @test resumed.n_batches == out.n_batches
                @test read(run_path) == saved_bytes
                for (a, b) in zip(resumed.results, out.results)
                    @test a.posterior_position == b.posterior_position
                    @test a.stepsize == b.stepsize
                    @test a.total_evaluation_counter == b.total_evaluation_counter
                end
            end
        end
    end
end
