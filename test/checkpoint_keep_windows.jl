@testitem "keep_windows limits the numbered window checkpoints" setup=[WarmupHMCSharedFixtures] begin
    using Test, WarmupHMC, Random, Serialization

    # Never reaches its target number of draws in the windows it may run.
    target = NoisyTrapProblem(6, -Inf, 5.0)
    init = (; position=zeros(6), squared_scale=ones(6))
    windows(dir) = sort!([parse(Int, m[1]) for m in match.(r"^cp_window_(\d+)\.jls$", readdir(dir)) if !isnothing(m)])
    stop_at(k) = (state, stage) -> state.outer_counter >= k
    sample(dir; kw...) = adaptive_warmup_mcmc(Xoshiro(1), target; init, n_draws=10_000, n_evaluations=200,
        checkpoint_dir=dir, callback=stop_at(5), kw...)

    mktempdir() do dir
        all_kept = sample(joinpath(dir, "all"))
        @test windows(joinpath(dir, "all")) == 1:5
        two = sample(joinpath(dir, "two"); keep_windows=2)
        @test windows(joinpath(dir, "two")) == 4:5
        @test isfile(joinpath(dir, "two", "cp_init.jls")) && isfile(joinpath(dir, "two", "cp_latest.jls"))
        # Deleting files changes no draw, and what is kept is the same.
        @test two.halo_position == all_kept.halo_position
        @test deserialize(joinpath(dir, "two", "cp_window_4.jls")).position ==
            deserialize(joinpath(dir, "all", "cp_window_4.jls")).position
        # The two files a completion resume reads (`_warming_stepsizes`) are among them.
        # So are the two it reads for a save inside the window that follows.
        latest = deserialize(joinpath(dir, "two", "cp_latest.jls"))
        inside = merge(latest, (; window_in_progress=true, outer_counter=latest.outer_counter + 1))
        for payload in (latest, inside)
            kept = WarmupHMC._warming_stepsizes(joinpath(dir, "two"), payload)
            @test !isnothing(kept)
            @test kept == WarmupHMC._warming_stepsizes(joinpath(dir, "all"), payload)
        end
    end

    mktempdir() do dir
        run = (; n_chains=2, n_draws=typemax(Int), n_evaluations_budget=60_000)
        gaussian = DiagGaussian(zeros(2), [1.0, 2.0])
        start = (; position=zeros(2), squared_scale=ones(2))
        cooperative_warmup_mcmc(Xoshiro(3), gaussian; init=start, run..., checkpoint_dir=joinpath(dir, "all"))
        cooperative_warmup_mcmc(Xoshiro(3), gaussian; init=start, run..., checkpoint_dir=joinpath(dir, "two"), keep_windows=2)
        for i in 1:2
            written = windows(joinpath(dir, "all", "chain_$i"))
            @test length(written) > 2
            @test windows(joinpath(dir, "two", "chain_$i")) == last(written, 2)
        end
    end

    # Refused before anything runs or is written.
    for keep_windows in (0, 1, true, 2.5, -1), sampler in (
            dir -> adaptive_warmup_mcmc(Xoshiro(1), target; init, checkpoint_dir=dir, keep_windows),
            dir -> completion_warmup_mcmc([Xoshiro(1)], target; init, checkpoint_dir=dir, keep_windows),
            dir -> cooperative_warmup_mcmc(Xoshiro(1), target; init, n_draws=10, checkpoint_dir=dir, keep_windows))
        mktempdir() do dir
            @test_throws ArgumentError sampler(joinpath(dir, "run"))
            @test !ispath(joinpath(dir, "run"))
        end
    end
end
