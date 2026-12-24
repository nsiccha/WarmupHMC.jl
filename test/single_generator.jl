@testitem "one generator and n_chains start the multi-chain samplers" setup=[WarmupHMCSharedFixtures] begin
    using Test, WarmupHMC, Random

    target = DiagGaussian(zeros(2), [1.0, 2.0])
    kw = (; init=(; position=zeros(2), squared_scale=ones(2)), n_draws=50)
    positions(results) = [r.posterior_position for r in results]
    # The streams of the cooperative sampler (decision `0m8p12j`).
    streams(seed, n) = (rng = Xoshiro(seed); [Xoshiro(rand(rng, UInt64)) for _ in 1:n])

    @test positions(adaptive_warmup_mcmc(Xoshiro(7), target; n_chains=3, kw...)) ==
        positions(adaptive_warmup_mcmc(streams(7, 3), target; kw...))
    @test adaptive_warmup_mcmc(Xoshiro(7), target; n_chains=1, kw...) isa Vector
    @test adaptive_warmup_mcmc(Xoshiro(7), target; kw...) isa NamedTuple
    @test length(adaptive_warmup_mcmc(Xoshiro(7), target; n_chains=2, parallel=false, kw...)) == 2

    all_chains = completion_warmup_mcmc(streams(7, 4), target; kw...)
    fit = completion_warmup_mcmc(Xoshiro(7), target; min_completed=4, kw...)
    @test positions(fit.results) == positions(all_chains.results)
    for (n_chains, quorum) in (1 => 1, 2 => 1, 4 => 3, 5 => 3, 8 => 6)
        completion = completion_warmup_mcmc(Xoshiro(7), target; n_chains, kw...).completion
        @test (completion.n_requested, completion.min_completed) == (n_chains, quorum)
    end
    @test completion_warmup_mcmc(Xoshiro(7), target; kw...).completion.n_requested == 4

    # A vector of generators already says how many chains there are: refused before a
    # chain starts, not passed on as each chain's own number of chains.
    calls = Ref(0)
    callback = (state, stage) -> (calls[] += 1; false)
    for sampler in (adaptive_warmup_mcmc, completion_warmup_mcmc)
        err = try sampler(streams(7, 2), target; n_chains=2, callback, kw...); nothing catch err; err end
        @test err isa ArgumentError
        @test err isa ArgumentError && occursin("ONE generator", err.msg)
        @test_throws ArgumentError sampler(Xoshiro(7), target; n_chains=0, callback, kw...)
    end
    @test calls[] == 0
end
