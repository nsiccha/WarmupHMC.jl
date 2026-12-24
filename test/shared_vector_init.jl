# A vector of numbers as `init` is one position, shared by every chain, in each of the
# three samplers. With as many coordinates as chains it used to be one entry per chain in
# two of them: chain `i` then started at random within `±init[i]`.
@testitem "a vector of numbers as init is one start for every chain" setup=[WarmupHMCSharedFixtures] begin
    using Test, WarmupHMC, Random

    n = 3
    target = DiagGaussian(zeros(n), ones(n))
    start = [0.5, -0.25, 1.0]
    rngs() = [Xoshiro(i) for i in 1:n]
    inits = WarmupHMC.ensurevector(start, n)
    @test inits == fill(start, n)
    @test all(i -> !(inits[i] === start), 1:n) && !(inits[1] === inits[2])
    # The same draws as with the position written out once per chain.
    per_chain = [copy(start) for _ in 1:n]
    kw = (; n_draws=50, monitor_ess=false)
    positions(results) = [r.posterior_position for r in results]
    @test positions(adaptive_warmup_mcmc(rngs(), target; init=start, kw...)) ==
        positions(adaptive_warmup_mcmc(rngs(), target; init=per_chain, kw...))
    @test positions(completion_warmup_mcmc(rngs(), target; init=start, kw...).results) ==
        positions(completion_warmup_mcmc(rngs(), target; init=per_chain, kw...).results)
    @test start == [0.5, -0.25, 1.0]

    # Per-chain starts, `missing` and one number for all chains keep their meaning.
    @test isequal(WarmupHMC.ensurevector([start, missing], 2), [start, missing])
    @test WarmupHMC.ensurevector(0.5, 3) == fill(0.5, 3)
    for sampler in (adaptive_warmup_mcmc, completion_warmup_mcmc)
        err = try sampler(rngs(), target; init=[start, start], kw...); nothing catch err; err end
        @test err isa ArgumentError
        @test err isa ArgumentError && occursin("2", err.msg) && occursin("3", err.msg)
    end
end
