@testitem "failed_criteria judges a fit by stated limits" begin
    using Test, WarmupHMC, Random
    judge = WarmupHMC.failed_criteria

    good = (; rhat_max=1.005, bulk_ess_min=800.0, tail_ess_min=700.0, n_divergent=1, n_chains=4)
    @test judge(good) == String[]
    # Limits are inclusive.
    @test isempty(judge((; good..., rhat_max=1.01, bulk_ess_min=400, tail_ess_min=400, n_chains=2)))
    @test judge((; good..., rhat_max=1.02, bulk_ess_min=399, tail_ess_min=3, n_chains=1)) ==
        ["fewer than 2 chains", "R-hat above 1.01", "bulk ESS below 400", "tail ESS below 400"]
    # What cannot be computed fails, also when it is not there at all.
    for undefined in (NaN, Inf, -Inf, nothing, missing, true)
        @test judge((; good..., rhat_max=undefined)) == ["R-hat missing or not finite"]
        @test judge((; good..., bulk_ess_min=undefined)) == ["bulk ESS missing or not finite"]
        @test judge((; good..., tail_ess_min=undefined)) == ["tail ESS missing or not finite"]
    end
    @test length(judge((;))) == 4
    @test judge(nothing; divergences_max=0) == ["fewer than 2 chains", "R-hat missing or not finite",
        "bulk ESS missing or not finite", "tail ESS missing or not finite", "divergence count missing"]
    # A limit that a caller stores as a floating-point number reads the same.
    @test judge((; good..., bulk_ess_min=3); bulk_ess_min=400.0) == ["bulk ESS below 400"]
    # No limit on divergent transitions unless one is stated.
    @test isempty(judge((; good..., n_divergent=4000)))
    @test judge(good; divergences_max=0) == ["divergent transitions"]
    @test isempty(judge(good; divergences_max=1))
    @test judge((; good..., n_divergent=6); divergences_max=5) == ["more than 5 divergent transitions"]
    @test judge(Base.structdiff(good, (; n_divergent=0)); divergences_max=0) == ["divergence count missing"]
    @test isempty(judge((; good..., rhat_max=1.04, bulk_ess_min=100, tail_ess_min=100, n_chains=1);
        rhat_max=1.05, bulk_ess_min=100, tail_ess_min=100, min_chains=1))
    # Read back from JSON.
    for K in (String, Any)
        @test isempty(judge(Dict{K,Any}(String(k) => v for (k, v) in pairs(good))))
    end
    @test judge(Dict{Symbol,Any}(pairs((; good..., rhat_max=2.0)))) == ["R-hat above 1.01"]
    for limits in ((; rhat_max=NaN), (; rhat_max=0.9), (; bulk_ess_min=-1), (; tail_ess_min=Inf),
                   (; min_chains=0), (; divergences_max=-1))
        @test_throws ArgumentError judge(good; limits...)
    end

    # On the summary of draws: chains stuck at their own values have no R-hat.
    chains = [randn(Xoshiro(i), 2, 1000) for i in 1:4]
    @test isempty(judge(WarmupHMC.sampler_diagnostics(chains; n_divergent=0)))
    stuck = WarmupHMC.sampler_diagnostics([fill(Float64(i), 2, 1000) for i in 1:4]; n_divergent=0)
    @test "R-hat missing or not finite" in judge(stuck) || "R-hat above 1.01" in judge(stuck)
end
