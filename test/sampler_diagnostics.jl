@testitem "sampler_diagnostics" setup=[WarmupHMCSharedFixtures] begin
    using Test, WarmupHMC
    using Random
    using LogDensityProblems
    import WarmupHMC.MCMCDiagnosticTools as MCDT

# The convergence summary consumers report. Hand-written copies dropped every
# undefined and infinite R-hat before taking the maximum, so a fit with a stuck
# chain read as converged. What this file holds is that nothing here does.
const summarize = WarmupHMC.sampler_diagnostics
const AGGREGATES = (:rhat_max, :bulk_ess_min, :tail_ess_min)
undefined(d) = all(k -> isnan(d[k]), AGGREGATES)

rng = Xoshiro(12)
chains = [randn(rng, 3, 32), randn(rng, 3, 40)]
healthy = summarize(chains; n_divergent=3, details=true)

@testset "values, on the last common draws" begin
    before = deepcopy(chains)
    a = permutedims(cat(chains[1], chains[2][:, end-31:end]; dims=3), (2, 3, 1))
    @test healthy.rhat == vec(MCDT.rhat(a))
    @test healthy.bulk_ess == vec(MCDT.ess(a; kind=:bulk))
    @test healthy.tail_ess == vec(MCDT.ess(a; kind=:tail))
    @test healthy.rhat_max == maximum(healthy.rhat)
    @test healthy.bulk_ess_min == minimum(healthy.bulk_ess)
    @test healthy.tail_ess_min == minimum(healthy.tail_ess)
    @test (healthy.n_chains, healthy.n_draws) == (2, 32)
    # Every retained draw counts here, not only the common tail.
    @test healthy.divergent_percent == 100 * 3 / 72
    @test isempty(healthy.nonfinite_coordinates) && isempty(healthy.constant_coordinates)
    @test chains == before
    plain = summarize(chains; n_divergent=3)
    @test keys(plain) == (:rhat_max, :bulk_ess_min, :tail_ess_min, :n_divergent,
                          :divergent_percent, :n_chains, :n_draws)
    @test plain == healthy[keys(plain)]
end

@testset "an undefined or infinite diagnostic is never dropped" begin
    # Each chain stuck at its own value, beside a healthy coordinate.
    stuck = summarize([vcat(chains[1][1:1, :], zeros(1, 32)),
                       vcat(chains[2][1:1, :], ones(1, 40))]; n_divergent=0, details=true)
    @test isfinite(stuck.rhat[1]) && isnan(stuck.rhat[2])
    @test isempty(stuck.constant_coordinates)
    @test isnan(stuck.rhat_max) && isnan(stuck.tail_ess_min)
    @test !(stuck.rhat_max <= 1.01)

    @test WarmupHMC._diagnostic_extreme(maximum, [1.0, Inf], Int[]) == Inf
    @test isnan(WarmupHMC._diagnostic_extreme(maximum, [1.0, NaN], Int[]))
    @test isnan(WarmupHMC._diagnostic_extreme(minimum, [400.0, NaN], Int[]))

    for invalid in (NaN, Inf, -Inf)
        ps = deepcopy(chains)
        ps[2][1, 1] = invalid  # before the last common draws
        bad = summarize(ps; n_divergent=0, details=true)
        @test bad.nonfinite_coordinates == [1]
        @test undefined(bad)
        @test isnan(bad.rhat[1]) && bad.rhat[2:end] == healthy.rhat[2:end]
    end
end

@testset "only a coordinate with one value everywhere is left out" begin
    # A structural constant, such as L[1,1] = 1 of a correlation factor.
    constant = summarize([vcat(p[1:1, :], ones(1, size(p, 2))) for p in chains];
                         n_divergent=0, details=true)
    @test constant.constant_coordinates == [2]
    @test isnan(constant.rhat[2])
    @test constant.rhat_max == healthy.rhat[1]
    # One differing draw outside the common tail is enough to keep it in.
    ps = [vcat(p[1:1, :], ones(1, size(p, 2))) for p in chains]
    ps[2][2, 1] = 2
    @test isempty(summarize(ps; n_divergent=0, details=true).constant_coordinates)
end

@testset "nothing to diagnose is undefined, not converged" begin
    for ps in ([zeros(2, 0), zeros(2, 0)], [randn(rng, 2, 32), zeros(2, 0)],
               [randn(rng, 2, 3), randn(rng, 2, 3)],
               [zeros(2, 32), zeros(2, 32)], [zeros(0, 32), zeros(0, 32)])
        @test undefined(summarize(ps; n_divergent=0))
    end
    @test isnan(summarize([zeros(2, 0)]; n_divergent=0).divergent_percent)
end

@testset "refused input" begin
    @test_throws ArgumentError summarize(Matrix{Float64}[]; n_divergent=0)
    @test_throws DimensionMismatch summarize([zeros(2, 8), zeros(3, 8)]; n_divergent=0)
    @test_throws ArgumentError summarize(chains; n_divergent=-1)
    @test_throws ArgumentError summarize(chains; n_divergent=73)
end

@testset "a sampler's results" begin
    problem = DiagGaussian([0.0, 1.0], [1.0, 2.0])
    results = adaptive_warmup_mcmc(Xoshiro.(1:3), problem; n_draws=200, progress=nothing)
    d = summarize([r.posterior_position for r in results];
                  n_divergent=sum(r -> r.n_divergent_samples, results))
    @test (d.n_chains, d.n_draws) == (3, minimum(r -> size(r.posterior_position, 2), results))
    @test d.rhat_max <= 1.05
    @test d.bulk_ess_min > 100
end
end
