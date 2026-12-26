@testitem "ELBO selection for random Pathfinder starts" setup=[WarmupHMCSharedFixtures] begin
using Test, WarmupHMC, Random, LinearAlgebra, Distributions
import LogDensityProblems as LDP
const WH = WarmupHMC

# Independent normal observations with group effects on both location and
# log standard deviation. At small observation scales the first optimizer
# step can send log τs far into its linear left tail. A locally plausible
# Gaussian there passes the single-fit checks.
struct ScaleEffectPanel
    y::Matrix{Float64}
end
function ScaleEffectPanel(rng::AbstractRNG; groups=37, n=60)
    z, w = randn(rng, groups), randn(rng, groups)
    ScaleEffectPanel([0.7 + 0.3z[j] + exp(-0.5 + 0.4w[j]) * randn(rng)
                      for _ in 1:n, j in 1:groups])
end
LDP.dimension(p::ScaleEffectPanel) = 4 + 2 * size(p.y, 2)
LDP.capabilities(::Type{ScaleEffectPanel}) = LDP.LogDensityOrder{1}()
LDP.logdensity(p::ScaleEffectPanel, x) = first(LDP.logdensity_and_gradient(p, x))
function LDP.logdensity_and_gradient(p::ScaleEffectPanel, x)
    J = size(p.y, 2)
    μ, β, logτμ, logτs = x[1], x[2], x[3], x[4]
    τμ, τs = exp(logτμ), exp(logτs)
    z, w = view(x, 5:4+J), view(x, 5+J:4+2J)
    # Independent normal priors and exponential priors on the two scales.
    lp = -μ^2 / 2 - β^2 / (2 * 1.5^2) + (logτμ - τμ) + (logτs - τs) -
        sum(abs2, z) / 2 - sum(abs2, w) / 2
    g = -x
    g[2:4] .= (-β / 1.5^2, 1 - τμ, 1 - τs)
    for (j, group) in enumerate(eachcol(p.y))
        logσ = β + τs * w[j]
        for y in group
            r = (y - μ - τμ * z[j]) * exp(-logσ)
            lp += -r^2 / 2 - logσ
            dμ, dlogσ = r * exp(-logσ), r^2 - 1
            g[1] += dμ
            g[2] += dlogσ
            g[3] += dμ * τμ * z[j]
            g[4] += dlogσ * τs * w[j]
            g[4+j] += dμ * τμ
            g[4+J+j] += dlogσ * τs
        end
    end
    lp, g
end

# Reconstruct a single path independently of the random-start loop.
function reference_path(target, rng)
    problem = WH._PathfinderTarget(target)
    q = rand(rng, Uniform(-2.0, 2.0), LDP.dimension(problem))
    WH._check_finite_init(problem, q)
    recorder = WH._TrajectoryRecorder(problem)
    fit = WH._pathfinder_or_refit(problem; rng, init=q, recorder,
        callback=WH.pathfinder_callback(nothing), maxiters=100)
    start = WH.initialize_mcmc(problem, fit; recorder)
    path = (; start, elbo=fit.fit_elbo_estimate.value)
    evaluations = WH.CountingPosterior(target)
    (; path..., score=WH._pathfinder_score(evaluations, path; rng), scoring=evaluations.count[])
end

@testset "the first path strands, the best of four does not" begin
    target = ScaleEffectPanel(Xoshiro(20261213))
    x = 0.1randn(Xoshiro(31), LDP.dimension(target))
    @test last(LDP.logdensity_and_gradient(target, x)) ≈
        fd_gradient(q -> LDP.logdensity(target, q), x) rtol=1e-5
    panel = WH.CountingPosterior(target)
    seed = 20_001
    reference = Xoshiro(seed)
    first_path = reference_path(panel, reference)
    rng = Xoshiro(seed)
    single = WH.initialize_mcmc(WH.CountingPosterior(target), missing;
        rng, progress=nothing, pathfinder_paths=1)
    @test single.position == first_path.start.position
    @test Matrix(single.squared_scale) == Matrix(first_path.start.squared_scale)
    @test WH._xoshiro_words(rng) == WH._xoshiro_words(reference)
    @test single.position[4] < -100

    paths = [first_path, (reference_path(panel, reference) for _ in 2:4)...]
    winner = argmax(p -> p.score, paths)
    @test winner.score > first_path.score
    # The unrefined fit is the first round of the refinement: two gradients a pair.
    @test all(p -> p.scoring == 2 * WH._SCORE_PAIRS * WH._SCORE_ROUNDS, paths)
    for init in (missing, 2.0, Uniform(-2.0, 2.0))
        rng = Xoshiro(seed)
        counted = WH.CountingPosterior(target)
        best = WH.initialize_mcmc(counted, init; rng, progress=nothing)
        @test counted.count[] == panel.count[]
        @test best.position == winner.start.position
        @test Matrix(best.squared_scale) == Matrix(winner.start.squared_scale)
        @test WH._xoshiro_words(rng) == WH._xoshiro_words(reference)
        @test all(>(-15), best.position[3:4])
    end
end

@testset "score ordering and both Pathfinder layouts" begin
    @test all(v -> WH._pathfinder_rank(v) < WH._pathfinder_rank(-1e100), (NaN, Inf, -Inf))
    estimates = [(; value=3.0), (; value=1.0)]
    @test WH._pathfinder_estimate((; elbo_estimates=estimates, fit_iteration=2)) == estimates[2]
    @test WH._pathfinder_estimate((; fit_elbo_estimate=estimates[1])) == estimates[1]
end

# Three normal components far apart, given by center, scale and log mass.
struct ThreeNormals
    centers::Vector{Vector{Float64}}
    scales::Vector{Float64}
    masses::Vector{Float64}
end
LDP.dimension(t::ThreeNormals) = length(t.centers[1])
LDP.capabilities(::Type{ThreeNormals}) = LDP.LogDensityOrder{1}()
LDP.logdensity(t::ThreeNormals, x) = first(LDP.logdensity_and_gradient(t, x))
function LDP.logdensity_and_gradient(t::ThreeNormals, x)
    d = length(x)
    each = [m - d * log(s) - d * log(2π) / 2 - sum(abs2, (x .- c) ./ s) / 2
            for (c, s, m) in zip(t.centers, t.scales, t.masses)]
    top = maximum(each)
    w = exp.(each .- top)
    lp = top + log(sum(w))
    w ./= sum(w)
    lp, sum(w[k] .* (t.centers[k] .- x) ./ t.scales[k]^2 for k in 1:3)
end
struct AnswerTarget{F}
    d::Int
    f::F
end
LDP.dimension(t::AnswerTarget) = t.d
LDP.capabilities(::Type{<:AnswerTarget}) = LDP.LogDensityOrder{1}()
LDP.logdensity(t::AnswerTarget, x) = first(t.f(x))
LDP.logdensity_and_gradient(t::AnswerTarget, x) = t.f(x)
fit_at(center, sds; elbo=0.0) = (; elbo, start=(; position=copy(center), center,
    squared_scale=Diagonal(abs2.(sds))))
plain_elbo(target, path) = WH._refined_elbo(target, path.start; rng=Xoshiro(5), rounds=1, pairs=50)

@testset "the score follows mass, neither the density nor the width of the fit" begin
    d = 100
    centers = [zeros(d), fill(20.0, d), fill(-20.0, d)]
    # The mass, a wide region with little of it, and a spike: at its center the
    # spike's density is e^170 times that of the region with the mass.
    target = ThreeNormals(centers, [1.0, 1.0, 0.1], [0.0, -50.0, -60.0])
    @test LDP.logdensity(target, centers[3]) - LDP.logdensity(target, centers[1]) > 165
    # Pathfinder's unfinished fit in the region with the mass is much too narrow, in
    # some directions more than in others; the two others fit well.
    unfinished = fit_at(fill(0.1, d), 0.05 .+ 0.3 .* rand(Xoshiro(2), d))
    wide = fit_at(centers[2], ones(d))
    spike = fit_at(centers[3], fill(0.1, d))
    @test plain_elbo(target, unfinished) < plain_elbo(target, spike) < plain_elbo(target, wide)
    refined = [WH._refined_elbo(target, p.start; rng=Xoshiro(6)) for p in (unfinished, wide, spike)]
    # Each is about the log mass of its own region.
    @test refined ≈ [0.0, -50.0, -60.0] atol=15
    for seed in 1:20
        score(p) = WH._pathfinder_score(target, p; rng=Xoshiro(seed))
        @test argmax(score, (wide, unfinished, spike)) === unfinished
    end
end

@testset "a fit of any width is refined to its log mass" begin
    d = 300
    normal = AnswerTarget(d, x -> (-sum(abs2, x) / 2 - d * log(2π) / 2, -x))
    mixed = exp.(4 .* rand(Xoshiro(7), d) .- 2)
    # Up to 100 times too narrow, as an unconverged L-BFGS fit is, or too wide.
    for sds in (fill(0.01, d), fill(0.1, d), ones(d), fill(10.0, d), mixed), seed in 1:3
        elbo = WH._refined_elbo(normal, fit_at(fill(0.1, d), sds).start; rng=Xoshiro(seed))
        @test elbo ≈ 0 atol=5
    end
end

@testset "scoring where the target has no finite value" begin
    start = fit_at(zeros(3), ones(3)).start
    for answer in (() -> (NaN, zeros(3)), () -> (-Inf, zeros(3)), () -> (0.0, fill(NaN, 3)), () -> error("no value"))
        @test WH._refined_elbo(AnswerTarget(3, _ -> answer()), start; rng=Xoshiro(1)) == -Inf
    end
    # Pathfinder's own ELBO decides then, and a finite refined ELBO beats any of them.
    nowhere = AnswerTarget(3, _ -> (NaN, zeros(3)))
    rank(elbo) = WH._pathfinder_score(nowhere, (; start, elbo); rng=Xoshiro(1))
    @test rank(-3.0) > rank(-4.0) > rank(NaN) == rank(Inf)
    normal = AnswerTarget(3, x -> (-sum(abs2, x) / 2, -x))
    @test WH._pathfinder_score(normal, (; start, elbo=-1e9); rng=Xoshiro(1)) > rank(1e9)
    # A half space: the widths shrink until the fit's draws stay inside.
    half = AnswerTarget(3, x -> x[1] < 0.2 ? (-sum(abs2, x) / 2, -x) : (-Inf, zeros(3)))
    @test isfinite(WH._refined_elbo(half, start; rng=Xoshiro(1)))
    @test_throws InterruptException WH._refined_elbo(
        AnswerTarget(3, _ -> throw(InterruptException())), start; rng=Xoshiro(1))
end

# A draw can fail before the optimizer starts. Count actual draws to
# distinguish skipping one path from retrying a whole batch.
struct ScriptedStarts <: ContinuousMultivariateDistribution
    draws::Vector{Vector{Float64}}
end
Random.rand(::AbstractRNG, s::ScriptedStarts, ::Int) = popfirst!(s.draws)
problem = DiagGaussian([1.0, -2.0], [1.0, 0.5])
@testset "only an empty batch retries" begin
    bad, good = fill(NaN, 2), zeros(2)
    expected = WH.initialize_mcmc(problem, good; rng=Xoshiro(3), progress=nothing)
    for draws in ([bad, good], [good, bad], [bad, bad, bad, good])
        init = ScriptedStarts(draws)
        start = @test_logs (:warn, r"Skipping failed Pathfinder path") match_mode=:any WH.initialize_mcmc(
            problem, init; rng=Xoshiro(3), progress=nothing, pathfinder_paths=2, ntries=2)
        @test start.position == expected.position
        @test isempty(init.draws)
    end
end

@testset "only random initializations use the path budget" begin
    q = zeros(2)
    for init in (q, (; position=q, squared_scale=ones(2)),
                 WH.mypathfinder(problem; rng=Xoshiro(7), init=q, maxiters=100))
        a, b = Xoshiro(9), Xoshiro(9)
        one = WH.initialize_mcmc(problem, init; rng=a, progress=nothing, pathfinder_paths=1)
        many = WH.initialize_mcmc(problem, init; rng=b, progress=nothing, pathfinder_paths=5)
        @test one.position == many.position
        @test Matrix(one.squared_scale) == Matrix(many.squared_scale)
        @test WH._xoshiro_words(a) == WH._xoshiro_words(b)
    end
    state = ContinuousNUTSState(Xoshiro(1), problem; pathfinder_paths=1)
    @test state.position == reference_path(problem, Xoshiro(1)).start.position
    for n in (false, true, 0, -1, 1.5, missing)
        @test_throws ArgumentError WH.initialize_mcmc(problem, missing;
            rng=Xoshiro(1), progress=nothing, pathfinder_paths=n)
        @test_throws ArgumentError completion_warmup_mcmc([Xoshiro(1)], problem; pathfinder_paths=n)
    end
end
end
