@testitem "pathfinder_starts returns the samplers' starts" setup=[WarmupHMCSharedFixtures] begin
    using Test, WarmupHMC, Random, LinearAlgebra, Statistics, Distributions
    starts(rngs, lpdf; kw...) = WarmupHMC.pathfinder_starts(rngs, lpdf; kw...)

    d = 6
    truth = (; mean=collect(1.0:d), sd=exp.(range(-1, 1; length=d)))
    target = DiagGaussian(truth.mean, truth.sd)
    rngs(n=2) = [Xoshiro(i) for i in 1:n]

    many = starts(rngs(), target; n_draws=4000)
    @test length(many) == 2
    for (i, start) in enumerate(many)
        # The start a sampler takes from the same generator, whatever `n_draws`.
        own = WarmupHMC.initialize_mcmc(target, missing; rng=Xoshiro(i), progress=nothing, maxiters=100)
        @test start.position == own.position
        @test start.position == only(starts([Xoshiro(i)], target)).position
        @test Matrix(start.squared_scale) == Matrix(own.squared_scale)
        L = start.scale * Matrix(1.0I, d, d)
        @test L * L' ≈ Matrix(start.squared_scale)
        # The draws have the fitted distribution's mean, not the start as theirs.
        @test size(start.draws) == (d, 4000)
        sd = sqrt.(diag(Matrix(start.squared_scale)))
        @test all(abs.(vec(mean(start.draws; dims=2)) .- start.center) .< 5 .* sd ./ sqrt(4000))
        @test !(start.center ≈ start.position)
        # Same generator, same order: the start, then the draws.
        rng = Xoshiro(i)
        WarmupHMC.initialize_mcmc(target, missing; rng, progress=nothing, maxiters=100)
        @test start.draws == start.center .+ start.scale * randn(rng, d, 4000)
    end
    # On a standard normal the fit is exact: its mean is the target's for every seed,
    # while the start, one draw from the fit, is a standard deviation away.
    exact = starts(rngs(20), DiagGaussian(zeros(d), ones(d)))
    @test all(s -> maximum(abs, s.center) < 1e-6, exact)
    @test 0.7 < std(reduce(vcat, [s.position for s in exact])) < 1.3
    one = starts(rngs(), target)
    @test all(s -> s.draws == reshape(s.position, d, 1), one)

    # As the samplers' `init`, without another Pathfinder run.
    fits = adaptive_warmup_mcmc(rngs(), target; init=many, n_draws=50)
    @test [f.initial_position for f in fits] == [s.position for s in many]

    # A given start has a position and a covariance only; its draws are around it.
    given = (; position=zeros(d), squared_scale=fill(4.0, d))
    start = only(starts(rngs(1), target; init=[given], n_draws=4000))
    @test start.center == start.position == zeros(d)
    @test all(isapprox.(vec(std(start.draws; dims=2)), 2; rtol=0.1))
    # A covariance changed by the caller decides, not the factor of the old one.
    wide = merge(many[1], (; squared_scale=4 .* Matrix(many[1].squared_scale)))
    start = only(starts(rngs(1), target; init=[wide], n_draws=4000))
    L = start.scale * Matrix(1.0I, d, d)
    @test L * L' ≈ wide.squared_scale
    @test start.center == many[1].center
    @test all(isapprox.(vec(std(start.draws; dims=2)), sqrt.(diag(wide.squared_scale)); rtol=0.1))
    # A factor alone stays one: its covariance is not formed.
    start = only(starts(rngs(1), target; init=[(; position=zeros(d), scale=Diagonal(fill(3.0, d)))], n_draws=4000))
    @test !haskey(start, :squared_scale)
    @test all(isapprox.(vec(std(start.draws; dims=2)), 3; rtol=0.1))
    @test_throws ArgumentError starts(rngs(), target; n_draws=0)
    @test_throws ArgumentError starts(rngs(), target; n_draw=3)
    @test_throws ArgumentError starts(rngs(), target; init=[given])
    @test_throws DimensionMismatch starts(rngs(), [target])
end
