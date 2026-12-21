@testitem "leapfrog gradients reuse the chain's vectors" setup=[WarmupHMCSharedFixtures] begin
    using Test, WarmupHMC, Random, LinearAlgebra, LogDensityProblems
    using WarmupHMC: DynamicHMC

    # Snag warmuphmc-evalua-1b399db6 (decision 1ihetpn): a target that writes its
    # gradient into a given vector (ReactiveKernelsPPL's
    # `sampler_value_and_gradient!`, through WarmupHMCReactiveKernelsPPLExt) gets
    # one of the chain's pooled vectors per leapfrog step instead of returning a
    # new one. The pool hands out a vector only when no trajectory point needs
    # it any more (`GradientPool`, src/kinetic_energy.jl). These tests give a
    # target the in-place call directly, which is what the extension does for a
    # ReactiveKernelsPPL query.

    # A correlated Gaussian. Below `edge` in its first coordinate it answers -Inf
    # with a NaN gradient (outside its support); above `nan_edge` in its second
    # it answers a NaN log density (a non-finite answer). `InPlace` only decides
    # whether the target also writes in place: the two twins compute the same
    # numbers with the same code.
    struct Gauss{InPlace}
        P::Matrix{Float64}
        edge::Float64
        nan_edge::Float64
    end
    Gauss{I}(P; edge=-Inf, nan_edge=Inf) where {I} = Gauss{I}(P, edge, nan_edge)
    twin(t::Gauss{I}) where {I} = Gauss{!I}(t.P, t.edge, t.nan_edge)
    LogDensityProblems.capabilities(::Type{<:Gauss}) = LogDensityProblems.LogDensityOrder{1}()
    LogDensityProblems.dimension(t::Gauss) = size(t.P, 1)
    value_and_gradient!(g, t::Gauss, x) = begin
        x[1] < t.edge && (fill!(g, NaN); return -Inf)
        mul!(g, t.P, x)
        g .*= -1
        x[2] > t.nan_edge ? NaN : dot(x, g) / 2
    end
    LogDensityProblems.logdensity(t::Gauss, x) = value_and_gradient!(similar(x, Float64), t, x)
    LogDensityProblems.logdensity_and_gradient(t::Gauss, x) = begin
        g = similar(x, Float64)
        (value_and_gradient!(g, t, x), g)
    end
    # Cooperative chains deep-copy their targets. Count calls in the test
    # module so those copies report to the same counter as the original.
    const in_place_calls = Threads.Atomic{Int}(0)
    struct TestInPlace end
    WarmupHMC._in_place_gradient_call(::Gauss{true}) = TestInPlace()
    WarmupHMC._call_in_place!(::TestInPlace, g, t::Gauss, x) =
        (Threads.atomic_add!(in_place_calls, 1); value_and_gradient!(g, t, x))

    d = 12
    A = randn(Xoshiro(1), d, d) ./ sqrt(d) + I
    P = Matrix(Symmetric(A' * A))
    # Plain, with a support edge (-Inf answers, divergent transitions), and with
    # a NaN band (non-finite answers WarmupHMC counts).
    targets = (; plain=Gauss{true}(P), support=Gauss{true}(P; edge=-1.2),
               nonfinite=Gauss{true}(P; nan_edge=1.5))

    # The transition loop of the samplers, on a raw target: the pooled run builds
    # each transition's Hamiltonian from the chain's pool, the owning run without.
    function run_chain(target, pool, seed, n; stepsize=0.25, depth=8, observe=nothing)
        rng = Xoshiro(seed)
        κ = DynamicHMC.GaussianKineticEnergy(Diagonal(fill(0.9, d)))
        Q = DynamicHMC.evaluate_ℓ(target, fill(0.1, d))
        algorithm = DynamicHMC.NUTS(; max_depth=depth)
        draws, steps, nonfinite, both_ways = Matrix{Float64}(undef, d, n), 0, 0, 0
        buffers = Int[]
        for k in 1:n
            H = isnothing(pool) ? WarmupHMC._hamiltonian(κ, target) :
                                  WarmupHMC._hamiltonian(κ, target, Q, pool)
            isnothing(observe) || (observe.energy[] = H.κ)
            Q, stats = DynamicHMC.sample_tree(rng, algorithm, H, Q, stepsize)
            draws[:, k] .= Q.q
            steps += stats.steps
            nonfinite += WarmupHMC._nonfinite_leaves(H)
            both_ways += !isnothing(H.κ.g[1]) && !isnothing(H.κ.g[2])
            isnothing(pool) || push!(buffers, length(pool.buffers))
        end
        (; draws, steps, nonfinite, both_ways, buffers, last=Q)
    end
    pool_for(target) = WarmupHMC._new_gradient_pool(target)

    @testset "the pool gives the owning call's draws: $name" for (name, target) in pairs(targets)
        n = 300
        owning = run_chain(twin(target), nothing, 7, n)
        before = in_place_calls[]
        pooled = run_chain(target, pool_for(target), 7, n)
        @test pooled.draws == owning.draws
        @test pooled.steps == owning.steps
        @test pooled.nonfinite == owning.nonfinite
        @test in_place_calls[] - before == pooled.steps
        # Trees grow in both directions, so both edges hold gradients.
        @test pooled.both_ways > n ÷ 4
        # The pool holds at most the deepest tree's candidates plus the two
        # edges, the directly multiplied vector and the chain's current point,
        # and no longer grows once it covers the deepest tree so far.
        @test maximum(pooled.buffers) <= 8 + 5
        @test pooled.buffers[end] == pooled.buffers[n ÷ 2]
        name === :support && @test owning.nonfinite == 0
        name === :nonfinite && @test owning.nonfinite > 0
    end

    # A vector the pool hands out again must be one nothing reads: overwrite
    # every vector it would hand out with NaN before each gradient. Overwriting
    # the current point's gradient as well must change the draws, or reach a NaN
    # position DynamicHMC refuses, so the check can fail.
    struct Poisoning
        energy::Base.RefValue{Any}
        poison_current::Bool
    end
    WarmupHMC._call_in_place!(c::Poisoning, g, t::Gauss, x) = begin
        e = c.energy[]
        pool = e.pool
        for i in eachindex(pool.buffers)
            b = pool.buffers[i]
            b === g && continue
            (WarmupHMC._is_free(e, pool, i) || (c.poison_current && b === pool.current)) && fill!(b, NaN)
        end
        value_and_gradient!(g, t, x)
    end
    @testset "a vector handed out again is never read: $name" for (name, target) in pairs(targets)
        owning = run_chain(twin(target), nothing, 11, 300)
        observe = Poisoning(Ref{Any}(nothing), false)
        poisoned = run_chain(target, WarmupHMC.GradientPool{Vector{Float64}}(observe), 11, 300; observe)
        @test poisoned.draws == owning.draws
        @test poisoned.nonfinite == owning.nonfinite
        control = Poisoning(Ref{Any}(nothing), true)
        broken = try
            run_chain(target, WarmupHMC.GradientPool{Vector{Float64}}(control), 11, 300; observe=control).draws
        catch err
            err isa DynamicHMC.DynamicHMCError || rethrow()
            err
        end
        @test broken != owning.draws
    end

    @testset "chains on threads each use their own pool" begin
        target = targets.plain
        serial = [run_chain(twin(target), nothing, s, 100).draws for s in 1:8]
        threaded = Vector{Matrix{Float64}}(undef, 8)
        Threads.@threads for s in 1:8
            threaded[s] = run_chain(target, pool_for(target), s, 100).draws
        end
        @test threaded == serial
    end

    # Once the pool covers the deepest tree, a transition allocates one gradient
    # vector less per leapfrog step than with the owning call.
    function allocated(target, pool, n)
        chain = run_chain(target, pool, 3, 200)        # compiles and fills the pool
        rng = Xoshiro(5)
        κ = DynamicHMC.GaussianKineticEnergy(Diagonal(fill(0.9, d)))
        algorithm = DynamicHMC.NUTS(; max_depth=8)
        Q, steps = chain.last, 0
        bytes = @allocated for _ in 1:n
            H = isnothing(pool) ? WarmupHMC._hamiltonian(κ, target) :
                                  WarmupHMC._hamiltonian(κ, target, Q, pool)
            Q, stats = DynamicHMC.sample_tree(rng, algorithm, H, Q, 0.25)
            steps += stats.steps
        end
        (; bytes, steps, buffers=isnothing(pool) ? 0 : length(pool.buffers),
           filled=isnothing(pool) ? 0 : chain.buffers[end])
    end
    @testset "a filled pool allocates no gradient vectors" begin
        target = targets.plain
        owning = allocated(twin(target), nothing, 100)
        pooled = allocated(target, pool_for(target), 100)
        @test pooled.steps == owning.steps
        @test pooled.buffers == pooled.filled
        @test owning.bytes - pooled.bytes >= pooled.steps * sizeof(Float64) * d
    end

    @testset "a target without the in-place call keeps the owning call" begin
        owning = twin(targets.plain)
        @test isnothing(WarmupHMC._new_gradient_pool(owning))
        recording = WarmupHMC.RecordingPosterior2(owning; rng=Xoshiro(1))
        @test isnothing(recording.gradient_pool)
        H = WarmupHMC._hamiltonian(DynamicHMC.GaussianKineticEnergy(d), recording,
                                   DynamicHMC.evaluate_ℓ(owning, zeros(d)))
        @test isnothing(H.κ.pool)
        # The wrappers that pass a gradient through unchanged also pass the
        # in-place call through, with their own effects.
        counting = WarmupHMC.CountingPosterior(targets.plain)
        pool = WarmupHMC._new_gradient_pool(counting)
        @test pool isa WarmupHMC.GradientPool
        g = zeros(d)
        @test WarmupHMC._logdensity_and_gradient!(pool.call, g, counting, ones(d)) ==
              first(LogDensityProblems.logdensity_and_gradient(owning, ones(d)))
        @test counting.count[] == 1
        @test g == last(LogDensityProblems.logdensity_and_gradient(owning, ones(d)))
    end

    # The samplers' own chains: the same draws with either call, and the pooled
    # chains really write in place.
    function run_pair(sample, target)
        before = in_place_calls[]
        owning = sample(twin(target))
        @test in_place_calls[] == before
        pooled = sample(target)
        @test in_place_calls[] > before
        owning, pooled
    end
    config = (; n_draws=60, n_evaluations=2_000, stepsize_adaptation_limit=8,
              recording_target=32, max_tree_depth=6,
              init=(; position=fill(0.2, d), squared_scale=ones(d)))
    @testset "adaptive_warmup_mcmc" begin
        owning, pooled = run_pair(targets.support) do t
            adaptive_warmup_mcmc(Xoshiro(3), t; config...)
        end
        @test pooled.posterior_position == owning.posterior_position
        @test pooled.posterior_gradient == owning.posterior_gradient
    end
    @testset "completion_warmup_mcmc counts the in-place calls" begin
        owning, pooled = run_pair(targets.plain) do t
            completion_warmup_mcmc([Xoshiro(6)], [t]; config...)
        end
        @test only(pooled.results).posterior_position == only(owning.results).posterior_position
        @test pooled.completion.gradient_calls == owning.completion.gradient_calls > 0
    end
    @testset "cooperative_warmup_mcmc" begin
        owning, pooled = run_pair(targets.plain) do t
            cooperative_warmup_mcmc(Xoshiro(4), t; n_chains=2, n_cores=2, n_draws=100)
        end
        for (a, b) in zip(owning.results, pooled.results)
            @test b.posterior_position == a.posterior_position
        end
    end
    @testset "stream_mcmc" begin
        mktempdir() do dir
            owning, pooled = run_pair(targets.plain) do t
                stream = stream_mcmc(Xoshiro(5), t, fill(0.2, d); path=tempname(dir),
                                     n_draws=80, metric=Diagonal(ones(d)), stepsize=0.25)
                try
                    copy(stream.draws)
                finally
                    close_stream(stream)
                end
            end
            @test pooled == owning
        end
    end
end
