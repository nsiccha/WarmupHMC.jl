@testitem "a step size that no transition adapts" setup=[WarmupHMCSharedFixtures] begin
    using Test, WarmupHMC
    using LinearAlgebra, LogDensityProblems, Random
    import DynamicHMC

# Focused invocation from the package root:
# julia --startup-file=no --project=test -e 'using TestItemRunner; using LinearAlgebra;
# BLAS.set_num_threads(1); TestItemRunner.run_tests(pwd(); filter=ti->endswith(ti.filename, "stepsize_unadapted.jl"))'

# Snag stepsize-adaptat-5217e6e6: with `stepsize_adaptation_limit` 0 or 1 no
# transition adapts the step size. The end of adaptation (limit 1) and every restart
# (both) read the average of a dual averaging state without updates, which is 1
# whatever the target. Such a chain samples with the last step size that passed the
# search's test, and a restart searches again under the metric it installed.
const W = WarmupHMC

# A correlated normal, on which a step size of 1 stopped every chain tried.
struct AR1{M}; precision::M; end
AR1(d, r) = AR1(SymTridiagonal([1.0; fill(1 + r^2, d - 2); 1.0], fill(-r, d - 1)) ./ (1 - r^2))
LogDensityProblems.capabilities(::Type{<:AR1}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.dimension(p::AR1) = size(p.precision, 1)
LogDensityProblems.logdensity(p::AR1, x) = -dot(x, p.precision, x) / 2
LogDensityProblems.logdensity_and_gradient(p::AR1, x) = (g = -(p.precision * x); (dot(x, g) / 2, g))

# Under the unit metric this normal needs a step size near its smallest scale.
narrow = DiagGaussian(zeros(3), [0.01, 0.02, 0.05])
position = [0.01, -0.02, 0.05]
unit = (; position, squared_scale=ones(3))
is_restart(x) = x.stage === :window && x.current_transition_counter == 0
sample(target, limit; seed=20261224, kwargs...) = begin
    log = NamedTuple[]
    callback = (state, stage) -> (push!(log, (; stage, state.stepsize, state.current_transition_counter,
        updates=state.stepsize_state.m - 1)); false)
    result = adaptive_warmup_mcmc(Xoshiro(seed), target; n_draws=100,
        stepsize_adaptation_limit=limit, callback, progress=nothing, kwargs...)
    @test first(log).stage === :init
    result, log
end
moved(x) = count(i -> x[:, i] != x[:, i-1], 2:size(x, 2)) / (size(x, 2) - 1)

@testset "the kept step size passed the search's test, twice that size did not" begin
    # Scales above 0.1 make the search double, scales below make it halve.
    for scale in (0.01, 1.0, 5.0), seed in 1:5
        target = DiagGaussian(zeros(3), fill(scale, 3))
        kinetic_energy = W._scale_energy(Diagonal(ones(3)))
        Q = DynamicHMC.evaluate_ℓ(target, fill(scale, 3) .* [1, -1, 0.5])
        kept = W._unadapted_stepsize(Xoshiro(seed), kinetic_energy, target, Q)
        ratio = DynamicHMC.local_log_acceptance_ratio(W._hamiltonian(kinetic_energy, target),
            DynamicHMC.PhasePoint(Q, DynamicHMC.rand_p(Xoshiro(seed), kinetic_energy)))
        threshold = DynamicHMC.InitialStepsizeSearch().log_threshold
        @test ratio(kept) > threshold
        @test ratio(2kept) <= threshold
    end
end

@testset "limit $limit, one window keeps the searched step size" for limit in (0, 1)
    result, log = sample(narrow, limit; init=unit, variance_cond_target=Inf)
    @test first(log).stepsize < 0.1
    @test !any(is_restart, log)
    @test result.stepsize == first(log).stepsize
    @test result.n_divergent_samples == 0
end

@testset "limit $limit, a metric that is never refitted" for limit in (0, 1)
    result, log = sample(narrow, limit; init=(; position, scale=Diagonal(ones(3))), adaptation=:stepsize)
    @test all(x -> x.stepsize < 0.1, log)
    @test result.n_divergent_samples == 0
    @test moved(result.posterior_position) > 0.9
end

@testset "limit $limit, a restart searches under its new metric" for limit in (0, 1)
    result, log = sample(narrow, limit; init=unit, n_evaluations=50)
    @test any(is_restart, log)
    # The refitted metric whitens the target, so its step size is far larger.
    @test result.stepsize > 10 * first(log).stepsize
    @test all(x -> x.updates == 0, log)
    @test result.n_divergent_samples == 0
    @test moved(result.posterior_position) > 0.3
end

@testset "limit $limit, a correlated normal from the default start" for limit in (0, 1)
    for seed in 1:3
        result, _ = sample(AR1(50, 0.95), limit; seed)
        @test result.n_divergent_samples == 0
        @test moved(result.posterior_position) > 0.9
    end
end

# An opt-in halving lowers the step size without an update, and stays in force.
@testset "limit $limit, a halving survives a restart" for limit in (0, 1)
    captured = Ref{Any}()
    adaptive_warmup_mcmc(Xoshiro(20261224), narrow; init=unit, n_draws=100, progress=nothing,
        stepsize_adaptation_limit=limit, variance_cond_target=Inf, divergence_tolerance=0.5,
        callback=(state, stage) -> (captured[] = state; false))
    state = captured[]
    kept = state.stepsize
    state.n_divergent_samples = state.n_samples   # as if every draw had diverged
    @test W._halve_stepsize!(state)
    @test state.stepsize == kept / 2
    state.restart = true
    rng = copy(state.rng)
    W._finish_outer_iteration!(state)
    @test state.current_transition_counter == 0
    @test state.stepsize == W._unadapted_stepsize(rng, state.kinetic_energy,
        parent(state.recording_lpdf), state.position_and_gradient) / 2
end

# An online centering installation starts a new adaptation, and the same transition can
# end its window with a restart: an average without updates at an adapting limit.
@testset "a restart right after a new adaptation started keeps its step size" begin
    captured = Ref{Any}()
    adaptive_warmup_mcmc(Xoshiro(20261224), narrow; init=unit, n_draws=100, progress=nothing,
        callback=(state, stage) -> (captured[] = state; false))
    state = captured[]
    W._drop_retained_draws!(state)
    state.stepsize_state = DynamicHMC.initial_adaptation_state(state.stepsize_adaptation, 0.3)
    state.stepsize = DynamicHMC.current_ϵ(state.stepsize_state)
    state.restart = true
    W._finish_outer_iteration!(state)
    @test state.current_transition_counter == 0
    @test state.stepsize ≈ 0.3
end

@testset "limit 2 adapts: the search's own start, then the average" begin
    result, log = sample(narrow, 2; init=unit, variance_cond_target=Inf)
    @test last(log).updates == 1
    @test result.stepsize != first(log).stepsize
    # The start of an adaptation is still DynamicHMC's result, failed step included.
    wide = DiagGaussian(zeros(3), ones(3))
    start(limit) = first(last(sample(wide, limit; init=unit))).stepsize
    @test start(2) == 2 * start(1) == 2 * start(0)
end
end
