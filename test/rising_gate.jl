@testitem "Rising-log-density gate on the window that reaches n_draws" setup=[WarmupHMCSharedFixtures] begin
    using Test, WarmupHMC
    using Random, LinearAlgebra, Logging, Statistics
    using LogDensityProblems
    using Serialization

# Focused invocation from the package root:
# julia --startup-file=no --project=test -e 'using TestItemRunner; using LinearAlgebra;
# BLAS.set_num_threads(1); TestItemRunner.run_tests(pwd(); filter=ti->endswith(ti.filename, "rising_gate.jl"))'

# A run ends as soon as its retained draws reach `n_draws`. A chain that has not
# reached the bulk of the posterior by then used to be returned as finished: its
# log density was still rising across the retained draws (todo 0nqig9w, from
# snag completion-quoru-307af450: one chain rose 7,318 nats over its 250
# draws). When the mean log density of the second half of the retained draws
# exceeds that of the first half by more than `max_log_density_rise` times
# sqrt(d/2), warm-up restarts where the chain is instead, at most twice per run,
# and then the draws are returned with a warning (user decision
# WarmupHMC/decisions/2026-12-01T13-11-56-744-12wz3r0, a stopgap).

# A chain that is still climbing at `n_draws`: a Gaussian whose scales span four
# orders of magnitude, every coordinate started 1,000 of its own scales from the
# mode (log density about -5e6), with a unit initial metric. The step size has to
# suit the narrowest scale, so the chain crosses the wide coordinates slowly:
# measured on three seeds with the gate off, it was still rising by about 100
# nats per draw when its 100 draws were retained (rise 1,769 to 3,685 in units
# of sqrt(d/2); the reported chain's was 1,092). A standard normal started far
# out is no such control: its trajectories swing through the mode, and it
# arrives during warm-up even from a log density of -50,000. The start is given
# directly, so Pathfinder does not move it to the mode first.
const D = 10
far_target = DiagGaussian(zeros(D), exp10.(range(-2, 2; length=D)))
far_init = (; position=1e3 .* far_target.sigma, squared_scale=ones(D))
# A target the gate leaves alone, from the default start.
target = DiagGaussian(zeros(D), ones(D))
gate_counts(counts) = (state, stage) -> (push!(counts, state.rising_gate_restarts); false)
rise(result) = WarmupHMC._log_density_rise(result.posterior_log_density, D)

@testset "the statistic: half-to-half rise in units of sqrt(d/2)" begin
    # A linear climb of s per draw over n draws rises s * n / 2 between halves.
    @test WarmupHMC._log_density_rise(collect(1.0:100.0), 2) ≈ 50.0
    @test WarmupHMC._log_density_rise(fill(-3.0, 100), 8) == 0.0
    # Only a rise counts: a falling chain (a start at the mode settling into the
    # typical set) gives a negative value.
    @test WarmupHMC._log_density_rise(collect(100.0:-1.0:1.0), 2) ≈ -50.0
end

@testset "the gate restarts at most twice, then warns and returns the draws" begin
    counts = Int[]
    dir = mktempdir()
    result = @test_logs (:warn, r"rising-gate restarts") match_mode=:any adaptive_warmup_mcmc(
        Xoshiro(20261201), far_target; init=far_init, n_draws=100,
        checkpoint_dir=dir, callback=gate_counts(counts), progress=nothing)
    @test maximum(counts) == 2
    @test last(counts) == 2
    @test size(result.posterior_position, 2) >= 100
    # Positive control of the scenario: the returned draws are still climbing.
    @test rise(result) > WarmupHMC._DEFAULT_MAX_LOG_DENSITY_RISE
    # Every gate restart dropped a full draw set, kept under `dropped_*` as at any restart.
    gate_windows = [i for i in 2:length(counts) if counts[i] > counts[i-1]]
    @test length(gate_windows) == 2
    for w in gate_windows
        payload = deserialize(joinpath(dir, "cp_window_$(w - 1).jls"))
        @test isempty(payload.posterior_position)
        @test size(payload.dropped_posterior_position, 2) >= 100
    end

    @testset "the count is checkpointed, so a resume keeps the bound" begin
        payload = deserialize(joinpath(dir, "cp_latest.jls"))
        @test payload.rising_gate_restarts == 2
        resumed_counts = Int[]
        # Still climbing at the resumed run's `n_draws`, but past its bound: it warns
        # instead of restarting a third time.
        resumed = @test_logs (:warn, r"rising-gate restarts") match_mode=:any adaptive_warmup_mcmc(
            Xoshiro(1), far_target; n_draws=200, checkpoint_dir=dir,
            resume=true, callback=gate_counts(resumed_counts), progress=nothing)
        @test all(==(2), resumed_counts)
        @test size(resumed.posterior_position, 2) >= 200
    end

    @testset "a checkpoint written before the key existed resumes with the count at zero" begin
        old = deserialize(joinpath(dir, "cp_latest.jls"))
        legacy = NamedTuple(k => v for (k, v) in pairs(old) if k != :rising_gate_restarts)
        state = WarmupHMC.restore_state(legacy, far_target, nothing; n_draws=400)
        @test state.rising_gate_restarts == 0
    end
end

@testset "max_log_density_rise = Inf switches the gate off" begin
    counts = Int[]
    result = adaptive_warmup_mcmc(Xoshiro(20261201), far_target; init=far_init, n_draws=100,
        max_log_density_rise=Inf, callback=gate_counts(counts), progress=nothing)
    @test all(iszero, counts)
    # The same climbing draws are returned as finished, as before the gate existed.
    @test rise(result) > WarmupHMC._DEFAULT_MAX_LOG_DENSITY_RISE
end

@testset "a run the gate does not fire on is unchanged" begin
    # Default threshold against the gate switched off, same seed: draw for draw
    # equal. The gate reads only the recorded log densities: no evaluation, no
    # random number.
    counts = Int[]
    default = adaptive_warmup_mcmc(Xoshiro(20261202), target; n_draws=300,
        callback=gate_counts(counts), progress=nothing)
    off = adaptive_warmup_mcmc(Xoshiro(20261202), target; n_draws=300,
        max_log_density_rise=Inf, progress=nothing)
    @test all(iszero, counts)
    @test default.posterior_position == off.posterior_position
    @test default.total_evaluation_counter == off.total_evaluation_counter
end

@testset "non-positive or NaN thresholds are refused" begin
    for bad in (0.0, -1.0, NaN)
        @test_throws ArgumentError adaptive_warmup_mcmc(Xoshiro(1), target; n_draws=10,
            max_log_density_rise=bad, progress=nothing)
    end
end
end
