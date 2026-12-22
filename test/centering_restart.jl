@testmodule CenteringRestartFixtures begin
using LogDensityProblems, Random, WarmupHMC
using WarmupHMC: reparametrizer
using DifferentiationInterface, Enzyme
export FunnelTarget, funnel_map, ordered_funnel_map, funnel_problem, exact_halo, centerings,
    reparametrizer, funnel_plan, declining_plan

# Neal's funnel in MODEL coordinates: v ~ N(0, 3²), x_i ~ N(0, exp(v)), with an
# analytic gradient. Snag window-centering-d8bb2388: on this target a chain whose
# linear frame fit the marginal scales never restarted, so it kept its centered
# start for the whole run.
struct FunnelTarget
    d::Int
end
LogDensityProblems.dimension(p::FunnelTarget) = p.d
LogDensityProblems.capabilities(::Type{FunnelTarget}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(p::FunnelTarget, y) = first(LogDensityProblems.logdensity_and_gradient(p, y))
function LogDensityProblems.logdensity_and_gradient(p::FunnelTarget, y)
    v = y[1]; x = y[2:end]; e = exp(-v)
    (-v^2 / 18 - sum(abs2, x) * e / 2 - (p.d - 1) * v / 2,
     [-v / 9 + sum(abs2, x) * e / 2 - (p.d - 1) / 2; -x .* e])
end
half_v(y) = y[1] / 2
pair(i, c) = i => Reparametrization(PartiallyCentered(1.0), PartiallyCentered(c), 0.0, half_v)
# Every x_i is centered on 0 with log-scale v/2; `c` is the source centering.
funnel_map(d, c) = IndexedReparametrization([pair(i, c) for i in 2:d])
# The same pairs split over two indexed stages.
ordered_funnel_map(d, c) = OrderedReparametrization(
    IndexedReparametrization([pair(i, c) for i in 2:3]),
    IndexedReparametrization([pair(i, c) for i in 4:d]))
map_dimension(map::IndexedReparametrization) = 1 + length(map.pairs)
map_dimension(map::OrderedReparametrization) = 1 + sum(s -> length(s.pairs), map.stages)
funnel_problem(map; scoring_plan=nothing) =
    ReparametrizedProblem(map, FunnelTarget(map_dimension(map)), AutoEnzyme(); scoring_plan)

# A plan that scores the funnel's pairs itself: it moves the observed coordinate
# and gradient to the candidate's frame, from the log-scale v/2.
funnel_plan() = CandidateScoringPlan((ir, q, g) -> (q, g),
    ((q, g), pair_number, i, rule, candidate) -> begin
        shift = (candidate.c - rule.source.c) * q[1] / 2
        ((1 - candidate.c) * q[1] / 2, q[i] * exp(shift), g[i] * exp(-shift))
    end)
# A plan that hands every pair to WarmupHMC's own score.
declining_plan() = CandidateScoringPlan((ir, q, g) -> nothing, (f, j, i, rule, c) -> nothing)

# Exact posterior draws mapped into the problem's source frame, with the source
# frame's gradients: the evidence a well-mixed window's halo holds.
function exact_halo(problem, n; rng=Xoshiro(1))
    map = reparametrizer(problem)
    d = LogDensityProblems.dimension(problem)
    model = reduce(hcat, [(v = 3randn(rng); [v; exp(v / 2) .* randn(rng, d - 1)]) for _ in 1:n])
    P = reduce(hcat, [last(WarmupHMC.InverseFunctions.inverse(map)(collect(y))) for y in eachcol(model)])
    G = reduce(hcat, [last(LogDensityProblems.logdensity_and_gradient(problem, q)) for q in eachcol(P)])
    P, G
end
centerings(map::IndexedReparametrization) = [last(p).source.c for p in map.pairs]
centerings(problem) = centerings(reparametrizer(problem))
end

@testitem "centering restart test: the gap between the current and the best centering" setup=[CenteringRestartFixtures] begin
    using Test, WarmupHMC, Random
    const W = WarmupHMC
    gap(problem, P, G) = W._centering_loss_gap(reparametrizer(problem), candidate_scoring_losses(problem, P, G))

    # A centered source on the funnel's exact draws: every pair's best candidate is
    # (nearly) non-centered, far below the centered loss.
    for map in (funnel_map(5, 1.0), ordered_funnel_map(5, 1.0))
        problem = funnel_problem(map)
        P, G = exact_halo(problem, 1000)
        P0, G0 = copy(P), copy(G)
        rows = candidate_scoring_losses(problem, P, G)
        @test gap(problem, P, G) > 0.5
        # It reads the halo and the controls and changes neither.
        @test P == P0 && G == G0
        @test all(==(1.0), map isa IndexedReparametrization ? centerings(map) :
                  reduce(vcat, centerings.(map.stages)))
        best = Dict((get(r, :stage_number, 0), r.pair_number) => r for r in rows
                    if r.loss == minimum(s.loss for s in rows if s.pair_number == r.pair_number &&
                                         get(s, :stage_number, 0) == get(r, :stage_number, 0)))
        @test all(r -> r.candidate <= 0.2, values(best))
    end
    # A non-centered source on the same posterior: the current centering is the
    # best or within noise of it, so the test does not restart.
    for map in (funnel_map(5, 0.0), ordered_funnel_map(5, 0.0))
        problem = funnel_problem(map)
        P, G = exact_halo(problem, 1000)
        @test gap(problem, P, G) < 0.05
    end
end

@testitem "centering restart test: which rows and pairs it reads" setup=[CenteringRestartFixtures] begin
    using Test, WarmupHMC
    const W = WarmupHMC
    # One accessor: the pairs must share a concrete element type.
    log_scale(y) = y[1] / 2
    map = IndexedReparametrization([
        2 => Reparametrization(PartiallyCentered(1.0), PartiallyCentered(1.0), 0.0, log_scale),
        3 => Reparametrization(PartiallyCentered(1.0), PartiallyCentered(0.37), 0.0, log_scale),
        4 => Reparametrization(PartiallyCentered(1.0), PartiallyCentered(0.5), 0.0, log_scale)])
    row(pair, c, loss) = (; pair_number=pair, index=pair + 1, candidate=c, loss, groups=10, effective_n=10.0)
    rows = [
        # Pair 1: current 1.0 scores -0.2, the best candidate -0.9.
        row(1, 0.0, -0.9), row(1, 0.5, missing), row(1, 1.0, -0.2),
        # Pair 2: its current 0.37 is not a scored candidate, so it is not tested.
        row(2, 0.0, -1.0), row(2, 1.0, 0.9),
        # Pair 3: its current loss is not finite, so it is not tested.
        row(3, 0.0, -1.0), row(3, 0.5, NaN),
        # A Markov chain state's row carries no pair number and is not read.
        (; chain_number=1, state_number=1, index=5, phi=0.0, psi=0.0, candidate=0.0, loss=-5.0,
           groups=10, effective_n=10.0)]
    @test W._centering_loss_gap(map, rows) ≈ 0.7
    # Without pair 1's best candidate its current centering is the best it has.
    @test W._centering_loss_gap(map, rows[2:end]) == 0
    @test W._centering_loss_gap(map, filter(r -> get(r, :pair_number, 0) != 1, rows)) == 0
    # Losses still `missing` (two or fewer groups) give no gap.
    @test W._centering_loss_gap(map, [row(1, 0.0, missing), row(1, 1.0, missing)]) == 0
end

@testitem "centering_restart_gap: validation" setup=[CenteringRestartFixtures] begin
    using Test, WarmupHMC, Random
    const W = WarmupHMC
    @test W._validate_centering_restart_gap(0.1) === 0.1
    @test W._validate_centering_restart_gap(1) === 1.0
    @test W._validate_centering_restart_gap(Inf) === Inf
    for bad in (0, -0.1, NaN, "0.1", nothing)
        @test_throws ArgumentError W._validate_centering_restart_gap(bad)
    end
    @test_throws ArgumentError adaptive_warmup_mcmc(Xoshiro(1), funnel_problem(funnel_map(3, 1.0));
        centering_restart_gap=0.0, progress=nothing)
end

@testitem "centering restart test: a fitting linear frame no longer freezes the centering" setup=[CenteringRestartFixtures] begin
    using Test, WarmupHMC, Random, Statistics
    # `variance_cond_target=Inf` switches off both linear restart tests, so
    # whatever restarts these runs is the centering test. Without it no window
    # restarts and the centered start is never refit: the frozen centering of
    # snag window-centering-d8bb2388.
    config = (; n_draws=400, progress=nothing, variance_cond_target=Inf,
              init=(; position=[0.5, 0.3, -0.4, 0.2, 0.1], squared_scale=ones(5)))
    # The callback sees every window boundary; a restart has just reset the
    # window's transition counter.
    restarts(counter) = (state, stage) -> (stage === :window && state.current_transition_counter == 0 &&
                                            (counter[] += 1); false)
    # The halo (`:linear_pool`) and a streaming mode's pending curve.
    for nonlinear_evidence in (:linear_pool, :all_good_leaves), seed in 1:3
        frozen = funnel_problem(funnel_map(5, 1.0))
        n_frozen = Ref(0)
        adaptive_warmup_mcmc(Xoshiro(seed), frozen; config..., nonlinear_evidence,
                             centering_restart_gap=Inf, callback=restarts(n_frozen))
        @test n_frozen[] == 0
        @test all(==(1.0), centerings(frozen))

        refit = funnel_problem(funnel_map(5, 1.0))
        n_refit = Ref(0)
        res = adaptive_warmup_mcmc(Xoshiro(seed), refit; config..., nonlinear_evidence,
                                   callback=restarts(n_refit))
        @test n_refit[] >= 1
        @test all(<=(0.5), centerings(refit))
        @test 2.4 < std(res.posterior_position[1, :]) < 3.6
    end

    # A `CandidateScoringPlan` fills the curve the refit selects from, with its own
    # scores or, for a pair it declines, WarmupHMC's.
    for plan in (funnel_plan, declining_plan), seed in 1:3
        frozen = funnel_problem(funnel_map(5, 1.0); scoring_plan=plan())
        n_frozen = Ref(0)
        adaptive_warmup_mcmc(Xoshiro(seed), frozen; config...,
                             centering_restart_gap=Inf, callback=restarts(n_frozen))
        @test n_frozen[] == 0
        @test all(==(1.0), centerings(frozen))

        refit = funnel_problem(funnel_map(5, 1.0); scoring_plan=plan())
        n_refit = Ref(0)
        res = adaptive_warmup_mcmc(Xoshiro(seed), refit; config..., callback=restarts(n_refit))
        @test n_refit[] >= 1
        @test all(<=(0.5), centerings(refit))
        @test 2.4 < std(res.posterior_position[1, :]) < 3.6
    end

    # A `WindowSelectionPlan` scores no candidates, so there is nothing to test:
    # no window restarts and its rule is never asked.
    asked = Ref(0)
    selected = funnel_problem(funnel_map(5, 1.0);
        scoring_plan=WindowSelectionPlan((ir, P, G) -> (asked[] += 1; false)))
    n_selected = Ref(0)
    adaptive_warmup_mcmc(Xoshiro(1), selected; config..., callback=restarts(n_selected))
    @test n_selected[] == 0 && asked[] == 0

    # A target without a reparametrization: the test has nothing to read, and the
    # run is the same with it switched off.
    plain = FunnelTarget(3)
    a = adaptive_warmup_mcmc(Xoshiro(7), plain; n_draws=200, progress=nothing)
    b = adaptive_warmup_mcmc(Xoshiro(7), plain; n_draws=200, progress=nothing, centering_restart_gap=Inf)
    @test a.posterior_position == b.posterior_position
    @test a.total_evaluation_counter == b.total_evaluation_counter
end
