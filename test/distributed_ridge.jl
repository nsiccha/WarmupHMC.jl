@testitem "collective reflections retain the fit and restart safeguards" begin
    using Test, WarmupHMC, Random, LinearAlgebra, Statistics, Distributions
    const WH = WarmupHMC
    metric(d) = WH.MatrixFactorization(WH.SuccessiveReflections(d), Diagonal(ones(d)))
    function ridge(rng, d, n)
        z = rand(rng, TDist(7), n)
        e = randn(rng, d - 1, n)
        p = [z'; e .- z']
        g = [(-8 .* z ./ (7 .+ z.^2))' .- sum(e; dims=1); -e]
        p, g
    end

    d = 257
    p, g = ridge(Xoshiro(918), d, 1000)
    pv, gv = ridge(Xoshiro(919), d, 1000)
    before = copy(p), copy(g)
    ratios = std.(eachrow(p)) .* std.(eachrow(g))
    @test findall(>=(log(2)), abs2.(log.(ratios))) == [1]
    baseline, candidate = metric(d), metric(d)
    old_loss = WH._fit_scale_then_reflect!(baseline, p, g; collective_reflection=false)
    limits = falses(d)
    new_loss = WH.update_loss!(candidate, p, g; tail_limits=limits)
    @test isempty(baseline.m1.reflections)
    @test 1 <= length(candidate.m1.reflections) <= WH._DEFAULT_MAX_REFLECTIONS
    @test new_loss < old_loss / 1.1
    @test WH._frame_loss(candidate, pv, gv) < WH._frame_loss(baseline, pv, gv) / 1.1
    @test p == before[1] && g == before[2]
    @test first(candidate.m1.idxs) == collect(1:d)
    @test all(length(idx) <= d for idx in candidate.m1.idxs)
    # The full direction must still pass the original projected loss test.
    r = first(candidate.m1.reflections)
    j = argmax(abs2.(r))
    v = -2r[j] .* r
    v[j] += 1
    @test WH._direction_loss(v, p, g) <= log(2)
    # The diagonal and its tail telemetry describe the selected frame.
    diagonal, reference_limits = Diagonal(ones(d)), falses(d)
    reflected_p = stack(candidate.m1 \ x for x in eachcol(p))
    reflected_g = stack(candidate.m1' * x for x in eachcol(g))
    @test WH.update_loss!(diagonal, reflected_p, reflected_g;
        tail_limits=reference_limits) ≈ new_loss
    @test diagonal.diag ≈ candidate.m2.diag
    @test limits == reference_limits
    for cap in (0, 1, 2)
        bounded = metric(d)
        WH.update_loss!(bounded, p, g; max_reflections=cap)
        @test length(bounded.m1.reflections) <= cap
        @test cap != 1 || length(bounded.m1.reflections) == 1
        @test WH.scale_from_data(WH.scale_data(bounded)) * ones(d) ≈ bounded * ones(d)
    end

    # Averaging the one bad coordinate with hundreds of mildly bad ones masks
    # this improvement under the old restart threshold. Its worst-coordinate
    # improvement and relative metric condition supply independent witnesses.
    options = (; diagonal=Diagonal(ones(d)),
        pathfinder=WH.MatrixFactorization(Diagonal(ones(d)), Diagonal(ones(d))),
        adaptive=metric(d))
    saved = deepcopy(options)
    @test WH._metric_change_condition_impl(options, :diagonal, p, g;
        collective_restart=false) < 2
    @test WH._metric_change_condition(options, :diagonal, p, g) > 2
    # Unfitted diagnostic buffers are uninitialized and can contain NaNs.
    @test isequal(options, saved)
    @test p == before[1] && g == before[2]
    WH.update_loss!(options.adaptive, p, g)
    @test WH._metric_change_condition(options, :adaptive, p, g) ≈ 1

    # A broad curved direction can lower the mean score while fitting that
    # direction badly. It must not bypass the one-dimensional safeguard.
    rng = Xoshiro(918)
    z = randn(rng, 2000)
    e = randn(rng, 64, 2000)
    curved_p = [z'; e .- z' .- 0.3 .* (z'.^2 .- 1)]
    curved_g = [-z' .- (1 .+ 0.6 .* z') .* sum(e; dims=1); -e]
    v = WH.grad_cov_ev(curved_g, curved_p .- mean(curved_p; dims=2))
    @test WH._direction_loss(v, curved_p, curved_g) > log(2)
    plain, guarded = metric(65), metric(65)
    @test WH.update_loss!(guarded, curved_p, curved_g) ==
        WH._fit_scale_then_reflect!(plain, curved_p, curved_g; collective_reflection=false)
    @test guarded == plain
end
