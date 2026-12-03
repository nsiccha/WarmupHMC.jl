@testitem "Reparametrizations" setup=[WarmupHMCSharedFixtures] begin
    using Test, WarmupHMC
    using Random, LinearAlgebra, Statistics
    using LogDensityProblems
    using Pkg, TOML
    using Distributions
    using DifferentiationInterface, Enzyme

# Unit tests for src/Reparametrizations.jl — the 4 exported reparametrization
# types (ReparametrizedProblem, IndexedReparametrization, PartiallyCentered,
# Reparametrization): round-trip / inverse correctness + logdensity wiring.

const PC = WarmupHMC.PartiallyCentered
const Rep = WarmupHMC.Reparametrization
const IR = WarmupHMC.IndexedReparametrization
const RP = WarmupHMC.ReparametrizedProblem
const reparam = WarmupHMC.reparam
const rinverse = WarmupHMC.inverse   # InverseFunctions.inverse, imported into WarmupHMC

@testset "Reparametrization inverse (constant args)" begin
    loc, log_scale = 0.5, 0.2
    r = Rep(PC(1.0), PC(0.0), loc, log_scale)
    x = 0.9
    ljac, y = reparam(r, x, nothing)             # 2nd arg is the vector for extractors; unused for constants
    @test (ljac, y) == reparam(PC(1.0), PC(0.0), x, loc, log_scale)
    ri = rinverse(r)
    @test ri.target.c == r.source.c              # inverse swaps target/source
    @test ri.source.c == r.target.c
    ljac2, z = reparam(ri, y, nothing)
    @test z ≈ x
    @test ljac + ljac2 ≈ 0
end

@testset "Reparametrization with extractor args" begin
    # loc from x[2], log_scale from x[3]
    r = Rep(PC(1.0), PC(0.0), x -> x[2], x -> x[3])
    xv = [0.9, 0.5, 0.2]                          # (value, loc, log_scale)
    ljac, y = reparam(r, xv[1], xv)
    @test ljac ≈ xv[3]
    @test y ≈ xv[2] + xv[1] * exp(xv[3])
end

# A callable struct is called like a `Function` (it used to be taken for a
# constant and fail later inside `reparam`; snag regularised-hors-bcdcdd84).
struct _LogScaleSum{I}
    idx::I
end
(f::_LogScaleSum)(x) = sum(x[i] for i in f.idx)

@testset "Reparametrization with callable-struct args" begin
    r = Rep(PC(1.0), PC(0.0), 0.0, _LogScaleSum((2, 3)))
    xv = [0.9, 0.5, 0.2]
    ljac, y = reparam(r, xv[1], xv)
    @test ljac ≈ xv[2] + xv[3]
    @test y ≈ xv[1] * exp(xv[2] + xv[3])
    @test reparam(r, xv[1], xv) == reparam(Rep(PC(1.0), PC(0.0), 0.0, x -> x[2] + x[3]), xv[1], xv)
end

@testset "IndexedReparametrization round-trip + passthrough" begin
    n = 5
    loc_idx, scale_idx = 4, 5                     # not among the transformed dims ⇒ passthrough
    ir = IR([
        i => Rep(PC(0.0), PC(1.0), x -> x[loc_idx], x -> x[scale_idx])
        for i in 1:3
    ])
    x = randn(n)
    ljac1, y = ir(x)
    @test y[loc_idx] == x[loc_idx]               # untransformed dims unchanged
    @test y[scale_idx] == x[scale_idx]
    @test y[1:3] != x[1:3]                        # transformed dims move
    ljac2, z = rinverse(ir)(y)                    # inverse recovers x
    @test z ≈ x
    @test ljac1 + ljac2 ≈ 0
    # empty ⇒ identity
    ir0 = IR([])
    lj, y0 = ir0(x)
    @test lj == 0
    @test y0 == x
end

@testset "ReparametrizedProblem logdensity" begin
    n = 5
    inner = DiagGaussian(zeros(n), ones(n))
    x = randn(n)
    # identity reparam ⇒ same dimension / capabilities / logdensity
    rp0 = RP(IR([]), inner)
    @test LogDensityProblems.dimension(rp0) == n
    @test LogDensityProblems.capabilities(typeof(rp0)) == LogDensityProblems.capabilities(typeof(inner))
    @test LogDensityProblems.logdensity(rp0, x) ≈ LogDensityProblems.logdensity(inner, x)
    # non-trivial reparam ⇒ logdensity = ljac + inner(y)
    loc_idx, scale_idx = 4, 5
    ir = IR([i => Rep(PC(0.0), PC(1.0), x -> x[loc_idx], x -> x[scale_idx]) for i in 1:3])
    rp = RP(ir, inner)
    ljac, y = ir(x)
    @test LogDensityProblems.logdensity(rp, x) ≈ ljac + LogDensityProblems.logdensity(inner, y)
end

# A coordinate sitting EXACTLY on its own centered location used to lose its whole
# gradient contribution. `reparam` computed `y` with `LogExpFunctions.xexpy(x -
# source.c * loc, ljac)`, and `xexpy` returns a CONSTANT zero when its first
# argument is zero and `ljac` is finite — a branch whose derivative is 0 where the
# true derivative is `exp(ljac)`. No error and no NaN, just a silently wrong
# gradient, so nothing here would have caught it except a finite-difference check
# aimed at the exact trigger.
#
# `source.c == 0` is the case to guard: fully non-centered is an ordinary
# configuration, and there the trigger collapses to `x_i == 0`, which is an
# entirely plausible coordinate value. Measured before the fix at
# `x = [0.7, 0, 0, 0, 0]`: 49% off central differences.
@testset "gradient at a coordinate exactly on its centered location" begin
    n = 5
    inner = DiagGaussian(zeros(n), ones(n))

    # `x_i - source.c * loc == 0` for every one of these, by construction
    triggers = [
        ("non-centered, one zero coordinate", 0.0, [0.7, 0.0, 0.3, 0.4, -0.1]),
        ("non-centered, several zeros",       0.0, [0.7, 0.0, 0.0, 0.0, -0.1]),
        # loc = x[4]; with source.c = 0.5 the trigger is x_i == 0.5 * x[4]
        ("half-centered, x_i == 0.5 * loc",   0.5, [0.4, 0.4, 0.4, 0.8, 0.25]),
    ]
    for (label, c_source, x) in triggers
        ir = IR([i => Rep(PC(1.0), PC(c_source), x -> x[4], x -> x[5]) for i in 1:3])
        rp = RP(ir, inner, AutoEnzyme())
        _, g = LogDensityProblems.logdensity_and_gradient(rp, x)
        ref = fd_gradient(z -> LogDensityProblems.logdensity(rp, z), x)
        @test g ≈ ref rtol = 1e-4
        # the specific failure was an exact zero where the reference is not zero
        for i in 1:3
            abs(ref[i]) > 1e-8 && @test !iszero(g[i])
        end
    end

end
end

@testitem "Centering control types survive adaptation" begin
    using Test, WarmupHMC, Random
    const PC = WarmupHMC.PartiallyCentered
    const SC = WarmupHMC.ScaleCentered
    const Rep = WarmupHMC.Reparametrization
    const IR = WarmupHMC.IndexedReparametrization

    rng = Xoshiro(195572)
    u, location = randn(rng, 400), randn(rng, 400)
    original = permutedims(hcat(u .+ 0.6 .* location, location))
    gradient = permutedims(hcat(-u, zeros(400)))
    location_at(x) = x[2]
    for c in (1, true, 1//1, 1f0, 1.0, big"1.0")
        F = typeof(float(c))
        @test typeof(PC(c).c) === typeof(c) # Producer's scalar API stays generic.
        rule = Rep(PC(c), PC(c), location_at, 0.0)
        @test typeof(rule.target.c) === F
        @test typeof(rule.source.c) === F
        @test WarmupHMC.inverse(WarmupHMC.inverse(rule)) == rule
        ir = IR([1 => rule])
        pair_type = eltype(ir.pairs)
        x, g = copy(original), copy(gradient)
        WarmupHMC.optimize!(ir, x, g)
        selected = last(only(ir.pairs))
        @test eltype(ir.pairs) === pair_type
        @test typeof(selected.source.c) === F
        @test 0 < selected.source.c < 1
        @test selected.target.c == 1
        @test selected.source.c ≈ F(2)/F(5) atol=eps(F)*4
        # Transporting to the selected source must preserve every model value.
        model_values = [WarmupHMC.reparam(selected, x[1, j], view(x, :, j))[2]
                        for j in axes(x, 2)]
        @test model_values ≈ original[1, :] atol=1e-6
        @test x[2, :] == original[2, :]
        @test g == gradient
        grid = WarmupHMC.reparametrization_candidates(rule.source)
        @test all(p -> typeof(p.c) === F, grid)
        @test [p.c for p in grid] == collect(range(zero(F), one(F), 11))
        scale_grid = WarmupHMC.reparametrization_candidates(
            rule.source; scale_grid=(-1.5, 0.0, 1.5))
        @test all(p -> typeof(p.midpoint) === F, scale_grid)
        scale_rule = Rep(PC(c), SC(c), 0.0, 0.0)
        @test typeof(scale_rule.source.midpoint) === F
        @test only(WarmupHMC.reparametrization_candidates(scale_rule.source)) ===
              scale_rule.source
        # The online writeback uses the same typed grid as pool selection.
        online_ir = IR([1 => rule])
        online = WarmupHMC.OnlineReparametrizer(online_ir)
        for j in axes(original, 2)
            WarmupHMC.OnlineStatsBase.fit!(online_ir, online,
                view(original, :, j), view(gradient, :, j))
        end
        WarmupHMC.optimize!(online_ir, online)
        @test last(only(online_ir.pairs)).source.c == selected.source.c

        # A scale-centering grid must also fit the widened rule's source union.
        scale_ir = WarmupHMC._scale_centering_reparametrizer(
            IR([1 => Rep(PC(c), PC(c), 0.0, location_at)]))
        widened_type = eltype(scale_ir.pairs)
        scale_online = WarmupHMC.OnlineReparametrizer(scale_ir;
            scale_grids=[(-1.5, 0.0, 1.5)])
        for j in axes(original, 2)
            WarmupHMC.OnlineStatsBase.fit!(scale_ir, scale_online,
                view(original, :, j), view(gradient, :, j))
        end
        WarmupHMC.optimize!(scale_ir, scale_online)
        @test eltype(scale_ir.pairs) === widened_type
        @test last(only(scale_ir.pairs)).source isa SC{F}
    end
    # The existing Float64 grid remains bit-for-bit unchanged.
    @test [p.c for p in WarmupHMC.reparametrization_candidates(PC(1.0))] ==
          collect(range(0, 1, 11))
end
