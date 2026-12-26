# julia --project=web web/verify_posteriordb_reparametrizations.jl
# The dashboard environment has PosteriorDB. No Stan compilation or model fit.
using Test, PosteriorDB, WarmupHMC
using WarmupHMCWeb: reparametrization

no_compile() = error("a data-backed map requested a compiled model")

# Move the source away from the target so applying the map reads the accessors.
# An identity map would skip them, including a bad mean or log-scale index.
function opposite_map(name, data)
    spec = reparametrization(name, no_compile, data)
    @test !isempty(spec.pairs)
    @test all(a -> !(Core.Box in fieldtypes(typeof(a))),
              (a for (_, r) in spec.pairs for a in r.args if a isa Function))
    IndexedReparametrization([
        i => Reparametrization(r.target, PartiallyCentered(1-r.target.c), r.args...)
        for (i, r) in spec.pairs])
end

function check_schools(n, centered)
    name = "eight_schools-eight_schools_" * (centered ? "centered" : "noncentered")
    ir = opposite_map(name, Dict("J" => n))
    x = [collect(1.0:n); 0.3; log(2.)]
    jac, y = ir(x)
    @test first.(ir.pairs) == 1:n
    @test y[1:n] ≈ (centered ? 0.3 .+ 2 .* x[1:n] : (x[1:n] .- 0.3) ./ 2)
    @test y[n+1:end] == x[n+1:end]
    @test jac ≈ (centered ? n : -n) * log(2.)
end

function check_gp(name, data)
    ir = opposite_map(name, data)
    a, b = data["slambda_1"], data["slambda_sigma_1"]
    n, m = size(a, 1), size(b, 1)
    @test first.(ir.pairs) == [4:3+n; 7+n:6+n+m]
    x = [0., log(2.), log(0.1), ones(n)..., 0., log(3.), log(0.2), ones(m)...]
    jac, y = ir(x)
    # Square root of the isotropic squared-exponential spectral density.
    sd(f, scale, len) = sqrt(scale^2 * (sqrt(2π)*len)^length(f) * exp(-len^2 * sum(abs2, f)/2))
    scales = [map(f -> sd(f, 2., 0.1), eachrow(a)); map(f -> sd(f, 3., 0.2), eachrow(b))]
    @test y[first.(ir.pairs)] ≈ inv.(scales)
    @test jac ≈ -sum(log, scales)
end

@testset "PosteriorDB coordinate maps" begin
    for n in (3, 11), centered in (true, false)
        check_schools(n, centered)
    end
    gp = "mcycle_gp-accel_gp"
    check_gp(gp, Dict("slambda_1" => [0.2, 0.3, 0.4], "slambda_sigma_1" => [0.1, 0.2]))
    check_gp(gp, Dict("slambda_1" => [1. 2.; 3. 4.], "slambda_sigma_1" => [2. 3.]))
    p = PosteriorDB.posterior(PosteriorDB.database(), gp)
    check_gp(gp, PosteriorDB.load(PosteriorDB.dataset(p)))
    @test isempty(reparametrization("other-unknown_centered", no_compile, nothing).pairs)
    @test first.(reparametrization("funnel", () -> 7, nothing).pairs) == 2:7
    @test first.(reparametrization("eight_schools-eight_schools_centered", 10, nothing).pairs) == 1:8
end
