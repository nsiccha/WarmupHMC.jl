# Absolute readings b_t + w_t, compared with an independently shifted model.
@testmodule MarkovOffsetFixtures begin
using LogDensityProblems, Enzyme, LinearAlgebra
export LevelModel, model_states, offset_values, AbsoluteWalk

offset_values(b::Real, x, T) = fill(b, T)
function offset_values(b, x, T)
    value = b(x)
    value isa Real ? fill(value, T) : value
end
function model_states(x, b, T)
    y = copy(x)
    y[1:T] .-= offset_values(b, x, T)
    y
end
struct LevelModel{P,B}
    model::P
    offset::B
    T::Int
end
LogDensityProblems.dimension(p::LevelModel) = LogDensityProblems.dimension(p.model)
LogDensityProblems.capabilities(::Type{<:LevelModel}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(p::LevelModel, x) =
    LogDensityProblems.logdensity(p.model, model_states(x, p.offset, p.T))
pulled(x, b, T, g) = dot(model_states(x, b, T), g)
function LogDensityProblems.logdensity_and_gradient(p::LevelModel, x)
    lp, g = LogDensityProblems.logdensity_and_gradient(p.model, model_states(x, p.offset, p.T))
    out = zero(x)
    Enzyme.autodiff(Enzyme.Reverse, pulled, Enzyme.Active, Enzyme.Duplicated(x, out),
                   Enzyme.Const(p.offset), Enzyme.Const(p.T), Enzyme.Const(g))
    lp, out
end

# A small Gaussian chain whose likelihood pins an absolute level. Its analytic
# gradient and posterior provide a check independent of both coordinate maps.
struct AbsoluteWalk
    y::Vector{Float64}
end
LogDensityProblems.dimension(p::AbsoluteWalk) = length(p.y) + 1
LogDensityProblems.capabilities(::Type{AbsoluteWalk}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(p::AbsoluteWalk, x) = first(LogDensityProblems.logdensity_and_gradient(p, x))
function LogDensityProblems.logdensity_and_gradient(p::AbsoluteWalk, x)
    T = length(p.y)
    w, b = x[1:T], x[T+1]
    innovations = [w[1]; w[2:T] - 0.9w[1:T-1]]
    precisions = [1.0; fill(4.0, T-1)]
    residual = p.y .- b .- w
    v = innovations .* precisions
    g = 16residual - v
    g[1:T-1] .+= 0.9v[2:T]
    (-dot(innovations, v) / 2 - 8sum(abs2, residual) - b^2 / 8,
     [g; 16sum(residual) - b / 4])
end
end

@testitem "MarkovChain offset: maps, Enzyme derivatives, selection and transport" setup=[WarmupHMCSharedFixtures, MarkovChainFixtures, MarkovOffsetFixtures] begin
    using Test, WarmupHMC, Random, LinearAlgebra
    using LogDensityProblems, DifferentiationInterface, Enzyme
    const W = WarmupHMC
    const LDP = LogDensityProblems
    T = 6
    rho(x) = tanh(x[8])
    initial(x) = x[9]
    drift(x) = (1 - rho(x)) * x[9]
    scales(x) = [x[7] - log1p(-rho(x)^2) / 2; fill(x[7], T - 1)]
    # A sampled scalar and a varying offset, including nonlinear dependence
    # on an untouched coordinate. The mean is distinct from the reading offset.
    offsets = (1.3, x -> x[10], x -> [x[10] + 0.1t * x[11]^2 for t in 1:T])
    pairs() = [12 => Reparametrization(PartiallyCentered(1.0), PartiallyCentered(0.4),
                                     x -> x[9], x -> x[7])]
    function build(b; external=false, kw...)
        chain = if external
            MarkovChain(1:T; coefficient=rho, log_scale=scales,
                initial=x -> initial(x) + offset_values(b, x, T)[1],
                drift=x -> begin
                    bs = offset_values(b, x, T)
                    [zero(eltype(x)); [drift(x) + bs[t] - rho(x) * bs[t-1] for t in 2:T]]
                end, kw...)
        else
            MarkovChain(1:T; coefficient=rho, log_scale=scales, initial, drift, offset=b, kw...)
        end
        IndexedReparametrization(pairs(); chains=[chain])
    end
    model = Smooth(12)
    problem(ir, b; external=false) = ReparametrizedProblem(ir,
        external ? LevelModel(model, b, T) : model, AutoEnzyme())
    x = 0.4randn(Xoshiro(17), 12)
    x[10] = 2.0
    controls = ((;), (; phi=1.0, c=0.0),
                (; phi=rand(Xoshiro(18), T), c=rand(Xoshiro(19), T)))
    @test_throws ArgumentError MarkovChain(1:T; log_scale=0.0, offset=[1.0])
    @test_throws ArgumentError MarkovChain(1:T; log_scale=0.0, offset=0.0, reference=1)
    @test_throws ArgumentError MarkovChain(1:T; log_scale=0.0, offset=0.0, level=0.0)
    for b in offsets, control in controls
        ir, external = build(b; control...), build(b; external=true, control...)
        rp, ep = problem(ir, b), problem(external, b; external=true)
        lj, y = ir(x)
        lj_ext, levels = external(x)
        @test y ≈ model_states(levels, b, T) atol=1e-12
        @test lj ≈ lj_ext atol=1e-12
        invlj, back = W._inverse_with_logabsdet_jacobian(ir, y)
        @test back ≈ x atol=1e-12
        @test lj + invlj ≈ 0 atol=1e-12
        @test last(W._inverse_with_logabsdet_jacobian(external, levels)) ≈ x atol=1e-12
        lp, g = LDP.logdensity_and_gradient(rp, x)
        elp, eg = LDP.logdensity_and_gradient(ep, x)
        @test lp ≈ elp atol=1e-11
        @test g ≈ eg atol=1e-10
        @test g ≈ fd_gradient(z -> LDP.logdensity(rp, z), x) rtol=1e-6
        if isempty(control)
            @test y[1:T] ≈ x[1:T] - offset_values(b, x, T)
            @test !W._is_identity(ir.chains[1])
        elseif all(isone, ir.chains[1].phi)
            ordinary = IndexedReparametrization(pairs(); chains=[MarkovChain(1:T;
                coefficient=rho, log_scale=scales, initial, drift, phi=1.0, c=0.0)])
            @test ir(x) == ordinary(x)
        end

        # Both coordinate declarations must select the same controls on the
        # same weighted evidence, then move every column to the same frame.
        P = x .+ 0.6randn(Xoshiro(20), 12, 40)
        G = reduce(hcat, [last(LDP.logdensity_and_gradient(rp, p)) for p in eachcol(P)])
        EG = reduce(hcat, [last(LDP.logdensity_and_gradient(ep, p)) for p in eachcol(P)])
        weights = [0.0; rand(Xoshiro(21), 39)]
        phi, psi, losses, n = W._chain_scores(ir.chains[1], P, G, weights)
        ephi, epsi, elosses, en = W._chain_scores(external.chains[1], P, EG, weights)
        @test phi ≈ ephi atol=1e-12
        @test psi == epsi && n == en == 39
        @test W.reparametrization_loss.(losses) ≈ W.reparametrization_loss.(elosses) atol=1e-10

        new = build(b; phi=rand(Xoshiro(22), T), c=rand(Xoshiro(23), T))
        Pnew, Gnew = similar(P), similar(G)
        W._jointly_transport_halo!(problem(new, b), ir, P, G, Pnew, Gnew)
        direct = reduce(hcat, [last(LDP.logdensity_and_gradient(problem(new, b), p)) for p in eachcol(Pnew)])
        @test Gnew ≈ direct atol=1e-9
        @test last(new(Pnew[:, 1])) ≈ last(ir(P[:, 1])) atol=1e-12
        movedP, movedG = copy(P), copy(G)
        old = ir.chains[1]
        W._move_chain_columns!(new.chains[1], old.phi, old.psi, old.c, movedP, movedG)
        @test movedP[1:T, :] ≈ Pnew[1:T, :] atol=1e-12
        @test movedG[1:T, :] ≈ Gnew[1:T, :] atol=1e-10

        recorded = W.reparam_controls(new)
        @test recorded.chains[1].offset === true
        fresh = build(b)
        W.restore_reparam_controls!(fresh, recorded)
        @test fresh(x) == new(x)
        snap = W.snapshot_reparametrization(new)
        @test snap(x) == new(x)
        snap.chains[1].phi[1] += 0.1
        @test snap.chains[1].phi != new.chains[1].phi
        @test_throws ArgumentError W.restore_reparam_controls!(external, recorded)
        @test_throws ArgumentError W.restore_reparam_controls!(new, W.reparam_controls(external))
    end
    # A one-state chain still carries the shift, including at the default controls.
    one = IndexedReparametrization([]; chains=[MarkovChain([2]; log_scale=0.0, offset=x -> x[1])])
    @test one([3.0, 5.0]) == (0.0, [3.0, 2.0])
    @test last(W._inverse_with_logabsdet_jacobian(one, [3.0, 2.0])) == [3.0, 5.0]
end

@testitem "MarkovChain offset: adaptive checkpoints, model draws and resume" setup=[MarkovOffsetFixtures] begin
    using Test, WarmupHMC, Random, LinearAlgebra, Statistics, Serialization
    using LogDensityProblems, DifferentiationInterface, Enzyme
    const W = WarmupHMC
    const LDP = LogDensityProblems
    T = 8
    model = AbsoluteWalk(2 .+ 0.2randn(Xoshiro(81), T))
    function problem(; offset=true, kw...)
        chain = MarkovChain(1:T; coefficient=0.9,
            log_scale=x -> [0.0; fill(log(0.5), T-1)],
            offset=offset ? (x -> x[T+1]) : nothing, kw...)
        ReparametrizedProblem(IndexedReparametrization([]; chains=[chain]), model, AutoEnzyme())
    end
    origin = zeros(T+1)
    score = last(LDP.logdensity_and_gradient(model, origin))
    Q = Symmetric(-reduce(hcat, [last(LDP.logdensity_and_gradient(model,
        Float64.(1:T+1 .== i))) - score for i in 1:T+1]))
    mu = Q \ score
    sd = sqrt.(diag(inv(Q)))
    init = (; position=zeros(T+1), squared_scale=ones(T+1))
    for adaptive in (false, true)
        mktempdir() do dir
            rp = problem(; phi=0.3, c=0.7)
            result = adaptive_warmup_mcmc(Xoshiro(82), rp; n_draws=200, init,
                nonlinear_adapt=adaptive, checkpoint_dir=dir)
            payload = deserialize(joinpath(dir, "cp_latest.jls"))
            @test payload.reparam_sources.chains[1].offset === true
            @test W.back_transform(payload, problem(), payload.posterior_position) ≈ result.posterior_position
            @test_throws ArgumentError W.back_transform(payload, problem(; offset=false), payload.posterior_position)
            chain = W.reparametrizer(rp).chains[1]
            if adaptive
                @test any(chain.phi .!= 0.3)
            else
                @test chain.phi == fill(0.3, T) && chain.c == fill(0.7, T)
            end
            # Returned states retain the model's zero-centered prior scale,
            # rather than returning the tightly observed absolute levels.
            @test maximum(abs.((vec(mean(result.posterior_position; dims=2)) - mu) ./ sd)) < 0.8
            fresh = problem()
            resumed = adaptive_warmup_mcmc(Xoshiro(83), fresh; n_draws=250,
                nonlinear_adapt=adaptive, checkpoint_dir=dir, resume=true)
            @test size(resumed.posterior_position, 2) >= 250
            @test W.reparam_controls(W.reparametrizer(fresh)).chains[1].offset === true
        end
    end
end
