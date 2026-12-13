@testmodule OrderedFixtures begin
using WarmupHMC, LogDensityProblems, LinearAlgebra, DifferentiationInterface, Enzyme
export DependentTarget, ScaledTarget, ShiftScale, SpatialFactor, rw_stage, path_stage, custom_stage,
    ordered_map, ordered_problem, ncn_map, grads, evaluated, approx_rows, projection_map
const W = WarmupHMC
const LDP = LogDensityProblems

# A non-Gaussian posterior with the dependency of snag markovchain-arou-955d28b1's
# BRM co-reports: a random walk w (coordinates 2:4, log-scale y[1]) and an AR(1)
# path u (5:7) seen through absolute readings w + u, then a heavy-tailed
# coordinate (8) located at u's last state. Its gradient is Enzyme's.
struct DependentTarget end
LDP.capabilities(::Type{DependentTarget}) = LDP.LogDensityOrder{1}()
LDP.dimension(::DependentTarget) = 8
function _dependent(y)
    ls = y[1]
    lp = -(ls + 0.5)^2 / (2 * 0.3^2)
    prev = zero(eltype(y))
    for t in 2:4
        lp += -((y[t] - prev) / exp(ls))^2 / 2 - ls
        prev = y[t]
    end
    for (k, t) in enumerate(5:7)
        m = k == 1 ? zero(eltype(y)) : 0.6 * y[t-1]
        lp += -((y[t] - m) / exp(ls / 5))^2 / 2 - ls / 5
    end
    for (k, obs) in enumerate((0.4, -0.3, 0.9))
        lp += -((obs - y[1+k] - y[4+k]) / 0.3)^2 / 2
    end
    lp - 2 * log1p((y[8] - 0.5 * y[7])^2 / 3)
end
LDP.logdensity(::DependentTarget, y) = _dependent(y)
LDP.logdensity_and_gradient(::DependentTarget, y) =
    value_and_gradient(_dependent, AutoEnzyme(), collect(float(y)))

# A log-scale prior on y[1], unit Gaussians elsewhere, one heavy tail.
struct ScaledTarget
    d::Int
end
LDP.capabilities(::Type{ScaledTarget}) = LDP.LogDensityOrder{1}()
LDP.dimension(p::ScaledTarget) = p.d
_scaled(y) = -(y[1] + 0.5)^2 / 0.18 - sum(abs2, @view(y[2:end])) / 2 - 2 * log1p(y[end]^2 / 3)
LDP.logdensity(::ScaledTarget, y) = _scaled(y)
LDP.logdensity_and_gradient(::ScaledTarget, y) = value_and_gradient(_scaled, AutoEnzyme(), collect(float(y)))

# A consumer-defined stage: coordinate `own` located at 0.5 * coordinate `parent`
# (which an earlier stage writes, read at its model value), scaled by exp(theta).
mutable struct ShiftScale <: W.AbstractReparametrization
    theta::Float64
    own::Int
    parent::Int
    direction::Int
end
function W.with_logabsdet_jacobian!(y::AbstractVector, f::ShiftScale, x::AbstractVector)
    if f.direction == 1
        y[f.own] = 0.5 * x[f.parent] + exp(f.theta) * x[f.own]
        return f.theta, y
    end
    y[f.own] = (x[f.own] - 0.5 * x[f.parent]) * exp(-f.theta)
    -f.theta, y
end
W.InverseFunctions.inverse(f::ShiftScale) = ShiftScale(f.theta, f.own, f.parent, -f.direction)
W.reparam_controls(f::ShiftScale) = (; theta=f.theta)
W.restore_reparam_controls!(f::ShiftScale, c) = (f.theta = c.theta; f)

# A fixed linear factor on coordinates `block`, applied after the adaptive maps.
struct SpatialFactor <: W.AbstractReparametrization
    block::UnitRange{Int}
    L::Matrix{Float64}
    Li::Matrix{Float64}
    logdet::Float64
    forward::Bool
end
SpatialFactor(block, L) = SpatialFactor(block, L, inv(L), first(logabsdet(L)), true)
function W.with_logabsdet_jacobian!(y::AbstractVector, f::SpatialFactor, x::AbstractVector)
    y[f.block] = (f.forward ? f.L : f.Li) * x[f.block]
    (f.forward ? f.logdet : -f.logdet), y
end
W.InverseFunctions.inverse(f::SpatialFactor) = SpatialFactor(f.block, f.L, f.Li, f.logdet, !f.forward)
W.reparam_controls(f::SpatialFactor) = (; definition=:spatial_v1, block=f.block, L=copy(f.L), forward=f.forward)

# Stage 1: the walk, its log-scale read from y[1].
rw_stage(; c=0.3) = IndexedReparametrization([
    t => Reparametrization(PartiallyCentered(1.0), PartiallyCentered(c),
                           x -> t == 2 ? zero(eltype(x)) : x[t-1], x -> x[1]) for t in 2:4])
# Stage 2: the path, whose readings are offset by the walk (and by y[8] with
# `reads8`), coordinates an earlier stage writes.
path_stage(; c=0.6, phi=0.5, reads8=false) = IndexedReparametrization(
    Pair{Int,Reparametrization{PartiallyCentered{Float64},PartiallyCentered{Float64},Tuple{Float64,Float64}}}[];
    chains=[MarkovChain(5:7; coefficient=0.6, log_scale=x -> x[1] / 5,
                        offset=reads8 ? (x -> x[2:4] .+ 0.1 .* x[8]) : (x -> x[2:4]), phi, c)])
custom_stage(; theta=0.2, parent=7, select! = (f, Z, G) -> false, synchronize! = identity) =
    AdaptiveStage(ShiftScale(theta, 8, parent, 1); coordinates=[8],
                  selection_plan=WindowSelectionPlan(select!; synchronize!))
# native, native, custom
ordered_map(; kw...) = OrderedReparametrization(rw_stage(), path_stage(), custom_stage(; kw...))
ordered_problem(; kw...) = ReparametrizedProblem(ordered_map(; kw...), DependentTarget(), AutoEnzyme())
# native, custom, native: the path reads the custom stage's coordinate.
ncn_map(; kw...) = OrderedReparametrization(rw_stage(), custom_stage(; parent=4, kw...),
                                            path_stage(; reads8=true))

# The geometry of co-report e548a029: times [1,1,2,2,3] in groups [a,b,a,b,a].
# Pairs transform the walk's z1, z2 (2:3) with scale exp(y[1]); group a's path
# (4:6) reads exp(y[1]) * (2/3 z1 + 1/3 z2) and group b's (7:8) exp(y[1]) * z1/2,
# both nonlinear and scale-dependent; then a fixed spatial factor mixes the paths.
function projection_map(; ordered=true)
    walk = [t => Reparametrization(PartiallyCentered(1.0), PartiallyCentered(0.3),
                                   x -> t == 2 ? zero(eltype(x)) : x[t-1], x -> x[1]) for t in 2:3]
    chains = (MarkovChain(4:6; coefficient=0.6, log_scale=log(0.5),
                          offset=x -> exp(x[1]) * (2 / 3 * x[2] + 1 / 3 * x[3]), phi=0.4, c=0.5),
              MarkovChain(7:8; coefficient=0.6, log_scale=log(0.5),
                          offset=x -> exp(x[1]) * x[2] / 2, phi=0.4, c=0.5))
    A = ordered ? OrderedReparametrization(IndexedReparametrization(walk),
                                           IndexedReparametrization(walk[1:0]; chains)) :
                  IndexedReparametrization(walk; chains)
    L = Matrix(1.0I, 5, 5)
    L[4, 1], L[5, 2], L[2, 1] = 0.4, 0.4, -0.2
    ComposedReparametrization(SpatialFactor(4:8, L), A)
end

grads(p, P) = reduce(hcat, [last(LDP.logdensity_and_gradient(p, q)) for q in eachcol(P)])
evaluated(p, x) = W.DynamicHMC.EvaluatedLogDensity(x, LDP.logdensity_and_gradient(p, x)...)
# Loss rows equal up to rounding: the same keys, numbers approximately equal.
approx_rows(a, b; rtol=1e-8) = length(a) == length(b) && all(zip(a, b)) do (r, s)
    keys(r) == keys(s) && all(keys(r)) do k
        u, v = r[k], s[k]
        u isa Number && v isa Number ? isapprox(u, v; rtol, atol=1e-10, nans=true) : isequal(u, v)
    end
end
end

@testitem "Ordered: maps, inverses and gradients" setup=[OrderedFixtures, WarmupHMCSharedFixtures] begin
    using Test, WarmupHMC, LinearAlgebra, LogDensityProblems, DifferentiationInterface, Enzyme
    const W = WarmupHMC
    const LDP = LogDensityProblems
    x = [0.1, 0.3, -0.5, 0.2, 0.7, -0.1, 0.4, 0.25]
    v = [0.3, -1.1, 0.7, 0.2, -0.4, 0.9, 0.5, -0.8]
    for A in (ordered_map(), ncn_map())
        p = ReparametrizedProblem(A, DependentTarget(), AutoEnzyme())
        jac, y = A(x)
        ijac, back = W.InverseFunctions.inverse(A)(y)
        @test back ≈ x atol=1e-12
        @test jac + ijac ≈ 0 atol=1e-12
        @test W.InverseFunctions.inverse(W.InverseFunctions.inverse(A)) === A
        # Stage by stage: each stage maps the previous one's output at its coordinates.
        z, total = copy(x), 0.0
        for (s, stage) in enumerate(A.stages)
            stage_jac, out = (stage isa AdaptiveStage ? stage.map : stage)(z)
            total += stage_jac
            z[A.coordinates[s]] = out[A.coordinates[s]]
        end
        @test y ≈ z atol=1e-14
        @test jac ≈ total
        lp, g = LDP.logdensity_and_gradient(p, x)
        @test lp ≈ LDP.logdensity(p, x)
        @test g ≈ fd_gradient(q -> LDP.logdensity(p, q), x) rtol=1e-6
        inverse_objective(q) = (r = W.InverseFunctions.inverse(A)(q); first(r) + dot(v, last(r)))
        @test W._reparam_gradient(AutoEnzyme(), W.InverseFunctions.inverse(A), y, x, v) ≈
              fd_gradient(inverse_objective, y) rtol=1e-6
        # The window-end transport gradient, between two settings of every stage.
        B = W.snapshot_reparametrization(A)
        W.restore_reparam_controls!(B, merge(W.reparam_controls(B), (; stages=map(W.reparam_controls(B).stages) do c
            c isa NamedTuple && haskey(c, :theta) ? (; theta=-0.3) :
            c isa NamedTuple ? merge(c, (; chains=[merge(h, (; phi=fill(0.8, 3), c=fill(0.2, 3))) for h in c.chains])) :
            [i => PartiallyCentered(0.9) for (i, _) in c]
        end)))
        @test W.reparam_controls(B) != W.reparam_controls(A)
        transport(q) = (m = last(B(q)); r = W.InverseFunctions.inverse(A)(m); first(B(q)) + first(r) + dot(v, last(r)))
        step! = W._transport_gradient_method(AutoEnzyme(), B, A, x, v)
        gnew = similar(x)
        step!(gnew, x, v)
        @test gnew ≈ fd_gradient(transport, x) rtol=1e-6
    end
    # An indexed stage's Enzyme steps match its map's own derivatives.
    A = ordered_map()
    for (s, stage) in enumerate(A.stages[1:2])
        lower = x
        upper = last(stage(x))
        g = copy(v)
        W._stage_gradient!(g, (; gx=zeros(8), sd=zeros(8)), AutoEnzyme(), stage, copy(lower), copy(upper))
        @test g ≈ fd_gradient(q -> (r = stage(q); first(r) + dot(v, last(r))), x) rtol=1e-6
        dm, ds = zeros(8), copy(v)
        W._accumulate_stage_inverse!(dm, ds, (; sd=zeros(8)), AutoEnzyme(), stage, A.coordinates[s], upper)
        @test dm .+ ds ≈ fd_gradient(q -> (r = W.InverseFunctions.inverse(stage)(q); first(r) + dot(v, last(r))), upper) rtol=1e-6
    end

    # The BRM projection geometry: one indexed map cannot express a path that
    # reads the walk at its model values (it reads sampler values, and the round
    # trip fails); ordered stages can, through the fixed spatial factor too.
    xp = [-0.3, 0.4, -0.6, 0.2, -0.1, 0.5, 0.3, -0.2]
    for ordered in (false, true)
        R = projection_map(; ordered)
        jac, y = R(xp)
        ijac, back = W.InverseFunctions.inverse(R)(y)
        if ordered
            @test back ≈ xp atol=1e-12
            @test jac + ijac ≈ 0 atol=1e-12
            # The paths' offsets read the walk's model values, scaled by exp(xp[1]).
            walk = last(R.indexed.stages[1](xp))
            @test last(R.indexed(xp))[4:8] ≈ last(R.indexed.stages[2](walk))[4:8]
            p = ReparametrizedProblem(R, ScaledTarget(8), AutoEnzyme())
            @test last(LDP.logdensity_and_gradient(p, xp)) ≈ fd_gradient(q -> LDP.logdensity(p, q), xp) rtol=1e-6
        else
            @test !isapprox(back, xp; atol=1e-6)
        end
    end

    # Empty and identity stages, and stages whose pairs share an accessor.
    shared = SharedAccessor(x -> [x[1], 2x[1]], 1)
    blocks = OrderedReparametrization(
        IndexedReparametrization([i => Reparametrization(PartiallyCentered(1.0), PartiallyCentered(0.2), 0.0, shared)
                                  for i in 2:4]),
        IndexedReparametrization(rw_stage().pairs[1:0]),
        IndexedReparametrization([i => Reparametrization(PartiallyCentered(1.0), PartiallyCentered(1.0), 0.0, 0.0)
                                  for i in 5:6]),
        custom_stage(; parent=4))
    p = ReparametrizedProblem(blocks, DependentTarget(), AutoEnzyme())
    jac, y = blocks(x)
    @test last(W.InverseFunctions.inverse(blocks)(y)) ≈ x atol=1e-12
    @test y[5:6] == x[5:6] && y[7] == x[7]
    @test last(LDP.logdensity_and_gradient(p, x)) ≈ fd_gradient(q -> LDP.logdensity(p, q), x) rtol=1e-6
    @test W.has_reparametrization(blocks)
    @test !W.has_reparametrization(OrderedReparametrization(IndexedReparametrization(rw_stage().pairs[1:0])))
end

@testitem "Ordered: stage-frame evidence, references and selection" setup=[OrderedFixtures] begin
    using Test, WarmupHMC, Random, LogDensityProblems, DifferentiationInterface, Enzyme
    const W = WarmupHMC
    const LDP = LogDensityProblems
    feed!(prob, rec, P, G, weights) = for k in axes(P, 2)
        iszero(weights[k]) && continue
        W._observe_nonlinear!(W.candidate_scoring_plan(prob), W.reparametrizer(prob),
                              rec.online, P[:, k], G[:, k], weights[k])
        W._mark_nonlinear_group!(W.candidate_scoring_plan(prob), rec.online)
    end
    modes = (:linear_pool, :nuts_weighted, :all_good_leaves)
    x = [0.1, 0.3, -0.5, 0.2, 0.7, -0.1, 0.4, 0.25]
    P = x .+ 0.4randn(Xoshiro(613), 8, 40)
    weights = [0.0; rand(Xoshiro(614), 39)]

    # One stage is an indexed map: the same controls, transport and loss rows.
    single() = IndexedReparametrization(rw_stage().pairs;
        chains=[MarkovChain(5:7; coefficient=0.6, log_scale=x -> x[1] / 5, phi=0.5, c=0.6)])
    for mode in modes
        a = ReparametrizedProblem(OrderedReparametrization(single()), DependentTarget(), AutoEnzyme())
        e = ReparametrizedProblem(single(), DependentTarget(), AutoEnzyme())
        G = grads(e, P)
        ar, er = W.NonlinearRecorder(a; mode, capacity=40), W.NonlinearRecorder(e; mode, capacity=40)
        feed!(a, ar, P, G, weights); feed!(e, er, P, G, weights)
        ap, ag, ep, eg = copy(P), copy(G), copy(P), copy(G)
        W.find_reparametrization!(a, ar, ap, ag, evaluated(a, x))
        W.find_reparametrization!(e, er, ep, eg, evaluated(e, x))
        @test W.reparam_controls(W.reparametrizer(a)).stages[1] == W.reparam_controls(W.reparametrizer(e))
        @test W.reparam_controls(W.reparametrizer(e)) != W.reparam_controls(single())
        @test ap ≈ ep atol=1e-11
        @test ag ≈ eg atol=1e-10
    end
    # Blocks in several stages: two walks whose pairs share a log-scale within
    # each walk (one block per walk), in separate stages. Neither reads the
    # other, so the ordered map is the indexed map holding both, and per-pair
    # selection, the arbitration of both blocks and the transport must agree
    # with that single map's.
    walks() = [t => Reparametrization(PartiallyCentered(1.0), PartiallyCentered(0.3),
                                      x -> t in (2, 5) ? zero(eltype(x)) : x[t-1], x -> s * x[1])
               for (t, s) in ((2, 1.0), (3, 1.0), (4, 1.0), (5, 0.5), (6, 0.5), (7, 0.5))]
    two_stages() = (w = walks(); OrderedReparametrization(IndexedReparametrization(w[1:3]),
                                                          IndexedReparametrization(w[4:6])))
    sources(ir) = [rule.source for (_, rule) in ir.pairs]
    @test length(W._centering_blocks(IndexedReparametrization(walks()).pairs)) == 2
    @test all(st -> length(W._centering_blocks(st.pairs)) == 1, two_stages().stages)
    for mode in modes
        a = ReparametrizedProblem(two_stages(), DependentTarget(), AutoEnzyme())
        e = ReparametrizedProblem(IndexedReparametrization(walks()), DependentTarget(), AutoEnzyme())
        G = grads(e, P)
        ar, er = W.NonlinearRecorder(a; mode, capacity=40), W.NonlinearRecorder(e; mode, capacity=40)
        feed!(a, ar, P, G, weights); feed!(e, er, P, G, weights)
        ap, ag, ep, eg = copy(P), copy(G), copy(P), copy(G)
        W.find_reparametrization!(a, ar, ap, ag, evaluated(a, x))
        W.find_reparametrization!(e, er, ep, eg, evaluated(e, x))
        A, E = W.reparametrizer(a), W.reparametrizer(e)
        @test vcat(sources(A.stages[1]), sources(A.stages[2])) == sources(E)
        @test ap ≈ ep atol=1e-11
        @test ag ≈ eg atol=1e-10
    end

    a = ReparametrizedProblem(OrderedReparametrization(single()), DependentTarget(), AutoEnzyme())
    e = ReparametrizedProblem(single(), DependentTarget(), AutoEnzyme())
    rows = candidate_scoring_losses(a, P, grads(e, P); weights)
    @test all(r -> r.stage_number == 1, rows)
    @test isequal([Base.structdiff(r, NamedTuple{(:stage_number,)}) for r in rows],
                  candidate_scoring_losses(e, P, grads(e, P); weights))

    # Native, custom, native: each native stage scores and selects on its frame
    # exactly as an explicit model-frame reference does. Stage 3's reference is the
    # path alone on the columns with stages 1 and 2 at their model values, and the
    # density in those coordinates; stage 1's is the walk alone, its target the
    # density of the rest of the map.
    A = ncn_map()
    model = last(A(P))
    Z2 = copy(P)
    Z2[[2, 3, 4, 8], :] = model[[2, 3, 4, 8], :]
    path_ref() = ReparametrizedProblem(path_stage(; reads8=true), DependentTarget(), AutoEnzyme())
    rest() = ReparametrizedProblem(OrderedReparametrization(custom_stage(; parent=4), path_stage(; reads8=true)),
                                   DependentTarget(), AutoEnzyme())
    walk_ref() = ReparametrizedProblem(rw_stage(), rest(), AutoEnzyme())
    p = ReparametrizedProblem(ncn_map(), DependentTarget(), AutoEnzyme())
    G = grads(p, P)
    G2 = grads(path_ref(), Z2)
    @test G ≈ grads(walk_ref(), P) atol=1e-10
    rows = candidate_scoring_losses(p, P, G; weights)
    stage_rows(s) = [Base.structdiff(r, NamedTuple{(:stage_number,)}) for r in rows if r.stage_number == s]
    @test approx_rows(stage_rows(3), candidate_scoring_losses(path_ref(), Z2, G2; weights))
    @test approx_rows(stage_rows(1), candidate_scoring_losses(walk_ref(), P, G; weights))
    @test isempty(stage_rows(2))
    @test !isempty(stage_rows(1)) && !isempty(stage_rows(3))
    for mode in modes
        p = ReparametrizedProblem(ncn_map(), DependentTarget(), AutoEnzyme())
        pr, wr = path_ref(), walk_ref()
        recs = map(q -> W.NonlinearRecorder(q; mode, capacity=40), (p, pr, wr))
        feed!(p, recs[1], P, G, weights)
        feed!(pr, recs[2], Z2, G2, weights)
        feed!(wr, recs[3], P, G, weights)
        W.find_reparametrization!(p, recs[1], copy(P), copy(G), evaluated(p, x))
        W.find_reparametrization!(pr, recs[2], copy(Z2), copy(G2), evaluated(pr, Z2[:, 1]))
        W.find_reparametrization!(wr, recs[3], copy(P), copy(G), evaluated(wr, x))
        selected = W.reparam_controls(W.reparametrizer(p)).stages
        path = W.reparam_controls(W.reparametrizer(pr)).chains[1]
        @test selected[3].chains[1].phi ≈ path.phi rtol=1e-8
        @test selected[3].chains[1].c ≈ path.c rtol=1e-8
        @test selected[3].chains[1].phi != [0.5, 0.5, 0.5]
        @test selected[1] == W.reparam_controls(W.reparametrizer(wr))
    end

    # A custom stage's evidence: its source coordinates (earlier stages at model
    # values) and the gradient of the density there, which WarmupHMC converts; its
    # plan is synchronized after construction and after each installation.
    for mode in modes
        seen = Ref{Any}(nothing)
        synced = Ref(0)
        p = ordered_problem(; select! = (f, Z, Gz) -> (seen[] = (copy(Z), copy(Gz)); f.theta = -0.3; true),
                            synchronize! = f -> (synced[] += 1))
        @test synced[] == 1
        A = W.reparametrizer(p)
        G = grads(p, P)
        rec = W.NonlinearRecorder(p; mode, capacity=40)
        feed!(p, rec, P, G, weights)
        old = W.snapshot_reparametrization(A)
        moved_P, moved_G = copy(P), copy(G)
        point = W.find_reparametrization!(p, rec, moved_P, moved_G, evaluated(p, x))
        @test A.stages[3].map.theta == -0.3
        @test synced[] == 2
        @test last(A(moved_P)) ≈ last(old(P)) atol=1e-10
        @test moved_G ≈ grads(p, moved_P) atol=1e-9
        @test last(A(point.q)) ≈ last(old(x)) atol=1e-11
        Z, Gz = seen[]
        mode === :linear_pool && @test size(Z, 2) == 40
        ref = ReparametrizedProblem(OrderedReparametrization(custom_stage()), DependentTarget(), AutoEnzyme())
        for k in axes(Z, 2)
            j = findfirst(c -> P[1, c] == Z[1, k] && P[8, c] == Z[8, k], axes(P, 2))
            z = copy(P[:, j])
            z[2:7] = last(old(P[:, j]))[2:7]
            @test Z[:, k] ≈ z atol=1e-12
            @test Gz[:, k] ≈ last(LDP.logdensity_and_gradient(ref, z)) atol=1e-9
        end
    end
end

@testitem "Ordered: rollback, contracts, controls and snapshots" setup=[OrderedFixtures] begin
    using Test, WarmupHMC, Random, LogDensityProblems, DifferentiationInterface, Enzyme
    const W = WarmupHMC
    x = [0.1, 0.3, -0.5, 0.2, 0.7, -0.1, 0.4, 0.25]
    P = x .+ 0.4randn(Xoshiro(23), 8, 30)
    plan(select!) = WindowSelectionPlan(select!)

    # A custom stage that declines keeps its controls, even changed; the native
    # stages still update.
    p = ordered_problem(; select! = (f, Z, G) -> (f.theta = 5.0; false))
    A = W.reparametrizer(p)
    before = W.reparam_controls(A)
    W.find_reparametrization!(p, copy(P), grads(p, P), evaluated(p, x))
    @test A.stages[3].map.theta == 0.2
    @test W.reparam_controls(A).stages[1] != before.stages[1]

    # A proposal that cannot be transported rolls back every stage.
    p = ordered_problem(; select! = (f, Z, G) -> (f.theta = NaN; true))
    A = W.reparametrizer(p)
    before = W.reparam_controls(A)
    G = grads(p, P)
    P0, G0 = copy(P), copy(G)
    point = evaluated(p, x)
    @test W.find_reparametrization!(p, P, G, point) === point
    @test isequal(W.reparam_controls(A), before)
    @test P == P0 && G == G0

    # A stage that writes outside its coordinates, or reads a coordinate a later
    # stage writes, makes the summed log-Jacobian wrong: refused at the window,
    # before any control changes.
    # (this one declares coordinate 8 but writes coordinate 1)
    leaky = OrderedReparametrization(rw_stage(),
        AdaptiveStage(ShiftScale(0.1, 1, 8, 1); coordinates=[8], selection_plan=plan((f, Z, G) -> true)))
    q = ReparametrizedProblem(leaky, DependentTarget(), AutoEnzyme())
    before = W.reparam_controls(leaky)
    @test_throws ArgumentError W.find_reparametrization!(q, copy(P), grads(q, P), evaluated(q, x))
    @test W.reparam_controls(leaky) == before
    misordered = ReparametrizedProblem(OrderedReparametrization(rw_stage(), custom_stage(), path_stage()),
                                       DependentTarget(), AutoEnzyme())
    before = W.reparam_controls(W.reparametrizer(misordered))
    @test_throws ArgumentError W.find_reparametrization!(misordered, copy(P), grads(misordered, P),
                                                         evaluated(misordered, x))
    @test W.reparam_controls(W.reparametrizer(misordered)) == before

    # Construction refusals: no stage, a coordinate in two stages, a stage of
    # another kind, a repeated coordinate, and attached selection plans.
    @test_throws ArgumentError OrderedReparametrization()
    @test_throws ArgumentError OrderedReparametrization(rw_stage(), rw_stage())
    @test_throws ArgumentError OrderedReparametrization(rw_stage(),
        AdaptiveStage(ShiftScale(0.0, 3, 1, 1); coordinates=[3], selection_plan=plan((f, Z, G) -> true)))
    @test_throws ArgumentError OrderedReparametrization(rw_stage(), ShiftScale(0.0, 8, 7, 1))
    @test_throws ArgumentError AdaptiveStage(ShiftScale(0.0, 8, 7, 1); coordinates=[8, 8],
                                             selection_plan=plan((f, Z, G) -> true))
    @test_throws ArgumentError ReparametrizedProblem(ordered_map(), DependentTarget(), AutoEnzyme();
        scoring_plan=plan((r, P, G) -> true))
    @test_throws ArgumentError ReparametrizedProblem(ordered_map(), DependentTarget(), AutoEnzyme();
        scoring_plan=CandidateScoringPlan((a, q, g) -> nothing, (f, j, i, r, c) -> nothing))

    # Controls restore into a map built as given; a different layout is refused,
    # and a late stage's mismatch leaves the earlier stages untouched.
    p = ordered_problem(; select! = (f, Z, G) -> (f.theta = -0.4; true))
    A = W.reparametrizer(p)
    W.find_reparametrization!(p, copy(P), grads(p, P), evaluated(p, x))
    controls = W.reparam_controls(A)
    @test controls.ordered && length(controls.layout) == 3
    fresh = ordered_map()
    W.restore_reparam_controls!(fresh, controls)
    @test W.reparam_controls(fresh) == controls
    @test fresh.stages[3].map.theta == -0.4
    @test last(fresh(x)) ≈ last(A(x))
    # another stage order, fewer stages, other coordinates in a stage
    for other in (OrderedReparametrization(rw_stage(), custom_stage(), path_stage()),
                  OrderedReparametrization(rw_stage(), path_stage()),
                  OrderedReparametrization(IndexedReparametrization(rw_stage().pairs[1:2]), path_stage(),
                                           custom_stage()))
        b = W.reparam_controls(other)
        @test_throws ArgumentError W.restore_reparam_controls!(other, controls)
        @test W.reparam_controls(other) == b
    end
    target = ordered_map()
    b = W.reparam_controls(target)
    @test_throws ArgumentError W.restore_reparam_controls!(target,
        merge(controls, (; stages=controls.stages[1:2])))
    @test W.reparam_controls(target) == b
    bad = merge(controls, (; stages=(controls.stages[1], merge(controls.stages[2],
        (; chains=[merge(controls.stages[2].chains[1], (; c=[0.1]))])), controls.stages[3])))
    @test_throws ArgumentError W.restore_reparam_controls!(target, bad)
    @test W.reparam_controls(target) == b

    # Snapshots are independent, the custom map included; the plan is shared.
    snap = W.snapshot_reparametrization(A)
    A.stages[3].map.theta = 3.0
    A.stages[2].chains[1].phi .= 0.9
    @test snap.stages[3].map.theta == -0.4
    @test snap.stages[2].chains[1].phi != fill(0.9, 3)
    @test snap.stages[3].selection_plan === A.stages[3].selection_plan
    @test snap.coordinates == A.coordinates && snap.coordinates !== A.coordinates
end

@testitem "Ordered: fixed model map and scale-dependent controls" setup=[OrderedFixtures, WarmupHMCSharedFixtures, ScaleChainGradients] begin
    using Test, WarmupHMC, Random, LinearAlgebra, LogDensityProblems, DifferentiationInterface, Enzyme
    const W = WarmupHMC
    const LDP = LogDensityProblems
    x = [0.1, 0.3, -0.5, 0.2, 0.7, -0.1, 0.4, 0.25]
    L = [1.0 0 0; 0.3 0.8 0; -0.2 0.1 1.2]
    R = ComposedReparametrization(SpatialFactor(2:4, L), ordered_map())
    p = ReparametrizedProblem(R, DependentTarget(), AutoEnzyme())
    jac, y = R(x)
    ijac, back = W.InverseFunctions.inverse(R)(y)
    @test back ≈ x atol=1e-12
    @test jac + ijac ≈ 0 atol=1e-12
    @test y ≈ last(R.fixed(last(R.indexed(x))))
    @test last(LDP.logdensity_and_gradient(p, x)) ≈ fd_gradient(q -> LDP.logdensity(p, q), x) rtol=1e-6
    P = x .+ 0.4randn(Xoshiro(5), 8, 30)
    G = grads(p, P)
    model = last(R(P))
    W.find_reparametrization!(p, P, G, evaluated(p, x))
    @test last(R(P)) ≈ model atol=1e-10
    @test G ≈ grads(p, P) atol=1e-9
    controls = W.reparam_controls(R)
    @test controls.composed && controls.indexed.ordered
    fresh = ComposedReparametrization(SpatialFactor(2:4, L), ordered_map())
    W.restore_reparam_controls!(fresh, controls)
    @test W.reparam_controls(fresh) == controls
    @test_throws ArgumentError W.restore_reparam_controls!(
        ComposedReparametrization(SpatialFactor(2:4, L), OrderedReparametrization(rw_stage(), path_stage())), controls)

    # The walk's log-scale reads x[1], so its pairs take scale-dependent candidates.
    # The path chain is widened too, which needs an Enzyme that can differentiate it
    # (`ScaleChainGradients`, markov_chain_arbitration.jl).
    if !ScaleChainGradients.refused()
        widened = W._scale_centering_problem(p)
        @test W.reparam_controls(W.reparametrizer(p)) == controls
        wr = W.reparametrizer(widened)
        @test all(pair -> W._admits_scale(last(pair)), wr.indexed.stages[1].pairs)
        @test last(LDP.logdensity_and_gradient(widened, x)) ≈ fd_gradient(q -> LDP.logdensity(widened, q), x) rtol=1e-6
        Pw = x .+ 0.4randn(Xoshiro(6), 8, 30)
        Gw = grads(widened, Pw)
        modelw = last(wr(Pw))
        W.find_reparametrization!(widened, Pw, Gw, evaluated(widened, x))
        @test last(wr(Pw)) ≈ modelw atol=1e-10
        @test Gw ≈ grads(widened, Pw) atol=1e-9
    end
end

@testitem "Ordered: sampler lifecycles and inspection" setup=[OrderedFixtures, ScaleChainGradients] begin
    using Test, WarmupHMC, Random, Serialization, LogDensityProblems, DifferentiationInterface, Enzyme
    const W = WarmupHMC
    const LDP = LogDensityProblems
    cfg = (; n_draws=24, n_evaluations=40, stepsize_adaptation_limit=24,
        recording_target=12, max_tree_depth=5, monitor_ess=false, max_divergent_fraction=1.,
        init=(; position=zeros(8), squared_scale=ones(8)), progress=nothing)
    selections = Ref(0)
    # Fit the custom stage's scale to the spread of coordinate 8 about its
    # location, in the stage's own source coordinates.
    fit_scale!(f, Z, G) = (selections[] += 1;
        r = Z[8, :] .- 0.5 .* Z[7, :];
        f.theta = clamp(log(sqrt(sum(abs2, r) / max(length(r), 1)) + 1e-3), -2, 2); true)
    make() = ordered_problem(; select! = fit_scale!)
    function check_output(result, dir, problem; density=true)
        cp = deserialize(joinpath(dir, "cp_latest.jls"))
        @test cp.reparam_sources.ordered
        @test W.back_transform(cp, problem, cp.posterior_position) ≈ result.posterior_position
        @test all(isfinite, result.posterior_position)
        # Draws and densities belong to the original target.
        density && @test result.posterior_log_density ≈
            [LDP.logdensity(DependentTarget(), q) for q in eachcol(result.posterior_position)]
        cp
    end
    for mode in (:linear_pool, :nuts_weighted, :all_good_leaves)
        mktempdir() do dir
            selections[] = 0
            p = make()
            r = adaptive_warmup_mcmc(Xoshiro(32), p; cfg..., nonlinear_evidence=mode, checkpoint_dir=dir)
            cp = check_output(r, dir, make())
            @test selections[] >= 1
            # A single chain adapts the problem's map: its stages are the report.
            live = W.reparametrizer(p)
            @test W.reparam_controls(live) == cp.reparam_sources
            # A map built as given and restored from the checkpoint reads the same.
            inspected = ordered_map()
            W.restore_reparam_controls!(inspected, cp.reparam_sources)
            @test inspected.stages[3].map.theta == live.stages[3].map.theta
            @test inspected.stages[2].chains[1].phi == live.stages[2].chains[1].phi
            @test inspected.stages[1].pairs == live.stages[1].pairs
            fresh = make()
            resumed = adaptive_warmup_mcmc(Xoshiro(2), fresh; cfg..., n_draws=32, checkpoint_dir=dir, resume=true)
            @test size(resumed.posterior_position, 2) >= 32
            check_output(resumed, dir, make())
            wrong = ReparametrizedProblem(OrderedReparametrization(rw_stage(), custom_stage(), path_stage()),
                                          DependentTarget(), AutoEnzyme())
            @test_throws ArgumentError adaptive_warmup_mcmc(Xoshiro(2), wrong; cfg..., n_draws=32,
                                                           checkpoint_dir=dir, resume=true)
        end
    end
    for schedule in (:online, :continuous)
        @test_throws ArgumentError adaptive_warmup_mcmc(Xoshiro(1), make(); cfg..., centering_schedule=schedule)
    end
    # Several chains adapt independent copies; the caller's map is unchanged.
    mktempdir() do dir
        p = make()
        before = W.reparam_controls(W.reparametrizer(p))
        r = adaptive_warmup_mcmc([Xoshiro(11), Xoshiro(12)], p; cfg...)
        @test W.reparam_controls(W.reparametrizer(p)) == before
        @test all(result -> all(isfinite, result.posterior_position), r)
    end
    mktempdir() do dir
        p = make()
        before = W.reparam_controls(W.reparametrizer(p))
        coop_cfg = Base.structdiff(cfg, (; max_divergent_fraction=1.))
        r = cooperative_warmup_mcmc(Xoshiro(8), p; coop_cfg..., n_chains=2, n_cores=1, checkpoint_dir=dir)
        for (i, result) in enumerate(r.results)
            check_output(result, joinpath(dir, "chain_$i"), make(); density=false)
        end
        @test W.reparam_controls(W.reparametrizer(p)) == before
    end
    mktempdir() do dir
        r = completion_warmup_mcmc([Xoshiro(9), Xoshiro(10)], make(); cfg..., min_completed=1, checkpoint_dir=dir)
        @test r.completion.quorum_met
        for (i, result) in enumerate(r.results)
            check_output(result, joinpath(dir, "chain_$i"), make())
        end
    end
    mktempdir() do dir
        p = make()
        before = W.reparam_controls(W.reparametrizer(p))
        r = adaptive_warmup_mcmc(Xoshiro(4), p; cfg..., nonlinear_adapt=false, checkpoint_dir=dir)
        @test W.reparam_controls(W.reparametrizer(p)) == before
        check_output(r, dir, make())
    end
    # Two-pass scale-dependent centering samples a widened copy and reports
    # what it selected in the ordered controls' shape.
    # The path chain is widened too, so this needs an Enzyme that can differentiate it.
    if !ScaleChainGradients.refused()
        p = make()
        r = adaptive_warmup_mcmc(Xoshiro(6), p; cfg..., scale_centering=true)
        @test r.selected_centering.ordered
        @test length(r.selected_centering.stages) == 3
        @test all(isfinite, r.posterior_position)
    end
end

@testitem "Ordered: cost linear in the dimension" setup=[OrderedFixtures] begin
    using Test, WarmupHMC, LogDensityProblems, DifferentiationInterface, Enzyme
    const W = WarmupHMC
    const LDP = LogDensityProblems
    # n walks of three steps, each read by a path of three states; then a custom
    # stage per path's last state. Dimension 1 + 9n.
    function scaled(n)
        walk = Int[]; path = Int[]
        for b in 0:n-1
            append!(walk, 2 + 9b .+ (0:2)); append!(path, 5 + 9b .+ (0:2))
        end
        pairs = [i => Reparametrization(PartiallyCentered(1.0), PartiallyCentered(0.3),
                                        x -> zero(eltype(x)), x -> x[1]) for i in walk]
        chains = [MarkovChain(path[3b+1:3b+3]; coefficient=0.6, log_scale=x -> x[1] / 5,
                              offset=x -> x[walk[3b+1]], phi=0.5, c=0.6) for b in 0:n-1]
        A = OrderedReparametrization(IndexedReparametrization(pairs),
                                     IndexedReparametrization(pairs[1:0]; chains))
        ReparametrizedProblem(A, ScaledTarget(1 + 9n), AutoEnzyme())
    end
    bytes(p) = begin
        x = 0.1 .* sin.(1:LDP.dimension(p))
        LDP.logdensity_and_gradient(p, x)
        rec = W.NonlinearRecorder(p; mode=:nuts_weighted, capacity=4)
        observe() = W._observe_nonlinear!(W.candidate_scoring_plan(p), W.reparametrizer(p), rec.online, x, x, 1.0)
        observe()
        inner = @allocated LDP.logdensity_and_gradient(ScaledTarget(LDP.dimension(p)), x)
        (; gradient=(@allocated LDP.logdensity_and_gradient(p, x)) - inner, observe=@allocated observe())
    end
    small, large = bytes(scaled(50)), bytes(scaled(200))
    # Four times the dimension costs about four times the memory: nothing per
    # pair of coordinates, and nothing per stage beyond its own coordinates.
    @test large.gradient < 5 * small.gradient
    @test large.observe < 5 * max(small.observe, 1024)
end
