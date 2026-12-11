@testmodule ComposedFixtures begin
using WarmupHMC, LogDensityProblems, LinearAlgebra, DifferentiationInterface, Enzyme
export FixedModelMap, OriginalTarget, IntermediateTarget, indexed_map, composed_problem
const W = WarmupHMC
const LDP = LogDensityProblems

# Nonlinear scale and shift, a dense block, and an untouched coordinate. The
# parent used by the adaptive pairs changes under F, exposing frame mixups.
struct FixedModelMap <: W.AbstractReparametrization
    shift::Float64
    a::Float64
    b::Float64
    Q::Matrix{Float64}
    Qi::Matrix{Float64}
    logdet::Float64
    direction::Int
end

function FixedModelMap(; shift=1.2)
    Q = [1.0 0.2 -0.3; 0.4 1.1 0.2; -0.1 0.3 0.8]
    FixedModelMap(shift, 0.15, 0.1, Q, inv(Q), first(logabsdet(Q)), 1)
end
function W.with_logabsdet_jacobian!(y::AbstractVector, f::FixedModelMap, x::AbstractVector)
    if f.direction == 1
        y[1] = x[1] + f.shift
        y[2] = exp(f.a*x[1])*x[2] + f.b*x[1]^2
        y[3:5] = f.Q*x[3:5]
        return f.a*x[1] + f.logdet, y
    end
    y[1] = x[1] - f.shift
    y[2] = (x[2] - f.b*y[1]^2)*exp(-f.a*y[1])
    y[3:5] = f.Qi*x[3:5]
    -f.a*y[1] - f.logdet, y
end
W.InverseFunctions.inverse(f::FixedModelMap) =
    FixedModelMap(f.shift, f.a, f.b, f.Q, f.Qi, f.logdet, -f.direction)
W.reparam_controls(f::FixedModelMap) =
    (; kind=:fixed_model_map_v1, shift=f.shift, a=f.a, b=f.b, Q=copy(f.Q), direction=f.direction)

struct OriginalTarget end
LDP.capabilities(::Type{OriginalTarget}) = LDP.LogDensityOrder{1}()
LDP.dimension(::OriginalTarget) = 6
LDP.logdensity(::OriginalTarget, y) = -sum(abs2, y)/2
LDP.logdensity_and_gradient(p::OriginalTarget, y) = (LDP.logdensity(p, y), -y)

# Independent formula for the density in F's input coordinates, with an
# analytic gradient. It never calls either reparametrization implementation.
struct IntermediateTarget
    f::FixedModelMap
end
LDP.capabilities(::Type{IntermediateTarget}) = LDP.LogDensityOrder{1}()
LDP.dimension(::IntermediateTarget) = 6
LDP.logdensity(p::IntermediateTarget, z) = first(LDP.logdensity_and_gradient(p, z))
function LDP.logdensity_and_gradient(p::IntermediateTarget, z)
    f = p.f
    e = exp(f.a*z[1])
    u, v, block = z[1]+f.shift, e*z[2]+f.b*z[1]^2, f.Q*z[3:5]
    lp = -(u^2+v^2+sum(abs2, block)+z[6]^2)/2 + f.a*z[1] + first(logabsdet(f.Q))
    g = [-u-v*(f.a*e*z[2]+2f.b*z[1])+f.a; -v*e; -f.Q'*block; -z[6]]
    lp, g
end
function indexed_map(; chains=true, empty=false, c=0.35)
    pairs = [i => Reparametrization(PartiallyCentered(1.0), PartiallyCentered(c),
        x -> x[1], x -> x[1]/4) for i in (2,6)]
    IndexedReparametrization(empty ? pairs[1:0] : pairs;
        chains=chains && !empty ? [MarkovChain(3:5; coefficient=0.6,
            log_scale=x -> x[1]/5, phi=0.4, c=0.7)] : ())
end
composed_problem(; fixed=FixedModelMap(), kw...) = ReparametrizedProblem(
    ComposedReparametrization(fixed, indexed_map(; kw...)), OriginalTarget(), AutoEnzyme())
end

@testitem "Composition: maps, gradients, selection and full-frame transport" setup=[ComposedFixtures, WarmupHMCSharedFixtures] begin
    using Test, WarmupHMC, Random, LinearAlgebra, LogDensityProblems, DifferentiationInterface, Enzyme
    const W = WarmupHMC
    const LDP = LogDensityProblems
    x = [0.3, -0.5, 0.2, 0.7, -0.1, 0.4]
    for chains in (false, true), empty in (false, true)
        p = composed_problem(; chains, empty)
        ir = W.reparametrizer(p)
        reference = ReparametrizedProblem(indexed_map(; chains, empty), IntermediateTarget(ir.fixed), AutoEnzyme())
        jac, y = ir(x)
        invjac, back = W.InverseFunctions.inverse(ir)(y)
        @test back ≈ x atol=1e-12
        @test jac+invjac ≈ 0 atol=1e-12
        @test W.InverseFunctions.inverse(W.InverseFunctions.inverse(ir)) === ir
        @test y[6] == last(ir.indexed(x))[6]
        @test LDP.logdensity(p,x) ≈ LDP.logdensity(reference,x) atol=1e-12
        lp, g = LDP.logdensity_and_gradient(p,x)
        @test lp ≈ LDP.logdensity(p,x)
        @test g ≈ last(LDP.logdensity_and_gradient(reference,x)) atol=1e-11
        @test g ≈ fd_gradient(z -> LDP.logdensity(p,z), x) rtol=1e-6
        @test last(ir(x)) ≈ last(ir.fixed(last(ir.indexed(x))))

        P = x .+ 0.4randn(Xoshiro(613),6,48)
        G = reduce(hcat, [last(LDP.logdensity_and_gradient(p,q)) for q in eachcol(P)])
        weights = [0.; rand(Xoshiro(614),47)]
        @test isequal(candidate_scoring_losses(p,P,G; weights),
                      candidate_scoring_losses(reference,P,G; weights))
        for mode in (:linear_pool, :nuts_weighted, :all_good_leaves)
            actual, expected = deepcopy(p), deepcopy(reference)
            ar = W.NonlinearRecorder(actual; mode, capacity=48)
            er = W.NonlinearRecorder(expected; mode, capacity=48)
            for k in axes(P,2)
                iszero(weights[k]) && continue
                for (prob, rec) in ((actual,ar),(expected,er))
                    W._observe_nonlinear!(W.candidate_scoring_plan(prob), W.reparametrizer(prob),
                        rec.online, P[:,k], G[:,k], weights[k])
                    W._mark_nonlinear_group!(W.candidate_scoring_plan(prob), rec.online)
                end
            end
            ap, ag, ep, eg = copy(P), copy(G), copy(P), copy(G)
            point = W.DynamicHMC.EvaluatedLogDensity(x, LDP.logdensity_and_gradient(actual,x)...)
            moved = W.find_reparametrization!(actual, ar, ap, ag, point)
            W.find_reparametrization!(expected, er, ep, eg, W.DynamicHMC.EvaluatedLogDensity(x, LDP.logdensity_and_gradient(expected,x)...))
            @test W.reparam_controls(W.reparametrizer(actual).indexed) == W.reparam_controls(W.reparametrizer(expected))
            @test ap ≈ ep atol=1e-11
            @test ag ≈ eg atol=1e-10
            @test last(W.reparametrizer(actual)(ap)) ≈ last(ir(P)) atol=1e-11
            direct = reduce(hcat, [last(LDP.logdensity_and_gradient(actual,q)) for q in eachcol(ap)])
            @test ag ≈ direct atol=1e-9
            @test last(W.reparametrizer(actual)(moved.q)) ≈ y atol=1e-11
            @test moved.∇ℓq ≈ last(LDP.logdensity_and_gradient(actual,moved.q)) atol=1e-10
        end
    end
end

@testitem "Composition: checkpoint compatibility, snapshots and rollback" setup=[ComposedFixtures] begin
    using Test, WarmupHMC, Random, DifferentiationInterface, Enzyme, LogDensityProblems
    const W = WarmupHMC
    p = composed_problem()
    ir = W.reparametrizer(p)
    controls = W.reparam_controls(ir)
    snapshot = W.snapshot_reparametrization(ir)
    ir.indexed.chains[1].phi .= 0.8
    @test snapshot.indexed.chains[1].phi == fill(0.4,3)
    snapshot.fixed.Q[1,1] = 9
    @test ir.fixed.Q[1,1] == 1
    before = W.reparam_controls(ir)
    @test_throws ArgumentError W.restore_reparam_controls!(ir, merge(controls,(;fixed=(;kind=:wrong))))
    @test W.reparam_controls(ir) == before
    @test_throws ArgumentError W.restore_reparam_controls!(ir, merge(controls,(;layout=(;pairs=[6,2],chains=[[3,4,5]]))))
    @test W.reparam_controls(ir) == before
    badpairs = merge(controls.indexed, (;pairs=controls.indexed.pairs[1:0]))
    @test_throws ArgumentError W.restore_reparam_controls!(ir,merge(controls,(;indexed=badpairs)))
    @test W.reparam_controls(ir) == before
    badchain = merge(controls.indexed.chains[1], (;c=[0.1]))
    @test_throws ArgumentError W.restore_reparam_controls!(ir, merge(controls,(;indexed=merge(controls.indexed,(;chains=[badchain])))))
    @test W.reparam_controls(ir) == before
    W.restore_reparam_controls!(ir, controls)
    @test W.reparam_controls(ir) == controls
    P = randn(Xoshiro(6),6,5)
    payload = (;dimension=6, reparam_sources=controls)
    @test W.back_transform(payload,composed_problem(),P) ≈ last(ir(P))
    @test_throws ArgumentError W.back_transform(payload,composed_problem(fixed=FixedModelMap(shift=2.)),P)

    # A proposal whose inverse cannot preserve physical points rolls back both
    # chains and pairs, leaving cached positions and gradients in the old frame.
    q = P[:,1]
    point = W.DynamicHMC.EvaluatedLogDensity(q, LogDensityProblems.logdensity_and_gradient(p,q)...)
    G = reduce(hcat,[last(LogDensityProblems.logdensity_and_gradient(p,x)) for x in eachcol(P)])
    old = W.snapshot_reparametrization(ir)
    ir.indexed.chains[1].c .= NaN
    newP, newG = similar(P), similar(G)
    result = W._validated_transport!(p,old,P,G,newP,newG,point)
    @test result === point
    @test W.reparam_controls(ir) == controls
    @test newP == P && newG == G
end

@testitem "Composition: scale-dependent controls and whole-map selection" setup=[ComposedFixtures, WarmupHMCSharedFixtures] begin
    using Test, WarmupHMC, Random, LogDensityProblems, DifferentiationInterface, Enzyme
    const W = WarmupHMC
    p = composed_problem(chains=false)
    original = W.reparam_controls(W.reparametrizer(p))
    widened = W._scale_centering_problem(p)
    @test W.reparam_controls(W.reparametrizer(p)) == original
    ir = W.reparametrizer(widened)
    @test all(pair -> W._admits_scale(last(pair)),ir.indexed.pairs)
    q = [0.2,0.5,-0.1,0.3,0.4,-0.2]
    @test last(LogDensityProblems.logdensity_and_gradient(widened,q)) ≈
        fd_gradient(x -> LogDensityProblems.logdensity(widened,x),q) rtol=1e-6
    cp = (;dimension=6,reparam_sources=W.reparam_controls(ir))
    @test W.back_transform(cp,widened,reshape(q,:,1)) ≈ reshape(last(ir(q)),:,1)

    selected = Ref(false)
    plan = WindowSelectionPlan((r,P,G) -> begin
        @test r isa ComposedReparametrization
        selected[] = true
        r.indexed.pairs .= [idx => Reparametrization(rule.target,PartiallyCentered(0.),rule.args...)
                            for (idx,rule) in r.indexed.pairs]
        true
    end)
    custom = ReparametrizedProblem(W.reparametrizer(p),OriginalTarget(),AutoEnzyme();scoring_plan=plan)
    P = q .+ 0.1randn(Xoshiro(83),6,10)
    G = reduce(hcat,[last(LogDensityProblems.logdensity_and_gradient(custom,x)) for x in eachcol(P)])
    physical = last(W.reparametrizer(custom)(P))
    point = W.DynamicHMC.EvaluatedLogDensity(q,LogDensityProblems.logdensity_and_gradient(custom,q)...)
    W.find_reparametrization!(custom,W.NonlinearRecorder(custom),P,G,point)
    @test selected[]
    @test all(pair -> last(pair).source.c == 0,W.reparametrizer(custom).indexed.pairs)
    @test last(W.reparametrizer(custom)(P)) ≈ physical
    @test G ≈ reduce(hcat,[last(LogDensityProblems.logdensity_and_gradient(custom,x)) for x in eachcol(P)])
end

@testitem "Composition: candidate callbacks and continuous coordinates" setup=[ComposedFixtures] begin
    using Test, WarmupHMC, Random, LogDensityProblems, DifferentiationInterface, Enzyme
    const W = WarmupHMC
    p = composed_problem(chains=false)
    ir = W.reparametrizer(p)
    q = [0.2,0.5,-0.1,0.3,0.4,-0.2]
    g = last(LogDensityProblems.logdensity_and_gradient(p,q))
    # Continuous and buffered scorers must read parent coordinates after A,
    # before F, even when F changes precisely that parent.
    for (j,(idx,rule)) in enumerate(ir.indexed.pairs)
        actual = W._direct_joint_args(ir, Ref{Union{Nothing,Vector{Float64}}}(nothing),rule,idx,q,g)
        expected = W._direct_joint_args(ir.indexed, Ref{Union{Nothing,Vector{Float64}}}(nothing),rule,idx,q,g)
        @test actual == expected
    end
    P = repeat(q,1,6) + 0.1randn(Xoshiro(3),6,6)
    @test W._batch_model_positions(W.DIRECT_CANDIDATE_SCORING,ir,P) ==
          W._batch_model_positions(W.DIRECT_CANDIDATE_SCORING,ir.indexed,P)
    prepared, synchronized = Ref(0), Ref(0)
    plan = CandidateScoringPlan((a,q,g) -> begin
        @test a isa IndexedReparametrization
        prepared[] += 1
        nothing
    end, (frame,j,idx,rule,c) -> nothing; synchronize! = r -> begin
        @test r isa ComposedReparametrization
        synchronized[] += 1
    end)
    custom = ReparametrizedProblem(ir,OriginalTarget(),AutoEnzyme(); scoring_plan=plan)
    G = reduce(hcat,[last(LogDensityProblems.logdensity_and_gradient(p,x)) for x in eachcol(P)])
    @test candidate_scoring_losses(custom,P,G) == candidate_scoring_losses(p,P,G)
    W._joint_frame(plan,ir,q,g)
    @test prepared[] == 7 && synchronized[] == 1
end

@testitem "Composition: adaptive, cooperative and quorum checkpoint lifecycles" setup=[ComposedFixtures] begin
    using Test, WarmupHMC, Random, Serialization, LogDensityProblems, DifferentiationInterface, Enzyme
    const W = WarmupHMC
    cfg = (; n_draws=24, n_evaluations=40, stepsize_adaptation_limit=24,
        recording_target=12, max_tree_depth=5, monitor_ess=false, max_divergent_fraction=1.,
        init=(;position=zeros(6),squared_scale=ones(6)), progress=nothing)
    function check_output(result,dir,problem; density=true)
        cp = deserialize(joinpath(dir,"cp_latest.jls"))
        @test cp.reparam_sources.composed
        @test W.back_transform(cp,problem,cp.posterior_position) ≈ result.posterior_position
        @test all(isfinite,result.posterior_position)
        # Reported densities belong to the ORIGINAL target, without either
        # change-of-variables term.
        if density
            @test result.posterior_log_density ≈
                [LogDensityProblems.logdensity(OriginalTarget(),q) for q in eachcol(result.posterior_position)]
        end
        cp
    end
    for schedule in (:window,:online,:continuous)
        mktempdir() do dir
            make() = composed_problem(chains=schedule===:window)
            p = make()
            r = adaptive_warmup_mcmc(Xoshiro(32),p; cfg..., centering_schedule=schedule, checkpoint_dir=dir)
            cp = check_output(r,dir,make())
            fresh = make()
            resumed = adaptive_warmup_mcmc(Xoshiro(2),fresh; cfg...,n_draws=32,checkpoint_dir=dir,resume=true)
            @test size(resumed.posterior_position,2) >= 32
            check_output(resumed,dir,make())
            @test W.reparam_controls(W.reparametrizer(fresh).fixed) == cp.reparam_sources.fixed
        end
    end
    for empty in (false,true)
        mktempdir() do dir
            p = composed_problem(; empty)
            before = W.reparam_controls(W.reparametrizer(p))
            r = adaptive_warmup_mcmc(Xoshiro(4),p;cfg...,nonlinear_adapt=false,checkpoint_dir=dir)
            @test W.reparam_controls(W.reparametrizer(p)) == before
            check_output(r,dir,composed_problem(;empty))
        end
    end
    mktempdir() do dir
        p = composed_problem()
        before = W.reparam_controls(W.reparametrizer(p))
        coop_cfg = Base.structdiff(cfg, (;max_divergent_fraction=1.))
        r = cooperative_warmup_mcmc(Xoshiro(8),p;coop_cfg...,n_chains=2,n_cores=1,checkpoint_dir=dir)
        for (i,result) in enumerate(r.results)
            check_output(result,joinpath(dir,"chain_$i"),composed_problem(); density=false)
        end
        @test W.reparam_controls(W.reparametrizer(p)) == before
    end
    mktempdir() do dir
        r = completion_warmup_mcmc([Xoshiro(9),Xoshiro(10)],composed_problem();
            cfg...,min_completed=1,checkpoint_dir=dir)
        @test r.completion.quorum_met
        for (i,result) in enumerate(r.results)
            check_output(result,joinpath(dir,"chain_$i"),composed_problem())
        end
    end
end
