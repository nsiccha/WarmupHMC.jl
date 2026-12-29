@testitem "Shared adaptive dual averaging and legacy update weights" begin
    using WarmupHMC, DynamicHMC, SHA
    const W = WarmupHMC
    const DA = W._DualAveraging

    @testset "the private source matches the reviewed file" begin
        bytes = read(joinpath(pkgdir(W), "src", "texts", "dual_averaging.jl"))
        header, body = split(String(copy(bytes)), "\n\n"; limit=2)
        @test occursin("# Body SHA-256: " * bytes2hex(sha256(body)), header)
        @test bytes2hex(sha256(bytes)) == "6da274b6763938ba63683c6477e698124278add5e0ed88cf9c6f8d303721f1a4"
    end

    settings = DynamicHMC.DualAveraging()
    start = W._initial_stepsize_state(0.001)
    @test start == DynamicHMC.initial_adaptation_state(settings, 0.001)
    @test W._settled_stepsize((; stepsize_state=start, stepsize=0.0005, legacy_stepsize=false)) === 0.0005
    proposal = W._adapt_stepsize(settings, start, settings.δ, false)
    @test proposal.m == 2
    @test exp(proposal.logϵ̄) ≈ 0.01
    @test proposal.logϵ̄ == proposal.logϵ
    for bad in (0., -1., Inf, NaN)
        @test_throws ArgumentError W._initial_stepsize_state(bad)
    end
    for bad in (-eps(), 1 + eps(), Inf, NaN)
        @test_throws ArgumentError W._adapt_stepsize(settings, start, bad, false)
    end

    for δ in (0.8, 0.97)
        cfg = DynamicHMC.DualAveraging(; δ)
        ref = DA.dual_averaging_restart(0.001)
        new, old = start, start
        for (i, a) in enumerate(Iterators.take(Iterators.cycle((δ, 0., 1., 0.93, 0.57)), 49))
            ref = DA.dual_averaging_update(ref, a, δ, cfg.γ, cfg.t₀, cfg.κ)
            new = W._adapt_stepsize(cfg, new, a, false)
            @test new.m == i + 1
            @test W._stepsize_record(new, false) == ref
            @test W._settled_stepsize((; stepsize_state=new, stepsize=0.001, legacy_stepsize=false)) ==
                exp(ref.log_step_bar)
            next = DynamicHMC.adapt_stepsize(cfg, old, a)
            @test W._adapt_stepsize(cfg, old, a, true) == next
            old = next
        end
    end
end

@testitem "Adaptive checkpoint weight convention survives pauses until reset" begin
    using WarmupHMC, DynamicHMC, Random, Serialization
    include(joinpath(@__DIR__, "checkpoint_cases.jl"))
    using .AdaptiveCheckpointCases: Banana, CONFIG, run_case, latest
    const W = WarmupHMC
    mktempdir() do dir
        run_case(dir; stop_at=2)
        init = deserialize(joinpath(dir, "cp_init.jls"))
        first = latest(dir)
        @test init.schema_version == 2
        @test first.schema_version == 7
        @test first.stepsize_state.m == 2
        @test first.stepsize_state.logϵ == first.stepsize_state.logϵ̄
        @test W.checkpoint_schema_version(Val(:adaptive)) == 7
        @test !W.restore_state(init, Banana(), nothing).legacy_stepsize

        settings = DynamicHMC.DualAveraging()
        a = DynamicHMC.adapt_stepsize(settings, init.stepsize_state, 0.86)
        old = merge(first, (; stepsize_state=a, stepsize=exp(a.logϵ), schema_version=3))
        restore(p) = W.restore_state(deepcopy(p), Banana(), nothing;
            n_draws=CONFIG.n_draws, stepsize_adaptation_limit=CONFIG.stepsize_adaptation_limit)
        @test restore(Base.structdiff(old, (; schema_version=nothing))).legacy_stepsize
        state = restore(old)
        @test state.legacy_stepsize
        @test W._settled_stepsize(state) == DynamicHMC.final_ϵ(a)
        @test W.checkpoint_payload(state).schema_version == 3
        state = restore(W.checkpoint_payload(state))
        @test state.legacy_stepsize
        @test state.stepsize_state == a
        @test W._adapt_stepsize(settings, a, 0.7, state.legacy_stepsize) ==
            DynamicHMC.adapt_stepsize(settings, a, 0.7)
        W._restart_stepsize!(state, 0.001)
        @test !state.legacy_stepsize
        @test W.checkpoint_payload(state).schema_version == 3
        state.stepsize_state = W._adapt_stepsize(settings, state.stepsize_state, 0.8, state.legacy_stepsize)
        @test W.checkpoint_payload(state).schema_version == 7
        @test W._settled_stepsize(state) ≈ 0.01

        # A corrupt average must be refused before a resumed run can overwrite it.
        for m in (-1, 0, typemax(Int))
            bad = DynamicHMC.DualAveragingState(a.μ, m, a.H̄, a.logϵ, a.logϵ̄)
            @test_throws ArgumentError restore(merge(old, (; stepsize_state=bad)))
        end
        bad = DynamicHMC.DualAveragingState(a.μ, a.m, NaN, a.logϵ, a.logϵ̄)
        @test_throws ArgumentError restore(merge(first, (; stepsize_state=bad)))
        @test_throws ArgumentError restore(merge(first, (; stepsize=0.0)))
        @test_throws ArgumentError restore(merge(first, (; schema_version=8)))
    end
end
