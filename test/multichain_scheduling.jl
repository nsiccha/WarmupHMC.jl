@testitem "multi-chain scheduling preserves routing, progress and failure boundaries" begin
    using WarmupHMC, Random, LinearAlgebra
    const TB = WarmupHMC.Treebars

    # Exercise the real array entry points with observable per-chain methods.
    # No initialization, checkpoint read or NUTS transition runs in this item.
    struct ChainCall{F}
        run::F
    end
    WarmupHMC.adaptive_warmup_mcmc(rng::AbstractRNG, p::ChainCall; kwargs...) =
        p.run(rng, (; kwargs...))
    WarmupHMC.resume_warmup_mcmc(p::ChainCall, path::AbstractString; kwargs...) =
        p.run(path, (; kwargs...))
    result(i) = (; slot=i, posterior_position=zeros(1, 0), n_divergent_samples=0)

    for parallel in (false, true), shown in (false, true), mode in (:adaptive, :resume)
        @testset "$mode parallel=$parallel progress=$shown" begin
            n = 4
            calls = Channel{Any}(n)
            targets = reshape([ChainCall((arg, kw) -> begin
                yield()
                put!(calls, (; slot=i, arg, kw, blas=BLAS.get_num_threads()))
                result(i)
            end) for i in 1:n], 2, 2)
            rngs = reshape(Xoshiro.(1:n), 2, 2)
            originals = deepcopy(rngs)
            inits = [(; position=[Float64(i)]) for i in 1:n]
            callback = (_, _) -> false
            stop_requested = () -> false
            saved_blas = BLAS.get_num_threads()
            values, tree = TB.with_progress(shown ? :state : nothing; description="root") do root
                values = if mode === :adaptive
                    adaptive_warmup_mcmc(rngs, targets; parallel, progress=root,
                        description="batch", init=inits, checkpoint_dir="output",
                        monitor_ess=false, callback, stop_requested, checkpoint_interval=7,
                        blas_threads=1, n_draws=123)
                else
                    resume_warmup_mcmc(targets, "input"; parallel, progress=root,
                        description="batch", checkpoint_name="saved.jls", checkpoint_dir="output",
                        callback, stop_requested, checkpoint_interval=7, blas_threads=1)
                end
                values, shown ? TB.render_text(root) : nothing
            end
            @test values == result.(1:n)
            @test values isa Vector{typeof(result(1))}
            @test BLAS.get_num_threads() == saved_blas
            @test rand.(rngs) == rand.(originals)
            observed = sort!([take!(calls) for _ in 1:n]; by=x -> x.slot)
            for (i, call) in enumerate(observed)
                @test call.blas == 1
                @test call.kw.description == "batch.$i"
                @test call.kw.checkpoint_dir == joinpath("output", "chain_$i")
                @test call.kw.callback === callback
                @test call.kw.stop_requested === stop_requested
                @test call.kw.checkpoint_interval == 7
                @test isnothing(call.kw.progress) == !shown
                if mode === :adaptive
                    @test call.arg === rngs[i]
                    @test call.kw.init === inits[i]
                    @test call.kw.monitor_ess === false
                    @test call.kw.n_draws == 123
                else
                    @test call.arg == joinpath("input", "chain_$i", "saved.jls")
                end
            end
            if shown
                @test occursin("batch (4/4)", tree)
                mode === :adaptive && @test occursin("no draws retained", tree)
                @test !occursin("✗", tree)
            end
        end
    end

    for mode in (:adaptive, :resume)
        run(targets, parallel) = mode === :adaptive ?
            adaptive_warmup_mcmc(Xoshiro.(1:length(targets)), targets; parallel) :
            resume_warmup_mcmc(targets, "input"; parallel)
        @testset "$mode failures" begin
            visited = Int[]
            failure = ErrorException("chain one failed")
            targets = [ChainCall((_, _) -> begin
                push!(visited, i)
                i == 1 && throw(failure)
                result(i)
            end) for i in 1:2]
            saved_blas = BLAS.get_num_threads()
            @test_throws failure run(targets, false)
            @test visited == [1]
            @test BLAS.get_num_threads() == saved_blas

            # With two worker threads, arrange for the first chain to fail
            # while the second is in flight. The caller must join the latter.
            if Threads.nthreads() >= 2
                entered = Channel{Nothing}(1)
                release = Channel{Nothing}(1)
                finished = Ref(false)
                targets = [
                    ChainCall((_, _) -> begin
                        take!(entered)
                        put!(release, nothing)
                        throw(failure)
                    end),
                    ChainCall((_, _) -> begin
                        put!(entered, nothing)
                        take!(release)
                        yield()
                        finished[] = true
                        result(2)
                    end),
                ]
                @test_throws CompositeException run(targets, true)
                @test finished[]
                @test BLAS.get_num_threads() == saved_blas
            end
        end
    end
end
