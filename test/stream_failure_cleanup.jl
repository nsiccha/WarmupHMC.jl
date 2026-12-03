@testitem "stream failures release mappings and ring handles" begin
    using Random, LogDensityProblems

    # Construct two committed source-frame columns; no NUTS transitions are run.
    function stream_fixture(root)
        path = joinpath(root, "draws")
        samples = [1.0 3.0; 2.0 4.0]
        rng = Xoshiro(17)
        states = repeat(collect(WarmupHMC._xoshiro_words(rng)), 1, 2)
        write(path, samples)
        write(path * ".rng_states", states)
        write(path * ".divergences", Int8[0, 1])
        ring = WarmupHMC._ring_create(path * ".ring", rng, 2)
        try
            WarmupHMC._ring_commit!(ring, rng, 2, 2)
        finally
            close(ring.io)
        end
        (; path, samples, states)
    end

    mapped(root) = Sys.islinux() ?
        filter(line -> occursin(root * "/", line), readlines("/proc/self/maps")) : String[]
    function handles(root)
        Sys.islinux() || return String[]
        targets = String[]
        for fd in readdir("/proc/self/fd"; join=true)
            target = try
                readlink(fd)
            catch err
                # The directory reader's own fd may already have closed.
                ispath(fd) && rethrow()
                continue
            end
            startswith(target, root * "/") && push!(targets, target)
        end
        sort!(targets)
    end

    struct StreamCleanupTarget
        failure::Symbol
        error::ErrorException
        root::String
        observed_maps::Vector{String}
        observed_handles::Vector{String}
    end
    target(kind, root) = StreamCleanupTarget(kind, ErrorException("stream cleanup $kind"),
        root, String[], String[])
    function observe(t)
        append!(t.observed_maps, mapped(t.root))
        append!(t.observed_handles, handles(t.root))
    end
    LogDensityProblems.dimension(::StreamCleanupTarget) = 2
    function LogDensityProblems.logdensity_and_gradient(t::StreamCleanupTarget, q)
        if t.failure === :evaluate
            observe(t)
            throw(t.error)
        end
        (-sum(abs2, q) / 2, -q)
    end
    function WarmupHMC.reparametrize!(t::StreamCleanupTarget, draws)
        draws .+= 10
        if t.failure === :model
            observe(t)
            throw(t.error)
        end
        nothing
    end
    # Only this private target's loop is replaced. Exercise the real public
    # driver, acquisitions, flush/result construction and cleanup around it.
    function WarmupHMC._stream_loop!(rng, t::StreamCleanupTarget, pg, kinetic_energy, stepsize;
            n_draws, ring, samples, rng_states, divergences, dimension, n_written, kwargs...)
        observe(t)
        if t.failure === :loop
            k = n_written + 1
            samples[:, k] .= [5.0, 6.0]
            rng_states[:, k] .= WarmupHMC._xoshiro_words(rng)
            divergences[k] = 0
            WarmupHMC._ring_commit!(ring, rng, k, dimension)
            throw(t.error)
        end
        (pg, rng, 0, 0, n_written)
    end

    # Prevent a GC finalizer from hiding a missing synchronous cleanup. No GC
    # cycles are forced, and the previous GC setting is restored on every exit.
    function failure_without_gc(f, root)
        enabled = GC.enable(false)
        try
            err = try
                f()
                nothing
            catch err
                err
            end
            @test err isa Exception
            @test isempty(mapped(root))
            @test isempty(handles(root))
            err
        finally
            GC.enable(enabled)
        end
    end

    @testset "successful readers and writers transfer live mappings" begin
        mktempdir() do root
            f = stream_fixture(root)
            t = target(:ok, root)
            reader = open_stream(f.path, t; model=true)
            writer = stream_mcmc(t; path=f.path, n_draws=2, metric=ones(2), stepsize=0.1)
            try
                @test reader.draws == f.samples .+ 10
                @test writer.draws == f.samples
                for result in (reader, writer)
                    @test result.position == f.samples[:, end]
                    @test result.rng_states == f.states
                    @test result.divergences == Int8[0, 1]
                end
                Sys.islinux() && @test length(mapped(root)) == 6
                @test isempty(handles(root))
            finally
                close_stream(reader)
                close_stream(writer)
            end
            @test close_stream(reader) === nothing
            @test close_stream(writer) === nothing
            @test isempty(mapped(root))
            @test isempty(handles(root))
            reopened = open_stream(f.path)
            try
                @test reopened.draws == f.samples
            finally
                close_stream(reopened)
            end
            rm(root; recursive=true)
            @test !ispath(root)
        end
    end

    @testset "reader acquisition and back-transform failures" begin
        for failure in (:rng_states, :divergences, :model)
            mktempdir() do root
                f = stream_fixture(root)
                original = read(f.path)
                ring_bytes = read(f.path * ".ring")
                if failure !== :model
                    sidecar = f.path * "." * String(failure)
                    open(sidecar, "r+") do io
                        truncate(io, failure === :rng_states ? 5sizeof(UInt64) : 1)
                    end
                end
                t = target(failure, root)
                err = failure_without_gc(root) do
                    open_stream(f.path, t; model=failure === :model)
                end
                if failure === :model
                    @test err === t.error
                    Sys.islinux() && @test length(t.observed_maps) == 1
                else
                    @test err isa BoundsError
                end
                @test read(f.path) == original
                @test read(f.path * ".ring") == ring_bytes
                # Repair only the deliberately truncated fixture, then prove
                # the failed reader did not damage the resumable source data.
                write(f.path * ".rng_states", f.states)
                write(f.path * ".divergences", Int8[0, 1])
                reader = open_stream(f.path)
                try
                    @test reader.draws == f.samples
                finally
                    close_stream(reader)
                end
            end
        end
    end

    @testset "writer failures preserve committed data" begin
        for failure in (:evaluate, :rng_states, :divergences, :loop)
            mktempdir() do root
                f = stream_fixture(root)
                original = read(f.path)
                ring_bytes = read(f.path * ".ring")
                if failure in (:rng_states, :divergences)
                    rm(f.path * "." * String(failure))
                    mkdir(f.path * "." * String(failure))
                end
                t = target(failure, root)
                err = failure_without_gc(root) do
                    stream_mcmc(t; path=f.path, n_draws=failure === :loop ? 3 : 2,
                        metric=ones(2), stepsize=0.1)
                end
                if failure in (:evaluate, :loop)
                    @test err === t.error
                    Sys.islinux() && @test length(t.observed_maps) == (failure === :loop ? 3 : 1)
                    @test t.observed_handles == (failure === :loop && Sys.islinux() ? [f.path * ".ring"] : [])
                else
                    @test err isa SystemError
                end
                @test read(f.path)[1:length(original)] == original
                if failure === :loop
                    @test WarmupHMC._ring_read(f.path * ".ring")[3] == 3
                    resumed = stream_mcmc(target(:ok, root); path=f.path, n_draws=3,
                        metric=ones(2), stepsize=0.1)
                    try
                        @test resumed.draws == [f.samples [5.0, 6.0]]
                        @test resumed.rng_states[:, 1:2] == f.states
                        @test resumed.divergences == Int8[0, 1, 0]
                    finally
                        close_stream(resumed)
                    end
                else
                    @test read(f.path * ".ring") == ring_bytes
                end
            end
        end
    end

    @testset "fresh acquisition failures" begin
        for suffix in (".ring", ".divergences")
            mktempdir() do root
                path = joinpath(root, "draws")
                mkdir(path * suffix)
                err = failure_without_gc(root) do
                    stream_mcmc(Xoshiro(17), target(:ok, root), zeros(2);
                        path, n_draws=2, metric=ones(2), stepsize=0.1)
                end
                @test err isa SystemError
                @test isdir(path * suffix)
            end
        end
        mktempdir() do root
            f = stream_fixture(root)
            before = read(f.path)
            # Mapping can fail after opening its IOStream. The helper owns that
            # handle until Mmap has accepted the dimensions.
            err = failure_without_gc(root) do
                WarmupHMC._open_mmap(f.path, Float64, (-1,))
            end
            @test err isa ArgumentError
            @test read(f.path) == before
        end
    end
end
