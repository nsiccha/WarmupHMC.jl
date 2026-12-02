@testitem "run JSON compatibility and atomic publication" begin
    using JSON, Serialization

    fixtures = joinpath(@__DIR__, "fixtures", "run_json")
    inputs = include(joinpath(fixtures, "inputs.jl"))
    mktempdir() do dir
        for (name, fields) in pairs(inputs)
            path = joinpath(dir, "nested", string(name) * ".json")
            @test WarmupHMC._write_json(path, fields) === nothing
            actual = JSON.parsefile(path)
            @test actual == JSON.parsefile(joinpath(fixtures, string(name) * ".json"))
            @test actual["schema_version"] isa Int
        end
        @test WarmupHMC.checkpoint_schema_version() == 2
        @test length(readdir(joinpath(dir, "nested"))) == length(inputs)

        # Exercise the caller that folds completion exceptions into text and
        # symbols/optional chain diagnostics into the shared JSON writer.
        message = "α😀\tline\nreturn\rnull\0quote\"slash\\"
        completion = (;
            schema_version=3, policy=:completion_quorum, stuck_chain_indices=Int[],
            chains=[(; status=:failed, finished_at_seconds=1.25,
                n_samples=nothing, n_retained_samples=0, error=ErrorException(message),
                stuck_reason=nothing, stepsize=NaN, reference_stepsize=Inf,
                divergent_fraction=-Inf)],
        )
        WarmupHMC._write_completion_summary(dir, completion)
        summary = JSON.parsefile(joinpath(dir, "run_summary.json"))
        @test summary["policy"] == "completion_quorum"
        @test summary["chain_statuses"] == ["failed"]
        @test summary["chain_errors"] == [message]
        @test summary["chain_n_samples"] == [nothing]
        @test summary["chain_stepsizes"] == [nothing]
        @test summary["chain_reference_stepsizes"] == [nothing]
        @test summary["chain_divergent_fractions"] == [nothing]
    end

    struct UnwritableRunField end
    JSON.lower(::UnwritableRunField) = error("controlled serialization failure")

    mktempdir() do dir
        path = joinpath(dir, "run_summary.json")
        fields = Pair{String,Any}["field" => UnwritableRunField()]
        @test_throws "controlled serialization failure" WarmupHMC._write_json(path, fields)
        @test isempty(readdir(dir))

        write(path, "previous complete record")
        @test_throws "controlled serialization failure" WarmupHMC._write_json(path, fields)
        @test read(path, String) == "previous complete record"
        @test readdir(dir) == ["run_summary.json"]
    end

    struct UnwritableCheckpointField end
    Serialization.serialize(::Serialization.AbstractSerializer, ::UnwritableCheckpointField) =
        error("controlled checkpoint serialization failure")

    @testset "checkpoint serialization keeps its bytes and previous record" begin
        mktempdir() do dir
            path = joinpath(dir, "cp_latest.jls")
            for value in (1, 2)
                payload = (; value, draws=[1.0, 2.0])
                @test WarmupHMC._atomic_serialize(path, payload) === nothing
                @test deserialize(path) == payload
                expected = IOBuffer()
                serialize(expected, payload)
                @test read(path) == take!(expected)
                @test readdir(dir) == ["cp_latest.jls"]
            end
            @test_throws "controlled checkpoint serialization failure" WarmupHMC._atomic_serialize(
                path, (; value=3, field=UnwritableCheckpointField()))
            @test deserialize(path).value == 2
            @test readdir(dir) == ["cp_latest.jls"]
        end
    end

    @testset "failed publication preserves the destination" begin
        # A nonempty directory cannot be replaced by an atomic file rename.
        # Force-move used to recursively delete it before installing the file.
        # This fails deterministically on that implementation, without relying
        # on racing a reader against the brief missing-destination interval.
        for writer in (
            path -> WarmupHMC._atomic_serialize(path, (; value=1)),
            path -> WarmupHMC._write_json(path, ["value" => 1]),
        )
            mktempdir() do dir
                path = joinpath(dir, "occupied")
                mkpath(path)
                sentinel = joinpath(path, "previous")
                write(sentinel, "keep this record")
                @test_throws Base.IOError writer(path)
                @test isdir(path)
                @test isfile(sentinel)
                if isfile(sentinel)
                    @test read(sentinel, String) == "keep this record"
                end
                @test readdir(dir) == ["occupied"]
            end
        end
    end
end
