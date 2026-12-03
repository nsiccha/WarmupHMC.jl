@testitem "TestRoutes exact selections reach the package and web runners" default_imports=false begin
    using Test
    # Execute the real entry points against inert items. This checks that
    # selecting one item never falls through to running the full scientific suite.
    root = normpath(joinpath(@__DIR__, ".."))
    environment = dirname(Base.active_project())
    for relative_runner in ("test/runtests.jl", "web/src/test/runtests.jl")
        mktempdir() do fixture
            write(joinpath(fixture, "Project.toml"), "[deps]\n")
            runner = joinpath(fixture, relative_runner)
            mkpath(dirname(runner))
            cp(joinpath(root, relative_runner), runner)
            write(joinpath(dirname(runner), "setup.jl"), """
                @testsnippet SelectionSetup begin
                    fixture_value = 42
                end
                """)
            items = joinpath(dirname(runner), "items.jl")
            write(items, """
                @testitem "alpha" tags=[:fast] setup=[SelectionSetup] begin
                    open(io -> println(io, "alpha"), ENV["WHMC_SELECTION_TRACE"], "a")
                    @test fixture_value == 42
                end
                @testitem "beta" tags=[:slow] begin
                    open(io -> println(io, "beta"), ENV["WHMC_SELECTION_TRACE"], "a")
                    @test true
                end
                """)
            other = joinpath(dirname(runner), "other.jl")
            write(other, """
                @testitem "alpha" tags=[:slow] begin
                    open(io -> println(io, "other alpha"), ENV["WHMC_SELECTION_TRACE"], "a")
                    @test true
                end
                """)
            prefix = replace(relpath(items, fixture), '\\' => '/') * "::"
            trace = joinpath(fixture, "executed.txt")
            function execute(args)
                rm(trace; force=true)
                output = IOBuffer()
                command = `$(Base.julia_cmd()) --startup-file=no --project=$environment $runner $args`
                process = run(pipeline(ignorestatus(addenv(command, "WHMC_SELECTION_TRACE" => trace));
                                       stdout=output, stderr=output))
                executed = isfile(trace) ? sort!(readlines(trace)) : String[]
                return success(process), executed, String(take!(output))
            end
            alpha = "--htmxo-test=" * prefix * "alpha"
            beta = "--htmxo-test=" * prefix * "beta"
            missing = "--htmxo-test=" * prefix * "missing"
            other_alpha = "--htmxo-test=" * replace(relpath(other, fixture), '\\' => '/') * "::alpha"

            ok, ran, _ = execute(String[])
            @test ok
            @test ran == ["alpha", "beta", "other alpha"]
            ok, ran, _ = execute([alpha])
            @test ok
            @test ran == ["alpha"]
            ok, ran, _ = execute([alpha, beta, alpha])
            @test ok
            @test ran == ["alpha", "beta"]
            ok, ran, _ = execute(["--htmxo-test", prefix * "alpha"])
            @test ok
            @test ran == ["alpha"]
            ok, ran, _ = execute([replace(alpha, '/' => '\\')])
            @test ok
            @test ran == ["alpha"]
            ok, ran, _ = execute([other_alpha])
            @test ok
            @test ran == ["other alpha"]
            ok, ran, _ = execute([alpha, other_alpha])
            @test ok
            @test ran == ["alpha", "other alpha"]
            ok, ran, output = execute([missing])
            @test !ok
            @test isempty(ran)
            @test occursin("unknown item key", output)
            ok, ran, output = execute([alpha, missing])
            @test !ok
            @test ran == ["alpha"] # Validation follows execution, as before.
            @test occursin("unknown item key", output)

            for args in (["--htmxo-test="], ["--htmxo-test=alpha"],
                         ["--htmxo-test=::alpha"], ["--htmxo-test=" * prefix],
                         ["--htmxo-test"], ["--htmxo-test", "--list"])
                ok, ran, output = execute(args)
                @test !ok
                @test isempty(ran)
                @test occursin("file::name", output)
            end

            if startswith(relative_runner, "web/")
                ok, ran, _ = execute([alpha, beta, "--tag=slow"])
                @test ok
                @test ran == ["beta"]
                ok, ran, output = execute([alpha, "--skip-tag=fast"])
                @test !ok
                @test isempty(ran)
                @test occursin("matched zero tests", output)
                ok, ran, output = execute([alpha, beta, "--list"])
                @test ok
                @test isempty(ran)
                @test occursin(prefix * "alpha", output)
                @test occursin(prefix * "beta", output)
                @test occursin(prefix * "alpha [fast]", output)

                ok, ran, _ = execute(["--name", "ALPHA", "--file", "items.jl", "--tag", ":fast"])
                @test ok
                @test ran == ["alpha"]
                ok, ran, _ = execute(["--skip-tag=absent"])
                @test ok
                @test ran == ["alpha", "beta", "other alpha"]
                ok, ran, output = execute([alpha, "--tag=slow"])
                @test !ok
                @test isempty(ran)
                @test occursin("matched zero tests", output)
                for args in (["--name=missing"], ["--file=missing"],
                             ["--list", "--name=missing"])
                    ok, ran, output = execute(args)
                    @test !ok
                    @test isempty(ran)
                    @test occursin("matched zero tests", output)
                end
                ok, ran, output = execute(["--tag=missing"])
                @test !ok
                @test isempty(ran)
                @test occursin("Unknown tag selection", output)
                ok, ran, output = execute(["--unknown-selector"])
                @test !ok
                @test isempty(ran)
                @test occursin("Unknown test selector", output)
            end

            # A fresh child must observe source edits and preserve test failure
            # output/nonzero status; the shared selector never executes a body.
            original = read(items, String)
            write(items, replace(original, "fixture_value == 42" => "fixture_value == 43"))
            ok, ran, output = execute([alpha])
            @test !ok
            @test ran == ["alpha"]
            @test occursin("Test Failed", output)
            write(items, replace(original, "println(io, \"alpha\")" => "println(io, \"edited alpha\")"))
            ok, ran, _ = execute([alpha])
            @test ok
            @test ran == ["edited alpha"]
        end
    end
end
