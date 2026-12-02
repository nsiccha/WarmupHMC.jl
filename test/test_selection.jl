@testitem "TestRoutes exact selections reach the package and web runners" begin
    # Execute the real entry points against two inert items. This checks that
    # selecting one item never falls through to running the full scientific suite.
    root = pkgdir(WarmupHMC)
    environment = dirname(Base.active_project())
    for relative_runner in ("test/runtests.jl", "web/src/test/runtests.jl")
        mktempdir() do fixture
            write(joinpath(fixture, "Project.toml"), "[deps]\n")
            runner = joinpath(fixture, relative_runner)
            mkpath(dirname(runner))
            cp(joinpath(root, relative_runner), runner)
            items = joinpath(dirname(runner), "items.jl")
            write(items, """
                @testitem "alpha" tags=[:fast] begin
                    open(io -> println(io, "alpha"), ENV["WHMC_SELECTION_TRACE"], "a")
                    @test true
                end
                @testitem "beta" tags=[:slow] begin
                    open(io -> println(io, "beta"), ENV["WHMC_SELECTION_TRACE"], "a")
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

            ok, ran, _ = execute(String[])
            @test ok
            @test ran == ["alpha", "beta"]
            ok, ran, _ = execute([alpha])
            @test ok
            @test ran == ["alpha"]
            ok, ran, _ = execute([alpha, beta, alpha])
            @test ok
            @test ran == ["alpha", "beta"]
            ok, ran, output = execute([missing])
            @test !ok
            @test isempty(ran)
            @test occursin("Unknown test selection", output)
            ok, _, output = execute([alpha, missing])
            @test !ok
            @test occursin("Unknown test selection", output)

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
            end
        end
    end
end
