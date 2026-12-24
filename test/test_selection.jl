@testitem "the package and web runners run the selected items only" default_imports=false begin
    using Test
    # How the two entry points call `run_test_items`, on inert items: a selection
    # never falls through to the full scientific suite, and a failure is reported.
    # SelectiveTests tests the selection itself.
    root = normpath(joinpath(@__DIR__, ".."))
    environment = dirname(Base.active_project())

    function check_runner(relative_runner, suite_root, cases)
        mktempdir() do fixture
            write(joinpath(fixture, "Project.toml"), "[deps]\n")
            runner = joinpath(fixture, relative_runner)
            directory = mkpath(dirname(runner))
            cp(joinpath(root, relative_runner), runner)
            record(name) = "open(io -> println(io, $(repr(name))), ENV[\"WHMC_SELECTION_TRACE\"], \"a\")"
            write(joinpath(directory, "items.jl"), """
                @testitem "alpha" tags=[:fast] begin
                    $(record("alpha"))
                end
                @testitem "beta" tags=[:slow] begin
                    $(record("beta"))
                end
                """)
            write(joinpath(directory, "other.jl"), """
                @testitem "alpha" tags=[:slow] begin
                    $(record("other alpha"))
                    @test false
                end
                """)
            prefix = replace(relpath(directory, joinpath(fixture, suite_root)), '\\' => '/')
            key(item) = "--htmxo-test=" * (prefix == "." ? "" : prefix * "/") * item
            # Two processes at a time; the checks stay in this task's test set.
            outcomes = asyncmap(enumerate(cases(key)); ntasks=2) do (i, (args, expected, message))
                trace = joinpath(fixture, "executed_$i.txt")
                output = IOBuffer()
                command = `$(Base.julia_cmd()) --startup-file=no --project=$environment $runner $args`
                process = run(pipeline(ignorestatus(addenv(command, "WHMC_SELECTION_TRACE" => trace));
                                       stdout=output, stderr=output))
                text = String(take!(output))
                (; args, expected, message, text, passed=success(process),
                    ran=isfile(trace) ? sort!(readlines(trace)) : String[])
            end
            for (; args, expected, message, text, passed, ran) in outcomes
                ran == expected && passed == isnothing(message) &&
                    (isnothing(message) || occursin(message, text)) ||
                    @error "wrong selection" relative_runner args ran text
                @test ran == expected
                @test passed == isnothing(message)
                @test isnothing(message) || occursin(message, text)
            end
        end
    end

    # Each case: the arguments, the items that run, and the message of a failure.
    check_runner("test/runtests.jl", ".", key -> [
        (String[], ["alpha", "beta", "other alpha"], "Test Failed"),
        ([key("items.jl::alpha"), key("items.jl::beta")], ["alpha", "beta"], nothing),
        (["--tag=fast"], ["alpha"], nothing),
        ([key("items.jl::alpha"), key("items.jl::missing")], String[], "unknown item key"),
        (["--unknown"], String[], "unknown argument"),
    ])
    check_runner("web/src/test/runtests.jl", "web/src/test", key -> [
        ([key("items.jl::alpha")], ["alpha"], nothing),
        (["--skip-tag=fast"], ["beta", "other alpha"], "Test Failed"),
        (["--name=ALPH", "--file=items"], ["alpha"], nothing),
        (["--tag=slow", "--tag=fast"], String[], "matched zero tests"),
    ])
end
