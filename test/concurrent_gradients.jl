@testitem "concurrent chains refuse reparametrization gradients that are unsafe beside other threads" begin
    using Test, WarmupHMC
    using DifferentiationInterface, Enzyme
    const WH = WarmupHMC

    # Registered Enzyme compiles gradients that a garbage collection started by
    # another thread can break; dogfood from 72d5d25 carries the repair (snag
    # `warmuphmc-concur-06de2cf4`). The extension asks the loaded Enzyme.
    # Registered Enzyme carries it from 0.13.228, under another name.
    has_repair = Base.get_extension(WarmupHMC, :WarmupHMCEnzymeExt)._has_safepoint_repair
    dogfood, registered, unrepaired = Module(), Module(), Module()
    Core.eval(dogfood, :(struct RestoreSafepointEffectsPass end))
    Core.eval(registered, :(struct PreserveSafepointEffectsPass end))
    @test has_repair(dogfood) && has_repair(registered) && !has_repair(unrepaired)
    repaired = has_repair(Enzyme.Compiler)
    for backend in (AutoEnzyme(), AutoEnzyme(; mode=Enzyme.Reverse), AutoEnzyme(; mode=Enzyme.Forward))
        reason = WH._unsafe_concurrent_gradients(backend)
        @test isnothing(reason) == repaired
        repaired || @test occursin("RestoreSafepointEffectsPass", reason)
    end
    @test isnothing(WH._unsafe_concurrent_gradients(nothing))

    # The refusal needs a second thread: another chain's, or an interactive one
    # beside a single chain. The suite usually runs on one. Julia 1.12 adds an
    # interactive thread to a plain `--threads=2`.
    cases = joinpath(@__DIR__, "concurrent_gradient_cases.jl")
    two_chains = VERSION >= v"1.12" ? "2,0" : "2"
    for (threads, run_cases) in (two_chains => "run_cases", "1,1" => "run_interactive_cases")
        program = "include(" * repr(cases) * "); ConcurrentGradientCases.$run_cases()"
        @test success(run(`$(Base.julia_cmd()) --threads=$threads --startup-file=no --project=$(dirname(Base.active_project())) -e $program`))
    end
end
