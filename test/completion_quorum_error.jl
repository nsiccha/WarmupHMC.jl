@testitem "CompletionQuorumError names each stuck reason and a non-quorum stop" begin
    using Test, WarmupHMC

# The error renders whatever completion record it carries: this sampler's, an
# older one, or the chart route's (PreWarmupHMC's extension, which reuses the
# type with `stuck_reason` in `(:not_finite, :warming, :lagging)` and can throw
# with its quorum met when a stop request or a nonzero status ended the run).
# Before 0.3.45 the message inferred every reason from `divergent_fraction`
# alone, so the chart's `:not_finite` and `:warming` chains read as a step-size
# collapse, `:lagging` ones as "after reaching `n_draws`", and a stopped chart
# run with enough chains as "quorum unmet" (todo `05d4uxz`).
_message(completion) = sprint(showerror, WarmupHMC.CompletionQuorumError((; results=(), completion)))

_chain(i; status=:stuck, kw...) = (; chain_index=i, status, kw...)

_record(; n_completed, min_completed, stuck=Int[], chains=[], kw...) =
    (; n_completed, min_completed, stuck_chain_indices=stuck, chains, kw...)

@testset "this sampler's reasons" begin
    m = _message(_record(n_completed=1, min_completed=3, stuck=[2, 3, 4, 5],
        stop_reason=:quorum_unmet, chains=[
            _chain(1; status=:completed, stuck_reason=nothing, divergent_fraction=0.0),
            _chain(2; stuck_reason=:divergence, divergent_fraction=0.4),
            _chain(3; stuck_reason=:stepsize, divergent_fraction=0.0),
            _chain(4; stuck_reason=:low_mass, divergent_fraction=0.0),
            _chain(5; stuck_reason=:stepsize, divergent_fraction=nothing)]))
    @test startswith(m, "Completion quorum unmet: 1 of 3 required chains completed;")
    @test occursin("; left out after reaching `n_draws` with a divergent fraction above " *
                   "`max_admitted_divergent_fraction`: [2]", m)
    @test occursin("; left out after reaching `n_draws` with a step size more than " *
                   "`stuck_stepsize_ratio` times smaller than their siblings': [3]", m)
    @test occursin("; left out after reaching `n_draws` with a log mass too far below " *
                   "the best sibling's: [4]", m)
    @test occursin("; left out during warm-up, their step size collapsed below their siblings': [5]", m)
    @test endswith(m, ". Inspect `outcome.completion.chains`.")
    # The quorum headline needs no stop note.
    @test !occursin("stop_reason", m)
end

@testset "chains sharing a reason are named together, in stuck_chain_indices order" begin
    m = _message(_record(n_completed=0, min_completed=2, stuck=[3, 1, 2], chains=[
        _chain(1; stuck_reason=:divergence, divergent_fraction=0.5),
        _chain(2; stuck_reason=:stepsize, divergent_fraction=nothing),
        _chain(3; stuck_reason=:divergence, divergent_fraction=0.3)]))
    @test occursin("`max_admitted_divergent_fraction`: [3, 1]; left out during warm-up", m)
end

@testset "the chart route's reasons" begin
    # The chart route records `divergent_fraction = nothing` for a chain that
    # kept no draws, which is how the old message picked the warm-up wording.
    m = _message(_record(n_completed=1, min_completed=2, stuck=[2, 3, 4],
        stop_reason=:quorum_unmet, stopped=false, status=0, chains=[
            _chain(1; status=:completed, divergent_fraction=0.0),
            _chain(2; stuck_reason=:not_finite, divergent_fraction=nothing),
            _chain(3; stuck_reason=:warming, divergent_fraction=nothing),
            _chain(4; stuck_reason=:lagging, divergent_fraction=0.01)]))
    @test startswith(m, "Completion quorum unmet: 1 of 2 required chains completed;")
    @test occursin("; left out with a log density that is not finite where they ended: [2]", m)
    @test occursin("; left out still in warm-up when the run ended: [3]", m)
    @test occursin("; left out with too few kept draws to count when the run ended: [4]", m)
    @test !occursin("step size", m)
    @test !occursin("n_draws", m)
    # A reason this version does not know is still named, not misread.
    m = _message(_record(n_completed=0, min_completed=1, stuck=[1],
        chains=[_chain(1; stuck_reason=:frozen, divergent_fraction=nothing)]))
    @test occursin("; left out as stuck (`stuck_reason = :frozen`): [1]", m)
end

@testset "the noun agrees with the count it describes" begin
    m = _message(_record(n_completed=1, min_completed=1, stop_reason=:stopped))
    @test startswith(m, "Completion run failed with 1 chain completed, enough for its quorum of 1; " *
                        "a stop request ended the run")
    m = _message(_record(n_completed=2, min_completed=1, stop_reason=:status, status=7))
    @test startswith(m, "Completion run failed with 2 chains completed, enough for its quorum of 1; " *
                        "the run ended with status 7,")
end

@testset "a stop or a status that ends the run is not a quorum shortfall" begin
    chains = [_chain(1; status=:completed, divergent_fraction=0.0),
              _chain(2; status=:completed, divergent_fraction=0.0),
              _chain(3; stuck_reason=:warming, divergent_fraction=nothing)]
    m = _message(_record(n_completed=2, min_completed=2, stuck=[3], chains=chains,
        stop_reason=:stopped, stopped=true, status=0))
    @test startswith(m, "Completion run failed with 2 chains completed, enough for its quorum of 2; " *
                        "a stop request ended the run before its end rule did (`stop_reason = :stopped`); " *
                        "left out still in warm-up when the run ended: [3]")
    @test !occursin("unmet", m)
    m = _message(_record(n_completed=3, min_completed=2, chains=chains[1:2],
        stop_reason=:status, stopped=false, status=1))
    @test m == "Completion run failed with 3 chains completed, enough for its quorum of 2; " *
               "the run ended with status 1, not by its end rule (`stop_reason = :status`). " *
               "Inspect `outcome.completion.chains`."
    # Below the quorum the headline stays, and the stop is named too.
    m = _message(_record(n_completed=0, min_completed=2, stop_reason=:stopped, stopped=true, status=1))
    @test m == "Completion quorum unmet: 0 of 2 required chains completed; " *
               "a stop request ended the run before its end rule did (`stop_reason = :stopped`). " *
               "Inspect `outcome.completion.chains`."
    # An unknown stop reason is named; the success reasons and this sampler's
    # `:quorum_unmet` add nothing.
    @test occursin("; the run ended with `stop_reason = :cancelled`",
        _message(_record(n_completed=2, min_completed=2, stop_reason=:cancelled)))
    for reason in (:quorum_unmet, :quorum_reached, :all_completed, :evidence)
        @test _message(_record(n_completed=0, min_completed=1, stop_reason=reason)) ==
              "Completion quorum unmet: 0 of 1 required chain completed. Inspect `outcome.completion.chains`."
    end
end

@testset "records without stuck_reason keep their old reading" begin
    m = _message(_record(n_completed=1, min_completed=3, stuck=[2, 3], chains=[
        _chain(1; status=:completed, divergent_fraction=0.0),
        _chain(2; divergent_fraction=0.2),
        _chain(3; divergent_fraction=nothing)]))
    @test m == "Completion quorum unmet: 1 of 3 required chains completed; " *
               "left out as stuck after reaching `n_draws`: [2]; " *
               "left out during warm-up, their step size collapsed below their siblings': [3]. " *
               "Inspect `outcome.completion.chains`."
    # A stuck index without a chain entry, and a record from before the
    # admission checks, which has no stuck chains at all.
    @test occursin("; left out as stuck: [4]",
        _message(_record(n_completed=0, min_completed=1, stuck=[4])))
    @test _message((; n_completed=0, min_completed=2)) ==
          "Completion quorum unmet: 0 of 2 required chains completed. Inspect `outcome.completion.chains`."
end

@testset "failed chains are still named" begin
    m = _message(_record(n_completed=2, min_completed=2, stop_reason=:stopped, chains=[
        _chain(1; status=:failed, error=ErrorException("target broke\nsecond line"))]))
    @test endswith(m, "; chain 1 failed: target broke. Inspect `outcome.completion.chains`.")
end
end
