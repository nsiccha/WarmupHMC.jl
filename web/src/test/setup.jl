# Shared `@testsnippet`s. A snippet's code is spliced into each requesting item's
# own module, so the old `if !@isdefined(...)` include-guards no longer do any
# work: nothing is ever defined twice, and one item cannot see another's
# definitions. Request them with `setup=[Targets]` etc. on the `@testitem`.
#
# `@testsnippet` rather than `@testmodule` deliberately: a module would put every
# name behind a qualifier, so `Funnel(3)` at its ~40 existing call sites would
# have to become `Targets.Funnel(3)`. A snippet keeps the names unqualified,
# which is what makes converting this suite a mechanical wrap.

# --- Determinism -------------------------------------------------------------
@testsnippet Determinism begin
    using LinearAlgebra: BLAS
    # The adaptive transformation update runs multithreaded BLAS, whose reduction
    # order is not deterministic run-to-run. Every byte-identity comparison in
    # this suite is verified under this pin.
    #
    # `runtests.jl` sets this too, for the whole-suite run. This copy is what
    # makes an item honest when it is run ALONE — from the VS Code test explorer,
    # or via `--htmxo-test=` — where `runtests.jl` never executes. An item that
    # compares draws for byte-identity must list `Determinism` in its `setup`.
    BLAS.set_num_threads(1)
end

# --- AD backend --------------------------------------------------------------
@testsnippet ADBackend begin
    using Enzyme, DifferentiationInterface

    # `ReparametrizedProblem` computes gradients through DifferentiationInterface,
    # which IS a direct dependency of WarmupHMC. The *backend* is not: WarmupHMC
    # is backend-agnostic and the caller supplies one.
    #
    # The suite uses `AutoEnzyme()`, the backend the `ReparametrizedProblem`
    # docstring recommends, from the Enzyme `dogfood` line that
    # `web/src/test/Project.toml` pins. It used `AutoForwardDiff()` until the
    # Enzyme adoption (todo `0e1dlis`): WarmupHMC's own code takes its gradients
    # with Enzyme. `enzyme.jl` covers the other accepted Enzyme spellings.
    #
    # Loading Enzyme is what makes `AutoEnzyme()` usable: it is a backend handle,
    # and DifferentiationInterface differentiates through it only once Enzyme is
    # loaded in the session. The behavioural gate of the old `ad_backend.jl`
    # survives as its own item in `ad_backend_gate.jl`.
end

# --- Targets -----------------------------------------------------------------
@testsnippet Targets begin
    # Self-contained test targets — no BridgeStan, no PosteriorDB, all with
    # analytic gradients so the target itself never needs an AD backend (the
    # reparametrization wrapper supplies its own).
    #
    # `include`d rather than inlined here so `targets.jl` stays usable from a
    # plain script — `golden_awm_capture.jl` needs the same targets and runs
    # outside any test runner.
    include(joinpath(@__DIR__, "targets.jl"))
end
