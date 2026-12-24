# Verify what the dashboard reports about a method's run: that a failure shows as
# one, and that "Final centering" is the adapted centering after a restart.
#
#     julia --project=web web/verify_method_status.jl [posterior]
#
# Exits nonzero on a failure. A script beside the app and not a `@testitem`, for
# the reason given in `verify_benchmark_routes.jl`. The first part needs no Stan
# model. The second compiles and samples `posterior`, which needs a C++ toolchain
# and Enzyme's dogfood line; leave the argument out to skip it.

ENV["WHMC_CACHE_DIR"] = mktempdir()

using WarmupHMCWeb
using WarmupHMCWeb: WhmcAppData, run_method!, value_status

failures = String[]
check(name, cond) = cond ? println("  ok    $name") :
                           (println("  FAIL  $name"); push!(failures, name))
throws(f) = try
    f()
    false
catch
    true
end

println("A failed run:")
# PosteriorDB does not know this name, so building the model throws.
p = WhmcAppData().posterior(:no_such_posterior)
check("starts as unstarted", p.result(:compile).status == :unstarted)
check("the run throws", throws(() -> run_method!(p, :compile)))
check("is failed afterwards", p.result(:compile).status == :failed)
check("its cell says FAIL", occursin("FAIL", string(p.result(:compile).status_cell(""))))
check("another method is still unstarted", p.result(:sample).status == :unstarted)
check("a second run runs again, and fails again", throws(() -> run_method!(p, :compile)))
check("a new process does not know the failure",
      WhmcAppData().posterior(:no_such_posterior).result(:compile).status == :unstarted)

if !isempty(ARGS)
    name = Symbol(only(ARGS))
    println("\nThe centering of $name:")
    reparam(data) = data.posterior(name).reparam
    centerings(spec) = [(idx, v.source.c) for (idx, v) in spec.pairs]
    first_run = WhmcAppData()
    start = centerings(reparam(first_run).spec)
    run_method!(first_run.posterior(name), :reparam)
    adapted = reparam(first_run).centering
    check("sampling moved it", adapted != start)
    check("the line shows the adapted centering", adapted == centerings(reparam(first_run).spec))
    # A new `WhmcAppData` over the same cache directory is a restarted app.
    restarted = WhmcAppData()
    check("the restarted app reads the run from disk",
          value_status(reparam(restarted)) == :ready)
    check("it rebuilds the starting centering", centerings(reparam(restarted).spec) == start)
    check("its line still shows the adapted one", reparam(restarted).centering == adapted)
end

if !isempty(failures)
    println("\n$(length(failures)) FAILURE(S):")
    foreach(f -> println("  - $f"), failures)
    exit(1)
end
println("\nAll checks passed.")
