# Verify what the dashboard reports about a method's run: that a failure shows as
# one without running again, that clearing a result clears its status, that the
# routes which clear answer, that retries replace the row or section error, that the
# detail opens without a Stan model, and that "Final centering" is the adapted
# centering after a restart.
#
#     julia --project=web web/verify_method_status.jl
#
# Exits nonzero on a failure. A script beside the app and not a `@testitem`, for
# the reason given in `verify_benchmark_routes.jl`. A small Julia density stands
# in for the Stan model, so no C++ toolchain is needed. The runs asked
# for through the routes compile the real one, and are made to fail at that.

ENV["WHMC_CACHE_DIR"] = mktempdir()

using WarmupHMCWeb
using WarmupHMCWeb: AppContext, WhmcAppData, clear_method!, remake, run_method!, value_status
using HTMXObjects: dispatch, OperationPolicy
import HTMX
import WarmupHMCWeb.LogDensityProblems as LDP

const NAME = Symbol("eight_schools-eight_schools_centered")

# Eight schools with standard normal priors, for the coordinates that
# `reparametrization` names: 1-8 the effects, 9 their mean, 10 their log scale.
struct EightSchools end
LDP.capabilities(::Type{EightSchools}) = LDP.LogDensityOrder{1}()
LDP.dimension(::EightSchools) = 10
LDP.logdensity(p::EightSchools, x) = first(LDP.logdensity_and_gradient(p, x))
function LDP.logdensity_and_gradient(::EightSchools, x)
    y = (28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0)
    sigma = (15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0)
    mu, log_tau = x[9], x[10]
    g = zeros(10)
    lp = -(mu^2 + log_tau^2) / 2 - 8log_tau
    g[9], g[10] = -mu, -log_tau - 8
    for i in 1:8
        z = (x[i] - mu) * exp(-log_tau)
        r = (y[i] - x[i]) / sigma[i]
        lp -= (z^2 + r^2) / 2
        g[i] = r / sigma[i] - z * exp(-log_tau)
        g[9] += z * exp(-log_tau)
        g[10] += z^2
    end
    lp, g
end

# The posterior `NAME` over `problem`, in an app started afresh on the cache directory.
started(problem) = remake(WhmcAppData().posterior(NAME); problem, dimension=10)

failures = String[]
check(name, cond) = cond ? println("  ok    $name") :
                           (println("  FAIL  $name"); push!(failures, name))
throws(f) = try
    f()
    false
catch
    true
end
root = AppContext()

println("A failed run:")
broken = started(nothing)   # no density, so every method throws
check("starts as unstarted", broken.result(:compile).status == :unstarted)
check("the run throws", throws(() -> run_method!(broken, :compile)))
check("is failed afterwards", broken.result(:compile).status == :failed)
check("its cell says FAIL", occursin("FAIL", string(broken.result(:compile).status_cell(root))))
check("another method is still unstarted", broken.result(:sample).status == :unstarted)
check("running it again throws again", throws(() -> run_method!(broken, :compile)))
check("a new process does not know the failure",
      started(nothing).result(:compile).status == :unstarted)
clear_method!(broken, :compile)
check("is unstarted once cleared", broken.result(:compile).status == :unstarted)
check("its cell no longer says FAIL",
      !occursin("FAIL", string(broken.result(:compile).status_cell(root))))

println("\nA failed reparam run:")
before = string(broken.reparam.section(root))
check("offers to run it first", occursin("Run", before) && !occursin("FAIL", before))
check("the run throws", throws(() -> run_method!(broken, :reparam)))
# Reading the failed value would run it again, and throw.
after = try string(broken.reparam.section(root)) catch err; sprint(showerror, err) end
check("its section says FAIL and offers another run",
      occursin("FAIL", after) && occursin("Run again", after))

println("\nA cleared result:")
working = started(EightSchools())
run_method!(working, :compile)
check("is ready after its run", working.result(:compile).status == :ready)
clear_method!(working, :compile)
check("is unstarted once cleared", working.result(:compile).status == :unstarted)

println("\nThe routes that clear:")
clearing(path) = dispatch(:DELETE, path; operation_policy=:blocking)
cleared = clearing("/posteriors/$NAME/result/compile/caches")
check("one method's result", cleared.status == 200 &&
      occursin("Cleared compile cache for $NAME", String(cleared.body)))
check("everything in memory", clearing("/caches").status == 200)

println("\nFailed runs and retries, as the page asks for them:")
# A POST without the page's swap header blocks in dispatch, dropping what
# the row sent ahead. Give even a cold run time to fail before the first poll.
request_run(method) = withenv("MAKE" => "/bin/false") do
    swap = method == :reparam ? "outerHTML" : "innerHTML"
    answer = dispatch(:POST, "/posteriors/$NAME/result/$method/run";
                      headers=["HX-Request" => "true", "HTMXO-Swap" => swap],
                      operation_policy=OperationPolicy(:auto; grace_period=60))
    # The error carries the row's HTML in an attribute.
    HTMX.unescape(String(answer.body)), get(Dict(answer.headers), "X-HTMXO-Error-Id", nothing)
end
row_id = "id=\"row-$NAME\""
for method in (:compile, :reparam)
    previous = nothing
    for attempt in ("run", "retry")
        body, uid = request_run(method)
        check("$method $attempt shows its own error once",
              !isnothing(uid) && count(uid, body) == 1 &&
              (isnothing(previous) || !occursin(previous, body)))
        if method == :compile
            check("$attempt returns one failed row with a retry link",
                  count(row_id, body) == 1 && occursin("FAIL", body) &&
                  occursin("/result/compile/run", body))
        else
            check("$attempt returns the failed section and its retry link",
                  !occursin(row_id, body) && occursin("FAIL", body) &&
                  occursin("Run again", body) && occursin("/result/reparam/run", body) &&
                  count("<section", body) == 1 && occursin("closest section", body))
        end
        previous = uid
    end
end

println("\nThe detail of a posterior whose compile fails:")
opened(path) = withenv("MAKE" => "/bin/false") do
    answer = dispatch(:GET, path; operation_policy=:blocking)
    answer.status, String(answer.body)
end
for path in ("/posteriors/$NAME/detail", "/posteriors/$NAME")
    clearing("/caches")
    status, body = opened(path)
    check("$path opens before any run", status == 200 && occursin("Reparam", body))
    request_run(:compile)
    status, body = opened(path)
    check("$path says FAIL and links to the row", status == 200 &&
          occursin("Compiles", body) && occursin("FAIL", body) && occursin("#$NAME\"", body))
end
clearing("/caches")

println("\nThe centering:")
centerings(spec) = [(idx, v.source.c) for (idx, v) in spec.pairs]
start = centerings(working.reparam.spec)
run_method!(working, :reparam)
adapted = working.reparam.centering
check("sampling moved it", adapted != start)
check("the line shows the adapted centering", adapted == centerings(working.reparam.spec))
restarted = started(EightSchools())
check("a restarted app reads the run from disk", value_status(restarted.reparam) == :ready)
check("it rebuilds the starting centering", centerings(restarted.reparam.spec) == start)
check("its line still shows the adapted one", restarted.reparam.centering == adapted)
check("its section renders it",
      occursin("Final centering", string(restarted.reparam.section(root))))
run_method!(working, :sample)
detail = try
    # No density and no dimension, as when the model does not build.
    string(remake(WhmcAppData().posterior(NAME); problem=nothing).detail_body(root))
catch err
    sprint(showerror, err)
end
check("stored runs show without the model",
      occursin("Final centering", detail) && occursin("WarmupHMC", detail) &&
      occursin("PASS", detail) && count("Dimension", detail) == 2)

println("\nSuccessful requests for the stored runs:")
body, uid = request_run(:sample)
check("the sampler returns its row without an error",
      isnothing(uid) && count(row_id, body) == 1 && !occursin("/result/sample/run", body))
body, uid = request_run(:reparam)
check("reparam returns its section without an error",
      isnothing(uid) && occursin("Final centering", body) && !occursin(row_id, body))

if !isempty(failures)
    println("\n$(length(failures)) FAILURE(S):")
    foreach(f -> println("  - $f"), failures)
    exit(1)
end
println("\nAll checks passed.")
