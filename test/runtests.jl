using TestItemRunner

# `Enzyme` is NOT an idle import in the test items. `AutoEnzyme()` is a BACKEND
# HANDLE, not a backend: DifferentiationInterface can only differentiate through
# it when Enzyme itself is loaded in the session. `invariant_scoring.jl` and
# `wrapped_logdensity.jl` construct one directly. Remove it and those items do
# not go quiet — they error.
#
# Enzyme is the only backend this suite exercises, deliberately. The initializer
# does not need one: `mypathfinder` pins `adtype = NoAD()` precisely so
# Optimization never synthesizes a gradient of its own, so no second AD package
# is reachable from the tested paths.

# TestRoutes sends one exact key per selected item. Keep ordinary Pkg.test()
# unchanged, while ensuring a web selection cannot silently run the full suite.
const TEST_ROOT = dirname(@__DIR__)
const TEST_PREFIX = "--htmxo-test="
const REQUESTED_TESTS = Set(arg[length(TEST_PREFIX)+1:end]
    for arg in ARGS if startswith(arg, TEST_PREFIX))
const AVAILABLE_TESTS = Set{String}()

function selected(item)
    path = replace(relpath(item.filename, TEST_ROOT), '\\' => '/')
    key = path * "::" * item.name
    push!(AVAILABLE_TESTS, key)
    isempty(REQUESTED_TESTS) || key in REQUESTED_TESTS
end

@run_package_tests filter=selected

unknown = setdiff(REQUESTED_TESTS, AVAILABLE_TESTS)
isempty(unknown) || error("Unknown test selection: " * join(sort!(collect(unknown)), ", "))
