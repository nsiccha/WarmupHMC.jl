# Run it against the test environment beside this file:
#
#     julia --project=web/src/test -e 'include("web/src/test/runtests.jl")'
#
# Selectors go after a `--` (`SelectiveTests.run_test_items` documents them):
#
#     -- --list                       # print the item keys, run nothing
#     -- --skip-tag=enzyme            # everything except the Enzyme items
#     -- --tag=reparametrization      # several tags: an item needs all of them
#     -- --name=halo                  # part of the name, in any case
#     -- --file=golden_awm            # part of the path beside this file
#     -- --htmxo-test='golden_awm.jl::the golden adaptive_warmup_mcmc harness'
#
# An unknown selector or value, or a selection without items, is an error before
# any item runs.

using SelectiveTests
using LinearAlgebra: BLAS

# Reproducibility: the adaptive transformation update runs multithreaded BLAS,
# whose reduction order is not deterministic run-to-run. Every byte-identity
# comparison in this suite is verified under this pin.
#
# It is ALSO in the `Determinism` snippet in `setup.jl`, and that is not
# redundant: an item run on its own — from the VS Code test explorer, or via
# `--htmxo-test=` — never executes this file, so an item that needs the pin must
# carry it itself. This line covers the whole-suite run.
BLAS.set_num_threads(1)

# The suite is this directory, not `web/src/`, which `@run_package_tests` would
# scan from here.
run_test_items(; root=@__DIR__, item_flag="--htmxo-test", tags=all, verbose=true,
    matches=(text, part) -> occursin(lowercase(part), lowercase(text)))
