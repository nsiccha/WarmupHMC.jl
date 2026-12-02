#!/usr/bin/env bash
# Instantiate the reviewed, portable documentation environment.
set -euo pipefail
test -f docs/Manifest.toml
julia --project=docs -e 'using Pkg; Pkg.instantiate(); Pkg.dependencies()'
(
    cd docs
    julia --project=. -e 'using DocumenterVitepress; run(`$(DocumenterVitepress.npm_cmd()) install --engine-strict --strict-peer-deps`)'
)
