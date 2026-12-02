#!/usr/bin/env bash
# Use the same WarmupHMC source closure as package and research CI.
set -euo pipefail
julia --project=docs .github/scripts/instantiate.jl
