#!/usr/bin/env bash
# WarmupHMC dashboard (WarmupHMCWeb, web/) gordito one-off service launcher: runs
# the app in the foreground on loopback, on the port the KB declares (8090, the
# app's port; a first argument overrides it for a test start on a scratch port).
# The KB starts it as a one-off service (`POST /remote_service_start`, Restart,
# Switch to latest; skill expose-publicly §2b-0) and serves it at /p/WarmupHMC/.
# It runs under non-interactive sshd, so PATH is set here, not inherited from an
# agent shell.
#
# The dashboard is served from gordito, not the desktop (user pick on decision
# 0qmidbw): its reparametrized sampling takes Enzyme gradients from the dogfood
# line (`WarmupHMCWeb.reparam_backend`), whose pinned commit declares a native
# libEnzyme build. The KB's pinned start loads that build, and such builds live
# on gordito, never on the desktop.
#
# web/app/main.jl (the desktop entry point) binds 0.0.0.0; this launcher calls
# the serve function itself so the service listens on loopback only. No Revise:
# a deployed app loads landed code in a fresh process, and --startup-file=no
# keeps a host startup.jl from loading it.
set -euo pipefail
export PATH="$HOME/.local/bin:$HOME/.julia/juliaup/bin:/usr/local/bin:/usr/bin:/bin"
# The results the dashboard computes go to a folder outside the checkout: the
# KB restarts and switches the service only from a clean checkout, and
# recreates a lost one.
export WHMC_CACHE_DIR="${WHMC_CACHE_DIR:-$HOME/.local/share/warmuphmc/cache}"
mkdir -p "$WHMC_CACHE_DIR"
port="${1:-${KB_SERVICE_PORT:-8090}}"
[[ "$port" =~ ^[0-9]+$ ]] || { echo "Error: port must be a number, got '$port'." >&2; exit 64; }
cd "$(dirname "$0")/../.."
# The KB instantiates this committed, pinned environment on every start,
# restart and switch, including the dogfood libEnzyme preferences for this host.
# Refresh its pins with pin-deps.sh --app WarmupHMC web web/app.
# kb-resolve: web/app
exec julia -t 4,1 --startup-file=no --project=web/app -e '
    using WarmupHMCWeb
    WarmupHMCWeb.serve(; host="127.0.0.1", port=parse(Int, ARGS[1]), revise=nothing, async=true)
    wait()
' "$port"
