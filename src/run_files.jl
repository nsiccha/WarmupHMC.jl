# Files a sampler writes beside its checkpoints, shared by every sampler that
# writes them: the checkpoint schema version and the write-once JSON run records.

# Publish a complete file in one same-directory rename. `mv(...; force=true)`
# removes the destination first on Julia 1.10/1.11, leaving a gap in which a
# reader (or a process crash) loses the previous checkpoint. Use Julia's libuv
# rename primitive directly: older Base.Filesystem.rename also falls back to
# copying on failure, which cannot provide atomic publication. A failed rename
# must leave the destination intact and propagate its error instead.
function _atomic_write(write_contents, path)
    tmp, io = mktemp(dirname(path); cleanup=false)
    try
        write_contents(io)
        close(io)
        err = ccall(:jl_fs_rename, Int32, (Cstring, Cstring), tmp, path)
        Base.uv_error("rename($(repr(tmp)), $(repr(path)))", err)
    finally
        close(io)
        ispath(tmp) && rm(tmp; force=true)
    end
    nothing
end

_atomic_serialize(path, payload) = _atomic_write(path) do io
    serialize(io, payload)
end

# --- Run manifest / summary ----------------------------------------------------
#
# Write-once JSON at the checkpoint_dir root, never rewritten:
#
#   run_manifest.json  at run START    — run identity + the criteria in force
#   run_summary.json   at FINALIZE     — the terminal answer
#
# The list above is the count; it is not also stated as a number, because a
# number and a list that can disagree eventually do.
#
# EXISTENCE of run_summary.json IS the run-completed signal: a consumer polling
# for "is this run done?" needs no parsing and no field. An earlier draft had a
# single manifest rewritten at finalize; that reintroduces the cp_latest.jls
# torn-read hazard in the one file every consumer must read to identify a run,
# so it was rejected in review.
#
# JSON rather than .jls lets a web process read run identity without Julia.
# JSON.jl owns encoding; non-finite numbers keep the on-disk null convention.

# Atomic write, same reason as the checkpoints: a crash during a WRITE-ONCE file
# must not strand a half-written one that a consumer would read as authoritative.
# `pairs` is deliberately Pair{String,Any} at every call site: a literal array
# mixing an Int with an Inf promotes to Float64, which would silently render
# `schema_version` as `1.0` and break a consumer parsing it as an integer.
_write_json(path, pairs) = begin
    mkpath(dirname(path))
    _atomic_write(path) do io
        JSON.json(io, Dict(pairs); allownan=true, nan="null", inf="null", ninf="null")
    end
    nothing
end

# --- Run key -------------------------------------------------------------------
#
# A checkpoint holds neither the model nor the data, so a resume cannot see that they
# changed. `run_key` is the caller's name for both, saved with the run and compared
# before a resume reads anything else from it.

_validate_run_key(::Nothing) = nothing
_validate_run_key(key::AbstractString) = isempty(key) ?
    throw(ArgumentError("`run_key` must not be empty; omit it for a run without a key")) : String(key)
_validate_run_key(key) = throw(ArgumentError(
    "`run_key` must be a string that names the model and its data, such as a hash of both; got $(typeof(key))"))

# The key the run `saved` keeps when it resumes. One saved without a key gains none,
# because nothing says which model it belongs to.
function _check_run_key(saved, key, source)
    key = _validate_run_key(key)
    _refuse_other_run_key(saved, key, source)
    saved_key = get(saved, :run_key, nothing)
    isnothing(saved_key) && !isnothing(key) &&
        @warn "$(repr(source)) was saved without a `run_key`, so whether it belongs to this " *
            "model and data ($(repr(key))) cannot be checked. Resuming it anyway."
    saved_key
end

function _refuse_other_run_key(saved, key, source)
    saved_key = get(saved, :run_key, nothing)
    isnothing(saved_key) || saved_key == key || throw(ArgumentError(
        "$(repr(source)) belongs to run_key=$(repr(saved_key)), but this call " *
        (isnothing(key) ? "passes no `run_key`" : "has run_key=$(repr(key))") *
        ". Resume it with the model and data it was started with, or use another directory " *
        "(or `overwrite=true`) for the new ones."))
end

# Every chain's key, before any chain writes. The chains of one directory can belong to
# different runs: `overwrite=true` with fewer chains leaves the other chains' files.
function _refuse_other_run_keys(files, key)
    key = _validate_run_key(key)
    for file in files
        isfile(file) && _refuse_other_run_key(deserialize(file), key, file)
    end
end

# --- Numbered window checkpoints -------------------------------------------------

# A completion resume reads the last two windows (`_warming_stepsizes`).
_validate_keep_windows(::Nothing) = nothing
_validate_keep_windows(n) = n isa Integer && !(n isa Bool) && n >= 2 ? Int(n) : throw(ArgumentError(
    "`keep_windows` must be `nothing`, which keeps every window checkpoint, or an integer of at least 2; got $(repr(n))"))

# Delete the numbered checkpoints of `dir` older than the `keep` newest, `latest` included.
_prune_windows(dir, latest, ::Nothing) = nothing
function _prune_windows(dir, latest, keep)
    for file in readdir(dir)
        window = match(r"^cp_window_(\d+)\.jls$", file)
        isnothing(window) || parse(Int, window[1]) > latest - keep || rm(joinpath(dir, file))
    end
end

"""
    checkpoint_schema_version() -> Int

Version of the shared boundary-checkpoint/manifest contract. The internal
`checkpoint_schema_version(Val(sampler))` also reports a sampler's maximum
readable version. Adaptive v3 describes an unfinished window. Adaptive v4 resumes a tree-boundary
centering schedule and its frame-specific score history. Adaptive v5 stores continuous
centering parameters, information and diagonal metric moments. Adaptive v6
fixes the metric and coordinate controls while calibrating step size, including
on recovery: older readers must not resume it with adaptive geometry. Adaptive v7
marks a nonempty step-size history whose first update has weight one. Earlier
histories keep their old weights until the next reset. Cooperative v3
covers target families, structured metrics, pending or extended first-draw
checks, recovery, and shared streaming or historical-frame evidence. Cooperative v4 also records unfinished pilot comparisons and independent same-target probes.
Writers retain earlier versions at compatible boundaries.

Policy (the contract, not just the number):

* **Additive changes do NOT bump it.** New keys may appear at any time, so
  readers MUST ignore unknown keys.
* **Changing an existing key's meaning or type, or removing it, DOES bump it.**
  A bump means exactly "re-read the contract".
* Therefore a reader seeing a version NEWER than it knows should **fail loudly**:
  since additions never bump, a higher version can only mean existing semantics
  changed.
"""
checkpoint_schema_version() = 2

# Maximum readable version per sampler.
checkpoint_schema_version(::Val) = checkpoint_schema_version()
checkpoint_schema_version(::Val{:adaptive}) = _NEW_AVERAGE_SCHEMA
checkpoint_schema_version(::Val{:cooperative}) = 4
