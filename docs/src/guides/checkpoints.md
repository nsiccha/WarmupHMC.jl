# Checkpoints

Save an adaptive run and continue it with a reconstructed target while preserving
the retained draws and learned sampler state.

## Continuation

Pass `checkpoint_dir` to save the run. On a later call, use the same directory
and `resume=true`, supply the same target and configuration, and increase
`n_draws` to extend the retained sample. The restored RNG state drives the
continuation; a new RNG argument does not reseed an existing checkpoint.

This program uses the `Gaussian` target from [Start](../index.md). Sampling runs
outside the docs build; the displayed program and result share a checked receipt.

```@eval
using WarmupHMC
include(joinpath(pkgdir(WarmupHMC), "docs/cache.jl"))
ManualCache.program("checkpoint")
```

```@example checkpoints
using WarmupHMC
include(joinpath(pkgdir(WarmupHMC), "docs/cache.jl")) # hide
c = ManualCache.load_summary()["checkpoint"] # hide
(; before=c["before"], after=c["after"], prefix_preserved=c["prefix_preserved"]) # hide
```

`prefix_preserved` compares the continued result's leading columns with the
original result. The temporary directory is removed after this demonstration;
use a persistent directory for a real run.

## Compatibility

Checkpoints do not serialize the target's model definition or data. Reconstruct
the same target before restoring. A dimension check cannot detect changed data
or a changed likelihood, so name both with `run_key` (0.3.58), a string such as a
hash of the model source and the data. With the SHA standard library that is
`run_key=bytes2hex(sha256(model_source * repr(data)))`, passed beside
`checkpoint_dir` in the first call and in every resume.

All three samplers save the key with the run. If the run has a saved key,
`resume=true` rejects a missing or different key, even when
`completion_warmup_mcmc` would only return a finished run. Choose a key that
stays the same across Julia sessions. The `hash` of a type or function can change.

If the run was saved without a key, check the model and data yourself.
Omitting `run_key` on resume gives no warning about the missing key. If you
supply a key, WarmupHMC warns that it has no saved key to compare it with.
Either way, the run resumes and stays unkeyed.

Resume, back-transformation and re-scoring check the saved coordinate layout
before applying controls. An empty pair vector still describes a frame.
Match the pair order, chain states, ordered stages and any fixed map.
Starting with 0.3.41, indexed chains record their ordered state indices.
For older checkpoints the reader checks the available information, including
chain lengths, references and offsets. Verify any unrecorded indices and
all accessor functions yourself.

The schema and sampler kind must be compatible. Reconstruct a custom scoring or
selection plan when the original run used one; adding or removing a plan on
restore is rejected. Omit `recording_target` to inherit the saved recorder
capacity. Supplying a different capacity is rejected.

`adaptation` is also saved. Omit it on resume to inherit `:all` or `:stepsize`;
an explicit different mode is rejected before new checkpoint or attempt writes.
With `:stepsize`, the saved factor and nonlinear controls stay fixed even if a
health gate restarts calibration. Older checkpoints without this field mean
`:all`. Fixed-policy adaptive checkpoints require at least schema 6.
Completion stores the policy in its run manifest (including for
slots with no checkpoint yet) and its terminal outcome; both unfinished and
finished resumes enforce it. Fixed-policy completion manifests and terminal
outcomes use schema 3.

### Step-size history

Starting in 0.3.65, adaptive warm-up gives the first proposed log step weight
one. With the same seed, the next transition and subsequent draws may differ
across releases. For exact replay, use the same release, environment, model
and settings as the original run.

The default `stepsize_adaptation_limit=50` allows 49 updates before the
step freezes. A limit of 2 freezes the first proposal, which can be too
large for the model. Limits of 0 and 1 skip updates.

An older checkpoint with step-size updates keeps the original weights when
you resume it. Pausing, saving again or continuing into another window
preserves that history. Restarting adaptation or installing a new online
centering starts a fresh average. Continuous changes of coordinates retain
the history. With no updates, the sampler keeps the actual step, including
any halving.

After the first update with the new weights, adaptive checkpoints use
**schema 7**. Even a frozen average needs the marker because the resume call
supplies the tuning limit. Older readers reject those files and ask you to
upgrade. Empty histories and averages still using the old weights retain
the earlier schema for their schedule and window phase.

Use `resume_warmup_mcmc` when a specific checkpoint path is already available.
The primary entry point's `resume=true` form is useful when the caller manages a
checkpoint directory. Consult the [sampling reference](../reference/sampling.md)
for the path layouts and options inherited from the saved state.

## Disk use

Every completed window leaves a numbered `cp_window_<k>.jls` file, and each holds
the full sampler state at that point, its retained draws included. `keep_windows=n`
(0.3.58, at least 2) deletes all but the `n` newest of each chain. The files from which
a run resumes always stay: `cp_latest.jls` of each chain, and `run_latest.jls` of a
cooperative run. Leave it out, as by default, to be able to look at every window later.

## Reading draws from a checkpoint

A payload stores positions in the sampler's coordinates.
`WarmupHMC.back_transform(payload, lpdf, positions)` maps them to model
coordinates with the reparametrization controls saved in the payload. Build
`lpdf` as it was built for the run. `posterior_position` holds the draws the run
still keeps and is empty after a restart. `dropped_posterior_position` holds the
draws the most recent restart discarded.

A restart discards its draws before it refits the centering. The discarded draws
belong to the controls saved as `dropped_reparam_sources`, and `reparam_sources`
holds the controls installed afterwards. `back_transform` applies the first to
positions that are columns of `dropped_posterior_position` and the second to
every other position. It raises when one call mixes the two under different
controls. It also raises for the discarded draws of a payload from an earlier
version, which does not record their controls, unless that payload's current
point is still its last discarded draw.

## Re-scoring before continuation

Ordinary resume restores cached values and gradients. To check and refresh an
adaptive checkpoint on another CPU, call
`WarmupHMC.rescore_warmup_checkpoint(lpdf, payload; rtol=1e-10)` explicitly.
It returns an independent payload; serialize that payload to a new path and
pass the path to `resume_warmup_mcmc`. For a checkpoint nested inside another
sampler, replace the nested payload with the returned value through that
sampler's supported checkpoint interface.

Supply the same target, data and reparametrization structure. Saved controls
are restored on a private reparametrizer; the caller's controls are unchanged.
The operation refreshes the live and retained posterior log densities and
gradients, halo gradients, and occupied nonlinear leaf-sample gradients.
For continuous centering it also refreshes the gradient of every occupied
anchor, up to 16 initializer points and 16 trajectory points. Each column
costs one evaluation even when positions repeat. Unused slots are skipped.
The audit identifies these gradients as `continuous_anchor_gradient`. Every stored
value or component compared must satisfy
`abs(new - old) <= rtol * max(abs(old), 1)`, and all evaluated positions,
values and gradients must be finite. A finite nonnegative `rtol` is required;
zero requires numerical equality. Excessive drift reports the largest scaled
deviation and its field, column and coordinate. The input remains unchanged
on both success and failure.

Random streams, sampler counters, the current window, metric and step size
are preserved. Accumulated moments, dual averaging and candidate losses are
also preserved: the full history needed to rebuild them is no longer retained.
Dropped-epoch snapshots remain unchanged in their original coordinates, with
the controls recorded for them.
Consequently this provides tolerance-checked continuation, with no guarantee
of the same trajectory across CPUs. Passing these checks also cannot establish
that two arbitrary model definitions or datasets are identical.

The returned `rescored` audit records the policy, tolerance, number of target
evaluations, changed-component counts, maximum absolute and scaled deviations,
and the location of the largest scaled deviation. Later checkpoints preserve
the audit. Its evaluations are separate from sampler cost counters. Work is
one target evaluation per retained point, linear vector work in the stored
coordinates, and an independent copy of the payload.

## Interruption

`stop_requested` is a cheap predicate polled at safe points. With parallel
chains it may run concurrently, so any shared state it reads must be thread-safe.
`checkpoint_interval` requests periodic checkpoints within a window. Neither
option interrupts initialization, a transition, window finalization, or I/O;
an interval is not a bound on checkpoint age, and a deadline predicate is not a
hard process deadline. Work after the last completed save must be repeated after
a crash.

The `callback` option observes initialization and window boundaries. Treat its
state as read-only. It is not a substitute for the finer-grained stop predicate.

The [Gaussian calibration example](../examples/gaussian.md) carries the receipt
for this continuation and explains which diagnostics describe retained draws.
