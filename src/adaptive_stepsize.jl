# The shared source counts completed updates. Keep the concrete state and
# one-based counter used by callbacks and serialized adaptive checkpoints.
module _DualAveraging
include("texts/dual_averaging.jl")
end

_stepsize_record(a, legacy) = (;
    mu=a.μ, m=legacy ? a.m : a.m - 1, hbar=a.H̄, log_step=a.logϵ, log_step_bar=a.logϵ̄)

_stepsize_state(a, legacy) = DynamicHMC.DualAveragingState(
    a.mu, legacy ? a.m : a.m + 1, a.hbar, a.log_step, a.log_step_bar)

function _checked_stepsize(step)
    isfinite(step) && step > 0 || throw(ArgumentError("expected a finite positive step size, got $step"))
    step
end

_initial_stepsize_state(step) =
    _stepsize_state(_DualAveraging.dual_averaging_restart(_checked_stepsize(step)), false)

# A shifted counter cannot reconstruct an old running average. Pass its
# original index through unchanged until the next real restart.
function _adapt_stepsize(settings, a, acceptance, legacy)
    0 <= acceptance <= 1 || throw(ArgumentError("expected acceptance in [0, 1], got $acceptance"))
    next = _DualAveraging.dual_averaging_update(_stepsize_record(a, legacy),
        acceptance, settings.δ, settings.γ, settings.t₀, settings.κ)
    _stepsize_state(next, legacy)
end

_settled_stepsize(state) = _DualAveraging.dual_averaging_averaged_step_size(
    _stepsize_record(state.stepsize_state, state.legacy_stepsize), state.stepsize)

function _restart_stepsize!(state, step)
    state.stepsize_state = _initial_stepsize_state(step)
    state.stepsize = step
    state.legacy_stepsize = false
    state
end

# The resume call supplies the adaptation limit, so even a frozen average
# must retain its update convention. Empty histories can always start fresh.
const _NEW_AVERAGE_SCHEMA = 7
function _legacy_stepsize(p)
    a = p.stepsize_state
    _checked_stepsize(p.stepsize)
    a isa DynamicHMC.DualAveragingState && 1 <= a.m < typemax(Int) - DynamicHMC.DualAveraging().t₀ &&
        all(isfinite, (a.μ, a.H̄, a.logϵ, a.logϵ̄)) ||
        throw(ArgumentError("invalid dual averaging state in adaptive checkpoint"))
    a.m > 1 && get(p, :schema_version, 1) < _NEW_AVERAGE_SCHEMA
end
