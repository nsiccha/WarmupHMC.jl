# Dual averaging of log step size (Hoffman and Gelman, 2014, Algorithm 6).
# Source: ReactiveKernelMethods.jl/src/dual_averaging.jl
# Last body-change release: provisional (unassigned)
# Requires: Julia Base 1.10 or later
# Body SHA-256: cdb455b03852d4fbaf2bb20927f9d8621fe77b03cfdbba9f78db85988417046c

# The caller checks the positive step size, acceptance in [0, 1] and the
# settings. Use the same floating-point type for the step, acceptance,
# target, gamma and kappa. The count m and the offset t0 are integers.

"""
    dual_averaging_restart(step_size)

Start a fresh history at `step_size`. The record holds the log anchor
`mu` for ten times that step, the number of completed updates `m`, the
smoothed acceptance error `hbar`, the next log step `log_step` and the
weighted average `log_step_bar`. A restart has zero updates. The average
has no observations yet, so keep the actual step until the first update.
"""
dual_averaging_restart(step_size) =
    (; mu = log(oftype(step_size, 10)) + log(step_size), m = 0, hbar = zero(step_size),
       log_step = log(step_size), log_step_bar = zero(step_size))

"""
    dual_averaging_update(state, acceptance_rate, target, gamma, t0, kappa)

Update towards `target` and average the proposed log step, as in Hoffman
and Gelman (2014, Algorithm 6). Update `m` gives the new proposal weight
`m^(-kappa)`. The first update has weight one. Take the next transition
with `exp(state.log_step)` from the returned record. Typical settings
are `gamma = 0.05`, `t0 = 10` and `kappa = 0.75`.
"""
function dual_averaging_update(state, acceptance_rate, target, gamma, t0, kappa)
    m = state.m + 1
    hbar = state.hbar + (target - acceptance_rate - state.hbar) / (m + t0)
    log_step = state.mu - sqrt(oftype(hbar, m)) / gamma * hbar
    log_step_bar = state.log_step_bar + oftype(hbar, m)^(-kappa) * (log_step - state.log_step_bar)
    (; mu = state.mu, m = m, hbar = hbar, log_step = log_step, log_step_bar = log_step_bar)
end

"""
    dual_averaging_update_used(state, acceptance_rate, target, gamma, t0, kappa)

Average the log step used by the transition, as in BlackJAX, then
propose the next step. The first update puts weight one on the log
step from the restart.
"""
function dual_averaging_update_used(state, acceptance_rate, target, gamma, t0, kappa)
    m = state.m + 1
    t = oftype(state.hbar, m)
    hbar = state.hbar + (target - acceptance_rate - state.hbar) / (t + t0)
    log_step_bar = state.log_step_bar + t^(-kappa) * (state.log_step - state.log_step_bar)
    log_step = state.mu - sqrt(t) / gamma * hbar
    (; mu = state.mu, m = m, hbar = hbar, log_step = log_step, log_step_bar = log_step_bar)
end

"""
    dual_averaging_averaged_step_size(state, actual_step)

Return the step size to keep when adaptation ends. Before any update,
return `actual_step` exactly. It can include a halving and avoids a
round trip through the logarithm. After an update the average applies.
"""
dual_averaging_averaged_step_size(state, actual_step) =
    state.m == 0 ? actual_step : exp(state.log_step_bar)
