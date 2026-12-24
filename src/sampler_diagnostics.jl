"""
    WarmupHMC.sampler_diagnostics(chains; n_divergent, details=false)

Summarize the convergence of a fit: maximum R-hat, minimum bulk and tail ESS,
and the divergence count and percentage. `chains` holds one parameters × draws
matrix per chain, as `posterior_position` does, and `n_divergent` counts the
divergences over all retained draws of these chains:

```julia
results = out.results  # of completion_warmup_mcmc or cooperative_warmup_mcmc
d = WarmupHMC.sampler_diagnostics([r.posterior_position for r in results];
    n_divergent=sum(r -> r.n_divergent_samples, results))
converged = isempty(WarmupHMC.failed_criteria(d))
```

Returns `(; rhat_max, bulk_ess_min, tail_ess_min, n_divergent,
divergent_percent, n_chains, n_draws)`. R-hat and ESS use the last `n_draws`
draws of every chain, the length of the shortest one. The percentage uses all
retained draws.

A diagnostic that cannot be computed is not left out of the maximum or minimum:

- An infinite R-hat stays `Inf`. An undefined diagnostic makes its aggregate
  `NaN`, for example when each chain is stuck at its own value.
- A `NaN` or infinite draw in any chain makes all three aggregates `NaN`, even
  outside the last common draws. So do fewer than four common draws.
- The one exception is a coordinate with the same value in every draw of every
  chain, such as a fixed entry of a correlation factor. It is left out, and if
  no other coordinate remains the aggregates are `NaN`.

[`failed_criteria`](@ref) compares the result with limits. Write a check of your own
as `rhat_max <= 1.01`, which fails for `NaN`. `rhat_max > 1.01` is also `false` for
`NaN` and would miss the problem.

`details=true` adds the per-coordinate vectors `rhat`, `bulk_ess` and
`tail_ess`, and the indices `constant_coordinates` and `nonfinite_coordinates`.
"""
function sampler_diagnostics(chains::AbstractVector{<:AbstractMatrix}; n_divergent::Integer,
                             details::Bool=false)
    isempty(chains) && throw(ArgumentError("sampler_diagnostics: no chains"))
    dim = size(first(chains), 1)
    for (c, p) in enumerate(chains)
        size(p, 1) == dim || throw(DimensionMismatch("chain $c has $(size(p, 1)) coordinates, not $dim"))
    end
    n_draws = minimum(p -> size(p, 2), chains)
    total = sum(p -> size(p, 2), chains)
    0 <= n_divergent <= total || throw(ArgumentError("n_divergent must be in 0:$total"))
    # Both read every retained draw, the ones before the common tail included.
    nonfinite_coordinates = [j for j in 1:dim if any(p -> any(!isfinite, view(p, j, :)), chains)]
    finite = setdiff(1:dim, nonfinite_coordinates)
    constant_coordinates = n_draws == 0 ? Int[] :
        [j for j in finite if all(p -> all(==(first(chains)[j, end]), view(p, j, :)), chains)]
    rhat, bulk_ess, tail_ess = (fill(NaN, dim) for _ in 1:3)
    # No minimum length: a short chain shortens the tail, it is not left out.
    stacked = _stack_chain_tails(chains; min_chain_draws=0)
    if !isnothing(stacked) && !isempty(finite)
        values = stacked[:, :, finite]
        rhat[finite] = vec(MCMCDiagnosticTools.rhat(values))
        bulk_ess[finite] = vec(MCMCDiagnosticTools.ess(values; kind=:bulk))
        tail_ess[finite] = vec(MCMCDiagnosticTools.ess(values; kind=:tail))
    end
    aggregate(f, x) = isempty(nonfinite_coordinates) ? _diagnostic_extreme(f, x, constant_coordinates) : NaN
    summary = (;
        rhat_max=aggregate(maximum, rhat),
        bulk_ess_min=aggregate(minimum, bulk_ess),
        tail_ess_min=aggregate(minimum, tail_ess),
        n_divergent=Int(n_divergent),
        divergent_percent=total == 0 ? NaN : 100 * n_divergent / total,
        n_chains=length(chains), n_draws,
    )
    details || return summary
    merge(summary, (; rhat, bulk_ess, tail_ess, constant_coordinates, nonfinite_coordinates))
end

# `maximum` and `minimum` keep `Inf` and propagate `NaN`; do not filter first.
function _diagnostic_extreme(f, values, constant_coordinates)
    kept = values[setdiff(eachindex(values), constant_coordinates)]
    isempty(kept) ? NaN : f(kept)
end

"""
    WarmupHMC.failed_criteria(diagnostics; min_chains=2, rhat_max=1.01, bulk_ess_min=400,
                              tail_ess_min=400, divergences_max=nothing)

The criteria that a fit fails, one sentence each; empty when it passes.
`diagnostics` is the result of [`sampler_diagnostics`](@ref), a dictionary with the
same keys, for example one read back from JSON, or `nothing` for a fit without any.

```julia
failed = WarmupHMC.failed_criteria(d; rhat_max=1.05, bulk_ess_min=100, tail_ess_min=100)
isempty(failed) || @warn "The fit is not usable: \$(join(failed, "; "))"
```

An undefined diagnostic fails its criterion: a `NaN`, `Inf` or missing R-hat is
never read as converged. A limit itself still passes. State the limits of a study
instead of relying on the defaults.

Divergent transitions fail a fit only when `divergences_max` is given. Report their
number in any case; it is `diagnostics.n_divergent`.
"""
function failed_criteria(diagnostics; min_chains::Integer=2, rhat_max::Real=1.01,
        bulk_ess_min::Real=400, tail_ess_min::Real=400,
        divergences_max::Union{Nothing,Integer}=nothing)
    min_chains >= 1 || throw(ArgumentError("min_chains must be at least 1, got $min_chains"))
    isfinite(rhat_max) && rhat_max >= 1 ||
        throw(ArgumentError("rhat_max must be finite and at least 1, got $rhat_max"))
    all(x -> isfinite(x) && x >= 0, (bulk_ess_min, tail_ess_min)) ||
        throw(ArgumentError("bulk_ess_min and tail_ess_min must be finite and not negative"))
    isnothing(divergences_max) || divergences_max >= 0 ||
        throw(ArgumentError("divergences_max must not be negative, got $divergences_max"))
    failed = String[]
    n_chains = _diagnostic(diagnostics, :n_chains)
    _is_defined(n_chains) && n_chains >= min_chains || push!(failed, "fewer than $min_chains chains")
    for (key, name, passes, limit) in (
            (:rhat_max, "R-hat", <=(rhat_max), "above $(_limit_text(rhat_max))"),
            (:bulk_ess_min, "bulk ESS", >=(bulk_ess_min), "below $(_limit_text(bulk_ess_min))"),
            (:tail_ess_min, "tail ESS", >=(tail_ess_min), "below $(_limit_text(tail_ess_min))"))
        value = _diagnostic(diagnostics, key)
        if !_is_defined(value)
            push!(failed, "$name missing or not finite")
        elseif !passes(value)
            push!(failed, "$name $limit")
        end
    end
    isnothing(divergences_max) && return failed
    n_divergent = _diagnostic(diagnostics, :n_divergent)
    if !_is_defined(n_divergent)
        push!(failed, "divergence count missing")
    elseif n_divergent > divergences_max
        push!(failed, divergences_max == 0 ? "divergent transitions" :
                      "more than $divergences_max divergent transitions")
    end
    failed
end

_diagnostic(::Nothing, key) = nothing
_diagnostic(d::NamedTuple, key) = get(d, key, nothing)
_diagnostic(d::AbstractDict, key) = get(() -> get(d, String(key), nothing), d, key)
_is_defined(x) = x isa Real && !(x isa Bool) && isfinite(x)
# `400`, also for a limit that was stored as `400.0`.
_limit_text(x) = isinteger(x) ? string(Integer(x)) : string(x)
