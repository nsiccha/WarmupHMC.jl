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
converged = d.rhat_max <= 1.01 && d.bulk_ess_min >= 400 && d.tail_ess_min >= 400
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

Write a check as `rhat_max <= 1.01`, which fails for `NaN`. `rhat_max > 1.01`
is also `false` for `NaN` and would miss the problem.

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
