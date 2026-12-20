# Effective sample sizes for the two sampling benchmarks. Each runner decides
# independently which failures to report and which should exclude a row.
record_helper(@__FILE__)

function ess_vec(draws::AbstractMatrix)
    d, n = size(draws)
    (n < 10 || !all(isfinite, draws)) && return Float64[]
    collect(MCMCDiagnosticTools.ess(reshape(permutedims(draws), (n, 1, d))))
end

"""Minimum over the finite entries, plus how many were not finite."""
function finite_min(v)
    w = filter(isfinite, v)
    (isempty(w) ? NaN : minimum(w), length(v) - length(w))
end

"""
Constrain `draws` through BridgeStan and reduce min-ESS over `shared` names only.
Returns `(min_ess, n_draws_constrained, n_constant)`.
"""
function shared_constrained_ess(model, names, shared, draws)
    keep = [i for (i, nm) in enumerate(names) if nm in shared]
    out = Matrix{Float64}(undef, length(keep), size(draws, 2))
    ok = falses(size(draws, 2))
    for j in axes(draws, 2)
        try
            v = BS.param_constrain(model, Vector{Float64}(draws[:, j]); include_tp = true)
            out[:, j] = v[keep]
            ok[j] = all(isfinite, @view out[:, j])
        catch
            ok[j] = false
        end
    end
    m, ndrop = finite_min(ess_vec(out[:, ok]))
    (m, count(ok), ndrop)
end
