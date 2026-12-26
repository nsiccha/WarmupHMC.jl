# ── Which of several Pathfinder paths starts the chain ──────────────────────
#
# Pathfinder scores a Gaussian fit by its evidence lower bound (ELBO): the mean
# log density of its draws plus its entropy. That is a lower bound on the log
# of the mass around the fit, and a good fit makes it tight. An L-BFGS fit that
# stopped after `maxiters` iterations is often far too narrow in many
# directions, and each of them costs entropy. On two pharmacokinetic posteriors
# with 312 and 320 coordinates (snag `random-start-the-6a20863f`), paths that had
# reached the region with the mass scored 100 to 300 nats of entropy below paths
# still on their way to it, more than their log density was higher. The best of
# four ELBOs was mostly a right start less often than a path taken at random, and
# some chains then stayed in the wrong region for about 15,000 gradients.
#
# The log density alone is no substitute: with errors in both variables it is
# unbounded where one error scale goes to 0, a spike without mass (snag
# `pathfinder-init-ccf42d2e`). So the score stays an ELBO, a lower bound on
# mass, and the fit is improved first until its bound says something. No draw
# is weighted by a density ratio.
#
# In the fit's own whitened coordinates, x = center + L (m + s ∘ z), a few
# damped rounds move the mean `m` along its gradient and set each width `s[i]` as
# WarmupHMC's metrics do, from the spread of the positions against the spread of
# the gradients. Both come from antithetic pairs ±z, whose half sum and half
# difference separate slope and curvature. The score is the best ELBO of any
# round, the first of which is the fit as Pathfinder left it. It costs 2 ×
# `pairs` × `rounds` gradients, and O(d k) work and O(d) memory per gradient
# beyond the target.
const _SCORE_ROUNDS = 20
const _SCORE_PAIRS = 4
# Weight of the newest round. The fit's own widths count for (1 - 0.2)^20 ≈ 1%
# after the last round.
const _SCORE_DAMPING = 0.2

function _refined_elbo(lpdf, start; rng, rounds=_SCORE_ROUNDS, pairs=_SCORE_PAIRS,
        damping=_SCORE_DAMPING)
    dimension = length(start.position)
    center = get(start, :center, start.position)
    scale = _initial_pathfinder_scale(start.squared_scale, dimension)
    adjoint_scale = scale'
    constant = first(logabsdet(start.squared_scale)) / 2 + dimension * log(2π) / 2
    # The refined fit: mean and precisions of the whitened coordinates.
    shift, Λ = zeros(dimension), ones(dimension)
    z, u, x = (zeros(dimension) for _ in 1:3)
    plus, minus, slope, spread = (zeros(dimension) for _ in 1:4)
    # Log density at `shift ± s ∘ z`, with the whitened gradient in `gradient`.
    # The product is taken at once: a target may reuse its gradient's memory.
    evaluate!(gradient, sign) = begin
        @. u = shift + sign * z / sqrt(Λ)
        mul!(x, scale, u)
        x .+= center
        point = _evaluate_or_nothing(lpdf, copy(x))
        isnothing(point) && return nothing
        mul!(gradient, adjoint_scale, point.∇ℓq)
        point.ℓq
    end
    best = -Inf
    for _ in 1:rounds
        elbo = constant - sum(log, Λ) / 2
        complete = 0
        slope .= 0
        spread .= 0
        for _ in 1:pairs
            Random.randn!(rng, z)
            a = evaluate!(plus, 1)
            b = isnothing(a) ? nothing : evaluate!(minus, -1)
            isnothing(b) && continue
            complete += 1
            # Minus the fit's own log density at the draws rather than plus its
            # entropy: the same mean, and no noise where the fit is good.
            elbo += (a + b + sum(abs2, z)) / (2 * pairs)
            @. slope += (plus + minus) / 2
            @. spread += abs2((plus - minus) / 2)
        end
        complete == pairs && (best = max(best, elbo))
        if complete > 0
            # sd(gradient) / sd(position), the precision a normal target would have
            @. Λ = _damped_precision(Λ, sqrt(spread / complete * Λ), damping)
            # At most one width a round, so a steep slope cannot throw the fit out.
            @. shift += clamp(damping * slope / complete / Λ, -1 / sqrt(Λ), 1 / sqrt(Λ))
        end
        # The fit reaches points without a finite density: halve its widths.
        complete == pairs || (Λ .*= 4)
        all(isfinite, shift) && all(l -> isfinite(l) && l > 0, Λ) || break
    end
    best
end

# A weighted mean of the old and the measured precision. Where a width must shrink,
# the mean of the precisions gets there in a few rounds however wide the fit was.
# Where it must grow, that mean falls by no more than `1 - damping` a round, which is
# too slow for a fit 100 times too narrow; the mean of the logarithms is not. For
# small changes both are the same.
_damped_precision(old, measured, damping) = measured > old ?
    (1 - damping) * old + damping * measured : old^(1 - damping) * measured^damping

"The target's value and gradient at `x`, or `nothing` where it is not finite or throws."
_evaluate_or_nothing(lpdf, x) = try
    point = _evaluate_if_finite(lpdf, x)
    isnothing(point) || !all(isfinite, point.∇ℓq) ? nothing : point
catch err
    err isa Union{InterruptException,OutOfMemoryError,StackOverflowError} && rethrow()
    nothing
end

"""
    _pathfinder_score(lpdf, candidate; rng)

What random starts are compared by: the ELBO of the candidate's fit after
`_refined_elbo` improved it, then Pathfinder's own ELBO, which decides
where no refined ELBO is finite. The generator of its draws is seeded from a copy of `rng`,
so the paths and the chain's later draws do not depend on the scoring.
"""
_pathfinder_score(lpdf, candidate; rng) = (
    _pathfinder_rank(_refined_elbo(lpdf, candidate.start; rng=Random.Xoshiro(rand(copy(rng), UInt64)))),
    _pathfinder_rank(candidate.elbo))
