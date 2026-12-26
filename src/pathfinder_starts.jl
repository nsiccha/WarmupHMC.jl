"""
    WarmupHMC.pathfinder_starts(rngs, lpdf_or_lpdfs; init=missing, n_draws=1, maxiters=100,
                                parallel=true, progress=nothing, kwargs...)

The Pathfinder start that [`adaptive_warmup_mcmc`](@ref) gives each chain, without
sampling: one `NamedTuple` per entry of `rngs`, with

* `position`: a point at which the target is finite, a draw from the fit unless
  every draw tried was unusable;
* `squared_scale`: the covariance of the normal distribution Pathfinder fitted, and
  `scale`, a factor `L` of it with `L * L' == squared_scale`;
* `center`: the mean of that distribution;
* `draws`: `n_draws` columns. For `n_draws=1` it is `position`; otherwise they are
  new draws from the fitted distribution, at which the target is not evaluated.

Each entry can be passed as a chain's `init`, and the whole result as the `init` of
several chains:

```julia
starts = WarmupHMC.pathfinder_starts([Xoshiro(i) for i in 1:4], lpdf; n_draws=100)
adaptive_warmup_mcmc(rngs, lpdf; init=starts)
```

`init` has the meaning it has for the samplers: `missing`, a number, a distribution,
one position for all chains, or a vector with one `init` per chain. Where Pathfinder
gives no usable fit, the samplers' fallback is returned, with a warning. It has a
position and a diagonal covariance, and `center` is the position. An `init` that gives a
start itself keeps what it gives: `center` is its position unless it names one, a
`squared_scale` determines `scale`, and one with a `scale` only gets no `squared_scale`.

`maxiters`, `pathfinder_paths`, `ntries` and the other initializer keywords mean what
they mean for the samplers. Give further Pathfinder options as `pathfinder_kw`. With
one `lpdf`, every chain works on its own copy. The positions are in the coordinates of
`lpdf`, which for a [`ReparametrizedProblem`](@ref) are those of its current
reparametrization.

Draws are in the order `position`, then `draws`, on each chain's own generator, so
`n_draws` does not change `position`.

Each entry is the best of its `pathfinder_paths` paths, chosen as for a chain. To
compare paths yourself, for example for a quick approximation without sampling, pass
one generator per path and `pathfinder_paths=1`, which returns every path:

```julia
paths = WarmupHMC.pathfinder_starts([Xoshiro(i) for i in 1:8], lpdf;
    pathfinder_paths=1, n_draws=100, maxiters=1000)
```
"""
pathfinder_starts(rngs::AbstractVector, lpdf; kwargs...) =
    pathfinder_starts(rngs, map(_ -> deepcopy(lpdf), rngs); kwargs...)
function pathfinder_starts(rngs::AbstractVector, lpdfs::AbstractVector; init=missing,
        n_draws::Integer=1, maxiters::Integer=100, parallel::Bool=true, progress=nothing,
        description="Pathfinder", pathfinder_kw=(;), blas_threads=_DEFAULT_BLAS_THREADS, kwargs...)
    _check_kwargs(:pathfinder_starts, kwargs)
    n = length(rngs)
    length(lpdfs) == n || throw(DimensionMismatch("got $(length(lpdfs)) densities for $n generators"))
    n_draws >= 1 || throw(ArgumentError("n_draws must be at least 1, got $n_draws"))
    inits = ensurevector(init, n)
    _refuse_unsafe_concurrent_gradients(:pathfinder_starts, lpdfs,
        parallel ? _concurrent_chains(n, n) : 1)
    _with_blas_threads(blas_threads) do
        with_progress(progress, n; description) do progress
            _map_chains(n, parallel, progress) do i
                with_progress(progress; description="$description.$i") do node
                    start = initialize_mcmc(lpdfs[i], inits[i]; rng=rngs[i], progress=node, maxiters,
                        kwargs..., pathfinder_kw...)
                    _start_with_draws(rngs[i], start, n_draws)
                end
            end
        end
    end
end

function _start_with_draws(rng, start, n_draws)
    position = collect(Float64, start.position)
    d = length(position)
    # The covariance decides where a start has both, as in the samplers.
    scale = haskey(start, :squared_scale) ? _initial_pathfinder_scale(start.squared_scale, d) : start.scale
    center = get(start, :center, position)
    draws = n_draws == 1 ? reshape(copy(position), d, 1) :
        center .+ scale * randn(rng, d, n_draws)
    merge(start, (; position, scale, center, draws))
end
