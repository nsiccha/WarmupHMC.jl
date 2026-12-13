# Reparametrization

Specify a transformation from sampler coordinates to model coordinates, including
the direction and log-scale of a partial centering.

## Coordinate map

`Reparametrization(target, source, location, log_scale)` maps source coordinates
used by the sampler into target coordinates expected by the model.
`PartiallyCentered(1.0)` is centered; `PartiallyCentered(0.0)` is non-centered.
The location and log-scale can be constants or callables on the position
vector. Pass the logarithm of the scale, not the scale itself.

`IndexedReparametrization` attaches maps to coordinate indices.
`ReparametrizedProblem` combines that map with a LogDensityProblems target. The
target endpoint stays fixed; adaptation changes the source endpoint. Equal
endpoints give the identity initially, even if adaptation will later move them.

This example maps a non-centered sampler coordinate to a centered model coordinate:

```@example coordinates
using WarmupHMC
transform = Reparametrization(
    PartiallyCentered(1.0), PartiallyCentered(0.0), 0.0, log(2.0))
indexed = IndexedReparametrization([1 => transform])
(; target=transform.target.c, source=transform.source.c,
   location=transform.args[1], log_scale=transform.args[2])
```

`Reparametrization` applies `float` to real centering controls, preserving
existing floating-point types. Adaptation grids retain the source type,
allowing integer inputs to adapt. Standalone `PartiallyCentered(c)` still
stores `c` unchanged.

For a fixed model map after adaptive pairs or chains, use
[`ComposedReparametrization`](../reference/transformations.md#Fixed-model-maps);
for adaptive maps that read each other's coordinates,
[`OrderedReparametrization`](../reference/transformations.md#Ordered-adaptive-stages).

## Nested hierarchies

The pairs are applied in order. An accessor may read the coordinates no pair
transforms and the coordinates of earlier pairs, and it reads an earlier pair's
coordinate at its model value. So a level centred on another level lists its
pairs after its parent's, and its location is written in the model's own terms.
It must not read its own coordinate, a coordinate of its own run of shared
pairs (see [Shared locations](#Shared-locations)), or a later pair's.

Here a group effect `z_g` (coordinate 3) is centred on `mu` (coordinate 1) with
log-scale `log_tau_g` (coordinate 2), and a unit effect (coordinate 4) is
centred on its group's centred effect `mu + exp(log_tau_g) * z_g`, with a fixed
log-scale. Both are non-centred in the model. Re-centering the group effect
keeps the model point and leaves the unit's sampler coordinate where it is:

```@example nested
using WarmupHMC
struct Endpoint   # one accessor type for both levels
    kind::Symbol
end
(e::Endpoint)(x) = e.kind === :mu ? x[1] : e.kind === :log_tau ? x[2] :
                   e.kind === :group_effect ? x[1] + exp(x[2]) * x[3] : 0.0
nested(c_group, c_unit) = IndexedReparametrization([
    3 => Reparametrization(PartiallyCentered(0.0), PartiallyCentered(c_group),
        Endpoint(:mu), Endpoint(:log_tau)),
    4 => Reparametrization(PartiallyCentered(0.0), PartiallyCentered(c_unit),
        Endpoint(:group_effect), Endpoint(:fixed))])
before, after = nested(0.7, 0.4), nested(0.2, 0.4)
x = [0.3, -0.5, 1.1, 0.8]
_, model = before(x)
_, x_after = WarmupHMC._inverse_with_logabsdet_jacobian(after, model)
(; model_point_kept=last(after(x_after)) ≈ model, unit_unchanged=x_after[4] ≈ x[4],
   group_moved=x_after[3] - x[3])
```

Because each model coordinate depends on the sampler's through its own pair's
centering only, centering selection scores each pair's candidates exactly,
without assuming that the pairs which read it keep their meaning. An
`IndexedReparametrization` therefore needs no special treatment for nested
levels; a joint endpoint function for several levels splits them with the
`stage` of a `SharedAccessor`, below.

## Accessor types

All pairs must share one concrete rule type. A callable struct can represent
either a coordinate lookup or a constant without mixing closure types:

```@example coordinates
struct Coordinate
    index::Int
    value::Float64
end
(c::Coordinate)(x) = c.index == 0 ? c.value : x[c.index]
locations = [Coordinate(3, 0.0), Coordinate(0, 0.5)]
maps = IndexedReparametrization([
    i => Reparametrization(PartiallyCentered(1.0), PartiallyCentered(0.0),
        locations[i], Coordinate(0, log(2.0))) for i in 1:2
])
(; concrete_rules=isconcretetype(eltype(maps.pairs)),
   locations=[c([0.0, 0.0, 1.5]) for c in locations])
```

The output checks the retained type and both accessors. Keep the pair order
and accessor meanings unchanged when rebuilding a checkpoint's target.

## Shared locations

Many coordinates take their location or log-scale from one computation:
a mean, or a vector of locations a model computes in one pass. Reuse one
accessor object across their pairs, or read element `i` of one function with
`SharedAccessor(f, i)`. Consecutive pairs in increasing index order that share
an accessor this way evaluate it once per vector: in the map and its inverse,
the gradient, the transport of retained states and centering selection. A block
of N coordinates then costs O(N) per evaluation rather than O(N²). The shared
function must not read the coordinates of its own block; it reads earlier
blocks' coordinates at their model values.

```@example coordinates
cell_locations(x) = x[1] .+ 0.5 .* x[2:4]   # three locations from one evaluation
cells = IndexedReparametrization([
    4 + i => Reparametrization(PartiallyCentered(0.0), PartiallyCentered(1.0),
        SharedAccessor(cell_locations, i), 0.0) for i in 1:3
])
x = collect(1.0:7.0)
(; locations=cell_locations(x), sampler=x[5:7], model=last(cells(x))[5:7])
```

The sampler coordinates are centred and the model's are not, so each model
coordinate is its sampler coordinate minus its location.

A location and a log-scale that read one function share its evaluation, so a
model can compute both in one pass. Read the locations with
`SharedAccessor(f, i)` and the log-scale with `SharedAccessor(f, n + 1)`, for an
`f(x)` that returns `[locations; log_scale]`:

```@example coordinates
endpoints(x) = [x[1] .+ 0.5 .* x[2:4]; x[1] / 2]   # locations and log-scale at once
joint = IndexedReparametrization([
    4 + i => Reparametrization(PartiallyCentered(0.0), PartiallyCentered(1.0),
        SharedAccessor(endpoints, i), SharedAccessor(endpoints, 4)) for i in 1:3
])
(; endpoints=endpoints(x), model=last(joint(x))[5:7])
```

Each model coordinate is now its sampler coordinate minus its location, scaled
by `exp(-0.5)`. Several blocks whose pairs all read one such function form one
run and evaluate it once; blocks that read a function each evaluate work they
share, such as a common log-scale, once per block.

When one function computes the endpoints of a nested hierarchy, the child
level's locations need the parent level's model values, so the two levels
cannot share one evaluation. Give their `SharedAccessor`s a stage:
`SharedAccessor(f, i, 1)` for the parent level and `SharedAccessor(f, i, 2)` for
the level centred on it. The function then runs once per stage, the second
time after the parent level is mapped:

```@example coordinates
levels(x) = [x[1]; x[1] + x[2]]   # the parent's location, then the child's
staged = IndexedReparametrization([
    2 => Reparametrization(PartiallyCentered(0.0), PartiallyCentered(1.0),
        SharedAccessor(levels, 1, 1), 0.0),
    3 => Reparametrization(PartiallyCentered(0.0), PartiallyCentered(1.0),
        SharedAccessor(levels, 2, 2), 0.0)])
x = [1.0, 3.0, 7.0]
_, model = staged(x)
(; parent=model[2], child=model[3], child_location=x[1] + model[2])
```

The child is centred on `x[1]` plus the parent's model value, `2.0`, not its
sampler value, `3.0`.

A pair whose source and target centerings are equal, as every pair built with
equal ends is until warm-up moves it, maps its coordinate to itself and
evaluates neither accessor on the map, its inverse, the gradient or the
transport. Centering selection still evaluates them for its candidates.

Registered Enzyme releases, through at least 0.13.219, reject one shape of
shared accessor in static Reverse mode with `EnzymeRuntimeActivityError`: one
that can return a constant it stores, such as the `Coordinate` struct above when
consecutive pairs share it. Accessors that only read the position, as in the
example above, are not affected. The limitation is tracked upstream as
[EnzymeAD/Enzyme.jl#4045](https://github.com/EnzymeAD/Enzyme.jl/issues/4045).

## Markov chains

`MarkovChain(states; log_scale, coefficient, drift, initial)` adapts random
walks, AR(1) series and discretely observed Ornstein–Uhlenbeck processes per
time step, from observed states towards innovations in unobserved stretches.

The model is written in the states `w_t`. State `t`'s location `m_t` is
`initial` for the first state and `coefficient * w[t-1] + drift` for every later
one, reading model states. The sampler uses
`(w_t - phi_t * m_t) * exp((c_t - 1) * log_scale)`, initially `(phi_t, c_t) = (0, 1)`.
Each restarting window regresses `w_t` on `m_t` to fit `phi_t`, then selects
`c_t` on the centering grid. Starting at `(1, 0)` maps standardized innovations
to a random walk:

```@example coordinates
walk = MarkovChain(1:3; log_scale = x -> x[4], phi = 1.0, c = 0.0)
innovations = IndexedReparametrization([]; chains = [walk])
z = [0.5, -1.0, 2.0, log(0.5)]
(; states = last(innovations(z))[1:3], walk = 0.5 .* cumsum(z[1:3]))
```

For absolute readings `base + w_t`, pass `offset = x -> x[base_index]`.
The sampler uses `(w_t + base - phi_t * (m_t + base)) * exp((c_t - 1) * log_scale)`:
the default `(0, 1)` gives the observed levels, and `(1, 0)` gives the original
innovations. Adaptation regresses the level on `m_t + base`; the prior's
`initial` and `drift`, the model and returned draws stay in the original states.
`offset` also accepts a constant or an accessor returning one value per state.

When readings see a chain only as `level_t + (w_t - w_r)`, relative to its state
`r` plus an offset, pass `reference = r` and `level`. Every other state then
gets a third control `psi_t`, its share of `w_r - level_t`; the
[`MarkovChain`](@ref) docstring describes the walk. At `psi = 1` the sampler
coordinates are what the readings see. This declaration cannot take `offset`:

```@example coordinates
anchored = MarkovChain(1:3; log_scale = 0.0, reference = 1, level = x -> x[4],
                       psi = [0.0, 1.0, 1.0])
w = [0.5, 0.8, 1.6, 2.0]   # three states and the offset
_, x = WarmupHMC._inverse_with_logabsdet_jacobian(
    IndexedReparametrization([]; chains = [anchored]), w)
(; sampler = x[2:3], readings = w[4] .+ (w[2:3] .- w[1]))
```

After that per-state choice, each chain is checked as a whole against its
innovation `(1, 0)`, its state as written `(0, 1)` and its shares refitted in
the chosen frame's own units, by the loss a diagonal metric fits on the retained
states; an alternative must lower it by 10%. This catches a share `phi_t < 1`
that leaves `(1 - phi_t) * m_t * exp((c_t - 1) * log_scale)` in a coordinate
whose scale is sampled: far from zero, that term moves every state with the
scale.

With `adaptive_warmup_mcmc(rng, problem; scale_centering = true)`, a chain
without a `reference` whose `log_scale` is callable can also take controls that
follow its scale: a state with midpoint `μ` and location `κ` samples
`(w_t - f m_t - (1 - f) κ) / (q sqrt(f))` with `f = 1 / (1 + (q / exp(μ))^2)`,
the innovation where `q` is small and the reading where it is large. Its
result's `selected_centering` records `midpoint` and `kappa` for such chains;
rebuild a chain with `MarkovChain(...; midpoint, kappa)` to reuse them:

```@example coordinates
curve = MarkovChain(1:3; log_scale = x -> x[4], phi = 1.0, c = 0.0,
                    midpoint = log(0.5), kappa = 0.25)
following = IndexedReparametrization([]; chains = [curve])
z = [0.5, -1.0, 2.0, log(0.5)]
f = 1 / (1 + (0.5 / 0.5)^2)
(; states = last(following(z))[1:3],
   first_state = 0.25 * (1 - f) + 0.5 * sqrt(f) * z[1])
```

Pass chains to `IndexedReparametrization(pairs; chains = [...])`. Samplers,
`nonlinear_adapt=false`, checkpoints and `WarmupHMC.back_transform` support them.
Accessors read only coordinates no chain or pair transforms; `SharedAccessor`s
of one function share its evaluation. Pair accessors must not read chain states.

Under a streaming `nonlinear_evidence` mode or a `CandidateScoringPlan`, a chain
is selected on a per-window sample of `recording_target` leaves, the memory of
the retained pool.

## Derivatives

A sampling wrapper needs an AD backend in its third constructor argument:
`ReparametrizedProblem(indexed, problem, backend)`. The wrapper reuses the inner
problem's gradient and differentiates the coordinate map and Jacobian. Load
DifferentiationInterface and the package implementing the chosen backend. For
Enzyme, load `Enzyme` and pass `AutoEnzyme()`; no function annotation is needed.

Registered Enzyme releases compile gradients that are not memory-safe while
another thread of the process allocates, which chains running at once do for
one another. So multi-chain `adaptive_warmup_mcmc` and `resume_warmup_mcmc` with
`parallel=true`, `completion_warmup_mcmc`, `cooperative_warmup_mcmc` with
`n_cores > 1`, and multi-chain `stream_mcmc` refuse, on more than one thread and
before any work, to run chains whose wrapper WarmupHMC differentiates with such
an Enzyme. The repair is on the `dogfood` branch of
[nsiccha/Enzyme.jl](https://github.com/nsiccha/Enzyme.jl/tree/dogfood) from
`72d5d25`.

The two-argument constructor evaluates a transformed log density but supplies
no sampling gradient. An empty indexed map adapts no coordinates.
`nonlinear_adapt=true` does not discover a hierarchy in a plain target: supply
the coordinate map explicitly.

## Adaptation and results

`nonlinear_adapt=false` freezes the source centering. It does not change the
coordinate convention of the returned draws: `posterior_position` is in the
wrapped model's frame for either setting. The other retained working arrays
are described in [Sampling](sampling.md).

After changing centering, WarmupHMC maps every retained position and the
current point back to model coordinates. Adding a small group effect to a
large location can round away the effect. If any coordinate fails
`isapprox` (absolute and relative tolerances `sqrt(eps(T))`), WarmupHMC
restores the previous centering, pool and current point. Its warning gives
the coordinate, values before and after, and pool column where applicable.
Nonfinite positions, gradients or current log density also trigger rollback.
Nonfinite-coordinate warnings include up to five indices and their map endpoints.

The default candidate rule can be replaced with a `CandidateScoringPlan` or a
`WindowSelectionPlan`. These advanced callbacks have different evidence and
checkpoint contracts; their interfaces are in the
[transformation reference](../reference/transformations.md).

The [Gaussian calibration example](../examples/gaussian.md) evaluates a
transformed density and checks its coordinate map and Jacobian.

Adaptive and quorum warm-up support [grid-based tree-boundary updates](../reference/transformations.md#Centering-between-NUTS-trees)
with `centering_schedule=:online` and [joint continuous centering and diagonal adaptation](../reference/transformations.md#Continuous-centering-and-diagonal-adaptation)
with `centering_schedule=:continuous`.
