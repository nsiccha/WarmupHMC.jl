# Changelog

Notable changes to WarmupHMC.jl. The public compatibility boundary is in
[Compatibility](https://nsiccha.github.io/WarmupHMC.jl/dev/reference/compatibility).
Released entries describe the version that shipped; historical paths below
refer to that version's tree.

## 0.3.65

- Adaptive warm-up uses the shared dual averaging rule from ReactiveKernelMethods.
  The first proposed log step now gets weight one. With the same seed, the
  second transition and later draws, restarts and costs may change.
- An existing average in an older adaptive checkpoint keeps its original
  weights until the next reset. Checkpoints with any updates under the new
  rule require an adaptive schema 7 reader, even after the step size freezes.
  Empty histories and histories using the old weights retain their earlier
  formats. The cooperative sampler is unchanged.

## 0.3.64

- SciMLOperators comes from the General registry again, with `[compat]` 1.30.5.
  That release allows DocStringExtensions 0.10, so WarmupHMC no longer needs its
  own SciMLOperators source, which held environments that inherit it at 1.30.4.
  An environment that still pins commit `1059c2d0` (version 1.30.4) must drop
  that pin. Sampling is unchanged.

## 0.3.63

- `cooperative_warmup_mcmc` checks pooled centering before retaining draws
  on a shared target with nonlinear adaptation. Previously, a good initial
  metric or a short run could leave every chain in a poor parametrization.
  A change can restart warm-up once before sampling, even if the metrics
  already fit. Each chain reports the first check in
  `accounting.centering_check`. Crash resume preserves that outcome.

## 0.3.62

- Random initialization compares its four Pathfinder paths by the evidence lower
  bound (ELBO) of their fits after refining them, instead of the ELBO of the fits
  as Pathfinder left them. An L-BFGS fit that has not converged is often far too
  narrow, which put paths in the right region behind paths still on their way to
  it. On two pharmacokinetic models with more than 300 coordinates the old choice
  was right less often than chance in three of four settings. The refinement adjusts the mean and the widths
  of a copy of each fit with 160 gradients. It costs 640 gradients per chain at
  the default of four paths. The chosen start is still Pathfinder's own, the paths
  themselves are the same as before, and a seeded run changes only where the choice
  does. `pathfinder_paths=1` compares nothing and is unchanged.

## 0.3.61

- `stepsize_adaptation_limit` 0 and 1, which adapt no step size, no longer sample with
  a step size of 1 whatever the target. Each window now uses the last step size that
  passed the initial search's acceptance test, and a restart searches again under its
  new metric. Before, a chain could stop moving: a correlated normal in 50 dimensions
  was stuck in every run tried. Limits of 2 and more, the default of 50 included, keep
  the same chains, with one exception: under `centering_schedule=:online`, a restart in
  the very transition that installed new centering controls started the next adaptation
  from a step size of 1, and now starts it from the step size in use.

## 0.3.60

- A warm-up can no longer hang in the metric fit. When a window's gradients had no
  direction left to reflect, for example after two reflections of a window with two
  draws, `tsvd` passed `NaN` to LAPACK, which on some OpenBLAS builds never returns
  (Julia 1.12 to 1.14 among them). The fit now stops that call and uses its existing
  power-iteration fallback, which it logs. Fits that worked before keep the same
  numbers.

## 0.3.59

- `WarmupHMC.failed_criteria(d; rhat_max, bulk_ess_min, tail_ess_min, min_chains,
  divergences_max)` lists the limits that a fit misses, from the result of
  `WarmupHMC.sampler_diagnostics`. An undefined R-hat or ESS fails. Divergent
  transitions fail a fit only when `divergences_max` is given.
- `WarmupHMC.pathfinder_starts(rngs, lpdf; init, n_draws, maxiters)` returns the
  Pathfinder start of each chain without sampling: position, covariance with a
  factor of it, the mean of the fitted distribution, and draws from it.
- `completion_warmup_mcmc(rng, lpdf; n_chains=4)` and
  `adaptive_warmup_mcmc(rng, lpdf; n_chains)` seed the chains from one generator, as
  `cooperative_warmup_mcmc` does. The quorum of this form defaults to three quarters
  of the chains. The forms with one generator per chain are unchanged.
- With an Enzyme that lacks the repair for gradients beside other threads, a single
  chain in a process with an interactive thread (`-t 1,1`, the default start of
  Julia 1.12) is refused too; before, only chains running at once were. The repair in
  registered Enzyme, from 0.13.228, is now recognized.

## 0.3.58

- `run_key="..."` in all three samplers names the model and data of a run.
  If a key was saved, `resume=true` requires the same key, even for a finished
  completion run. A run saved without a key stays unkeyed. The sampler cannot
  check whether the model or data changed and warns only if you supply a key
  on resume.
- `keep_windows=n` in all three samplers keeps only the `n` newest numbered window
  checkpoints of each chain (at least 2). The default keeps all of them.
- `init=[0.1, 0.2, ...]`, a vector of numbers, is now one starting position for
  every chain in `adaptive_warmup_mcmc` and `completion_warmup_mcmc` too, as in
  `cooperative_warmup_mcmc`. Before, with as many numbers as chains, chain `i`
  started at random within `±init[i]`; otherwise the call failed. For one range per
  chain, pass the starts themselves. A per-chain vector of the wrong length now
  raises an `ArgumentError` that says so.

## 0.3.57

- A dense matrix given as `init.scale` now works with the default adaptation.
  Before, the run stopped with an indexing error at the end of its first full
  window. Only `adaptation=:stepsize` ran.
- `history_length` now sets the number of curvature pairs in Pathfinder's fitted
  inverse Hessian too. Before, it reached only the optimizer, and the fit kept
  Pathfinder's default of 6. Runs that do not pass it are unchanged.
- With `linear_restart_source=:nuts_weighted` or `:all_good_leaves`, a warm-up
  restart by a health gate no longer multiplies the diagonal metric by a leftover
  gradient. The default `:halo` was not affected.
- `completion_warmup_mcmc(...; resume=true)` now also judges a chain that was
  left out in the middle of a warm-up window, by the last two windows it
  completed. Before, only a checkpoint at a window boundary was judged, and such
  a chain was always restarted. As before, the check needs a sibling whose
  checkpoint holds draws.
- After a resume, the progress lines count transitions and gradient evaluations
  per second from the resume. Before, they divided the totals of the whole run by
  the time since the resume.

## 0.3.56

- `WarmupHMC.sampler_diagnostics(chains; n_divergent, details=false)`
  summarizes the convergence of a fit: maximum R-hat, minimum bulk and tail ESS,
  and the divergence count and percentage. An infinite R-hat stays infinite and
  an undefined one makes the maximum `NaN`, so neither can be mistaken for
  convergence. Call it by its qualified name: it is not exported, so it cannot
  clash with a function of this name that another package already exports.

## 0.3.55

- WarmupHMC no longer requires DocStringExtensions 0.10.2. It never loaded that
  package, but the requirement kept it out of every environment with a package
  that still needs 0.9, such as the registered LinearSolve or AdvancedHMC.
  Without such a package, Pkg still installs the newest release. Remove your own
  source or pin of DocStringExtensions if you added it for WarmupHMC.

## 0.3.54

- A window now also restarts on `centering_restart_gap` when a
  `CandidateScoringPlan` scores the centerings, as models from
  BayesianRegressionModels have. Before, only the default scorer had this test,
  so such a chain could keep a poor centering while its linear metric fit.
  Seeded runs change where the test fires and are unchanged elsewhere.
  `centering_restart_gap=Inf` restores the previous behavior. A
  `WindowSelectionPlan` scores no candidates and still has no such test.

## 0.3.53

- The adaptive metric's direction search no longer asks TSVD.jl for more
  directions than a short window of draws has. TSVD.jl 0.4.4 answers with
  repeated directions. A corrected TSVD.jl refuses, which would have limited such
  windows to one direction. Seeded runs can change where a window holds 30 draws
  or fewer, for example with a small `recording_target`.
- SciMLBase comes from the General registry again, with `[compat]` 3.60. That
  release allows DocStringExtensions 0.10, so WarmupHMC no longer needs its own
  SciMLBase source.

## 0.3.52

- `stream_mcmc` started from an in-memory checkpoint payload no longer advances
  the payload's own random generator. Two streams from one payload now start
  alike, as two streams from its file already did.
- `cooperative_warmup_mcmc` and `ContinuousNUTSState` refuse the factor-only
  `init = (; position, scale)` with an `ArgumentError` that names the supported
  form, instead of a missing-field error.

## 0.3.51

- `[compat]` admits ReparametrizableDistributions 0.4 besides 0.3, and the
  package's own source moves to 0.4.0. That release removes functions WarmupHMC
  does not use. `PartiallyCentered` and `reparam` are unchanged, and so is
  sampling.

## 0.3.50

- Pathfinder initialization now compares the target log density at the first
  finite draw with its value at the selected optimizer iterate. A drop of more
  than `10 (d + 10)` nats triggers the existing rescaled retry, as does a fit
  that misses curvature measured by the optimizer. The draw check no longer
  uses an importance weight. Seeded runs can change when the checks disagree.

## 0.3.49

- A target that writes its gradient into a given vector no longer gets a new
  gradient vector per leapfrog step. With ReactiveKernelsPPL loaded (new weak
  dependency, extension `WarmupHMCReactiveKernelsPPLExt`), a target with a
  method of `ReactiveKernelsPPL.sampler_value_and_gradient!`, such as a
  ReactiveKernelsPPL sampler query or BayesianRegressionModels'
  `rk_logdensity_problem`, writes each leapfrog gradient of
  `adaptive_warmup_mcmc`, `completion_warmup_mcmc`, `cooperative_warmup_mcmc`
  and `stream_mcmc` into one of the chain's own vectors. A vector is reused once
  no point of the trajectory needs it, so a filled chain allocates no gradient
  vectors. Draws are unchanged. Every other target keeps
  `LogDensityProblems.logdensity_and_gradient`. The gradient of a chain's current
  point is now rewritten in a later transition, so a callback that keeps
  `state.position_and_gradient` must copy it.

## 0.3.48

- `scale_centering = true` (`adaptive_warmup_mcmc`, `completion_warmup_mcmc`) is
  deprecated, warns once per session and will be removed. It chooses the
  centering from a first run whose draws are discarded, which is a pilot fit.
  What it samples is unchanged. Use the default warm-up, and leave a level with
  few groups out of the adapted pairs, in the model's non-centered frame; a
  ReactiveKernelsPPL model can learn its parametrization during warm-up with
  PreWarmupHMC instead.

## 0.3.47

- `ReparametrizedProblem` now refuses a chain with scale-dependent controls on
  every Julia version when its Enzyme lacks the repair
  `boxed_constant_argument_slot`; 0.3.46 exempted Julia 1.12 and later. On
  Julia 1.13 the registered Enzyme 0.13.224 returned a NaN derivative in the
  log-scale of a chain that `scale_centering = true` widened, and failed the
  scale-dependent chain items with `EnzymeRuntimeActivityError` (macOS and
  Windows rows of test.yml run 49840588145). The pinned `dogfood` Enzyme
  (`5296a321`) carries the repair and is unaffected.

## 0.3.46

- Each `MarkovChain`'s per-state choice is now checked as a whole at
  restarting windows, as blocks of pairs are: against the innovation
  `(1, 0)`, the state as written `(0, 1)` (and, with a reference, the state
  relative to it), and the shares refitted in the chosen frame's units, by the
  metric-fit loss on the retained states over the coordinates the trials
  change, with the 10% margin.
  This replaces per-state shares near one that left
  `(1 - phi) m / q^(1 - c)` in every coordinate of a chain located far from
  zero with a sampled scale (snag `markovchain-leve-166430a8`). Seeded runs
  with chains can change; `CandidateScoringPlan` and `WindowSelectionPlan`
  keep their own choices.
- `scale_centering = true` now also widens Markov chains without a
  `reference` whose `log_scale` is callable: their states can take controls
  that follow the sampled scale, the Gaussian conditional
  `(w - f m - (1 - f) kappa) / (q sqrt(f))` with
  `f = 1 / (1 + (q / exp(midpoint))^2)`. `MarkovChain(...; midpoint, kappa)`
  builds such a chain; `selected_centering` records `midpoint` and `kappa`,
  which only a chain built with `midpoint` restores. Default warm-up scores
  no scale-dependent candidate for a chain built without `midpoint`, and its
  map and gradient are unchanged.
- On Julia before 1.12, `ReparametrizedProblem` refuses a chain with
  scale-dependent controls, including one that `scale_centering = true` would
  widen, when its Enzyme lacks the repair `boxed_constant_argument_slot`, as
  registered releases do. Such a gradient can write derivatives into the chain's
  `midpoint` and `kappa`, so the map would drift while it samples. The `dogfood`
  branch of nsiccha/Enzyme.jl carries the repair from `5296a321`, which the test
  environments and the dashboard now pin.

## 0.3.45

- A finished chain's progress node now reports the ESS of the draws it
  returns. For a `ReparametrizedProblem` those are model-coordinate draws, so the final
  `min. ESS` message and the last `ess` label of an `adaptive_warmup_mcmc`
  chain (alone, in a multi-chain run or in `completion_warmup_mcmc`) and of
  each `cooperative_warmup_mcmc` chain node equal `minimum(result.ess)` and
  `result.ess`. Before, they reported the sampler's working coordinates. The
  stopping rules, each window's `ess` label and the checkpoints' and
  cooperative batch log's `min_ess` keep the working coordinates. For a plain target nothing
  changes.
- `CompletionQuorumError`'s message names each stuck chain by its recorded
  `stuck_reason` (`:divergence`, `:stepsize`, `:low_mass`, and the chart
  route's `:not_finite`, `:warming` and `:lagging`) instead of inferring one
  from `divergent_fraction`, which named the chart route's `:not_finite` and `:warming`
  chains as step-size collapses and its `:lagging` chains as stuck after
  reaching `n_draws`. When a stop request or a nonzero status ended a run that
  completed enough chains (`stop_reason = :stopped` or `:status`), the message
  says so instead of "quorum unmet". A record without `stuck_reason` reads as
  before.

## 0.3.44

- With windowed centering, a window whose linear frame fits now also
  restarts when the evidence its centering refit reads (the halo, or the
  pending candidate curve under a streaming `nonlinear_evidence`) shows that
  a pair's centering should move: when the pair's current centering scores
  worse than its best candidate by more than `centering_restart_gap`
  (default `0.1`) in the per-pair selection loss. Before, the centering was refit only when the linear test
  restarted, so on Neal's funnel a chain whose Pathfinder factor fit the
  marginal scales could keep its centered start for the whole run and
  return a too-narrow marginal with divergences. Seeded runs on which the
  test fires change; runs on which it does not are unchanged. The window
  that reaches `n_draws` is not tested. `centering_restart_gap=Inf` restores
  the previous behavior; a caller that set `variance_cond_target=Inf` to
  hold every restart off now also passes `centering_restart_gap=Inf`.

## 0.3.43

- `scale_centering = true` now accepts a `ReparametrizedProblem` that carries a
  `CandidateScoringPlan`, such as the per-cell problems of
  BayesianRegressionModels' `adaptive_centering_problem`. Before, these problems
  were refused before any chain started. Such a plan scores online, so a window
  scores the `ScaleCentered` midpoints placed on the pool that the previous
  restarting window retained. The first window scores the constants. When pass
  1 reaches `n_draws`, it selects once more on its last window's evidence, so
  that pass 2 keeps a frame chosen among the midpoints that window scored. The
  default scoring's pass 1 is unchanged. The plan
  receives `ScaleCentered` candidates, and `ScaleCentered` sources in `score`
  and `synchronize!`. When the call ends, the plan is synchronized with the
  caller's own pairs again. A `WindowSelectionPlan` is still refused.
- The new export `centering_at(c, log_scale)` gives the constant
  `PartiallyCentered` that a `ScaleCentered` or constant centering applies at a
  log-scale. A plan uses it to score `ScaleCentered` candidates with the map's
  own formula.
- With online evidence (a plan, `:all_good_leaves` or `:nuts_weighted`), a pair
  built with a `ScaleCentered` source now scores midpoints from the second
  window on, as `:linear_pool` already did. Before, it kept its source. This
  changes seeded runs of that configuration only.
- `candidate_scoring_losses(lpdf, positions, gradients)` places `ScaleCentered`
  midpoints on the supplied columns for a plan too.
- Runs without `scale_centering` and without a `ScaleCentered` source are
  unchanged, with or without a plan.

## 0.3.42

- Random initialization now runs four Pathfinder paths per chain and uses
  the start with the highest finite evidence lower bound (ELBO). This reduces
  the risk of starting deep in a log-scale tail. It costs extra evaluations
  and changes seeded runs. Set `pathfinder_paths=1` for the previous behavior.
  Supplied vectors, Pathfinder results and named tuples keep their behavior.

## 0.3.41

- Checkpoint readers reject incompatible coordinate layouts before installing
  controls. This prevents a different map from silently relabeling retained
  draws on resume. New indexed Markov-chain checkpoints record the ordered
  state indices. Older checkpoints use the layout information they contain.
- Explicit checkpoint re-scoring now checks and refreshes each occupied
  continuous-centering anchor gradient. The audit counts up to 32 additional
  evaluations. Ordinary resume incurs no additional target evaluations.

## 0.3.40

- `centering_schedule=:continuous` now estimates each control from weighted
  position and gradient moments at eleven candidates, with interpolation
  between them. This replaces the per-effect Gauss–Newton step. The memory
  of the fit grows with warm-up. Custom scoring proxies select controls
  while the diagonal uses actual source coordinates. Older continuous
  checkpoints keep their controls and metric moments and start accumulating
  candidate evidence on resume. Seeded runs can change. The default
  `:window` schedule and `:online` are unchanged.

## 0.3.39

- `OrderedReparametrization(stages...)` applies adaptive maps in order, so a
  map may read coordinates that an earlier stage adapts, at their model
  values: a Markov chain located at a random walk that pairs adapt, through
  projections and a fixed model map too. A stage is an
  `IndexedReparametrization`, selected by WarmupHMC's own rules, or an
  `AdaptiveStage(map; coordinates, selection_plan)`, a consumer-defined map
  with its own `WindowSelectionPlan`. Each stage selects on evidence in its
  own source coordinates; WarmupHMC converts frames and gradients, installs
  and transports every stage's controls together and rolls all of them back
  on a failed update. Checkpoints record each stage's controls with the stage
  layout and refuse a different layout. `ComposedReparametrization` accepts an
  ordered map as its adaptive component. Their stages and components are
  documented for reading what a run selected. Adaptation runs at restarting
  windows.

## 0.3.38

- `ComposedReparametrization(fixed, indexed)` combines a fixed model-coordinate
  map with the existing adaptive pairs and Markov chains. Selection retains
  the indexed policy; gradients, transport, returned draws and checkpoints
  use the full composition. Checkpoint restore validates the fixed-map
  description and indexed layout before changing any adaptive controls.

## 0.3.37

- `MarkovChain(...; offset=...)` adapts absolute readings `offset_t + w_t`
  between their observed levels and the original innovations. Offsets accept
  scalar or per-state accessors, including shared accessors. The model and
  returned draws remain in the original states; checkpoints record whether
  the chain has an offset and reject a mismatched declaration on restore.
  `reference` and `level` retain their relative-reading meaning.

## 0.3.36

- The adaptive metric also tries a collective position direction, allowing a
  reflection to include individually well-fitted coordinates in a distributed
  ridge. It retains the projected-direction check and total reflection cap,
  and replaces the ordinary fit only when the old/new mean frame loss exceeds 1.1.
- The adaptive shape restart test also considers the worst coordinate's loss
  when the selected adaptive metric's old/new mean frame loss exceeds 1.1. The
  restart threshold and relative metric condition still apply. These linear
  changes do not resolve general curved ridges or state-dependent funnels.
- The test environment declares the Enzyme native-library preference dependency
  used by the canonical resolver; host-local preferences are ignored by git.

## 0.3.35

- Adaptive and completion warm-up accept a finite, nonsingular real dense
  matrix in `init=(; position=q, scale=L)`. Initialization preserves the full
  action of `L`, including both triangles, and owns a copy with a cached LU
  factorization for solves. Use `adaptation=:stepsize` to retain that factor
  through calibration, recovery and checkpoint resume.

## 0.3.34

- `Reparametrization` converts real-valued centering controls to floating point
  when constructing a rule, preserving existing floating-point types. Both
  constant and scale-dependent adaptation grids retain that type, avoiding late
  writeback errors for integer, rational, Float32 and BigFloat controls. The
  standalone `PartiallyCentered` constructor remains generic.
- Adaptive reflection metric fitting preserves the caller's position and
  gradient halos, so subsequent metric candidates receive the same evidence.
  The fitted reflections, diagonal scales and loss are unchanged.

## 0.3.33

- Adaptive and completion warm-up accept `adaptation=:stepsize`: calibrate
  step size while keeping the initial linear metric and nonlinear controls
  fixed, including through bounded health-gate restarts and step-size halving.
  Completion keeps its quorum and all three admission checks. Checkpoints
  persist the policy; resume inherits it and rejects a conflicting policy.
- `init=(; position=q, scale=L)` supplies a structured covariance factor to
  adaptive or completion warm-up without running Pathfinder or forming `L*L'`.
  The sampler owns a copy. Existing `squared_scale` initializers and the
  default `adaptation=:all` behavior remain supported.

## 0.3.32

- `completion_warmup_mcmc` no longer leaves out a chain for mixing slowly in
  high dimension. Its mass score adds the log of each coordinate's sample
  standard deviation. A chain with few effective draws has covered only part
  of its mode, so each of those comes out low, by the same sign in every
  coordinate: at 8 effective draws per coordinate and 1,000 coordinates,
  same-mode chains scored a median 86 nats below an independent chain. The
  score's block error does not see this, and 12% of such chains were left
  out as `:low_mass`. The score now adds, per coordinate, half of how much the
  log sample variance over all draws exceeds its mean over the two halves of
  the draws, at most `log 2` (a random walk's growth). In the same case the
  median gap fell to 9 nats and no chain was left out. The correction errs
  low: it never scored a slowly mixing chain above an independent one by more
  than noise, so such a chain cannot become the reference and push healthy
  siblings out. A correction computed from per-coordinate effective sample
  sizes did, by a median 12 nats in that case. On the calibration targets of
  the mass check (Gaussians, AR(1) to 400 coordinates, Student-t, centred
  funnels, eight schools, a sinusoid with side lobes; 100 to 1,000 draws), no
  chain changed verdict, and every side-lobe chain left out before still is.
- The ceiling of a chain without a block error is unchanged, except that it is
  raised to the corrected score where that is higher. It already allows about
  a nat per coordinate for volume a chain has not explored.
- Completion result schema 8 identifies the corrected score. Scores and
  ceilings recorded under schema 7 are not comparable with schema 8 ones.

## 0.3.31

- `adaptive_warmup_mcmc` no longer returns a chain as finished while its log
  density is still rising. A chain that has not reached the bulk of the
  posterior when its retained draws reach `n_draws` used to be returned with
  them: in one reported quorum fit, a chain's log density rose 7,318 nats over
  its 250 retained draws and ended 4,388 nats below its siblings, at no
  divergence and an ordinary step size. Now, at the window that reaches
  `n_draws`, when the mean log density of the second half of the retained draws
  exceeds that of the first half by more than `max_log_density_rise` times
  `sqrt(d/2)` (default `50`), warm-up restarts where the chain is, as the
  divergence gate does. At most twice per run; then the draws are returned with
  a warning. The default fired on none of the healthy chains it was calibrated
  on (near-Gaussian, Student-t and Neal's funnel targets up to 400 coordinates,
  100 to 1,000 draws), whose log density varies by more than `sqrt(d/2)` on
  heavy-tailed and funnel-shaped targets; the reported chain's rise was more
  than twenty times the default. The check reads only the log densities already
  recorded, so a run it does not fire on is unchanged draw for draw. `max_log_density_rise=Inf` switches it off. Every
  chain `completion_warmup_mcmc` runs goes through it; there, a restarting chain
  that its siblings outpace is left out by the quorum. A stopgap until
  initialization gets such chains to the bulk.
- Checkpoints carry the gate's restart count as `rising_gate_restarts`, so a
  resumed run keeps the bound. The key is additive: an older checkpoint resumes
  with the count at zero.

## 0.3.30

- Continuous warm-up no longer moves an effect's centering control on a tree
  that has no evidence about it, and no longer lets one step rescale an
  effect's chart by more than a factor `e`. On a 935-coordinate hierarchical
  model with three HSGP terms, one tree moved a high-frequency HSGP weight's
  control from 0 to 0.80. The weight's log scale was −122, so the chart
  rescaled its coordinate by `e^−98`, its metric scale stayed 16 orders of
  magnitude off, and the chain's step size fell to `1e-16` within 16
  transitions. The scorer could not tell the weight's candidates apart (its
  spectral scale was below the scorer's floor): the control moved only
  because earlier trees, at a shorter length scale, had left information
  coupling it to the position offset. Two changes:
  - A tree whose information on a control is at rounding level
    (`sqrt(eps())`) next to the information the effect has accumulated now
    counts like an exact zero: the effect's control and joint parameters stay,
    and its diagonal comes from the ordinary estimator for that tree.
  - Each Gauss–Newton step is shortened along its own direction until it
    changes the log inverse mass by at most 1 and `|Δc·ℓ|` by at most 1, where
    `ℓ` is the log scale of the effect's own rule at the current point. An
    effect with `|ℓ| ≤ 1` is unaffected.

  This affects `centering_schedule=:continuous` with any scoring plan. Effects
  whose scale lies far below their prior's typical value, such as HSGP weights
  at long length scales, move their controls more slowly than before.

## 0.3.29

- Continuous warm-up no longer lets a metric scale run away. Its per-effect fit
  takes one damped Gauss–Newton step on the centering control, two offsets and
  the log inverse mass, and keeps the control in `[0, 1]`. When that bound cut
  the control's step, the offsets and log inverse mass still took the uncut
  step, so for an effect whose fit wanted a control outside the interval they
  drifted tree after tree. On a 935-coordinate hierarchical model one scale
  grew past `1e7`, the step size fell below `1e-8` and adaptive warm-up did not
  end. Two changes:
  - When the bound cuts the control's step, the other three parameters take
    the step that belongs to the control change actually made.
  - Since 0.3.25 the direct scalar centering map takes its position and
    gradient means and its diagonal inverse mass from discounted moments in the
    installed frame. A `CandidateScoringPlan` that reports the source position
    and gradient for an effect at its installed control now gets that update
    for the effect, checked at the current point after each tree. An effect
    for which a plan supplies another proxy keeps the four-parameter fit.

  This affects `centering_schedule=:continuous` from 0.3.24 on targets with a
  custom scoring plan, including BayesianRegressionModels'
  `adaptive_centering_problem`. The direct map was covered by 0.3.25.

## 0.3.28

- `completion_warmup_mcmc` can leave out a chain whose log-mass error cannot be
  estimated. The error comes from deleting blocks of draws, and a chain whose
  log density drifts or barely mixes cannot supply the eight blocks that needs.
  A missing error precluded exclusion, so such a chain was kept however far
  below its siblings it sat (8,055 nats in the report). It is now read at its
  ceiling, the highest score any weighting of its own draws can reach: its
  highest log density plus the log volume of the box its draws span. It is left
  out when the reference, four of its standard errors low, still lies more than
  `max_admitted_log_mass_gap` nats above that ceiling.
- The mass reference is the highest score whose error is known, so a chain
  without an error no longer switches the comparison off for its siblings. No
  chain is left out relative to a sibling whose own error is unknown, and
  verdicts between chains with known errors are unchanged.
- `completion.chains[i]` records `log_mass_ceiling`, and `run_summary.json`
  `chain_log_mass_ceilings`. Completion result schema 7 identifies the rule;
  older terminal checkpoints reopen as recorded.

## 0.3.27

- Checkpoints record the reparametrization controls of their dropped draws. A
  restart drops its draws and then refits the centering, so
  `dropped_posterior_position` was sampled under other controls than the
  `reparam_sources` saved beside it. After any restart that changed the
  centering, `WarmupHMC.back_transform(payload, lpdf, payload.dropped_posterior_position)`
  therefore returned wrong model coordinates without an error, for adaptive and
  cooperative checkpoints. Payloads now carry the additive key
  `dropped_reparam_sources`. `back_transform` applies it to positions that are
  columns of the payload's dropped draws and `reparam_sources` to every other
  position. It raises for a call that mixes the two under different controls,
  and for the dropped draws of a payload written by an earlier version, unless
  that payload's current point is still its last dropped draw, which shows that
  the restart kept the controls. Checkpoint schema versions are unchanged.

## 0.3.26

- Bound retained Pathfinder initialization state independently of iteration count.
  The pinned fork's `save_trace=false` leaves all per-iteration histories empty
  and exposes `fit_elbo_estimate` and `fit_log_density` for the selected fit.
  WarmupHMC consumes those fields and reconstructs recovery history with bounded
  storage. Fit selection, draws and RNG state are preserved; an early selected
  fit can require an additional deterministic optimizer replay.

## 0.3.25

- Continuous warm-up with the direct scalar centering map fits the position
  and gradient means and diagonal inverse mass from discounted moments in the
  installed frame. This stabilizes metric adaptation from a single start
  when many effects share scale parameters.

## 0.3.24

- Adaptive and quorum completion warm-up accept `centering_schedule=:continuous`.
  Each adapting tree fits continuous centering, diagonal inverse mass and
  step size. Plain and fixed-control targets use the online diagonal directly.
  Cached starting positions and full gradients initialize the batch fit.
  Historical observations have a 20-tree half-life. Each chain returns a
  source-frame `centering_handoff` for a subsequent initializer or warm-up.
  Adaptive v5 checkpoints resume the optimizer and its frame-dependent evidence.
- Preserve the inferred vector type on cached kinetic-energy products during NUTS.

## 0.3.23

- Adaptive and quorum completion warm-up accept `centering_schedule=:online`
  for indexed constant source controls. Each chain scores candidate frames
  from proposal-weighted NUTS nodes, installs stable controls between trees,
  and reserves 16 final-frame step-size updates inside the existing budget by
  default. Each result records its buffer, installations and freeze transition. Interrupted runs resume
  the schedule and its evidence from disk.

## 0.3.22

### Added

- Quorum completion records save model-gradient calls, transition steps and
  windows entered for every chain, including failed and omitted chains.
  The run totals distinguish initialization, final sampling draws and calls made
  during the current attempt. These fields also appear in the JSON run summary.

## 0.3.21

### Changed

- Adaptive and completion progress trees report the scores from the latest
  linear metric refit, the fitted reflection count, directional scale changes
  and one-sided limits. Sampling performance distinguishes step-size tuning
  from retained draws.

## 0.3.20

### Fixed

- A nearly constant gradient in a one-sided warm-up window could give a
  moving coordinate an excessively large diagonal scale. The fit now limits
  that scale using the mean gradient, as it already did for constant slopes.

## 0.3.19

### Fixed

- A centering update now rolls back when a retained warm-up point or the
  current chain position loses a model coordinate to floating-point rounding.
  The warning identifies the coordinate and its values before and after the
  round trip. Metric adaptation continues with the original positions and gradients.

## 0.3.18

### Fixed

- Cooperative sampling checks warm-up drift and nearby pilot positions on
  each chain's own target before retaining its first draw or using it as a
  donor. A suspect chain can update its metric in place and run an independent
  same-target check. Qualification and probe transitions count toward the
  budget. Production starts with a fresh fixed-kernel transition.

## 0.3.17

### Changed

- Completion compares eligible finished chains against one final best mass
  score. A late finisher can change earlier verdicts. When that drops the
  passing count below the requested quorum, unfinished chains continue from
  their current round boundary. The mass error now uses contiguous blocks of
  draws to estimate joint uncertainty in log density and marginal volume.
  Chains with too little information for a mass exclusion pass that check.
  Completion result and attempt schema 5 identify the new rule. Reopening
  a successful terminal checkpoint preserves its original schema and verdicts.

## 0.3.16

### Added

- Every sampler reports the leapfrog points where the target answered `+Inf`
  or `NaN`, or a finite log density with a non-finite gradient. They stay
  divergent leaves, as before, and the draws do not change, but they are no
  longer silent: `adaptive_warmup_mcmc`, `completion_warmup_mcmc` and
  `cooperative_warmup_mcmc` results and checkpoints carry
  `n_nonfinite_leaves` (the run's total), `stream_mcmc` results carry it for
  the call, `fixed_kernel_nuts_step` and `continuous_nuts_step` return
  `nonfinite` for the transition, a chain's progress node gains a
  `nonfinite leaves` label once one occurs, and a run warns at its first one
  with its log density and non-finite gradient coordinates. The answer `-Inf`,
  for a point outside the target's support, is not counted. A Stan `simplex`
  whose `dirichlet` concentration is near 1e-3 underflows to 0 and answers
  `+Inf`; before this, such a run showed only extra divergences.

## 0.3.15

### Changed

- A family slot of `cooperative_warmup_mcmc` whose cold replacement also
  fails no longer ends the run. That slot returns `:recovery_failed` with no
  draws and its abandoned attempts, the other targets keep sampling, and the
  run returns `stop_reason = :recovery_failed` once they hold their draws.
  A failed first-wave slot's receivers start from the nearest qualified
  first-wave slot instead. Runs on one shared target still stop at the
  failure.

## 0.3.14

### Changed

- `cooperative_warmup_mcmc` accepts an ordered family of conditional targets.
  Each target qualifies its own first draw and returns its own draws and
  accounting. Target features enable a second wave of starts from nearby
  pilot chains. `FixedCoordinates` exposes a conditional of an existing
  log density by fixing the coordinates outside a supplied index set.
- Shared-target cooperative chains also check acceptance, divergence and
  the scaled gradient before retaining their first draw.
- The cooperative sampler fits up to 16 Householder reflections per cluster.
  Set `max_reflections=0` for a diagonal metric. Shared-target runs can pool
  streaming centering evidence, including candidate scores. They refit shared
  centering when every running chain already needs a restart.
- Cooperative chains can borrow a healthy cluster's metric and step-size
  estimate. A persistent extreme failure can trigger one cold replacement at
  the same index. Results report abandoned attempts and the indices used for
  pooled ESS. The shared-target convergence check uses every retained history.

## 0.3.13

### Changed

- Adaptive and completion chain progress bars identify the warm-up window
  that restarted when the counter returns to zero. A step-size halving also
  labels the counter reset when the chain discards draws and resumes sampling.

## 0.3.12

### Changed

- `completion_warmup_mcmc` leaves out a chain whose step size collapses while
  it warms up, instead of waiting for it to reach `n_draws` (snag
  `collapsed-chains-10d2df94`). On a 20-chain fit, four chains ran for hours at
  step sizes of 1e-11 to 1e-7 with metric scales near 1e-9, every transition at
  the tree-depth ceiling, and one was 11 hours from `n_draws`, where the
  step-size check would first have judged it. At every warm-up window boundary,
  its own or a sibling's, a running chain whose step size at each of its last
  two window boundaries is below the median of its siblings that keep draws by
  more than `stuck_stepsize_ratio` times 10 (100 at the default) is `:stuck`
  with `stuck_reason = :stepsize`, and stops at its next transition (it polls
  between transitions, so it does not finish its window). Measured on 393 window
  boundaries of healthy chains on 11 targets, the larger of a chain's last two
  window-boundary step sizes was at most 2.6 times below that median; collapsed
  chains sat 1e3 to 1e16 times below. Its `completion.chains` entry records the
  `stepsize` and `reference_stepsize` it was judged by, with no
  `divergent_fraction`, and `CompletionQuorumError` names such chains as left
  out during warm-up. A resumed run judges a partial checkpoint the same way
  before restarting its slot. `stuck_stepsize_ratio = Inf` switches it off with
  the step-size check. A run in which every chain collapses together is still
  not caught.
- Completion chains now poll between transitions (the same control as
  `stop_requested`), so a Treebars interrupt also reaches them between
  transitions; the quorum's own stop still waits for the end of a chain's
  current window. A caller's `stop_requested` is combined with the warm-up
  check's.
- A warm-up window whose recorded positions never moved in some coordinate (the
  chain's step size times its metric scale is below what a Float64 position can
  resolve there) reads `frozen` in the progress tree's "marginal scale changes",
  not `Inf`; the returned and checkpointed `scale_changes` keep the number. The
  first such window of a run `@warn`s, naming how many coordinates did not move
  and that rerunning the chain, or sampling with `completion_warmup_mcmc`, is
  the remedy.

## 0.3.11

### Changed

- A `MarkovChain`'s accessors that read one function share its evaluation, as a
  pair's location and log-scale do (snag `markovchain-acce-da401817`). Pass
  `log_scale`, `coefficient`, `drift`, `initial` and `level` as
  `SharedAccessor`s over one `f` (or one accessor object for several of them)
  and `f` runs once per chain on every path: the map and its inverse, the
  gradient (Enzyme extension and generic), the window-end transport and the
  selection. Before, each accessor ran `f` on its own: four times per map and
  eight per gradient for ReactiveKernelsPPL's chain kernel, which computes every
  state's log-scale, coefficient and drift in one pass. Results equal reading
  `f` once per accessor, exactly for the maps and the selection and to rounding
  for the gradients. Chains whose accessors read different functions evaluate
  as before.

## 0.3.10

### Changed

- A Pathfinder start's memory no longer grows with `maxiters` (snag
  `pathfinder-start-30deca51`). Pathfinder 0.10.9 keeps its whole L-BFGS
  trajectory, the Gaussian it fits at every iterate and their ELBO draws until
  it returns, about 34 words per coordinate and iterate at WarmupHMC's
  settings, and Bruno passes its fits' `maxiters` (1000 in its reports) to
  every chain's start. WarmupHMC now pins our fork `nsiccha/Pathfinder.jl`
  (`save-trace-false` at `c24c131`, upstream draft mlcolab/Pathfinder.jl#437)
  in `[sources]` and runs Pathfinder with `save_trace=false`, which scores each
  fit as its iterate is reached and keeps only the selected one. The checks of
  the start need more of the trajectory than that fit: its iterate, and the
  stretch of iterates its L-BFGS history is built from. WarmupHMC records the
  last 32 iterates as the run goes and, when that stretch lies before them,
  replays L-BFGS to the fit's iterate, which reproduces the trajectory bit for
  bit; the checks read exactly what they read from the whole trajectory before.
  Measured peak memory of one start (`initialize_mcmc` from a vector, fresh
  process): 879 MB → 26 MB at d = 2,000 and 5.9 GB → 0.11 GB at d = 20,000 on a
  Gaussian at `maxiters = 1000`, 4.2 GB → 0.05 GB on a funnel at d = 20,000. The
  replay costs gradient evaluations only when the fit is selected early (the
  funnel: 6,107 → 6,287 at `maxiters = 1000`, 850 → 1,015 at 100). Pathfinder
  scores the fits from a different random stream without its trace, so its
  selected iterate and draw, and every draw after them, differ from 0.3.9's for
  a given seed. A Pathfinder `PosDefException` on a kinked log density now
  leaves the run at the failing iterate and is refit as before; a
  `PosDefException` the target throws is still rethrown. `pathfinder_kw =
  (; save_trace = true)` keeps the trace. Julia does not apply a dependency's
  `[sources]`, so a consumer pins the fork itself (`scripts/install.jl` does);
  with a Pathfinder release WarmupHMC reads Pathfinder's trace, as before.
- A caller's `PathfinderResult` without its trace (`save_trace = false`) is
  accepted as `init`: its trajectory is replayed. Before, the checks of the
  start indexed its empty trace.

## 0.3.9

### Changed

- A leapfrog step multiplies by the metric once instead of three times, in
  every sampler (snag `fixed-kernel-nut-d274a5f0`). The kinetic energy built
  from a scale `L` is `M⁻¹ = L L'`, and DynamicHMC multiplied by it three times
  per step: for the half-step momentum, then twice for the new momentum, once
  for the leaf's kinetic energy and once for its turn statistic. Each product
  is two products of `L`, O(d · k) for the `:pathfinder` and `:adaptive`
  scales, so on a 1,000- to 2,000-dimensional logistic regression a step with
  the `:pathfinder` metric spent more time outside the gradient than in it.
  Each transition now carries `M⁻¹ p` and `M⁻¹ ∇ℓ` along its trajectory, so a
  step makes the one product `M⁻¹ ∇ℓ` at its new point and gets the others by
  linearity, and the leapfrog allocates fewer temporaries. The kernel is
  unchanged. The carried products equal the direct ones up to rounding, so
  draws for a given seed differ from 0.3.8's by rounding at first and then
  diverge, as the compatibility page allows; a resumed run still reproduces the
  uninterrupted one bit for bit, because nothing is carried from one transition
  to the next.

## 0.3.8

### Changed

- `adaptive_warmup_mcmc` (and so `completion_warmup_mcmc`, whose chains are
  adaptive runs) evaluates the chain's current point once more at the end of
  every warm-up window, and `cooperative_warmup_mcmc` evaluates each chain's
  current point at every round barrier. When the target no longer answers a
  finite log density and gradient there, the call raises an `ErrorException`
  naming the stored and new log densities and up to five nonfinite gradient
  coordinates (snag `centred-latent-l-16f7838d`). A chain only ever sits where
  its target answered finite, so such an answer means the target keeps state
  between evaluations and an earlier evaluation broke it. Before, every later
  transition diverged at its first evaluation: the step size fell towards
  zero, a completion chain was left out as stuck, and the divergence gate's
  warning blamed the chain's position. In the reported run, one `NaN`
  evaluation at a leapfrog point left a ReactiveKernelsPPL sampler target
  returning `NaN` in eight gradient coordinates at every later position. The
  extra evaluation is not counted in `total_evaluation_counter`, uses no random
  numbers, and leaves the draws of a target that depends on the position alone
  unchanged, bit for bit.
- `CompletionQuorumError`'s message names each failed chain with the first line
  of its error (`; chain 1 failed: …`). Before, a failed chain's exception was
  visible only in `outcome.completion.chains[i].error`.

## 0.3.7

### Fixed

- Pathfinder initialization checks curvature and estimates its recovery scale
  over the selected fit's L-BFGS history, including rejected pairs in that
  span. Earlier steps in steep tails could incorrectly mark a usable fit as
  unusable and shrink the recovery scale enough to stall warm-up. Fits whose
  entire history rejects collapsed curvature still trigger recovery. The
  check respects the history length of caller-supplied Pathfinder results.

## 0.3.6

### Added

- `MarkovChain(states; ..., reference = r, level)` for a chain whose readings
  see it only relative to one of its own states, as `level_t + (w_t - w_r)`
  (snag `markovchain-on-a-ed98880f`, decision `11fctf6`): a level reported as
  its change since an anchor time, plus an offset. The per-state regression on
  the previous state assumed a posterior that is Markov in time order; such
  readings break that, because every read state also depends on `w_r`. It
  returned `phi` ≈ 0.99 in the read block (nearly the innovation frame) and the
  anchor level mixed worst. With a reference the walk starts at `r`, located at
  `initial`, and goes forward over `r+1, …, T` and backward over `r-1, …, 1`,
  each backward state located at its next state through that state's
  transition. Every other state gets a third control `psi_t`, the share of
  `R_t = w_r - level_t` in its location:
  `x_t = (w_t - phi_t * m_t - psi_t * R_t) * exp((c_t - 1) * log_scale_t)`. At
  every restarting window `(phi_t, psi_t)` are refitted by weighted least
  squares of `w_t` on `(m_t, R_t)`, bounded to the triangle `phi, psi >= 0`,
  `phi + psi <= 1` (the state, the state relative to the reference, the
  innovation), then `c_t` is chosen on the grid as before. `level` is an
  accessor of untransformed coordinates, one value or one per state, default
  `0.0`; `psi` takes starting values like `phi` and `c`. Costs stay linear in
  the chain's length.
  - Measured on a walk of the reporter's shape (790 states read as
    `base + (w_t - w_67)` from state 68 to 571, nothing before or after;
    sampled `log q`, `base`, `log sigma`; 4 chains × 1,000 draws; 5 data sets
    over two regimes), on the model as written: without a reference 40–119
    gradient evaluations per draw, max R-hat 1.013–1.544 and 0.07–0.54 min
    bulk ESS per 1,000 gradients; with `reference = 67` alone 19–31, R-hat up
    to 1.383, the offset `base` mixing worst; with `reference = 67,
    level = base` 15.0, R-hat 1.010–1.029 and 3.6–8.9 per 1,000 gradients.
    With the anchor inside the readings (state 300, 3 data sets) the plain
    chain took 71–94 gradients per draw (R-hat up to 1.642) and the reference
    15.0–15.2 (R-hat ≤ 1.015).
- A chain with a reference records its controls as
  `(; reference, phi, c, psi)`; restoring them onto a chain with another
  reference, or without one, is refused. `candidate_scoring_losses` rows of a
  chain gain `psi` (zero without a reference).

### Changed

- A chain without a reference maps, inverts and selects exactly as in 0.3.5,
  bit for bit. Its Enzyme gradient is the same function computed by restructured
  code, which can round differently (by 2e-16 on one coordinate of the
  package's check), so a run with such a chain can draw a different sequence
  from 0.3.5 at the same seed, from the same distribution.

## 0.3.5

### Changed

- Adaptive centering checks the per-pair choice block-wise (snag
  `warmuphmc-0-3-4-aeb3d521`). Per-pair selection scores each pair by its own
  coordinate's position-gradient correlation, which cannot see the stiffness a
  block's frame puts on the log-scale and location coordinates the block reads.
  At every restarting window, after the per-pair choice, each block of pairs
  reading one callable log-scale is now checked against the block-wide
  candidates: each of the eleven constants given to all its pairs, or, under
  `scale_centering = true`, each of the block's `ScaleCentered` midpoints. They
  are compared by the loss the diagonal metric fits, the mean over all
  coordinates of std(position) · std(gradient), on the retained states moved
  into the trial frame. A block-wide candidate replaces the per-pair choice
  only when it lowers that loss by 10%. At most 32 blocks (the largest) and 500
  retained states take part, so the cost stays linear in the dimension; it uses
  map gradients only, no target evaluations. `CandidateScoringPlan` and
  `WindowSelectionPlan` problems keep their own choice, and
  `candidate_scoring_losses` still reports the per-pair losses. Default fits
  can therefore choose a different centering than 0.3.4 did; a fit whose blocks
  the check leaves alone is unchanged draw for draw.
  - Measured on ODLProject's AP 2.5 sparse thinning fit (89 coordinates, seed
    72, "none"; `scale_centering = true` through completion, 4 chains × 1,000
    draws, gordito): at sampler seeds 1072 / 72, max R-hat 1.023 / 1.036 →
    1.005 / 1.019 and min bulk ESS 177 / 167 → 703 / 489. The natural-level and
    site-inventory blocks, which the per-pair choice had left centred in some
    chains and non-centred in others, are centred in every chain.
  - The reporter's 12 `scale_centering` fits of those data (seeds 71–73, "first
    only" and "none", two sampler seeds each): fits above max R-hat 1.05 went
    from 5 to 2 and the median min bulk ESS from 110 to 231. Default cell
    selection, 4 fits (seeds 72–73): above 1.05 from 3 to 1, min bulk ESS 21–101
    → 113–595. One fit in 12 still had one chain held at small
    `residual_trend.spread` / `rate_gap.spread` (max R-hat 1.53), as on 0.3.4 at
    another seed; those blocks keep their per-pair centerings.
  - Held-out (posteriordb eight schools, radon ×2 and seeds, plus Neal's funnel;
    8 seeds each, `bench/research/run_reparam_benchmark.jl`): default fits are
    identical draw for draw in 40 of 40 runs; `scale_centering` fits are
    identical on eight schools and the funnel and within seed-to-seed spread on
    the other three (median ESS per 1,000 gradients 26.4 / 21.6 / 6.1 →
    23.5 / 22.9 / 8.3).
  - On the three-level toy of snag `adaptive-two-lev-635adfff` (completion, 4
    chains, 12 runs per regime) default fits are unchanged draw for draw, and
    `scale_centering` fits are within run-to-run noise.

## 0.3.4

### Added

- `completion_warmup_mcmc` takes `scale_centering = true` (snag
  `adaptive-two-lev-635adfff`). Each chain runs the two passes of
  `adaptive_warmup_mcmc(...; scale_centering = true)`: pass 1 selects its
  centering, pass 2 samples that frame from a fresh start, and each result
  carries `selected_centering` and `first_pass`. The quorum can stop a chain at
  a boundary of either pass; one stopped in pass 1 runs no pass 2 and is
  `:stopped`. The admission checks judge pass 2 only. The two passes' limits
  (no `checkpoint_dir`, `resume`, `overwrite`, `checkpoint_interval`,
  `PathfinderResult` `init`, `nonlinear_adapt = false` or streaming evidence)
  are refused before any chain starts. Before, completion refused the keyword,
  and a consumer had to switch to multi-chain `adaptive_warmup_mcmc` and keep
  every chain.
- `adaptive_warmup_mcmc(...; scale_centering = true)` takes `callback` and
  `stop_requested`, which reach both passes. At pass 1's boundaries the
  callback's `stage` is `:first_pass_init` or `:first_pass_window`; at pass 2's
  it is `:init` or `:window`. A stop during pass 1 (a literal `true` from the
  callback, the predicate, or a Treebars interrupt) runs no pass 2: the call
  returns pass 1's draws so far.

### Documentation

- `adaptive_warmup_mcmc`'s docstring ("Scale-dependent centering", rendered in
  the reference) says that selection scores each pair on its own
  and cannot see the funnel neck a constant centering leaves at small scales,
  so adding a level's pairs is not guaranteed to sample at least as well as
  leaving the level in the model's frame. Measured on a three-level toy (3
  groups of 3 units, 72 four-chain runs over two data regimes): adding the
  group level's pairs to the unit level's raised the runs with max R-hat above
  1.02 from 2 to 9 (in 5, one chain held at small group scales) and the
  divergent transitions from 1,698 to 5,312; with `scale_centering = true` it
  had 1 such run and 292 divergent transitions, at about half the bulk ESS per
  total gradient (the second warm-up), the same per sampling gradient.

## 0.3.3

### Added

- `completion_warmup_mcmc` leaves out a chain that finished in a minor mode far
  below its siblings, at an ordinary step size and without divergences, which
  neither existing check could see (snag `default-starts-t-013b07f7`, decision
  `1csfn2g`). A chain that reaches `n_draws` now counts toward `min_completed`
  only if its estimated log posterior mass is not more than
  `max_admitted_log_mass_gap` (default 25) nats below the largest of its
  siblings' estimates, or not more than 4 standard errors below it; otherwise
  it is `:stuck`, with `stuck_reason = :low_mass`. The estimate is the mean
  model-frame log density of the retained draws plus `Σᵢ log sdᵢ` of their
  per-coordinate standard deviations, so a wide genuine mode is not mistaken
  for a minor one for its lower density; its standard error is that of the
  mean log density, `sd / √ESS`. It is linear in the dimension, and each chain
  is compared in the model's own parametrization whatever centering it
  adapted. `max_admitted_log_mass_gap=Inf` switches the check off. Measured
  with every chain kept, 4 chains per run: on a sinusoid regression whose
  likelihood has side lobes, 10 of 24 chains from the default starts sat in
  lobes 44–168 nats below; 3 of them passed both existing checks, at max R-hat
  2.1–2.6, and the mass check leaves out all 3. On 136 healthy chains of 11
  targets (Gaussians to d = 1000, AR(1) to d = 400, equal-mass mixtures of
  unequal widths, Student-t, centred funnels to d = 50, eight schools) it
  leaves out none: the largest gap, 49.5 nats on the d = 50 funnel, was within
  2.3 standard errors. `completion.chains[i]` records `log_mass`,
  `log_mass_se`, `reference_log_mass` and `reference_log_mass_se`,
  `run_summary.json` the matching `chain_*` columns, and the outcome and run
  manifest the threshold; both move to `schema_version` 4. A finished run
  recorded before the check reopens as recorded whatever threshold is passed.
  The check compares chains with each other only, so it keeps a run in which
  every chain sits in one minor mode.
- `adaptive_warmup_mcmc` results carry `posterior_log_density`: the model's log
  density at each returned draw, in its own parametrization (for a
  `ReparametrizedProblem`, the inner problem's, without the reparametrization's
  log-Jacobian), recorded as the sampler samples. Checkpoints carry it in the
  sampling frame under an additive key, `rescore_warmup_checkpoint` refreshes
  it under the same tolerance as the live log density, and a checkpoint written
  before it resumes with it evaluated once at the retained draws.

### Changed

- The `:adaptive` metric's reflection fit no longer stops at the first
  gradient direction that fails its one-dimensional check. When the top
  gradient singular direction of the badly fitted coordinates fails, the fit
  tries the next nine in singular order and reflects the first that passes; it
  stops only when none of the ten does (decision `01buaqu`). The top direction
  often fails off the Gaussian: a coordinate whose scale varies across the
  window, as a funnel's neck does, has the largest gradient spread and no
  single scale fits it. The earlier rule then left every correlation behind
  that coordinate unfitted, and on some posteriors the metric stayed diagonal
  at every window (snag `adaptive-metric-ec8b47d3`). The search runs only when
  the top direction fails, through one truncated SVD of rank 10, so the fit
  stays linear in the dimension and `max_reflections` still bounds it.
  Measured end to end (1000 draws, `nonlinear_adapt=false`) on 15 posteriordb
  models plus Neal's funnel, the fit changed on 7 of the models and on the
  funnel; the other 8 ran identically (6 seeds each). Over 46 seeds each, the
  changed targets took 0.72 times the gradient evaluations per minimum bulk
  ESS (geometric mean over the 8). Per target: pilots 0.17 times, gp_pois_regr
  0.80, irt_2pl 0.85, eight-schools (centered) 0.85, the funnel 0.91,
  mcycle_gp 0.93, nes2000 0.95 and diamonds 0.96. Only pilots' and
  gp_pois_regr's 95% intervals exclude 1. On a 35-dimensional applied
  posterior where the earlier fit added no reflection at any window (282–315
  leapfrog steps per draw, snag `adaptive-metric-ec8b47d3`), it installed 16
  reflections, the `max_reflections` bound, at 88–111 steps per draw: 0.35 and
  0.88 times the gradient evaluations per minimum bulk ESS (2 seeds). A
  refit's median fit time is 1.4 times the earlier one's (112 refits of these
  runs). The badly fitted block is now copied into a contiguous matrix before
  its SVD, which alone makes a fit 0.7 times as long, with the same result to
  rounding (within 1e-10 on those refits).

### Fixed

- A `MarkovChain`'s refitted coefficient `phi_t` is bounded to `[0, 1]`, between
  the state and its innovation, where a Gaussian Markov posterior's conditional
  slope lies. It was the unbounded least-squares slope of `w_t` on `m_t`, so a
  location that barely varied over a window gave noise over a vanishing
  variance. On an Ornstein-Uhlenbeck series whose coefficient is
  `exp(-1 / range)`, a chain that wandered to a tiny range had `m_t ≈ 1e-65` and
  `phi` of 1e47–1e67. Back at an ordinary range `phi * m_t` moved every state by
  as much, so the chain stayed at the tiny range for the rest of the run (snag
  `non-centred-ou-s-83c75167`: 3 of 6 runs of 4 chains on the reporter's
  32-group model, max R-hat 1.39–1.60, with step-size halvings and, in two of
  them, 3 and 26 divergent draws). With the bound, no chain of the same 6 runs
  stays at a tiny range, and none halves its step size or diverges. Where
  every slope already lay in `[0, 1]`, the fit is unchanged.
- `adaptive_warmup_mcmc` (and `completion_warmup_mcmc`'s chains) refit the
  linear metric only at a window that restarts, and a window restarted only
  when the active metric's per-coordinate scales were off by
  `variance_cond_target`. Once they fit, that test reads about 1 on any
  posterior, however correlated, so the successive reflections that a later,
  larger window could fit were never installed: the run kept an early window's
  diagonal or Pathfinder metric to the end. A window now also restarts when the
  candidates refit on its halo select a metric of another shape (another
  candidate, or new reflections) that fits the halo at least
  `variance_cond_target` times better than the active metric and differs from
  it by at least that relative condition number, measured matrix-free in
  O(d · `max_reflections`). Nothing changes where the refit keeps the active
  candidate's shape. On 15 posteriordb models (4 seeds each, 1000 draws), 52
  of 60 runs were identical. The 7 changed runs of pilots and diamonds took
  0.03–0.88 times the gradient evaluations per minimum bulk ESS (pilots: 9–40
  divergent draws down to 2–5), and one eight-schools (centered) run took 1.8
  times as many. On a 100-dimensional rotated Student-t, 3 of 4 runs now
  install the reflections a fourth run found by itself: a quarter of the
  gradients per draw, but the worst coordinate mixes more slowly, 1.1–1.9 times
  the evaluations per minimum ESS. Where the reflection fit stopped at the
  first gradient direction that failed its one-dimensional check at every
  window, the metric stayed diagonal; the fit now searches past a failing
  first direction (Changed, above).
- The warning for a rejected centering update counted only the transported
  pool's nonfinite entries, so an update rejected because the chain's current
  point was not finite in the new coordinates read `bad_positions = 0` and
  `bad_gradients = 0`. It now names what was not finite: the retained pool
  (with how many of its states have nonfinite positions or gradients), or the
  current point's coordinates, log density or gradient. It lists up to five
  such coordinates, each moved pair among them with the location and log-scale
  its map reads there. The rejection itself is unchanged: the run continues
  with the previous centering, pool and current point, exactly as if the
  selection had kept them (snag `completion-warmu-b757327c`).
- `LogDensityProblems.logdensity_and_gradient` of a `ReparametrizedProblem` at a
  position that is not a `Vector`, such as `view(P, :, j)` or a column of
  `eachcol(P)`, differentiated the view itself. Enzyme's derivative of a view is
  a zeroed copy of its whole parent, so each gradient cost time and memory in the
  size of `P`, and the gradient it returned kept that copy: a loop over the
  columns of a pool or a matrix of draws was quadratic in its size. The position
  is now copied into a `Vector` first. Its gradient is the gradient at that
  `Vector`, bit for bit, and is a `Vector`. The samplers pass `Vector`s and are
  unchanged (snag `reparametrized-g-af31aa45`).
- The default centering selection (`nonlinear_evidence = :linear_pool`) could
  end the sampler call with a `DomainError` from `log`. It scored the retained
  pool with OnlineStatsBase's raw moments, whose position variance cancels to a
  tiny negative number for a candidate whose positions do not move, as in the
  committed frame of a chain stuck in a funnel neck (measured on a two-level
  nested hierarchy whose group scale's posterior reaches 0.03). The pool search
  now scores with the same centred moments as the streaming scorer and
  `candidate_scoring_losses`, which cannot go negative, and a nonpositive
  variance gives a nonfinite loss, which selection excludes. Elsewhere the two
  agree up to rounding: on 12 chains of that model that did not hit the error,
  selections and draws were identical (snag `nested-centering-3858d508`).

### Documentation

- Reorganize the manual into Start, Guides, Examples, and Reference. Add a
  source-checked Gaussian summary and build-generated calibration figure.
- Move research generators under `bench/`, remove committed research dumps and
  the evidence catalogue, and remove the broken dashboard embed.
- Document the current reparametrization and checkpoint contracts, add an
  installation helper, and remove the internal API catalogue.
- Note that registered Enzyme rejects a shared accessor that can return a
  constant it stores, tracked upstream as EnzymeAD/Enzyme.jl#4045.

## 0.3.2

### Added

- `adaptive_warmup_mcmc(rng, lpdf; scale_centering = true)`, an opt-in
  two-pass warm-up for hierarchies whose group scale spans orders of magnitude
  in the posterior, where one constant centering keeps a funnel neck at one end.
  A new exported centering source, `ScaleCentered(midpoint)`, follows the
  pair's sampled scale: `c(ℓ) = τ² / (τ² + exp(2 midpoint))` at log-scale
  `ℓ = log τ`. Pass 1 selects it for every pair whose log-scale is read from a
  callable, on a copy of `lpdf`; pass 2 samples from a fresh start with that
  frame held fixed. The problem passed in is not mutated. The result adds
  `selected_centering` and `first_pass`, and its `total_evaluation_counter`
  counts both passes. On the snag's two-level toy (16 chains × 6 datasets) it
  had 0–0.13% divergent transitions against the default's 0.06–2.5%, at
  between 0.3 and 1.7 times the default's bulk ESS per gradient. On posteriordb
  eight_schools, both radon models, seeds and Neal's funnel, where the default
  already samples without divergences, it cost 2.1–3.1 times the default's
  gradients per effective draw, so use it where the default diverges. Default
  fits are unchanged: on the toy they reproduce 0.3.1's divergence counts and
  ESS exactly. Not supported with checkpoints, `callback`, `resume` or the
  streaming evidence modes, and refused by `completion_warmup_mcmc`,
  `cooperative_warmup_mcmc` and `resume_warmup_mcmc` (snag
  `nested-centering-3858d508`).

## 0.3.1

### Added

- `MarkovChain(states; log_scale, coefficient, drift, initial)`, passed as
  `IndexedReparametrization(pairs; chains = [...])`, centres a latent random
  walk, AR(1) series or discretely observed Ornstein–Uhlenbeck process
  adaptively per time step. State `t`'s sampler coordinate is
  `(w_t - phi_t * m_t) * exp((c_t - 1) * log_scale_t)`, with `m_t` its location
  given the previous state in the model's frame. At every restarting window,
  `phi_t` is refitted by least-squares regression of `w_t` on `m_t`, and `c_t`
  is chosen on the centering grid in the frame of the new `phi`. Neither fixed
  frame suits a partially observed walk. The centred one mixes badly through
  unobserved stretches. The non-centred one needs more gradient evaluations per
  draw the longer the walk is observed. The chain's map, inverse and Enzyme
  gradient are one pass over its states. Chains work with the adaptive and
  cooperative samplers, `nonlinear_adapt=false`, checkpoints,
  `WarmupHMC.back_transform` and the matrix form of `candidate_scoring_losses`
  (snag `random-walk-bloc-fc175e21`).
- An `IndexedReparametrization` with chains records its controls under
  `reparam_sources` as `(; pairs, chains)`. Without chains they are the pairs'
  vector, as before, and existing maps, gradients, selections and checkpoints
  are unchanged.

## 0.3.0

### Changed

- **Breaking:** within an `IndexedReparametrization`, a location or log-scale
  accessor reads a coordinate that an earlier pair transforms at its model
  (`target`) value, no longer at its sampler value. A level centred on another
  level is then centred on its parent's model value. Re-centering the parent
  keeps the meaning of the coordinates centred on it, so the window-end
  transport leaves them in place. Centering selection also scores a parent's
  candidates exactly; it assumed this before, and was wrong for a parent that
  another pair reads. The order rule is unchanged: an accessor reads no
  coordinate of its own pair, of its own run of shared pairs, or of a later
  pair.
- A map whose accessors read only coordinates that no pair transforms computes
  the same map as before. Its Enzyme gradient sums the same terms in another
  order, so the same seed can give draws that differ from 0.2.23 by rounding.
- An accessor that imitated model-frame reads, by re-applying an earlier pair's
  map to that pair's sampler coordinate, now applies the map twice. Read the
  earlier pair's coordinate directly instead.

### Added

- `SharedAccessor(f, index, stage)`: an optional stage, 1 by default. Pairs
  that read one function at different stages form separate runs, evaluated in
  order. One joint endpoint function can then serve every level of a nested
  hierarchy, and it is evaluated once per level.

## 0.2.23

### Fixed

- Samplers that would run chains at once refuse, with an `ArgumentError`
  before any work, a `ReparametrizedProblem` whose map WarmupHMC differentiates
  with an Enzyme that lacks the concurrent-GC repair (registered releases).
  Such gradients are not memory-safe while another thread allocates, so these
  runs crashed the process or, on Julia 1.12, could return wrong gradients.
  This covers multi-chain `adaptive_warmup_mcmc` and `resume_warmup_mcmc` with
  `parallel=true`, `completion_warmup_mcmc`, `cooperative_warmup_mcmc` with
  `n_cores > 1`, and multi-chain `stream_mcmc`, on more than one thread. The
  repair is on the `dogfood` branch of
  [nsiccha/Enzyme.jl](https://github.com/nsiccha/Enzyme.jl/tree/dogfood) from
  `72d5d25`. Plain densities and empty maps are unaffected.

## 0.2.22

### Fixed

- Cooperative `target_ess` success now also requires agreement over every
  nonempty chain's full retained history, using rank-normalized split R-hat
  below `rhat_threshold` (default 1.01). Unequal histories keep every draw and
  give each split chain equal weight. Short or non-finite histories cannot
  establish agreement. Both ESS and R-hat are checked in the returned model
  frame. The ESS subset selection, restart rule and other stop reasons are
  unchanged. The run manifest records the R-hat bound.

## 0.2.21

### Changed

- A location and a log-scale that read one function (the same accessor object,
  or `SharedAccessor`s over one `f`) evaluate it once per run of pairs instead
  of once each, on every path: the map and its inverse, the gradient (generic
  and Enzyme), the transport of retained states and centering selection. One
  function returning `[locations; log_scale]` can therefore serve the pairs of
  one block, or of several blocks, with one evaluation per vector (snag
  `centering-evalua-54d5e611`).
- A pair whose source and target centerings are equal maps its coordinate
  exactly to itself with a zero log-Jacobian and evaluates neither accessor on
  the map, its inverse, the gradient or the transport. Before, it evaluated both
  and matched the identity to rounding, and a non-finite location or log-scale
  made its coordinate `NaN`. Every pair built with equal ends starts this way,
  so for the same seed, draws of a reparametrized run differ from 0.2.20 by
  that rounding. A pool coordinate whose selected centering equals its current
  one is no longer moved through the identity either. Maps, inverses and
  selection of pairs that are not identities are bit for bit unchanged, and
  their gradients and transport are unchanged within rounding.

## 0.2.20

### Changed

- `completion_warmup_mcmc` warns about runtime selection only when its outcome
  is one: at least one chain was kept and another was stopped short of
  `n_draws` (by the quorum, a callback or an interrupt) or never started. The
  warning now prints after the chains settle, not before sampling, and
  `completion.selection_warning` and `run_summary.json` hold `""` otherwise.
  With `min_completed = length(rngs)`, or when every chain finished, nothing is
  printed. Stuck and failed chains do not count as a selection.
  `run_manifest.json`, written before sampling, carries the text only when
  `min_completed` is below the slot count. Reopening a finished run warns iff
  its recorded field is non-empty, so runs recorded before this version still
  warn (snag `completion-warni-282737a4`).

## 0.2.19

### Added

- `SharedAccessor(f, i)`, an accessor reading element `i` of `f(x)`.
  Consecutive pairs of an `IndexedReparametrization`, in increasing index
  order, whose accessors are the same object or read the same `f` now evaluate
  it once per vector instead of once per pair: in the map and its inverse, the
  gradient (generic and Enzyme), the transport of retained states and centering
  selection. A location shared by N coordinates costs O(N) per evaluation
  instead of O(N²); results equal the pair-by-pair evaluation, derivatives to
  rounding (snag `use-the-public-i-0660224b`).

## 0.2.18

### Added

- `WarmupHMC.rescore_warmup_checkpoint(lpdf, payload; rtol=1e-10)` returns an
  independent adaptive checkpoint with the live evaluation and all retained
  pointwise gradients refreshed under componentwise tolerance checks. It
  preserves random streams and accumulated adaptation history, restores saved
  reparametrization controls privately, and carries an audit through later
  checkpoints. Ordinary resume is unchanged. This supports explicit
  tolerance-checked continuation after a CPU change, without promising exact
  cross-CPU trajectories or detecting every change of model or data.

## 0.2.17

### Fixed

- A Pathfinder start on a target with a collapsed scale (a random-effect
  variance near zero beside normal ones, as a SAEM conditional has when Ω
  collapses) no longer starts the chain far out with a useless metric.
  Pathfinder drops every L-BFGS curvature pair above 1e12, so its fit there is
  an identity covariance up to 1e12 times too wide; its draw was finite, so it
  was the start, at log densities around -1e23 from an init at -0.4, and the
  fit's scale was the first metric, so the step size fell to about 1e-9 and the
  chain never returned (snag `warmuphmc-contin-51744bcf`, reporter
  NLMEEstimation: 13 of 24 subjects' `ContinuousNUTSState` chains on Bruno's
  joint TGI model). A fit is now unusable when its covariance is far wider than
  a curvature its own L-BFGS trajectory measured, or when the target at its
  draw lies far below what the fit predicts; neither its draw nor its scale is
  then used. Pathfinder runs again from the same start on the target rescaled
  by a diagonal estimated from that trajectory, and the chain starts from that
  run's draw with its metric (an `@info`), or, if that run is unusable too, at
  the first run's fit iterate with the diagonal as its metric (a warning). Every
  sampler that initializes through Pathfinder is affected the same way. A run
  whose fit passes both checks is unchanged, draw for draw.

## 0.2.16

### Fixed

- `IndexedReparametrization` rejects at construction an accessor (location or
  log-scale argument) that is neither a `Real` constant nor callable, naming the
  argument and the index; it used to fail only later, inside the centering or
  its gradient (snag `built-an-indexed-3fed939c`). It complements 0.2.15's
  callable-struct accessor fix.
- Its error for pairs without one concrete type now names the first pair's
  concrete rule type (the widened element type hid it) and the remedy: one
  accessor type for every pair, such as closures built at one place or one
  callable struct holding either a coordinate or a constant. The docstring
  says what widens the type: constants in some pairs beside closures in
  others, and closures written at different places in the source.

## 0.2.15

### Added

- Opt-in step-size halving for targets that keep diverging at the adapted step
  size, such as the regularised horseshoe: `divergence_tolerance` on
  `adaptive_warmup_mcmc` (and so on `completion_warmup_mcmc`). When more than
  that fraction of the draws of the window that reaches `n_draws` diverged, the
  step size is halved and the draws are resampled from where the chain is,
  without re-adapting; at most three times per run. A halving also records the
  acceptance rate the halved step size achieves, and every later step-size
  adaptation (after a restart, or in a resumed run) targets that rate instead of
  `target_acceptance_rate`. Default `1.0` (off): runs that do not opt in are
  unchanged. The result carries `stepsize_halvings` and
  `effective_target_acceptance_rate`; the checkpoint carries the halving state.
  `completion_warmup_mcmc`'s stuck-chain check compares step sizes before any
  halving. `bench/horseshoe_divergences.jl` is the reproduction.

### Fixed

- A `Reparametrization` location or log-scale given as a callable struct is
  called on the parameter vector like a `Function`. It used to be taken for a
  constant and failed later inside `reparam` with a `MethodError`.

## 0.2.14

### Added

- Adaptive warm-up can checkpoint and stop between complete NUTS transitions
  inside a long window. Resume preserves the unfinished window's evaluation
  budget and adaptation state. Boundary callbacks and default sampling remain
  unchanged; unfinished-window files require the new reader. See
  [Checkpoints, Callbacks and Resume](https://nsiccha.github.io/WarmupHMC.jl/dev/#Checkpoints,-Callbacks-and-Resume).

## 0.2.13

### Changed

- `[compat]` admits LogExpFunctions 1.0.2 and later besides 0.3
  (`"0.3, 1.0.2"`). WarmupHMC was the package holding BRM/ReactiveKernels
  fitting environments at 0.3, whose `logsumexp` gives a tied maximum's whole
  derivative to one element under Enzyme (JuliaStats/LogExpFunctions.jl#128,
  fixed in 1.0.2). 1.0.0 and 1.0.1 still carry that branch and stay excluded.
  WarmupHMC's own `logsumexp`/`logaddexp` calls (NUTS leaf weights) are not
  differentiated and return the same values on either version (snag
  `warmuphmc-logexp-c30a5ec2`).

## 0.2.12

### Changed

- `cooperative_warmup_mcmc`: the default `restart_threshold` is now 2 instead of
  √2. That is the value `adaptive_warmup_mcmc` uses for the same statistic
  (`variance_cond_target`). At √2 a chain could restart late in warm-up on
  estimate noise alone, dropping its draws (snag `cooperative-warm-96ff19ae`).
  Seeded runs return different draws from the first batch end where the two
  values decide differently; `restart_threshold=sqrt(2)` keeps the old rule.

## 0.2.11

### Changed

- The scalar partial-centering transform now comes from
  ReparametrizableDistributions 0.3. `WarmupHMC.PartiallyCentered` re-exports
  that type; the wrappers, adaptation and gradient behavior are preserved.

## 0.2.10

### Added

- `fit_gaussian_moments`: a public weighted-draw moment fitter returning an
  owned mean, portable successive-reflections scale and bounded direction-fit
  diagnostics. It learns directions without gradients, retains no cloud and
  forms no dense covariance. See the [API contract](https://nsiccha.github.io/WarmupHMC.jl/dev/api#Weighted-posterior-moments)
  for probability-weight semantics, computational bounds and approximation
  limits (snag `public-bounded-w-71cc4bc3`).

## 0.2.9

### Added

- `scale_data(L)` and `scale_from_data(data)` (exported): a learned diagonal
  or successive-reflections scale as plain arrays,
  `(; diagonal, indices, reflections)`, and back to an operator whose products,
  solves and fixed kernel are bit-identical to the original's. The docstring
  states the exact draw, solve and `log|det|` formulas on the data, so a
  normalized Gaussian reference or a tuning schedule can be carried and
  evaluated without WarmupHMC's internal types. The `:pathfinder` entry after
  a diagonal `init` (a product of two diagonals) exports as their entrywise
  product, equal to rounding; after a Pathfinder run it is a low-rank factor
  with no such form and is refused (snag `smc-pilot-kernel-fe4ff9a2`).
- `FixedKernelNUTSState(state; position, rng)`: a new chain on an existing
  state's kernel. It takes its own copies of `position` and `rng` and shares
  the metric, step size, tree depth and reparametrization controls, so N
  particles of an SMC sampler hold one kernel instead of N copies, and it steps
  exactly as a state with its own copy of the kernel does (snag
  `smc-pilot-kernel-fe4ff9a2`).

### Fixed

- A scale the samplers learn — `scale_options[active_transformation]` of an
  `adaptive_warmup_mcmc` result or checkpoint, for each of its three families
  (the `Diagonal`, the Pathfinder low-rank-plus-diagonal factor and the
  bounded successive-reflections `ScaleThenReflect`) — answers
  `LinearAlgebra.logabsdet`, `det` and `logdet`, and a vector solve `L \ x`.
  All four threw `CanonicalIndexError` on the two structured families: Base
  answers them through `lu`, which indexes the matrix, and these operators
  define no `getindex` (snag `smc-pilot-kernel-fe4ff9a2`, reporter
  ReactiveKernels: a normalized Gaussian reference `N(μ, L L')` built from a
  pilot's scale needs `log|det L|`). Each is computed from the operator's
  factors in O(d · reflections), never through a d × d matrix; a reflection
  `I - 2 r r'` contributes `log|1 - 2 r ⋅ r|` (zero for the unit `r` a fit
  stores) and its sign. `logdet` of a real scale with a negative determinant
  (an odd number of reflections) throws `DomainError`, as for a dense matrix;
  a Gaussian's normalizing constant takes `first(logabsdet(L))`.

## 0.2.8

### Fixed

- A Pathfinder start — every sampler's default `init`, and a vector `init`,
  on `adaptive_warmup_mcmc`, `cooperative_warmup_mcmc`, `completion_warmup_mcmc`
  and `ContinuousNUTSState` alike — no longer allocates two dense d × d
  matrices. Pathfinder hands Optimization.jl an objective without a
  `hess_prototype`, and OptimizationOptimJL wraps L-BFGS in an
  `Optim.TwiceDifferentiable` whose Hessian buffer defaults to dense d × d
  and is copied once (SciML/Optimization.jl#893, closed by a change that
  covers only the constrained path): 2 × d² × 8 bytes a first-order method
  never reads, 20 GB at d = 35,784 (snag `pathfinder-start-ff294a50`,
  reporter NLMEEstimation: one SAEM subject of 35,783 nested random effects).
  WarmupHMC now builds the objective itself (`_pathfinder_objective`) with a
  `Diagonal` Hessian prototype, so the start allocates O(d · history), and the
  trajectory, fit, ELBO and draw are bit-identical to Pathfinder's own builder.
  `test/linear_scaling.jl` records every allocation of a full
  `ContinuousNUTSState` start and refuses any object of d × d size.

## 0.2.7

### Fixed

- A vector `init` at a stationary point of the log density (a mode: a MAP
  estimate, an empirical-Bayes estimate) initializes. L-BFGS declares
  convergence there before its first step, so Pathfinder returned no fit and
  `initialize_mcmc` raised "Pathfinder produced no ELBO estimates" from every
  sampler, `ContinuousNUTSState` included (snag `pathfinder-start-890fde27`,
  reporter NLMEEstimation: its Louis information and `saem(…; η0 = modes)`
  start every subject's chain at its FOCE(I) mode). Pathfinder now runs from
  the start plus a Gaussian jitter (standard deviation 0.05 per coordinate,
  then 1.0), and the chain starts from that run's draw with its metric; the
  same retry serves a finite start from which Pathfinder's first line search
  fails. If no jittered run fits either, the chain starts exactly at the given
  position with a unit diagonal metric, with a warning. A start Pathfinder
  fits is initialized exactly as before, and WarmupHMC's own random starts
  still redraw on a failure.

## 0.2.6

### Fixed

- A vector `init` on a target with a bounded support starts the chain inside
  it. Pathfinder's fit is a Gaussian, so the draw it starts the chain from
  could land where the log density is `-Inf` (or the model answers `NaN`), and
  every sampler then refused a start the caller never chose:
  `ContinuousNUTSState` with "the log density is -Inf at the initial position",
  `adaptive_warmup_mcmc` with DynamicHMC's "Starting point has non-finite
  density." (snag `pathfinder-draw-c1e43cb7`, reporter NLMEEstimation: a SAEM
  conditional whose first random effect is bounded at 0.6 in magnitude; 12 of
  40 seeds on a Gaussian whose mode sits 0.2 SD inside such a bound). The
  initializer now redraws from the same fit, up to ten times, and failing that
  starts at the L-BFGS iterate the fit was made at (then the other iterates,
  from the trajectory's end back to the start), with a warning; the fit's
  covariance gives the first metric either way. A run whose first draw is
  finite is unchanged, draw for draw.

## 0.2.5

### Added

- `reposition!(state::ContinuousNUTSState, position)`: translates the chain to
  a caller-supplied position, moving the mean of its position evidence by the
  same vector and nothing else, so the adapted metric, step size, evidence
  spread, κ fit, counters and random stream carry on and a translated target
  sampled by the translated chain is the same chain (snag
  `continuous-nuts-a09d94e2`, reporter NLMEEstimation: SAEM's mu-referenced
  re-centring shifts each subject's η after every M-step so that φ = Dθ + η
  stays where it was, and under a minibatch replaces an excluded chain by a
  prior draw; a translation of the target leaves the kernel valid). The
  position is copied and not evaluated; the next `continuous_nuts_step`
  evaluates it under its target. Rebuilding the state through
  `init = (; position, squared_scale)` instead restarts the metric evidence
  from the pseudo-count and runs the step-size search again.

## 0.2.4

### Added

- `ContinuousNUTSState` and `continuous_nuts_step`: a NUTS chain for a target
  that changes between transitions, whose diagonal metric and step size keep
  adapting on every transition. `FixedKernelNUTSState` / `fixed_kernel_nuts_step`
  advance a changing target under a kernel learned once, which mixes worse the
  further the target moves from where it was learned (snag
  `continuous-nuts-15212ad7`, reporter NLMEEstimation: SAEM's conditional
  posteriors move at every iteration). The new state starts as
  `adaptive_warmup_mcmc` does (`init` takes every form documented there;
  Pathfinder by default), and each `continuous_nuts_step` feeds every good
  leapfrog leaf of its transition into exponentially forgotten position and
  gradient moments (half-life `half_life` transitions, default 20; the start
  scale enters as `prior_weight` pseudo-states, default 10), takes the Nutpie
  diagonal scale of those moments as the next metric, carries the step size
  through the metric change, and moves it toward `target_acceptance_rate`
  through the cooperative sampler's κ fit over the recent transitions.
  `adapt=false` takes the transition under the current kernel and is the fixed
  kernel's draw. The state is advanced in place and holds O(d) memory; the
  leaves are not stored. `bench/continuous_nuts_saem.jl` compares it with the
  frozen kernel on SAEM-shaped changing targets.

### Changed

- `_fit_log_kappa` (internal) takes the sizes of its two search grids as
  keywords; the cooperative sampler's defaults are unchanged.

## 0.2.3

### Changed

- Every sampler now runs with single-threaded BLAS by default, and gives the
  caller's BLAS thread count back when it returns or throws. A new keyword on
  every entry point (`adaptive_warmup_mcmc`, `resume_warmup_mcmc`,
  `completion_warmup_mcmc`, `cooperative_warmup_mcmc`, `stream_mcmc`,
  `fixed_kernel_nuts_step`), `blas_threads` (default `1`), sets the count;
  `blas_threads = nothing` leaves BLAS untouched, which is the previous
  behaviour. Every leapfrog step takes `dot` products of posterior-length
  vectors, which OpenBLAS runs on all its threads above 10,000 entries; its
  idle workers then busy-wait while the gradient is computed, and under a CPU
  quota or with chains on Julia threads they take the gradient's CPU (snag
  `openblas-threads-2f1bf9e9`). The count is process-global: nested and
  concurrent sampler calls share one setting, and other BLAS work in the same
  process runs single-threaded while a sampler runs. A fixed seed now
  reproduces its draws without the caller setting BLAS threads.

## 0.2.2

The first patch bump under the per-landing version policy: a landing that adds
or changes public API bumps the patch version, so a dependant can state it as
its `[compat]` floor. 0.2.2 also contains everything listed under 1.0.0 below,
which is written against 0.2.1.

### Changed

- `completion_warmup_mcmc` no longer admits a chain merely because it reached
  `n_draws`. A chain whose step size collapsed, or whose transitions diverge,
  takes short, cheap trajectories and can finish before every healthy chain,
  and the quorum kept it. Such a chain is now left out as `:stuck`: it does not
  count toward `min_completed`, so the quorum waits for chains that pass. Two
  new keywords set the checks: `max_admitted_divergent_fraction` (default
  `0.1`) and `stuck_stepsize_ratio` (default `10`, against the median latest
  step size of the sibling chains that are keeping draws). `completion` reports
  `stuck_chain_indices`, `n_stuck` and both thresholds, and each chain's
  `stepsize`, `reference_stepsize`, `divergent_fraction` and `stuck_reason`; its
  `schema_version` is now 3. A finished run recorded before this change reopens
  as recorded.

## 1.0.0 — unreleased

First release with a stated compatibility contract. The code has been usable for
a long time; what 1.0 adds is a promise about which parts of it will not move.

### The contract

- **Semantic versioning now covers** the exported names, the keywords
  `adaptive_warmup_mcmc` accepts, and the field names *and order* of the
  `NamedTuple` it returns. Stated in full under
  [What semver covers](https://nsiccha.github.io/WarmupHMC.jl/dev/api#What-semver-covers),
  and enforced by `test/public_api.jl`, which pins each of them against a
  literal list — deliberately literal, so that changing the public surface
  requires editing the test that describes it.
- **It deliberately does not cover the numbers.** Draws, step sizes and the
  adaptation path change whenever the sampler improves: a minor release may
  return different draws for the same seed. Anything that needs bit-stability
  should pin an exact version.
- Non-exported names are not covered, including those that appear in the API
  reference. They are listed there because the exported docstrings link to them
  — a consequence of `checkdocs = :exports`, not a promise.

### What 0.2.1 actually was

Worth stating before the delta, because it decides how to read it: 0.2.1's
`src/WarmupHMC.jl` **commented out most of its own `include` lines**. Twelve
files sat in `src/` without being loaded — the reparametrization machinery, the
recorder, the cooperative sampler, the NUTS implementation. Four were live:
`MatrixExpressions.jl`, `WrappedLogDensityProblems.jl`, `adaptive_warmup_mcmc.jl`
and `progress.jl`. 1.0.0 loads every file in `src/` and comments out none.

So the honest reading of everything below is that most of it is not a
modification of code a 0.2.1 user was running — it is code that was dark.

### Added since 0.2.1

0.2.1 exported a single name, `adaptive_warmup_mcmc`. Everything below is new
public surface since then; `README.md` lists what the total now is, and
`test/public_api.jl` is what enforces it.

- `cooperative_warmup_mcmc` — multi-chain sampler that pools every chain's
  warm-up evidence through soft clusters, from one seed RNG, with a returned
  `stop_reason`, a stable `chain_index` in results, and write-once
  `run_manifest.json` / `run_summary.json`. It replaced, before any release, a
  scheduler that parked chains and the separate `clustered_warmup_mcmc`, which
  is gone.
- `resume_warmup_mcmc` — byte-identical resume from an on-disk checkpoint.
  **Added and deprecated within this same window**: `resume=true` on the
  samplers themselves supersedes it. It ships exported and documented, carrying
  a deprecation warning, so 1.0's compatibility promise covers it — that is why
  it is listed rather than quietly dropped.
- `CandidateScoringPlan` — steers online candidate adaptation.
- `WindowSelectionPlan` — replaces the candidate grid with a user rule that
  chooses the controls at every restarting window from `recording_target`
  equally weighted states: the retained pool, or a weight-proportional sample
  of the window's NUTS leaves. It also adapts reparametrizers that are not an
  `IndexedReparametrization`, through a small controls interface
  (`reparam_controls`, `restore_reparam_controls!`,
  `snapshot_reparametrization`).
- The reparametrization types `ReparametrizedProblem`,
  `IndexedReparametrization`, `PartiallyCentered` and `Reparametrization`.
- **On-disk checkpointing** across all three samplers, on a shared contract:
  `checkpoint_dir`, `resume`, `overwrite`, plus an observational `callback` at
  window boundaries. Checkpoints are written atomically, hold pure sampler
  state, and keep the draws a restart would otherwise discard. A payload's
  positions are in the sampler's working frame, and `WarmupHMC.back_transform`
  maps them into the model's own — so a consumer can materialize a running
  reparametrized fit's partial results, which previously had no entry point.
- **Keyword validation.** Unknown keywords raise `ArgumentError` instead of
  being silently forwarded and ignored.
- **A divergence gate on the window that ends the run** (`max_divergent_fraction`,
  default `0.5`). A run ends as soon as its retained draws reach `n_draws`,
  without the restart test on that window. A chain that had moved on from the
  region its kernel was adapted in could therefore return mostly divergent draws.
  When more than that fraction of the retained draws diverged, warm-up now
  restarts where the chain is instead. It does so at most twice per run, then
  returns the draws with a warning, because rerunning is the caller's job.
- Online estimators for the linear restart source and for nonlinear leaf
  evidence; NUTS leaves weighted by proposal probability.

### Changed

- **Neither of 0.2.1's package extensions survives; one new one is added.**
  0.2.1 carried two (`SerializationExt` on `Serialization`, `TermExt` on
  `Term`). In 1.0.0 `Serialization` is a plain dependency and `Term` is gone.
  The new `WarmupHMCEnzymeExt` on `Enzyme` changes no API (`b14ee88`): with a
  reverse-mode `AutoEnzyme` backend and an `IndexedReparametrization` it
  differentiates the reparametrization pair by pair instead of in one pass,
  which removes a per-accessor-call allocation from every gradient and every
  window-end transport on accessors that read shared mutable state. The
  gradient agrees with the one-pass one to rounding.
- **Progress reporting moved to `Treebars`** (from `Term`), which is what
  renders the tree-shaped progress bar.
- **`DifferentiationInterface` is a hard dependency** — new in this window,
  not a promoted extension. `InverseFunctions` was added; `StatsBase` dropped.
- **Minimum Julia is 1.10** (was 1.9), and every dependency now carries a
  `[compat]` bound.
- The multi-chain method gives every chain its own log-density problem.

### Fixed — in code 0.2.1 actually loaded

Only three, and the scope is deliberate: a fix to a file 0.2.1 never `include`d
could not have affected anyone running 0.2.1, and listing it here would imply
otherwise.

- **Pathfinder initialization uses the supplied gradient** (`0ccdcec`).
  Optimization's default `AutoForwardDiff` path was synthesizing its own
  gradient and calling `logdensity` with `Dual`-valued parameters, which
  native-backed targets such as BridgeStan cannot accept. Now passes
  `NoAD()` and the target's own `logdensity_and_gradient`.
- **Pathfinder initialization survives a trajectory its fit cannot
  factorize** (`c1750fd`). On a log density with a kink at its mode, L-BFGS
  ends on the kink, and Pathfinder's inverse-Hessian fit throws a
  `PosDefException`. A vector `init` then ended the sampler call, and a random
  start could use up all ten retries. The initializer now refits on the
  longest prefix of the trajectory that factorizes, with a warning; a run that
  Pathfinder completes is unchanged.
- **`AbstractMatrixExpression` has structural `hash`/`isequal`/`==`**
  (`3b3c05d`). These are matrix-free operators: they subtype `AbstractMatrix`
  for `mul!`/`ldiv!` but define no `getindex`, so Base's generic fallbacks
  iterated via `getindex` and threw `CanonicalIndexError` the moment one became
  a `Dict` key.

Everything else repaired during this window — the draw back-transform direction,
joint halo transport, the halo recording rate, pooled joint ESS — was in code
0.2.1 did not load. Those are in the git history, not here.

### Evidence

Every performance claim in the documentation is rendered at build time from a
checked-in JSON file under `docs/benchmark/results/`; none is typed in. The
cross-sampler comparison behind the README's "faster than standard methods"
sentence is
[WarmupHMC vs other samplers](https://nsiccha.github.io/WarmupHMC.jl/dev/sampler-comparison),
which counts its own verdict from the rows — including the finding that the
per-gradient verdict reproduces across repeated runs and the wall-clock one does
not. See [Evidence](https://nsiccha.github.io/WarmupHMC.jl/dev/evidence) for the
full artifact index.

**No page in this documentation measures correctness of the draws.** The
comparison is an efficiency measurement, and says so before its own tables.
