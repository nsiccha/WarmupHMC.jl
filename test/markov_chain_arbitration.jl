# Snag markovchain-leve-166430a8 (decision 0n43kfp, option "fixed controls by
# default, scale-dependent chains only with scale_centering = true"): every
# MarkovChain is checked as a whole against its exact endpoints and its
# shares refitted in its chosen frame's units, and `scale_centering = true` lets
# a chain's controls follow its sampled scale.

@testmodule ChainArbitrationFixtures begin
using LogDensityProblems, Random, LinearAlgebra, Statistics
using WarmupHMC
using DifferentiationInterface: AutoEnzyme
import Enzyme
export LevelWalk, level_chain, prior_draws, conditional_draws, frame_pool, coupling

# Absolute levels L_1..L_T of a stationary AR(1) series around the level `mu`
# with persistence `rho` and innovation scale q:
#     L_1 ~ N(mu, q / sqrt(1 - rho^2)),  L_t ~ N(rho L_{t-1} + (1 - rho) mu, q),
# observed as y_t ~ N(L_t, sigma) where `observed[t]`. Coordinates: the levels
# (1:T), log q (T + 1, prior N(log_q0, s_q)), mu (T + 2, prior N(mu0, s_mu)) and
# `extra` independent standard normal coordinates no map touches.
struct LevelWalk
    y::Vector{Float64}
    observed::BitVector
    sigma::Float64
    rho::Float64
    log_q0::Float64
    s_q::Float64
    mu0::Float64
    s_mu::Float64
    extra::Int
end
LevelWalk(y, observed, sigma, rho, log_q0, s_q, mu0, s_mu) =
    LevelWalk(y, observed, sigma, rho, log_q0, s_q, mu0, s_mu, 0)
LogDensityProblems.dimension(m::LevelWalk) = length(m.y) + 2 + m.extra
LogDensityProblems.capabilities(::Type{LevelWalk}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(m::LevelWalk, x) = first(LogDensityProblems.logdensity_and_gradient(m, x))
function LogDensityProblems.logdensity_and_gradient(m::LevelWalk, x)
    T = length(m.y)
    L = x[1:T]
    lq, mu = x[T+1], x[T+2]
    q = exp(lq)
    s1 = q / sqrt(1 - m.rho^2)
    e = similar(L)
    e[1] = (L[1] - mu) / s1
    for t in 2:T
        e[t] = (L[t] - m.rho * L[t-1] - (1 - m.rho) * mu) / q
    end
    r = m.observed .* (m.y .- L) ./ m.sigma
    z = view(x, T+3:T+2+m.extra)
    lp = -sum(abs2, e) / 2 - T * lq - sum(abs2, r) / 2 -
         (lq - m.log_q0)^2 / (2 * m.s_q^2) - (mu - m.mu0)^2 / (2 * m.s_mu^2) - sum(abs2, z) / 2
    g = zeros(T + 2 + m.extra)
    g[T+3:end] .= .-z
    g[1] -= e[1] / s1
    g[T+2] += e[1] / s1
    for t in 2:T
        g[t] -= e[t] / q
        g[t-1] += m.rho * e[t] / q
        g[T+2] += (1 - m.rho) * e[t] / q
    end
    g[1:T] .+= r ./ m.sigma
    g[T+1] = sum(abs2, e) - T - (lq - m.log_q0) / m.s_q^2
    g[T+2] -= (mu - m.mu0) / m.s_mu^2
    lp, g
end
# The level frame BRM builds: a chain on the levels located at the sampled mean.
function level_chain(m::LevelWalk; kw...)
    T = length(m.y)
    rho = m.rho
    MarkovChain(1:T; coefficient=rho, drift=x -> (1 - rho) * x[T+2], initial=x -> x[T+2],
                log_scale=x -> [x[T+1] - log1p(-rho^2) / 2; fill(x[T+1], T - 1)], kw...)
end

# Exact prior draws (model frame), the posterior when nothing is observed.
function prior_draws(m::LevelWalk, n; rng=Xoshiro(1))
    T = length(m.y)
    X = zeros(T + 2 + m.extra, n)
    for k in 1:n
        lq = m.log_q0 + m.s_q * randn(rng)
        mu = m.mu0 + m.s_mu * randn(rng)
        q = exp(lq)
        X[T+3:end, k] .= randn(rng, m.extra)
        L = zeros(T)
        L[1] = mu + q / sqrt(1 - m.rho^2) * randn(rng)
        for t in 2:T
            L[t] = m.rho * L[t-1] + (1 - m.rho) * mu + q * randn(rng)
        end
        X[1:T+2, k] = [L; lq; mu]
    end
    X
end
# Draws of the levels from their exact Gaussian conditional given (log q, mu),
# with (log q, mu) drawn from their priors (dense, small T only). The levels'
# conditional, and so every state's gradient, is the posterior's.
function conditional_draws(m::LevelWalk, n; rng=Xoshiro(1))
    T = length(m.y)
    X = zeros(T + 2 + m.extra, n)
    D = Matrix(Bidiagonal(ones(T), fill(-m.rho, T - 1), :L))
    for k in 1:n
        lq = m.log_q0 + m.s_q * randn(rng)
        mu = m.mu0 + m.s_mu * randn(rng)
        q = exp(lq)
        prec = fill(q^-2, T)
        prec[1] = (1 - m.rho^2) / q^2
        Q = D' * Diagonal(prec) * D + Diagonal(m.observed ./ m.sigma^2)
        F = cholesky(Symmetric(Q))
        b = D' * (prec .* [mu; fill((1 - m.rho) * mu, T - 1)]) .+ m.observed .* m.y ./ m.sigma^2
        X[:, k] = [F \ b .+ (F.U \ randn(rng, T)); lq; mu; randn(rng, m.extra)]
    end
    X
end
# Model-frame draws moved into `ir`'s source frame, with their gradients there.
function frame_pool(ir, m, X)
    rp = ReparametrizedProblem(ir, m, AutoEnzyme())
    P = reduce(hcat, [WarmupHMC._inverse_with_logabsdet_jacobian(ir, c)[2] for c in eachcol(X)])
    G = reduce(hcat, [last(LogDensityProblems.logdensity_and_gradient(rp, c)) for c in eachcol(P)])
    P, G
end
# The mean, over the chain's states, of the share of each source coordinate's
# variance that log q explains (squared correlation).
coupling(P, T) = mean(cor(P[t, :], P[T+1, :])^2 for t in 1:T)
end

@testitem "a chain that follows its scale asks for the Enzyme repair" setup=[ChainArbitrationFixtures] begin
    using Test, WarmupHMC, Random
    using DifferentiationInterface, Enzyme
    const W = WarmupHMC

    # Reverse must not write into the chain's `Const` controls (Enzyme snag
    # `reverse-writes-i-948aad77`); dogfood from 5296a321 carries the repair.
    repaired = VERSION >= v"1.12" || isdefined(Enzyme, :has_dogfood_repair) &&
        Enzyme.has_dogfood_repair(:boxed_constant_argument_slot)
    @test include("scale_chains_refused.jl") == !repaired
    @test isnothing(W._unsafe_scale_dependent_chains(nothing))

    struct UnsafeBackend end
    W._unsafe_scale_dependent_chains(::UnsafeBackend) = "The test backend is unsafe."
    T = 4
    m = LevelWalk(zeros(T), trues(T), 0.1, 0.7, log(0.1), 1.2, 0.0, 1.0)
    map_of(; kw...) = IndexedReparametrization([]; chains=[level_chain(m; kw...)])
    message(f) = try
        f()
        ""
    catch e
        e isa ArgumentError ? e.msg : rethrow()
    end
    backend = repaired ? UnsafeBackend() : AutoEnzyme()
    for ir in (map_of(; midpoint=Inf), OrderedReparametrization(map_of(; midpoint=0.0)))
        text = message(() -> ReparametrizedProblem(ir, m, backend))
        @test occursin("`midpoint` and `kappa`", text) && occursin("5296a321", text)
        # Without a gradient of WarmupHMC's there is nothing to refuse.
        @test ReparametrizedProblem(ir, m) isa ReparametrizedProblem
    end
    # A chain with constant controls is differentiated by any backend, and only
    # `scale_centering = true` widens it.
    constant = ReparametrizedProblem(map_of(), m, backend)
    @test occursin("scale_centering = true", message(() -> adaptive_warmup_mcmc(
        Xoshiro(1), constant; n_draws=10, scale_centering=true)))
end

@testitem "MarkovChain scale-dependent controls: map, inverse, gradient, transport and controls" setup=[WarmupHMCSharedFixtures, MarkovChainFixtures, ChainArbitrationFixtures] skip=include("scale_chains_refused.jl") begin
    using Test, WarmupHMC, Random, LinearAlgebra
    using LogDensityProblems
    using DifferentiationInterface, Enzyme
    const LDP = LogDensityProblems
    logistic(z) = 1 / (1 + exp(-z))
    const W = WarmupHMC
    # One frame read by all four accessors of a walk, its coefficient read off
    # `x`, as a fitted autoregressive coefficient is.
    struct SharedWalkFrame
        T::Int
    end
    function (f::SharedWalkFrame)(z)
        T = f.T
        rho = 0.2 + 0.6 / (1 + exp(-z[T+3]))
        log_scale = fill(z[T+1], T)
        log_scale[1] = z[T+1] - log1p(-rho^2) / 2
        (; initial=z[T+2], drift=(1 - rho) * z[T+2], coefficient=rho, log_scale)
    end

    T = 8
    walk(; kw...) = MarkovChain(1:T; log_scale=x -> x[T+1], coefficient=0.9,
                                drift=x -> 0.1 * x[T+2], initial=x -> x[T+2], kw...)
    midpoints = [Inf, -0.5, 0.3, Inf, 1.2, -1.0, 0.0, 2.0]
    kappas = [0.0, 0.7, -0.4, 0.0, 1.1, 0.2, -0.3, 0.5]
    curved() = walk(; phi=[0.4; ones(T - 1)], c=[0.6; zeros(T - 1)], midpoint=midpoints, kappa=kappas)
    x = 0.5 .* randn(Xoshiro(3), T + 2)

    @testset "construction" begin
        @test_throws ArgumentError walk(; kappa=0.5)
        @test_throws ArgumentError walk(; midpoint=NaN)
        @test_throws ArgumentError walk(; midpoint=-Inf)
        @test_throws ArgumentError walk(; midpoint=0.0, kappa=Inf)
        @test_throws DimensionMismatch walk(; midpoint=[0.0, 1.0])
        @test_throws ArgumentError MarkovChain(1:T; log_scale=0.0, reference=2, midpoint=0.0)
        @test isnothing(walk().curves)
        chain = walk(; midpoint=Inf)
        @test chain.curves.midpoint == fill(Inf, T) && chain.curves.kappa == zeros(T)
        @test W._is_identity(chain)
        @test !W._is_identity(walk(; midpoint=Inf, kappa=0.1))
    end

    @testset "a midpoint of Inf is the constant rule" begin
        phi, c = rand(Xoshiro(5), T), rand(Xoshiro(6), T)
        plain = IndexedReparametrization([]; chains=[walk(; phi, c)])
        constant = IndexedReparametrization([]; chains=[walk(; phi, c, midpoint=Inf)])
        @test constant(x) == plain(x)
        y = last(plain(x))
        @test W._inverse_with_logabsdet_jacobian(constant, y) == W._inverse_with_logabsdet_jacobian(plain, y)
    end

    @testset "the map and its inverse" begin
        ir = IndexedReparametrization([]; chains=[curved()])
        ljac, y = ir(x)
        back_ljac, back = W._inverse_with_logabsdet_jacobian(ir, y)
        @test back ≈ x atol = 1e-12
        @test ljac + back_ljac ≈ 0 atol = 1e-12
        # A scale-dependent state is the Gaussian conditional standardization.
        q, mu = exp(x[T+1]), x[T+2]
        expected_ljac = (1 - 0.6) * x[T+1]
        for t in 2:T
            m = 0.9 * y[t-1] + 0.1 * mu
            isfinite(midpoints[t]) || (@test y[t] ≈ m + x[t] * q; expected_ljac += x[T+1]; continue)
            f = logistic(2 * (midpoints[t] - x[T+1]))
            @test f ≈ 1 / (1 + (q / exp(midpoints[t]))^2)
            @test y[t] ≈ f * m + (1 - f) * kappas[t] + x[t] * q * sqrt(f)
            expected_ljac += x[T+1] + log(f) / 2
        end
        @test y[1] ≈ 0.4 * mu + x[1] * q^0.4
        @test ljac ≈ expected_ljac
        # With an offset, the location is relative to the reading's offset.
        offset = IndexedReparametrization([]; chains=[walk(; offset=x -> x[T+2], phi=1.0, c=0.0,
                                                          midpoint=0.1, kappa=0.4)])
        _, z = offset(x)
        f = logistic(2 * (0.1 - x[T+1]))
        m = 0.9 * z[1] + 0.1 * mu
        @test z[2] + mu ≈ f * (m + mu) + (1 - f) * 0.4 + x[2] * q * sqrt(f)
        back_ljac, back = W._inverse_with_logabsdet_jacobian(offset, z)
        @test back ≈ x atol = 1e-12
    end

    @testset "the gradient" begin
        problem = Smooth(T + 2)
        ir = IndexedReparametrization([]; chains=[curved()])
        rp = ReparametrizedProblem(ir, problem, AutoEnzyme())
        lp, g = LDP.logdensity_and_gradient(rp, x)
        @test lp ≈ LDP.logdensity(rp, x)
        @test g ≈ fd_gradient(z -> LDP.logdensity(rp, z), x) rtol = 1e-6
        y = last(ir(x))
        g_y = last(LDP.logdensity_and_gradient(problem, y))
        generic = invoke(W._reparam_gradient, Tuple{Any,Any,Any,Any,Any}, AutoEnzyme(), ir, x, y, g_y)
        @test W._reparam_gradient(AutoEnzyme(), ir, x, y, g_y) ≈ generic atol = 1e-12
    end

    @testset "the window-end transport" begin
        problem = Smooth(T + 2)
        old = IndexedReparametrization([]; chains=[walk(; phi=0.5, c=0.5)])
        new = IndexedReparametrization([]; chains=[curved()])
        g_old = last(LDP.logdensity_and_gradient(ReparametrizedProblem(old, problem, AutoEnzyme()), x))
        x_new, model = similar(x), similar(x)
        W._transport_position!(x_new, model, new, old, x)
        @test last(new(x_new)) ≈ last(old(x)) atol = 1e-12
        enzyme = W._transport_gradient_method(AutoEnzyme(), new, old, copy(x_new), copy(g_old))
        g1 = similar(x)
        enzyme(g1, copy(x_new), copy(g_old))
        direct = last(LDP.logdensity_and_gradient(ReparametrizedProblem(new, problem, AutoEnzyme()), x_new))
        @test g1 ≈ direct atol = 1e-10
        # Moving pool columns into the new controls agrees with the transport.
        positions, gradients = reshape(copy(x), :, 1), reshape(copy(g_old), :, 1)
        moving = walk(; phi=0.5, c=0.5, midpoint=Inf)
        before = W._copied_controls(moving)
        W._restore_chain!(moving, W._copied_controls(curved()))
        W._move_chain_columns!(moving, before, positions, gradients)
        @test positions[1:T, 1] ≈ x_new[1:T] atol = 1e-12
        @test gradients[1:T, 1] ≈ g1[1:T] atol = 1e-10
    end

    @testset "a gradient leaves the chain's controls unchanged" begin
        # Every reverse call takes the chain as `Enzyme.Const`, so none may change
        # its controls, and the map at a point is the same before and after a
        # gradient there.
        frame = SharedWalkFrame(T)
        shared(; kw...) = MarkovChain(1:T; initial=SharedAccessor(frame, :initial),
            drift=SharedAccessor(frame, :drift), coefficient=SharedAccessor(frame, :coefficient),
            log_scale=SharedAccessor(frame, :log_scale), kw...)
        fitted() = shared(; phi=[0.4; ones(T - 1)], c=[0.6; zeros(T - 1)], midpoint=midpoints,
                          kappa=kappas)
        z = 0.5 .* randn(Xoshiro(4), T + 3)
        problem = Smooth(T + 3)
        unchanged(chain, before) = W._copied_controls(chain) == before
        for ordered in (false, true)
            chain = fitted()
            indexed = IndexedReparametrization([]; chains=[chain])
            ir = ordered ? OrderedReparametrization(indexed) : indexed
            before = W._copied_controls(chain)
            rp = ReparametrizedProblem(ir, problem, AutoEnzyme())
            lp = LDP.logdensity(rp, z)
            lp_g, g = LDP.logdensity_and_gradient(rp, z)
            @test unchanged(chain, before)
            @test LDP.logdensity(rp, z) == lp == lp_g
            @test g ≈ fd_gradient(u -> LDP.logdensity(rp, u), z) rtol = 1e-6
        end
        # The window-end transport differentiates the new map and the old inverse.
        old = IndexedReparametrization([]; chains=[shared(; phi=0.5, c=0.5, midpoint=0.4, kappa=0.2)])
        new = IndexedReparametrization([]; chains=[fitted()])
        old_before, new_before = W._copied_controls(only(old.chains)), W._copied_controls(only(new.chains))
        g_old = last(LDP.logdensity_and_gradient(ReparametrizedProblem(old, problem, AutoEnzyme()), z))
        z_new, model = similar(z), similar(z)
        W._transport_position!(z_new, model, new, old, z)
        transport = W._transport_gradient_method(AutoEnzyme(), new, old, copy(z_new), copy(g_old))
        transport(similar(z), copy(z_new), copy(g_old))
        @test unchanged(only(old.chains), old_before) && unchanged(only(new.chains), new_before)
    end

    @testset "controls, snapshots and restore" begin
        ir = IndexedReparametrization([]; chains=[curved()])
        controls = W.reparam_controls(ir).chains[1]
        @test controls.midpoint == midpoints && controls.kappa == kappas
        snap = W.snapshot_reparametrization(ir)
        snap.chains[1].curves.midpoint .= 0.0
        @test ir.chains[1].curves.midpoint == midpoints
        W._restore_reparametrization!(snap, ir)
        @test snap.chains[1].curves == ir.chains[1].curves
        # Restored onto a chain built with midpoints, the map is the same.
        fresh = IndexedReparametrization([]; chains=[walk(; midpoint=Inf)])
        W.restore_reparam_controls!(fresh, W.reparam_controls(ir))
        @test fresh(x) == ir(x)
        # A chain built without them refuses scale-dependent controls, with the fix.
        err = try
            W.restore_reparam_controls!(IndexedReparametrization([]; chains=[walk()]), W.reparam_controls(ir))
            nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("midpoint = controls.midpoint", err.msg)
        # A chain whose states all hold constants records what a plain chain does,
        # and plain controls restore onto a chain that can take midpoints.
        constant = IndexedReparametrization([]; chains=[walk(; phi=0.3, midpoint=Inf)])
        @test keys(W.reparam_controls(constant).chains[1]) == (:states, :phi, :c)
        W.restore_reparam_controls!(fresh, W.reparam_controls(IndexedReparametrization([]; chains=[walk(; phi=0.3)])))
        @test fresh.chains[1].curves.midpoint == fill(Inf, T) && fresh(x) == constant(x)
    end
end

@testitem "MarkovChain arbitration: a prior-dominated level walk moves to its innovation" setup=[ChainArbitrationFixtures] begin
    using Test, WarmupHMC, Random, Statistics
    using DifferentiationInterface, Enzyme
    const W = WarmupHMC

    # Nothing observed, a level far from zero (0.75) and a scale whose posterior
    # spans orders of magnitude: the reporter's weak factor without its data. The
    # per-state choice a window can make here, shares near 0.9 at an
    # intermediate scale exponent, keeps (1 - phi) * 0.75 / q^(1 - c) in every
    # coordinate.
    T = 30
    m = LevelWalk(zeros(T), falses(T), 1.0, 0.7, -4.0, 1.0, 0.75, 0.02)
    X = prior_draws(m, 1000; rng=Xoshiro(7))
    chosen = IndexedReparametrization([]; chains=[level_chain(m; phi=0.9, c=0.5)])
    P, G = frame_pool(chosen, m, X)
    @test coupling(P, T) > 0.3
    lpdf = ReparametrizedProblem(chosen, m, AutoEnzyme())
    old = W.snapshot_reparametrization(chosen)
    W._arbitrate_blocks!(lpdf, old, P, G)
    chain = W.reparametrizer(lpdf).chains[1]
    @test chain.phi == ones(T) && chain.c == zeros(T)
    innovation, _ = frame_pool(W.reparametrizer(lpdf), m, X)
    @test coupling(innovation, T) < 0.01
    # The innovation is not re-decided away once the chain is there.
    W._arbitrate_blocks!(lpdf, W.snapshot_reparametrization(W.reparametrizer(lpdf)),
                         frame_pool(W.reparametrizer(lpdf), m, X)...)
    @test chain.phi == ones(T) && chain.c == zeros(T)
    # A CandidateScoringPlan keeps its own choice.
    plan = CandidateScoringPlan((x, g) -> nothing, (pair_index, candidate, frame) -> nothing)
    planned = ReparametrizedProblem(IndexedReparametrization([]; chains=[level_chain(m; phi=0.9, c=0.5)]),
                                    m, AutoEnzyme(); scoring_plan=plan)
    W._arbitrate_blocks!(planned, old, P, G)
    @test W.reparametrizer(planned).chains[1].phi == fill(0.9, T)
    # The same chain among 1500 coordinates it does not touch: each adds a term of
    # at least 1 to every trial, and over the whole frame they dilute the chain's
    # misfit below the margin. The trials are compared over the coordinates they
    # change.
    wide = LevelWalk(zeros(T), falses(T), 1.0, 0.7, -4.0, 1.0, 0.75, 0.02, 1500)
    Xw = prior_draws(wide, 1000; rng=Xoshiro(7))
    among = IndexedReparametrization([]; chains=[level_chain(wide; phi=0.9, c=0.5)])
    Pw, Gw = frame_pool(among, wide, Xw)
    lw = ReparametrizedProblem(among, wide, AutoEnzyme())
    learned = W._frame_fit_loss(Pw, Gw)
    moved = IndexedReparametrization([]; chains=[level_chain(wide; phi=1.0, c=0.0)])
    best = W._frame_fit_loss(frame_pool(moved, wide, Xw)...)
    @test best * W._BLOCK_ARBITRATION_MARGIN > learned
    W._arbitrate_blocks!(lw, W.snapshot_reparametrization(among), Pw, Gw)
    @test W.reparametrizer(lw).chains[1].phi == ones(T) && W.reparametrizer(lw).chains[1].c == zeros(T)
    # The comparison set: a coordinate no trial changes, measurable or not, is left
    # out; the margin applies to the rest.
    @test W._chain_choice([[1.5, 2.0], [1.2, 2.0]]) == 2
    @test W._chain_choice([[1.5, Inf], [1.2, Inf]]) == 2
    @test W._chain_choice([[1.25, 2.0], [1.2, 2.0]]) == 1
    @test W._chain_choice([[Inf, 2.0], [1.2, 2.0], [1.1, Inf]]) == 2
    @test W._chain_choice([[1.5, 2.0]]) == 1
end

@testitem "MarkovChain arbitration: an observed level walk keeps its state frame" setup=[ChainArbitrationFixtures] begin
    using Test, WarmupHMC, Random, Statistics
    using DifferentiationInterface, Enzyme
    const W = WarmupHMC

    # Every level observed far more precisely than the walk's own scale: the
    # states, as the readings see them, are nearly independent, and the
    # innovations are strongly correlated.
    T = 30
    truth = 0.75 .+ 0.25 .* cumsum(randn(Xoshiro(2), T)) ./ 3
    y = truth .+ 0.02 .* randn(Xoshiro(3), T)
    m = LevelWalk(y, trues(T), 0.02, 0.93, log(0.25), 0.1, 0.75, 0.05)
    X = conditional_draws(m, 1000; rng=Xoshiro(8))
    chosen = IndexedReparametrization([]; chains=[level_chain(m)])
    P, G = frame_pool(chosen, m, X)
    lpdf = ReparametrizedProblem(chosen, m, AutoEnzyme())
    W._arbitrate_blocks!(lpdf, W.snapshot_reparametrization(chosen), P, G)
    chain = W.reparametrizer(lpdf).chains[1]
    @test chain.phi == zeros(T) && chain.c == ones(T)
    # From its innovation it moves to the state the readings see.
    innovation = IndexedReparametrization([]; chains=[level_chain(m; phi=1.0, c=0.0)])
    lpdf = ReparametrizedProblem(innovation, m, AutoEnzyme())
    W._arbitrate_blocks!(lpdf, W.snapshot_reparametrization(innovation), frame_pool(innovation, m, X)...)
    @test W.reparametrizer(lpdf).chains[1].phi == zeros(T)
end

@testitem "MarkovChain scale-dependent selection follows the scale" setup=[ChainArbitrationFixtures] skip=include("scale_chains_refused.jl") begin
    using Test, WarmupHMC, Random, Statistics
    using DifferentiationInterface, Enzyme
    const W = WarmupHMC

    # Observed with precision 1 / 0.1^2 while q ranges over orders of magnitude
    # around 0.1: the Gaussian conditional's share is 1 / (1 + (q / 0.1)^2), the
    # innovation where q is small and the reading where it is large. No constant
    # share and scale fit both ends.
    T = 20
    y = 0.75 .+ 0.05 .* randn(Xoshiro(4), T)
    m = LevelWalk(y, trues(T), 0.1, 0.7, log(0.1), 1.2, 0.75, 0.05)
    X = conditional_draws(m, 2000; rng=Xoshiro(9))
    constant = IndexedReparametrization([]; chains=[level_chain(m)])
    curved = IndexedReparametrization([]; chains=[level_chain(m; midpoint=Inf)])
    for ir in (constant, curved)
        P, G = frame_pool(ir, m, X)
        W.optimize!(ir, P, G)
    end
    @test isnothing(constant.chains[1].curves)
    k = curved.chains[1].curves
    # Every state takes a midpoint, near log 0.1 = -2.3, where the observations'
    # precision meets the walk's, and a location near the observed level.
    @test all(isfinite, k.midpoint)
    @test all(abs.(k.midpoint .- log(0.1)) .< 1.0)
    @test curved.chains[1].phi == ones(T) && curved.chains[1].c == zeros(T)
    @test mean(abs.(k.kappa[2:T] .- 0.75)) < 0.2
    # Its coordinates follow the scale less than the constant choice's.
    @test coupling(first(frame_pool(curved, m, X)), T) < coupling(first(frame_pool(constant, m, X)), T)
    # The retrospective rows list the midpoints with their locations.
    rp = ReparametrizedProblem(IndexedReparametrization([]; chains=[level_chain(m; midpoint=Inf)]),
                               m, AutoEnzyme())
    rows = candidate_scoring_losses(rp, frame_pool(rp.reparametrizer, m, X)...)
    curve_rows = filter(r -> r.candidate isa NamedTuple, rows)
    @test length(curve_rows) == 11 * T && length(rows) == 22 * T
    @test all(r -> keys(r.candidate) == (:midpoint, :kappa) && r.phi == 1.0, curve_rows)
end

@testitem "scale_centering = true: a Markov chain follows its scale, the default never does" setup=[ChainArbitrationFixtures] skip=include("scale_chains_refused.jl") begin
    using Test, WarmupHMC, Random, Statistics
    using DifferentiationInterface, Enzyme
    const W = WarmupHMC

    T = 20
    y = 0.75 .+ 0.05 .* randn(Xoshiro(4), T)
    m = LevelWalk(y, trues(T), 0.1, 0.7, log(0.1), 1.2, 0.75, 0.05)
    rp() = ReparametrizedProblem(IndexedReparametrization([]; chains=[level_chain(m)]), m, AutoEnzyme())
    caller = rp()
    r = adaptive_warmup_mcmc(Xoshiro(1), caller; n_draws=200, scale_centering=true)
    @test size(r.posterior_position) == (T + 2, 200)
    @test isnothing(W.reparametrizer(caller).chains[1].curves)
    @test W.reparametrizer(caller).chains[1].phi == zeros(T)
    selected = r.selected_centering.chains[1]
    @test haskey(selected, :midpoint) && count(isfinite, selected.midpoint) > T ÷ 2
    # The selected frame is rebuilt from the record on a chain built with midpoints.
    rebuilt = IndexedReparametrization([]; chains=[level_chain(m; midpoint=Inf)])
    W.restore_reparam_controls!(rebuilt, r.selected_centering)
    @test rebuilt.chains[1].curves.midpoint == selected.midpoint
    @test_throws ArgumentError W.restore_reparam_controls!(W.reparametrizer(rp()), r.selected_centering)
    # With a `CandidateScoringPlan` a chain places its midpoints on the window's own
    # evidence: it needs no earlier restarting window and no plan callback.
    scored = Ref(0)
    plan = CandidateScoringPlan((ir, q, g) -> nothing, (frame, j, i, r, c) -> (scored[] += 1; nothing))
    planned = ReparametrizedProblem(IndexedReparametrization([]; chains=[level_chain(m)]), m,
                                    AutoEnzyme(); scoring_plan=plan)
    p = adaptive_warmup_mcmc(Xoshiro(1), planned; n_draws=200, scale_centering=true)
    @test size(p.posterior_position) == (T + 2, 200) && scored[] == 0
    @test count(isfinite, p.selected_centering.chains[1].midpoint) > T ÷ 2
    @test isnothing(W.reparametrizer(planned).chains[1].curves)
    # Default warm-up never scores a scale-dependent candidate.
    d = adaptive_warmup_mcmc(Xoshiro(1), rp(); n_draws=100)
    @test size(d.posterior_position, 2) == 100
    # A chain with a constant log-scale or a reference is not widened, and a map
    # with nothing to widen is refused.
    fixed = MarkovChain(1:T; log_scale=log(0.1), initial=0.75)
    @test isnothing(only(W._scale_centering_chains([fixed])).curves)
    @test W._scale_centering_chains((fixed, level_chain(m))) isa Tuple
    @test only(W._scale_centering_chains([level_chain(m)])).curves isa W.ChainCurves
    @test_throws ArgumentError adaptive_warmup_mcmc(Xoshiro(1),
        ReparametrizedProblem(IndexedReparametrization([]; chains=[fixed]), m, AutoEnzyme());
        n_draws=10, scale_centering=true)
end

@testitem "A chain built with midpoint: default warm-up, checkpoints, resume and fixed controls" setup=[ChainArbitrationFixtures] skip=include("scale_chains_refused.jl") begin
    using Test, WarmupHMC, Random, Statistics, Serialization
    using DifferentiationInterface, Enzyme
    const W = WarmupHMC

    T = 20
    y = 0.75 .+ 0.05 .* randn(Xoshiro(4), T)
    m = LevelWalk(y, trues(T), 0.1, 0.7, log(0.1), 1.2, 0.75, 0.05)
    problem(; kw...) = ReparametrizedProblem(
        IndexedReparametrization([]; chains=[level_chain(m; kw...)]), m, AutoEnzyme())

    dir = mktempdir()
    lpdf = problem(; midpoint=Inf)
    result = adaptive_warmup_mcmc(Xoshiro(3), lpdf; n_draws=200, checkpoint_dir=dir)
    chain = W.reparametrizer(lpdf).chains[1]
    # Default warm-up adapts a chain built with midpoints among them.
    @test count(isfinite, chain.curves.midpoint) > T ÷ 2
    payload = deserialize(joinpath(dir, "cp_latest.jls"))
    controls = payload.reparam_sources.chains[1]
    @test controls.midpoint == chain.curves.midpoint && controls.kappa == chain.curves.kappa
    # The payload's raw draws mapped with its controls are the returned draws,
    # on a map built with midpoints only.
    raw = payload.posterior_position
    @test W.back_transform(payload, problem(; midpoint=Inf), raw) ≈ result.posterior_position
    @test_throws ArgumentError W.back_transform(payload, problem(), raw)
    # Resume restores the scale-dependent controls onto a fresh problem.
    fresh = problem(; midpoint=Inf)
    resumed = adaptive_warmup_mcmc(Xoshiro(99), fresh; n_draws=300, checkpoint_dir=dir, resume=true)
    @test size(resumed.posterior_position, 2) >= 300
    @test all(isfinite, resumed.posterior_position)
    # nonlinear_adapt = false keeps them, and the draws stay in the model frame.
    fixed = problem(; phi=1.0, c=0.0, midpoint=log(0.1), kappa=0.75)
    kept = adaptive_warmup_mcmc(Xoshiro(4), fixed; n_draws=300, nonlinear_adapt=false)
    k = W.reparametrizer(fixed).chains[1].curves
    @test k.midpoint == fill(log(0.1), T) && k.kappa == fill(0.75, T)
    @test abs(mean(kept.posterior_position[T+2, :]) - 0.75) < 0.1
end
