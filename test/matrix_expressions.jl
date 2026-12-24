@testitem "Dense supplied scale preserves its operator" begin
    using Test, WarmupHMC, LinearAlgebra, Serialization
    const WH = WarmupHMC
    # Nontriangular, nonsymmetric and with a negative determinant. Neither a
    # triangular cast nor a covariance Cholesky represents this operator.
    L = [-1.0 0.2 0.3; 0.4 2.0 0.5; 0.6 0.7 3.0]
    x = [0.7, -0.2, 0.5]
    A = WH._initial_supplied_scale(L, 3)
    @test norm(cholesky(Symmetric(L * L')).L * x - L * x) > 0.1
    @test norm(LowerTriangular(L) * x - L * x) > 0.1
    @test size(A) == (3, 3)
    @test A * x == L * x
    @test logabsdet(A) == logabsdet(L)
    @test last(logabsdet(A)) == -1
    for (B, reference) in ((A, L), (A', L'), (WH.MatrixInverse(A), inv(L)),
            (WH.MatrixInverse(A'), inv(L')),
            (WH.MatrixFactorization(A, A'), L * L'))
        @test B * x ≈ reference * x
        @test B \ x ≈ reference \ x
        @test first(logabsdet(B)) ≈ first(logabsdet(reference))
        @test last(logabsdet(B)) == last(logabsdet(reference))
        for operation in (mul!, ldiv!)
            expected = operation === mul! ? reference * x : reference \ x
            y = copy(x)
            @test operation(y, B, y) === y
            @test y ≈ expected
            # The output overlaps the input without being the same view.
            backing = [x; 99.0]
            operation(view(backing, 2:4), B, view(backing, 1:3))
            @test backing[2:4] ≈ expected
        end
    end
    y = copy(x)
    ldiv!(A, y)
    @test y ≈ L \ x
    # A refit applies the factor to the whole halo at once.
    X = [x 2x .- 1 [0.1, 3.0, -2.0] x]
    for (B, reference) in ((A, L), (A', L'))
        @test B * X ≈ reference * X
        @test B \ X ≈ reference \ X
        @test B * view(X, :, 2:3) ≈ reference * X[:, 2:3]
        @test B \ view(X, :, 2:3) ≈ reference \ X[:, 2:3]
    end
    scaled = WH.MatrixFactorization(A, Diagonal([0.5, 1.0, 2.0]))
    @test scaled \ X ≈ (L * Diagonal([0.5, 1.0, 2.0])) \ X
    # Serialization and deepcopy retain cache semantics and dictionary keys.
    io = IOBuffer()
    serialize(io, A)
    seekstart(io)
    restored = deserialize(io)
    for B in (deepcopy(A), restored)
        @test B == A
        @test isequal(B, A)
        @test hash(B) == hash(A)
        @test Dict(A => :owned)[B] === :owned
        @test B * x == L * x
        @test B' \ x ≈ L' \ x
    end
    tasks = [Threads.@spawn begin
        y = copy(x)
        for _ in 1:20
            mul!(y, A, y)
            ldiv!(y, A, y)
        end
        y
    end for _ in 1:8]
    @test all(y -> y ≈ x, fetch.(tasks))
    L .= 0
    @test A * x == restored * x
    @test A' \ x ≈ restored' \ x
    for invalid in (zeros(3, 3), fill(Inf, 3, 3), fill(NaN, 3, 3),
                    ComplexF64[1 0 0; 0 1 0; 0 0 1], "factor")
        @test_throws ArgumentError WH._initial_supplied_scale(invalid, 3)
    end
    @test_throws DimensionMismatch WH._initial_supplied_scale(ones(2, 3), 3)
    for matrix in (Float32[1 2; 3 4], [1 2; 3 4], view([1.0 2; 3 4], :, :))
        B = WH._initial_supplied_scale(matrix, 2)
        @test B * x[1:2] ≈ matrix * x[1:2]
        # The cached LU retains the factor's precision; the dense reference
        # promotes to Float64 before factoring when its right-hand side does.
        @test B' \ x[1:2] ≈ matrix' \ x[1:2] rtol=16eps(float(eltype(matrix)))
    end
end

@testitem "MatrixExpressions" setup=[WarmupHMCSharedFixtures] begin
    using Test, WarmupHMC
    using Random, LinearAlgebra, Statistics
    using LogDensityProblems
    using Pkg, TOML
    using Distributions
    using DifferentiationInterface, Enzyme

# Unit tests for src/MatrixExpressions.jl — matrix-free operators.
#
# These types subtype `AbstractMatrix` for the operator interface
# (`mul!`/`ldiv!`/`adjoint`/`size`) but deliberately define NO `getindex`, so
# any element-indexing op throws. We test the matrix-free methods against dense
# references, plus a regression for the structural `hash`/`isequal`/`==` added
# in commit `3b3c05d` (hashing an operator as a Dict key used to crash).

const MI = WarmupHMC.MatrixInverse
const MF = WarmupHMC.MatrixFactorization
const SR = WarmupHMC.SuccessiveReflections
const STR = WarmupHMC.ScaleThenReflect

# A well-conditioned lower-triangular factor (realistic: a Cholesky L).
_lower(n) = LowerTriangular(randn(n, n) + 2n * I)
_diag(n) = Diagonal(rand(n) .+ 0.5)
# A single normalized Householder reflection over all n indices.
_reflection(v) = SR([collect(1:length(v))], [v], zeros(length(v)), zeros(length(v)), zeros(length(v)))

@testset "MatrixInverse" begin
    n = 4
    x = randn(n); y = similar(x)
    for M in (_diag(n), _lower(n))
        A = MI(M)
        @test size(A) == size(M)
        @test size(A, 1) == n
        mul!(y, A, x);  @test y ≈ M \ x        # mul! solves
        ldiv!(y, A, x); @test y ≈ M * x        # ldiv! multiplies
        mul!(y, A', x); @test y ≈ M' \ x       # adjoint = MatrixInverse(M')
    end
    D = _diag(n)
    @test MI(MI(D)) === D                       # double inverse collapses to parent
end

@testset "MatrixFactorization" begin
    n = 4
    L = _lower(n); D = _diag(n)
    A = MF(L, D)                                 # represents L*D
    M = Matrix(L) * Matrix(D)
    x = randn(n); y = similar(x)
    @test size(A) == (n, n)
    mul!(y, A, x);  @test y ≈ M * x
    ldiv!(y, A, x); @test y ≈ M \ x
    mul!(y, A', x); @test y ≈ M' * x             # (L*D)' = D'*L'
    # matrix-argument * and \
    X = randn(n, 3)
    @test A * X ≈ M * X
    @test A \ X ≈ M \ X
    # 2-arg in-place ldiv!
    xc = copy(x); ldiv!(A, xc); @test xc ≈ M \ x
    # MatrixInverse of a factorization flips + inverts the factors
    Ai = MI(A)
    mul!(y, Ai, x); @test y ≈ M \ x
end

@testset "SuccessiveReflections" begin
    n = 5
    x = randn(n); y = similar(x)
    # empty ⇒ identity
    S0 = SR(n)
    @test size(S0) == (n, n)
    mul!(y, S0, x);  @test y ≈ x
    ldiv!(y, S0, x); @test y ≈ x
    # one Householder reflection H = I - 2vvᵀ (orthogonal + symmetric ⇒ H⁻¹ = H)
    v = normalize(randn(n))
    S1 = _reflection(v)
    H = I - 2 * v * v'
    mul!(y, S1, x);  @test y ≈ H * x
    ldiv!(y, S1, x); @test y ≈ H \ x
    mul!(y, S1', x); @test y ≈ H' * x            # adjoint = MatrixInverse(S1)
end

@testset "ScaleThenReflect alias" begin
    n = 4
    v = normalize(randn(n))
    S = _reflection(v); D = _diag(n)
    A = MF(S, D)                                  # scale (D) then reflect (S): H*D
    @test A isa STR
    H = I - 2 * v * v'
    M = H * Matrix(D)
    x = randn(n); y = similar(x)
    mul!(y, A, x); @test y ≈ M * x
end

@testset "structural hash/isequal/== (regression for 3b3c05d)" begin
    n = 4
    L = _lower(n); D = _diag(n)
    v = normalize(randn(n)); idxs = [collect(1:n)]
    # Builders producing two structurally-equal-but-distinct operators.
    mk_mf() = MF(copy(L), copy(D))
    mk_mi() = MI(copy(D))
    mk_sr() = SR(deepcopy(idxs), [copy(v)], zeros(n), zeros(n), zeros(n))

    @testset "type $(nameof(typeof(mk())))" for mk in (mk_mf, mk_mi, mk_sr)
        a, b = mk(), mk()
        # Base's AbstractArray hash would index via getindex ⇒ CanonicalIndexError.
        @test hash(a) isa UInt
        @test hash(a) == hash(b)                 # structural, all-fields
        @test isequal(a, b)
        @test a == b
        @test isequal(a, a)
        # THE crash path: operator as a Dict key (DynamicObjects memoize! cache).
        d = Dict(a => 1)
        @test haskey(d, b)
        @test d[b] == 1                          # lookup via structural hash + isequal
    end

    # Realistic nested key from the warmup pipeline:
    # MatrixFactorization(SuccessiveReflections, Diagonal) — the `adaptive` scale option.
    nested() = MF(SR(deepcopy(idxs), [copy(v)], zeros(n), zeros(n), zeros(n)), copy(D))
    dn = Dict(nested() => :ok)
    @test dn[nested()] == :ok

    # Kinetic-energy shape: MatrixFactorization(L, L').
    kd = Dict(MF(copy(L), copy(L)') => 7)
    @test kd[MF(copy(L), copy(L)')] == 7

    # Different concrete expression types compare unequal WITHOUT indexing.
    @test !isequal(mk_mi(), mk_mf())
    @test mk_mi() != mk_mf()

    # The matrix-free contract itself: element indexing is deliberately unsupported.
    @test_throws Base.CanonicalIndexError mk_mf()[1, 1]
    @test_throws Base.CanonicalIndexError mk_sr()[1, 1]
end

# Snag `tsvd-fallback-er-38ce8e53`: when one coordinate is left in the
# reflection loop, `grad_cov_ev` gets a 1 × n block. `tsvd` breaks down on many
# of those, and every breakdown logged an error with a stack trace before the
# power-iteration fallback returned `[1]`. A one-row block now gets `[1]` directly.
@testset "a one-row block gets its singular vector without tsvd's error" begin
    rng = Xoshiro(1)
    blocks = [randn(rng, 1, 1000) .* exp(randn(rng)) .+ randn(rng) for _ in 1:100]
    # Positive control: these blocks include ones TSVD 0.4.4 itself throws on. A
    # later release may handle them (its issue 25); the results below hold for both.
    tsvd_fails_on_one_row = pkgversion(parentmodule(WarmupHMC.tsvd)) <= v"0.4.4"
    tsvd_throws(g) = try
        WarmupHMC.tsvd(g; initvec=ones(1))
        false
    catch
        true
    end
    tsvd_fails_on_one_row && @test count(tsvd_throws, blocks) > 0
    for g in blocks
        v = @test_logs WarmupHMC.grad_cov_ev(nothing, g)
        @test v == [1.0]
        @test v == WarmupHMC._top_left_singular_vector(g)
    end

    # The call site: one badly scaled coordinate among three. The reflection loop
    # reaches the 1 × n block, adds no reflection, and logs nothing.
    n_throwing = 0
    for _ in 1:50
        p = randn(rng, 3, 1000) .* [10.0, 1.0, 1.0]
        g = randn(rng, 3, 1000)
        n_throwing += tsvd_throws(g[1:1, :])
        t = @test_logs WarmupHMC.update_loss!(SR(3), p, g)
        @test isempty(t.reflections)
        @test t.transformation_losses[1] > log(2) > maximum(t.transformation_losses[2:3])
    end
    tsvd_fails_on_one_row && @test n_throwing > 0
end

# A block with no direction left puts NaN into the matrix `tsvd` gives to LAPACK,
# and LAPACK never returns on some OpenBLAS builds (Julia 1.12 and later). The
# first block is what two reflections left of a window with two draws. Without the
# check of the products this test hangs there, or throws on the other builds.
@testset "a block without a direction left does not hang the reflection fit" begin
    blocks = [
        [3.3610267347050637e-16 0.0; -1.734723475976807e-17 0.0;
         6.310056643865636e-17 0.0; -2.168404344971009e-19 0.0],
        [202.0 0.0; 0.0 0.0],
    ]
    for g in blocks
        checked = WarmupHMC._CheckedProducts(g)
        if pkgversion(parentmodule(WarmupHMC.tsvd)) <= v"0.4.4"
            @test_throws "no direction left" WarmupHMC.tsvd(checked; initvec=ones(size(g, 1)))
        end
        v = @test_logs match_mode=:any WarmupHMC.grad_cov_ev(nothing, g)
        @test abs(dot(v, svd(g).U[:, 1])) > 1 - 1e-10
    end

    # A block `tsvd` can handle gives the same bits with and without the check.
    rng = Xoshiro(3)
    for (m, n, k) in ((2, 100, 1), (8, 100, 1), (40, 100, 10))
        g = randn(rng, m, n)
        @test WarmupHMC.tsvd(WarmupHMC._CheckedProducts(g), k; initvec=ones(m)) ==
            WarmupHMC.tsvd(g, k; initvec=ones(m))
    end
end

# Strongly correlated pairs with scales over two decades, as a window `update_loss!`
# sees: positions `p` and their gradients `g = -Σ⁻¹ p`. Every pair is badly
# fitted on the diagonal, so the reflection fit wants one reflection per pair.
_correlated_pairs_window(rng, d; n=1000, ρ=0.95) = begin
    s = exp.(2 .* rand(rng, d) .- 1)
    z1, z2 = randn(rng, d ÷ 2, n), randn(rng, d ÷ 2, n)
    p = zeros(d, n); g = zeros(d, n)
    for (k, i) in enumerate(1:2:d-1)
        u, v = z1[k, :], ρ .* z1[k, :] .+ sqrt(1 - ρ^2) .* z2[k, :]
        p[i, :], p[i+1, :] = s[i] .* u, s[i+1] .* v
        # precision of the pair's standardized coordinates: [1 -ρ; -ρ 1] / (1 - ρ²)
        g[i, :] = -(u .- ρ .* v) ./ ((1 - ρ^2) * s[i])
        g[i+1, :] = -(v .- ρ .* u) ./ ((1 - ρ^2) * s[i+1])
    end
    p, g
end

@testset "the product applies reflections without copying per reflection" begin
    # The former product, verbatim: it gathered `y[idx]` as a copy for every
    # reflection and the in-place update unaliased a second one (1.29 MB per
    # product at d = 400 with 300 reflections). The shipped product must agree
    # with it bit for bit: the dot is the same contiguous BLAS `dot`.
    reference!(y, A, x, order) = begin
        (; idxs, reflections) = A
        y .= x
        for i in order
            vy = dot(reflections[i], y[idxs[i]])
            y[idxs[i]] .-= 2 .* reflections[i] .* vy
        end
        y
    end
    rng = Xoshiro(3)
    d = 60
    p, g = _correlated_pairs_window(rng, d)
    t = WarmupHMC.update_loss!(SR(d), p, g; max_reflections=typemax(Int))
    @test length(t.reflections) > 10
    for _ in 1:20
        x = randn(rng, d)
        @test mul!(similar(x), t, x) == reference!(similar(x), t, x, reverse(eachindex(t.idxs)))
        @test ldiv!(similar(x), t, x) == reference!(similar(x), t, x, eachindex(t.idxs))
    end
    x = randn(rng, d); y = similar(x)
    z = copy(x)
    @test mul!(z, t, z) == mul!(y, t, x)        # aliased, as `MatrixFactorization` calls it
    mul!(y, t, x)
    @test @allocated(mul!(y, t, x)) <= 8d + 128  # one O(d) buffer, not O(Σ|idx|)
end

@testset "max_reflections bounds the reflection fit" begin
    rng = Xoshiro(4)
    d = 60
    p, g = _correlated_pairs_window(rng, d)
    fit(; kwargs...) = WarmupHMC.update_loss!(SR(d), copy(p), copy(g); kwargs...)
    unbounded = fit(max_reflections=typemax(Int))
    # Positive control: unbounded, this window takes more than the default bound.
    @test length(unbounded.reflections) > WarmupHMC._DEFAULT_MAX_REFLECTIONS
    @test length(fit().reflections) == WarmupHMC._DEFAULT_MAX_REFLECTIONS
    bounded = fit(max_reflections=3)
    @test length(bounded.reflections) == 3
    # The bound stops the greedy loop early: its reflections are the unbounded
    # fit's first ones.
    @test bounded.reflections == unbounded.reflections[1:3]
    @test bounded.idxs == unbounded.idxs[1:3]
    @test isempty(fit(max_reflections=0).reflections)
end

# Coordinate 1: a scale mixture (σ = 0.05 or 10, a funnel's neck and mouth). It
# has the largest gradient spread, and no single scale fits it, so the top
# singular direction fails the 1-D check. Coordinates 2 and 3: a Gaussian pair
# with ρ = 0.95, each coordinate badly fitted alone, whose minor axis is an exact
# 1-D direction (decision `01buaqu`).
_failing_top_window(rng; n=400) = begin
    σ = ifelse.(rand(rng, n) .< 0.5, 0.05, 10.0)
    x1 = σ .* randn(rng, n)
    C = [1 0.95; 0.95 1]
    x23 = cholesky(C).L * randn(rng, 2, n)
    [x1'; x23], [(-x1 ./ σ .^ 2)'; -(C \ x23)]
end

@testset "the reflection fit searches past a failing top direction" begin
    for seed in 1:5
        p, g = _failing_top_window(Xoshiro(seed))
        fit(; kwargs...) = WarmupHMC.update_loss!(SR(3), copy(p), copy(g); kwargs...)
        @test isempty(fit(n_directions=1).reflections)  # the earlier rule stops at the top direction
        found = fit()
        @test length(found.reflections) == 1            # the pair's minor axis
        @test found.idxs[1] == [1, 2, 3]
        # It reflects the pair, not the mixture coordinate, and fits both of them.
        @test abs(found.reflections[1][1]) < 0.05
        @test all(<(log(2)), found.transformation_losses[2:3])
        @test found.transformation_losses[1] >= log(2)
        # The `:adaptive` candidate's loss drops with it.
        stl(; kwargs...) = WarmupHMC.update_loss!(MF(SR(3), Diagonal(ones(3))), copy(p), copy(g); kwargs...)
        @test stl() < stl(n_directions=1)
    end
end

# The search asks for `k` directions of a block with one column per draw. A block
# of fewer draws has fewer singular directions, and so has one whose earlier
# reflections used some up (rank `r` below). `tsvd` cannot compute the rest:
# TSVD 0.4.4 returns repeated ones, the fix for its issue 47 throws.
@testset "the direction search returns the directions a short window has" begin
    rng = Xoshiro(7)
    k = WarmupHMC._DEFAULT_N_DIRECTIONS
    for (m, n, r) in ((60, 2, 2), (60, 3, 3), (60, k - 1, k - 1), (60, k, k), (60, k + 1, k + 1),
                      (60, k + 2, k + 2), (60, 60, 60), (k + 2, 3, 3), (3, 60, 3),
                      (60, k, k - 3), (60, 2k, k - 2), (60, 2k, 2k))
        g = exp.(randn(rng, m)) .* randn(rng, m, r) * (r == n ? I(n) : randn(rng, r, n))
        directions = @test_logs WarmupHMC._leading_directions(g, k)
        @test length(directions) == min(k, m, n)
        U = reduce(hcat, directions)
        @test norm(U'U - I) < 1e-6
        reference = svd(g).U
        @test all(j -> abs(dot(view(U, :, j), view(reference, :, j))) > 1 - 1e-6, 1:min(k, m, r))
    end
end

@testset "the reflection fit reflects the caller's window in place" begin
    # The loop reflects a contiguous copy of the bad block and writes the rows
    # back; the diagonal fit reads the reflected window next.
    rng = Xoshiro(5)
    d = 40
    p, g = _correlated_pairs_window(rng, d)
    pf, gf = copy(p), copy(g)
    t = WarmupHMC.update_loss!(SR(d), pf, gf)
    @test length(t.reflections) > 2                     # positive control: the loop ran
    reflect(x) = begin
        y = copy(x)
        for (idx, v) in zip(t.idxs, t.reflections)
            y[idx, :] .-= 2 .* v * (v' * y[idx, :])
        end
        y
    end
    @test pf ≈ reflect(p) && gf ≈ reflect(g)
    @test !(pf ≈ p)
    @test t.s1 ≈ std.(eachrow(pf)) && t.s2 ≈ std.(eachrow(gf))
end

@testset "determinants and vector solves (a scale as a Gaussian reference's square root)" begin
    # Base answers `logabsdet`, `det`, `logdet` and `A \ x` through `lu`, which
    # indexes element by element: on these operators all four threw
    # `CanonicalIndexError` (snag `smc-pilot-kernel-fe4ff9a2`), so a learned
    # scale could not give a normalized `N(μ, L L')` its `log|det L|`.
    n = 6
    rng = Xoshiro(11)
    dense(A) = reduce(hcat, [mul!(zeros(n), A, Matrix{Float64}(I, n, n)[:, i]) for i in 1:n])
    reflections(k) = SR([collect(1:n - i + 1) for i in 1:k],
        [normalize(randn(rng, n - i + 1)) for i in 1:k], zeros(n), zeros(n), zeros(n))
    operators = (
        "ScaleThenReflect, 2 reflections" => MF(reflections(2), _diag(n)),
        "ScaleThenReflect, 3 reflections" => MF(reflections(3), _diag(n)),
        "triangular then diagonal" => MF(_lower(n), _diag(n)),
        "MatrixInverse of a ScaleThenReflect" => MI(MF(reflections(2), _diag(n))),
        "adjoint of a ScaleThenReflect" => MF(reflections(2), _diag(n))',
        "no reflections" => SR(n),
    )
    @testset "$label" for (label, A) in operators
        M = dense(A)
        x = randn(rng, n)
        @test A \ x ≈ M \ x
        @test (A \ x) isa Vector{Float64}
        l, s = logabsdet(A)
        lM, sM = logabsdet(M)
        @test l ≈ lM atol = 1e-12
        @test s == sM
        @test det(A) ≈ det(M)
        if sM > 0
            @test logdet(A) ≈ logdet(M) atol = 1e-12
        else
            # A real matrix with a negative determinant has no real logdet; the
            # operator answers as the dense matrix does.
            @test_throws DomainError logdet(M)
            @test_throws DomainError logdet(A)
        end
    end
    # The determinant lemma is exact for a stored vector that is not unit norm.
    nonunit = SR([collect(1:n)], [fill(0.3, n)], zeros(n), zeros(n), zeros(n))
    @test all(logabsdet(nonunit) .≈ logabsdet(dense(nonunit)))
    # A sampler-fitted scale: the reference density built from it is exactly
    # the dense Gaussian's, with no d × d matrix formed along the way.
    d = 40
    p, g = _correlated_pairs_window(Xoshiro(5), d)
    L = MF(SR(d), Diagonal(ones(d)))
    WarmupHMC.update_loss!(L, p, g)
    @test !isempty(L.m1.idxs)                      # positive control: reflections were fitted
    μ = randn(Xoshiro(6), d)
    reference_logpdf(x) = (z = L \ (x .- μ); -dot(z, z) / 2 - first(logabsdet(L)) - d * log(2π) / 2)
    Ld = reduce(hcat, [mul!(zeros(d), L, Matrix{Float64}(I, d, d)[:, i]) for i in 1:d])
    reference = MvNormal(μ, Symmetric(Ld * Ld'))
    for _ in 1:5
        x = μ .+ L * randn(rng, d)
        @test reference_logpdf(x) ≈ logpdf(reference, x)
    end
end
@testset "scale_data / scale_from_data: a learned scale as plain arrays and back" begin
    d = 40
    p, g = _correlated_pairs_window(Xoshiro(5), d)
    L = MF(SR(d), Diagonal(ones(d)))
    WarmupHMC.update_loss!(L, p, g)
    @test !isempty(L.m1.idxs)                      # positive control: reflections were fitted
    data = scale_data(L)
    @test data isa NamedTuple{(:diagonal, :indices, :reflections)}
    @test data.diagonal isa Vector{Float64}
    @test data.indices isa Vector{Vector{Int}}
    @test data.reflections isa Vector{Vector{Float64}}
    @test length(data.indices) == length(L.m1.idxs)
    # fresh arrays: mutating the data leaves the scale alone
    before = mul!(zeros(d), L, ones(d))
    data2 = scale_data(L)
    data2.diagonal .= 99.0; data2.indices[1][1] = 1; data2.reflections[1] .= 0.0
    @test mul!(zeros(d), L, ones(d)) == before

    rebuilt = scale_from_data(data)
    @test rebuilt isa STR
    rng = Xoshiro(21)
    for _ in 1:5
        x = randn(rng, d)
        @test mul!(zeros(d), rebuilt, x) == mul!(zeros(d), L, x)   # bit-identical
        @test ldiv!(zeros(d), rebuilt, x) == ldiv!(zeros(d), L, x)
        @test rebuilt \ x == L \ x
    end
    @test logabsdet(rebuilt) == logabsdet(L)

    # The documented formula, implemented from the data alone, is the operator.
    function formula_mul(data, z)
        y = data.diagonal .* z
        for i in reverse(eachindex(data.reflections))
            idx, r = data.indices[i], data.reflections[i]
            y[idx] .-= 2 .* r .* dot(r, y[idx])
        end
        y
    end
    function formula_ldiv(data, x)
        y = copy(x)
        for i in eachindex(data.reflections)
            idx, r = data.indices[i], data.reflections[i]
            y[idx] .-= 2 .* r .* dot(r, y[idx])
        end
        y ./ data.diagonal
    end
    formula_logabsdet(data) = sum(log ∘ abs, data.diagonal) +
        sum(r -> log(abs(1 - 2 * dot(r, r))), data.reflections; init=0.0)
    z = randn(rng, d)
    @test formula_mul(data, z) ≈ L * z
    @test formula_ldiv(data, z) ≈ L \ z
    @test formula_logabsdet(data) ≈ first(logabsdet(L)) atol = 1e-12

    # The kernel built from the rebuilt scale takes the original's transitions.
    target = DiagGaussian(zeros(d), collect(range(0.5, 2.0, length=d)))
    same_steps(a, b) = begin
        sa = FixedKernelNUTSState(Xoshiro(3), zeros(d); metric=a, stepsize=0.4)
        sb = FixedKernelNUTSState(Xoshiro(3), zeros(d); metric=b, stepsize=0.4)
        for _ in 1:5
            ra, rb = fixed_kernel_nuts_step(sa, target), fixed_kernel_nuts_step(sb, target)
            ra.state.position == rb.state.position || return false
            ra.stats.steps == rb.stats.steps || return false
            sa, sb = ra.state, rb.state
        end
        true
    end
    blas_threads = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    try
        @test same_steps(L, rebuilt)
        D = Diagonal(collect(range(0.5, 2.0, length=d)))
        ddata = scale_data(D)
        @test isempty(ddata.indices) && isempty(ddata.reflections)
        @test ddata.diagonal == D.diag && ddata.diagonal !== D.diag
        Drebuilt = scale_from_data(ddata)
        @test Drebuilt isa STR
        @test mul!(zeros(d), Drebuilt, z) == D * z
        @test Drebuilt \ z == D \ z
        @test same_steps(D, Drebuilt)
    finally
        BLAS.set_num_threads(blas_threads)
    end

    # A product of two diagonals, the `:pathfinder` entry after a diagonal
    # `init` (no Pathfinder run), exports as their entrywise product: equal to
    # rounding, one multiplication per coordinate, not bit for bit. Reported in
    # snag `smc-pilot-kernel-fe4ff9a2`, where such an entry was the active scale
    # and the first `scale_data` refused it.
    D1, D2 = _diag(d), _diag(d)
    DD = MF(D1, D2)
    dd = scale_data(DD)
    @test isempty(dd.indices) && isempty(dd.reflections)
    @test dd.diagonal == D1.diag .* D2.diag
    DDrebuilt = scale_from_data(dd)
    @test DDrebuilt * z ≈ DD * z rtol = 1e-14
    @test DDrebuilt \ z ≈ DD \ z rtol = 1e-14
    @test first(logabsdet(DDrebuilt)) ≈ first(logabsdet(DD)) rtol = 1e-14 atol = 1e-14
    pilot = adaptive_warmup_mcmc(Xoshiro(827), DiagGaussian([0.0, 0.0], [1.0, 0.5]);
        init=(; position=[0.1, -0.1], squared_scale=ones(2)),
        n_draws=64, n_evaluations=100, recording_target=64, stepsize_adaptation_limit=24,
        max_reflections=4, nonlinear_adapt=false, monitor_ess=false, max_tree_depth=6)
    @test pilot.scale_options.pathfinder isa MF{Float64,<:Diagonal,<:Diagonal}
    for k in keys(pilot.scale_options)          # every entry of a diagonal-init run exports
        Lk = pilot.scale_options[k]
        rk = scale_from_data(scale_data(Lk))
        x2 = [0.3, -0.7]
        @test rk * x2 ≈ Lk * x2 rtol = 1e-14
        @test first(logabsdet(rk)) ≈ first(logabsdet(Lk)) rtol = 1e-14 atol = 1e-14
    end

    # Refused: a scale with no plain-data form (the `:pathfinder` family is a
    # foreign factor times a diagonal), and data that cannot describe a scale.
    @test_throws ArgumentError scale_data(MF(_lower(4), _diag(4)))
    good = (; diagonal=[1.0, 2.0, 3.0], indices=[[1, 2, 3], [2, 3]],
        reflections=[normalize([1.0, 1.0, 0.0]), normalize([1.0, -1.0])])
    @test scale_from_data(good) isa STR
    bad(; kw...) = merge(good, (; kw...))
    @test_throws ArgumentError scale_from_data(bad(diagonal=Float64[], indices=Vector{Int}[], reflections=Vector{Float64}[]))
    @test_throws ArgumentError scale_from_data(bad(reflections=good.reflections[1:1]))
    @test_throws ArgumentError scale_from_data(bad(diagonal=[1.0, 0.0, 3.0]))
    @test_throws ArgumentError scale_from_data(bad(diagonal=[1.0, NaN, 3.0]))
    @test_throws ArgumentError scale_from_data(bad(indices=[[1, 2, 4], [2, 3]]))
    @test_throws ArgumentError scale_from_data(bad(indices=[[1, 2, 2], [2, 3]]))
    @test_throws ArgumentError scale_from_data(bad(indices=[Int[], [2, 3]], reflections=[Float64[], good.reflections[2]]))
    @test_throws ArgumentError scale_from_data(bad(reflections=[good.reflections[1], [1.0]]))
    @test_throws ArgumentError scale_from_data(bad(reflections=[good.reflections[1], [Inf, 0.0]]))
    @test_throws ArgumentError scale_from_data(bad(indices=[[1, 2], [1, 2, 3]],
        reflections=[normalize([1.0, 1.0]), normalize([1.0, 1.0, 1.0])]))
end

@testset "relative metric condition: matrix-free, against a dense SVD" begin
    # σ_max(A⁻¹B) · σ_max(B⁻¹A), the restart test's measure of a metric change
    # (snag adaptive-metric-ec8b47d3), from power iterations on the operators.
    κ(A, B) = (s = svdvals(Matrix(A) \ Matrix(B)); maximum(s) / minimum(s))
    dense(L) = (d = size(L, 1); hcat((L * Matrix(1.0I, d, d)[:, j] for j in 1:d)...))
    rng = Xoshiro(17)
    n = 9
    D1 = Diagonal(exp.(randn(rng, n))); D2 = Diagonal(exp.(randn(rng, n)))
    # Two diagonals: the max/min of their ratio, the marginal-scale condition.
    r = D2.diag ./ D1.diag
    @test WarmupHMC._relative_metric_condition(D1, D2) ≈ maximum(r) / minimum(r) rtol = 1e-6
    # Reflections composed with a diagonal (the :adaptive family), and a
    # triangular factor times a diagonal (the shape of a :pathfinder entry).
    v1 = normalize(randn(rng, n)); v2 = normalize(randn(rng, 5))
    R = SR([collect(1:n), collect(3:7)], [v1, v2], zeros(n), zeros(n), zeros(n))
    S = MF(R, Diagonal(exp.(2 .* randn(rng, n))))
    P = MF(_lower(n), _diag(n))
    for (A, B) in ((D1, S), (S, D1), (P, S), (S, P), (D1, P))
        @test WarmupHMC._relative_metric_condition(A, B) ≈ κ(dense(A), dense(B)) rtol = 1e-5
    end
    # An orthogonal factor is the same metric: B = A·Q reads 1.
    @test WarmupHMC._relative_metric_condition(D1, MF(D1, R)) ≈ 1 atol = 1e-8
    # A one-dimensional target: any change of one scale is the same metric shape.
    @test WarmupHMC._relative_metric_condition(Diagonal([2.0]), Diagonal([3.0])) ≈ 1
    # The same scale reads exactly 1, and nothing d × d is built: the
    # workspace is a few d-vectors.
    @test WarmupHMC._relative_metric_condition(S, S) ≈ 1 atol = 1e-10
    m = 2000
    big = Diagonal(exp.(randn(rng, m)))
    WarmupHMC._relative_metric_condition(big, big)
    @test @allocated(WarmupHMC._relative_metric_condition(big, big)) < 16 * 8 * m
end
end

@testitem "ScaleThenReflect preserves caller halos" begin
    using Test, WarmupHMC, Random, LinearAlgebra

    # Two correlated Gaussian blocks give useful reflections, without sampling.
    L = Matrix{Float64}(I, 6, 6)
    for (i, j, rho) in ((1, 2, 0.99), (3, 4, 0.97))
        L[j, i] = rho
        L[j, j] = sqrt(1 - rho^2)
    end
    positions = L * randn(Xoshiro(20261022), 6, 400)
    gradients = -(L' \ (L \ positions))
    metric() = WarmupHMC.MatrixFactorization(
        WarmupHMC.SuccessiveReflections(6), Diagonal(ones(6)))
    bytes(x) = reinterpret(UInt8, vec(copy(x)))

    for views in (false, true)
        pparent, gparent = zeros(8, 402), zeros(8, 402)
        pparent[2:7, 2:401] .= positions
        gparent[2:7, 2:401] .= gradients
        p = views ? view(pparent, 2:7, 2:401) : copy(positions)
        g = views ? view(gparent, 2:7, 2:401) : copy(gradients)
        before = bytes.((p, g, pparent, gparent))
        fitted, reference = metric(), metric()
        Random.seed!(851)
        loss = WarmupHMC.update_loss!(fitted, p, g)
        owned_p, owned_g = copy(positions), copy(gradients)
        Random.seed!(851)
        WarmupHMC.update_loss!(reference.m1, owned_p, owned_g)
        reference_loss = WarmupHMC.update_loss!(reference.m2, owned_p, owned_g)

        @test length(fitted.m1.idxs) > 0
        @test loss == reference_loss
        @test fitted.m1.idxs == reference.m1.idxs
        @test fitted.m1.reflections == reference.m1.reflections
        @test fitted.m2 == reference.m2
        @test fitted * ones(6) == reference * ones(6)
        @test bytes.((p, g, pparent, gparent)) == before
        # A later candidate sees exactly the original evidence.
        diagonal, diagonal_reference = Diagonal(ones(6)), Diagonal(ones(6))
        @test WarmupHMC.update_loss!(diagonal, p, g) ==
              WarmupHMC.update_loss!(diagonal_reference, positions, gradients)
        @test diagonal == diagonal_reference
    end
end

@testitem "a dense init.scale runs the default adaptation" setup=[WarmupHMCSharedFixtures] begin
    using Test, WarmupHMC, Random, LinearAlgebra
    L = [-1.0 0.2 0.3; 0.4 2.0 0.5; 0.6 0.7 3.0]
    init = (; position=[0.3, -0.2, 0.4], scale=L)
    target = DiagGaussian(zeros(3), [0.5, 1.0, 2.0])
    settings = (; init, n_draws=60, n_evaluations=16, recording_target=32,
        stepsize_adaptation_limit=12, max_tree_depth=5)
    # `variance_cond_target=1.0` restarts, and so refits, at every window that ends
    # before `n_draws`. `Inf` restarts at none.
    for variance_cond_target in (1.0, Inf)
        result = adaptive_warmup_mcmc(Xoshiro(1), target; settings..., variance_cond_target)
        @test size(result.posterior_position) == (3, 60)
        @test all(isfinite, result.posterior_position)
        @test !isempty(result.scale_changes)
    end
    @test L == [-1.0 0.2 0.3; 0.4 2.0 0.5; 0.6 0.7 3.0]
end
