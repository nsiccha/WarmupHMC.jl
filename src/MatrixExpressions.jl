abstract type AbstractMatrixExpression{T} <: AbstractMatrix{T} end
Base.show(io::IO, ::MIME"text/plain", A::AbstractMatrixExpression) = show(io, A)
Base.size(A::AbstractMatrixExpression, i) = size(A)[i]
struct MatrixInverse{T,M<:AbstractMatrix{T}} <: AbstractMatrixExpression{T}
    parent::M
end
struct MatrixFactorization{T,M1<:AbstractMatrix{T},M2<:AbstractMatrix{T}} <: AbstractMatrixExpression{T}
    m1::M1
    m2::M2
end
struct SuccessiveReflections{T,I} <: AbstractMatrixExpression{T}
    idxs::Vector{Vector{I}}
    reflections::Vector{Vector{T}}
    s1::Vector{T}
    s2::Vector{T}
    transformation_losses::Vector{T}
end

# Explicit caller-supplied dense factors retain their original action. LU is
# only a solve cache: using its triangular factors for multiplication (or
# factoring L*L') would change L. Never share mutable vector scratch between
# calls, since completion chains can apply a factor concurrently.
struct _DenseScale{T,M<:AbstractMatrix{T},F,D} <: AbstractMatrixExpression{T}
    matrix::M
    factorization::F
    determinant::D
end
function _DenseScale(A::AbstractMatrix{<:Real})
    matrix = float.(Matrix(A))
    all(isfinite, matrix) || throw(ArgumentError("init.scale must be finite and nonsingular"))
    factorization = lu(matrix; check=false)
    issuccess(factorization) || throw(ArgumentError("init.scale must be finite and nonsingular"))
    _DenseScale(matrix, factorization, logabsdet(factorization))
end
_DenseScale(::AbstractMatrix) = throw(ArgumentError("init.scale must be a real matrix factor"))
Base.size(A::_DenseScale) = size(A.matrix)
Base.show(io::IO, A::_DenseScale) = print(io, "Dense scale factor of size ", size(A))
Base.adjoint(A::_DenseScale) = _DenseScale(A.matrix', A.factorization', A.determinant)
LinearAlgebra.logabsdet(A::_DenseScale) = A.determinant
LinearAlgebra.mul!(y::AbstractVector, A::_DenseScale, x::AbstractVector) =
    mul!(y, A.matrix, Base.mightalias(y, x) ? copy(x) : x)
LinearAlgebra.ldiv!(y::AbstractVector, A::_DenseScale, x::AbstractVector) =
    ldiv!(y, A.factorization, Base.mightalias(y, x) ? copy(x) : x)
LinearAlgebra.ldiv!(A::_DenseScale, x::AbstractVector) = ldiv!(x, A, x)
# A metric refit applies the factor to the whole halo at once.
Base.:\(A::_DenseScale, x::AbstractMatrix) = A.factorization \ x
Base.:*(A::_DenseScale, x::AbstractMatrix) = A.matrix * x
# The solve cache and determinant are derived from the owned matrix. Compare
# the matrix itself, including after serialization/deepcopy of the cache.
Base.hash(A::_DenseScale, h::UInt) = hash(A.matrix, hash(typeof(A), h))
Base.isequal(A::T, B::T) where {T<:_DenseScale} = isequal(A.matrix, B.matrix)
Base.:(==)(A::T, B::T) where {T<:_DenseScale} = A.matrix == B.matrix

# These expressions subtype `AbstractMatrix` for the
# operator interface (`mul!`/`ldiv!`) but deliberately define no `getindex`.
# Base's generic `AbstractArray` `hash`/`isequal`/`==` iterate the elements via
# `getindex` and therefore throw, which crashes as soon as one lands in a Dict
# key (e.g. DynamicObjects' memoization cache). Define structural (all-fields)
# hashing and equality instead. Dense factors above compare their matrix only;
# the other expressions hold plain arrays or further matrix expressions.
Base.hash(A::AbstractMatrixExpression, h::UInt) = begin
    h = hash(typeof(A), h)
    for i in 1:nfields(A)
        h = hash(getfield(A, i), h)
    end
    h
end
Base.isequal(A::T, B::T) where {T<:AbstractMatrixExpression} =
    all(i -> isequal(getfield(A, i), getfield(B, i)), 1:nfields(A))
Base.:(==)(A::T, B::T) where {T<:AbstractMatrixExpression} =
    all(i -> getfield(A, i) == getfield(B, i), 1:nfields(A))
# Different concrete expression types are structurally distinct (consistent
# with hashing `typeof` above); decide without touching `getindex`.
Base.isequal(::AbstractMatrixExpression, ::AbstractMatrixExpression) = false
Base.:(==)(::AbstractMatrixExpression, ::AbstractMatrixExpression) = false

Base.show(io::IO, A::MatrixInverse) = print(io, "MatrixInverse($(parent(A)))")
Base.size(A::MatrixInverse, args...) = size(parent(A), args...)
Base.parent(A::MatrixInverse) = A.parent
Base.adjoint(A::MatrixInverse) = MatrixInverse(parent(A)')
MatrixInverse(A::MatrixInverse) = parent(A)
LinearAlgebra.mul!(y::AbstractVector, A::MatrixInverse, x::AbstractVector) = ldiv!(y,parent(A),x)
LinearAlgebra.ldiv!(y::AbstractVector, A::MatrixInverse, x::AbstractVector) = mul!(y,parent(A),x)

Base.show(io::IO, A::MatrixFactorization) = print(io, "MatrixFactorization(", A.m1, " * ", A.m2, ").")
Base.size(A::MatrixFactorization) = (size(A.m1, 1), size(A.m2, 2))
Base.adjoint(A::MatrixFactorization) = MatrixFactorization(A.m2', A.m1')
MatrixInverse(A::MatrixFactorization) = MatrixFactorization(MatrixInverse(A.m2), MatrixInverse(A.m1))
LinearAlgebra.mul!(y::AbstractVector, A::MatrixFactorization, x::AbstractVector) = begin 
    mul!(y, A.m2, x)
    mul!(y, A.m1, y)
    y
end
LinearAlgebra.ldiv!(y::AbstractVector, A::MatrixFactorization, x::AbstractVector) = begin 
    ldiv!(y, A.m1, x)
    ldiv!(y, A.m2, y)
    y
end
LinearAlgebra.ldiv!(A::MatrixFactorization, x::AbstractVector) = ldiv!(A.m2, ldiv!(A.m1, x))
Base.:\(A::MatrixFactorization, x::AbstractMatrix) = begin 
    y = zero(x)
    for (yi, xi) in zip(eachcol(y), eachcol(x))
        ldiv!(yi, A, xi)
    end
    y
end
Base.:*(A::MatrixFactorization, x::AbstractMatrix) = begin 
    y = zero(x)
    for (yi, xi) in zip(eachcol(y), eachcol(x))
        mul!(yi, A, xi)
    end
    y
end

SuccessiveReflections(n::Int64) = SuccessiveReflections(
    Vector{Vector{Int64}}(),
    Vector{Vector{Float64}}(),
    Vector{Float64}(undef,n),
    Vector{Float64}(undef,n),
    Vector{Float64}(undef,n)
)
Base.show(io::IO, A::SuccessiveReflections) = print(io, "SuccessiveReflections with $(length(A.idxs)) reflections.")
Base.size(A::SuccessiveReflections) = (length(A.s1), length(A.s1))
Base.adjoint(A::SuccessiveReflections) = MatrixInverse(A)
# Apply reflections `order` (indices into `A.idxs`) to `x`, writing `y`. Each
# reflection is y[idx] -= 2 r (r ⋅ y[idx]). The gathered y[idx] goes into ONE
# buffer, sized by the first (largest: the bad set only shrinks) index set, so
# the product allocates O(d) once instead of two copies per reflection, and the
# dot is still a contiguous BLAS `dot` on the same values: bit-identical to the
# former `dot(r, y[idx])` / `y[idx] .-= 2 .* r .* vy`.
_apply_reflections!(y, A::SuccessiveReflections, x, order) = begin
    (;idxs, reflections) = A
    y .= x
    isempty(idxs) && return y
    buffer = similar(y, length(first(idxs)))
    for i in order
        idx, r = idxs[i], reflections[i]
        gathered = view(buffer, 1:length(idx))
        @inbounds for (k, j) in enumerate(idx)
            gathered[k] = y[j]
        end
        vy = dot(r, gathered)
        @inbounds for (k, j) in enumerate(idx)
            y[j] -= 2 * r[k] * vy
        end
    end
    y
end
LinearAlgebra.mul!(y::AbstractVector, A::SuccessiveReflections, x::AbstractVector) =
    _apply_reflections!(y, A, x, reverse(eachindex(A.idxs)))
LinearAlgebra.ldiv!(y::AbstractVector, A::SuccessiveReflections, x::AbstractVector) =
    _apply_reflections!(y, A, x, eachindex(A.idxs))
ScaleThenReflect{T,I,V} = MatrixFactorization{T,SuccessiveReflections{T,I},Diagonal{T,V}}

# A scale `L` the sampler learned (`scale_options[active_transformation]`) is
# also the square root of a Gaussian `N(μ, L * L')`, which a caller can use as a
# reference distribution: a draw is `μ + L * z`, a whitening solve `L \ (x - μ)`,
# and the normalizing constant needs `log|det L|`. Base answers the solve and
# the determinant through `lu`, which indexes the matrix element by element and
# so throws `CanonicalIndexError` on these index-free operators. Each expression
# therefore defines them from its factors, without forming a d × d matrix.
Base.:\(A::AbstractMatrixExpression, x::AbstractVector) =
    ldiv!(similar(x, promote_type(eltype(A), eltype(x)), size(A, 2)), A, x)
# One reflection `y[idx] -= 2 r (r ⋅ y[idx])` is `I - 2 r r'` on the coordinates
# `idx`, whose determinant is `1 - 2 r ⋅ r` (the matrix determinant lemma): -1
# for the unit `r` a fit stores, and exact for whatever `r` the operator holds.
LinearAlgebra.logabsdet(A::SuccessiveReflections) = begin
    l, s = zero(eltype(A)), one(eltype(A))
    for r in A.reflections
        δ = 1 - 2 * dot(r, r)
        l += log(abs(δ))
        s *= sign(δ)
    end
    (l, s)
end
LinearAlgebra.logabsdet(A::MatrixInverse) = begin
    l, s = _logabsdet(parent(A))
    (-l, s)
end
LinearAlgebra.logabsdet(A::MatrixFactorization) = begin
    l1, s1 = _logabsdet(A.m1)
    l2, s2 = _logabsdet(A.m2)
    (l1 + l2, s1 * s2)
end
LinearAlgebra.det(A::AbstractMatrixExpression) = begin
    l, s = logabsdet(A)
    s * exp(l)
end
# A factor may be a transposed operator from another package (the `:pathfinder`
# scale holds a transposed Pathfinder Woodbury factor). A real matrix and its
# transpose share their determinant, so take it from the parent, which defines
# it; Base's `logabsdet` would index the transpose instead.
_logabsdet(A) = logabsdet(A)
_logabsdet(A::Union{Transpose{<:Real},Adjoint{<:Real}}) = _logabsdet(parent(A))

"""
    scale_data(L) -> (; diagonal, indices, reflections)

The plain-data form of a scale `L` the samplers learn: `scale_options.diagonal`
or `scale_options.adaptive` of an [`adaptive_warmup_mcmc`](@ref) result or
checkpoint, or a [`ContinuousNUTSState`](@ref)'s `scale`. Every field is a fresh
array (`diagonal::Vector{Float64}`, `indices::Vector{Vector{Int}}`,
`reflections::Vector{Vector{Float64}}`), never an alias of `L`.
[`scale_from_data`](@ref) rebuilds the operator.

`L` is `H₁ ⋯ H_k · Diagonal(diagonal)` with `k = length(reflections)`, where
`H_i = I - 2 P_iᵀ r_i r_iᵀ P_i`, `r_i = reflections[i]`, and `P_i` selects the
coordinates `indices[i]`. On a vector, in O(d · k):

* `y = L * z`: `y = diagonal .* z`, then for `i = k, …, 1`,
  `y[indices[i]] .-= 2 .* r_i .* dot(r_i, y[indices[i]])`;
* `y = L \\ x`: `y = copy(x)`, the same step for `i = 1, …, k`, then
  `y ./= diagonal`;
* `log|det L| = sum(log ∘ abs, diagonal) + sum(log(abs(1 - 2 dot(r_i, r_i))))`,
  whose second sum is zero for the unit `r_i` a fit stores.

A `Diagonal` has no reflections. A product of two diagonals, which is what the
`:pathfinder` option is after a diagonal `init = (; position, squared_scale)`
(no Pathfinder run), has no reflections either, and its `diagonal` is the two
factors' entrywise product. That product is rounded once per coordinate, so
the rebuilt scale agrees with such an `L` to rounding, not bit for bit. Any
other scale is an `ArgumentError`, including the `:pathfinder` option after a
Pathfinder run, whose low-rank factor has no such form.
"""
scale_data(L::Diagonal) = (; diagonal=Vector{Float64}(L.diag),
    indices=Vector{Int}[], reflections=Vector{Float64}[])
scale_data(L::MatrixFactorization{<:Any,<:Diagonal,<:Diagonal}) =
    (; diagonal=Vector{Float64}(L.m1.diag .* L.m2.diag),
    indices=Vector{Int}[], reflections=Vector{Float64}[])
scale_data(L::ScaleThenReflect) = (; diagonal=Vector{Float64}(L.m2.diag),
    indices=[Vector{Int}(idx) for idx in L.m1.idxs],
    reflections=[Vector{Float64}(r) for r in L.m1.reflections])
scale_data(L::AbstractMatrix) = throw(ArgumentError(
    "`scale_data` takes a `Diagonal`, a product of two `Diagonal`s or a " *
    "successive-reflections scale (the `:diagonal` and `:adaptive` entries of " *
    "`scale_options`, and the `:pathfinder` entry after a diagonal `init`); got " *
    "a $(nameof(typeof(L))). The `:pathfinder` entry after a Pathfinder run, a " *
    "low-rank factor, has no plain-data form."))

"""
    scale_from_data(data) -> L

Rebuild the scale that `data` describes, in the form [`scale_data`](@ref)
returns: `(; diagonal, indices, reflections)`, any object with those three
properties. The result is a `WarmupHMC.ScaleThenReflect` (with no reflections
for diagonal data) that [`FixedKernelNUTSState`](@ref) takes as `metric` and
that answers `L * z`, `L \\ x`, `mul!`, `ldiv!`, `logabsdet` and `det` without
forming a d × d matrix. Its products, solves and the kernel built from it are
bit-identical to those of the `Diagonal` or reflection scale `data` was taken
from, and agree to rounding with a product of two diagonals. `data` is copied.

An `ArgumentError` names the offending entry when the data cannot describe such
a scale: `indices` and `reflections` differ in length; a `diagonal` entry is not
finite and positive; an index set is empty, leaves `1:length(diagonal)`, repeats
a coordinate, or differs in length from its reflection; a reflection entry is
not finite; or an index set is longer than the first. A fitted scale's index
sets only shrink, and the product's work buffer is sized by the first one.
"""
function scale_from_data(data)
    diagonal = Vector{Float64}(data.diagonal)
    indices = [Vector{Int}(idx) for idx in data.indices]
    reflections = [Vector{Float64}(r) for r in data.reflections]
    d = length(diagonal)
    d >= 1 || throw(ArgumentError("`diagonal` is empty."))
    length(indices) == length(reflections) || throw(ArgumentError(
        "`indices` has $(length(indices)) index sets but `reflections` has " *
        "$(length(reflections)) reflections; each reflection needs its index set."))
    for (j, s) in enumerate(diagonal)
        _usable_scale(s) || throw(ArgumentError(
            "`diagonal[$j]` is $s; a scale entry must be finite and positive."))
    end
    for (i, (idx, r)) in enumerate(zip(indices, reflections))
        isempty(idx) && throw(ArgumentError("`indices[$i]` is empty."))
        all(j -> 1 <= j <= d, idx) || throw(ArgumentError(
            "`indices[$i]` holds a coordinate outside 1:$d."))
        allunique(idx) || throw(ArgumentError(
            "`indices[$i]` repeats a coordinate; a reflection acts on distinct coordinates."))
        length(r) == length(idx) || throw(ArgumentError(
            "`reflections[$i]` has $(length(r)) entries but `indices[$i]` has $(length(idx))."))
        all(isfinite, r) || throw(ArgumentError(
            "`reflections[$i]` holds a non-finite entry."))
        length(idx) <= length(first(indices)) || throw(ArgumentError(
            "`indices[$i]` has $(length(idx)) coordinates, more than `indices[1]` " *
            "($(length(first(indices)))); the index sets may only shrink."))
    end
    MatrixFactorization(
        SuccessiveReflections(indices, reflections, zeros(d), zeros(d), zeros(d)),
        Diagonal(diagonal))
end

# Top left singular vector of `g` (d × n): the direction `tsvd(g)[1][:, 1]`
# returns. Power iteration on `g * g'`, applied as two products, never forms a
# d × d matrix: O(d n) per iteration (linear-in-d rule, decision `1o12joq`).
function _top_left_singular_vector(g; maxiter=1000, tol=1e-12)
    v = normalize!(ones(size(g, 1)))
    w, u = similar(v), zeros(eltype(v), size(g, 2))
    for _ in 1:maxiter
        mul!(u, g', v)
        mul!(w, g, u)
        nw = norm(w)
        nw > 0 || return v
        w ./= nw
        converged = 1 - abs(dot(w, v)) < tol
        v, w = w, v
        converged && break
    end
    v
end

# The largest singular value of an operator M given through its normal operator
# `normal!(w, v)`, which writes M'M v into `w`: power iteration on M'M, whose
# Rayleigh quotient approaches σ_max(M)² from below. O(d) workspace, one
# application of the normal operator per step; the start vector is fixed, so the
# result draws no random number.
function _largest_singular_value(normal!, d; maxiter=1000, rtol=1e-8)
    v = normalize!([1 + (i - 1) / d for i in 1:d])
    w = similar(v)
    λ = 0.0
    for _ in 1:maxiter
        normal!(w, v)
        λnew = dot(v, w)
        nw = norm(w)
        isfinite(nw) || return Inf
        nw > 0 || return 0.0
        w ./= nw
        v, w = w, v
        converged = abs(λnew - λ) <= rtol * λnew
        λ = λnew
        converged && break
    end
    sqrt(max(λ, 0.0))
end

# `g` for `tsvd`, with every product checked. TSVD 0.4.4 divides each Lanczos vector
# by its length without looking at it. A vector that vanished turns into NaN, which
# shows in the next product, before the bidiagonal matrix holds it. LAPACK returns
# for every finite bidiagonal matrix, but can loop forever on a non-finite one. The
# sum bounds the length that `tsvd` computes from the product, so that is finite too.
struct _CheckedProducts{M}
    g::M
end
Base.size(a::_CheckedProducts, dims...) = size(a.g, dims...)
Base.eltype(a::_CheckedProducts) = eltype(a.g)
Base.adjoint(a::_CheckedProducts) = _CheckedProducts(a.g')
Base.:*(a::_CheckedProducts, x::AbstractVector) = begin
    y = a.g * x
    isfinite(sum(abs, y)) || error("the Lanczos iteration broke down: the block has no direction left")
    y
end

# How far the scale `B` is from the scale `A`, as metrics: the relative condition
# number σ_max(A⁻¹B) · σ_max(B⁻¹A) of the change A → B. Two power iterations of
# operator products, O(d · reflections) each, never a d × d matrix (decision
# `1o12joq`). An orthogonal factor does not count (B = A·Q gives 1: the same
# kinetic energy), and for two diagonals it is the max/min of their ratio, the
# marginal-scale condition the restart test has always used.
function _relative_metric_condition(A, B)
    d = LinearAlgebra.checksquare(A)
    t1, t2 = zeros(d), zeros(d)
    At, Bt = A', B'
    forward!(w, v) = (mul!(t1, B, v); ldiv!(t2, A, t1); ldiv!(t1, At, t2); mul!(w, Bt, t1); w)
    backward!(w, v) = (mul!(t1, A, v); ldiv!(t2, B, t1); ldiv!(t1, Bt, t2); mul!(w, At, t1); w)
    _largest_singular_value(forward!, d) * _largest_singular_value(backward!, d)
end

# The fallback used to be `eigen(Symmetric(cov(g')))`: a dense d × d covariance
# and eigendecomposition (O(d²) memory, O(d³) time), and the top eigenvector of
# the CENTERED covariance, a different vector from the uncentered singular
# vector `tsvd` returns (todo `0hsdtfg`). The power iteration computes the same
# quantity as `tsvd`, linearly.
#
# A 1 × n block (one coordinate left in `update_loss!`'s reflection loop) has a
# one-dimensional column space, so its top left singular vector is `[1]` — the
# vector the fallback returns for it, exactly. `tsvd` cannot compute it: the first
# Lanczos step already spans that space, so the next residual is zero or rounding
# noise. An exact zero puts NaN into the bidiagonal, and LAPACK's `bdsdc!` then
# throws `LAPACKException(2)`, on about a third of 1 × n blocks. Each such call
# logged an error with a stack trace (snag `tsvd-fallback-er-38ce8e53`). Blocks
# with two or more rows of ordinary draws leave rounding noise and pass, also when
# they are rank-deficient.
#
# A block can still run out of directions exactly: two draws leave rounding noise
# after two reflections, sometimes with a column of zeros. `bdsdc!` does not always
# throw then. On some OpenBLAS builds it never returns, and no fallback catches
# that, so both `tsvd` calls get the block as `_CheckedProducts`.
grad_cov_ev(p, g) = size(g, 1) == 1 ? ones(1) : try
    tsvd(_CheckedProducts(g); initvec=ones(size(g, 1)))[1][:, 1]
catch e
    @error "tsvd(...) failed, falling back to power iteration" size(g) exception=(e, catch_backtrace())
    _top_left_singular_vector(g)
end
# How many reflections one fit may add, unless the sampler is told otherwise
# (`max_reflections`). Every reflection is stored over the coordinates that were
# still badly fitted when it was found, and every metric product applies all of
# them, so storage, a product and the fit itself are O(d · max_reflections): linear
# in the dimension for a fixed bound (decision `1o12joq`). Unbounded, a strongly
# correlated target keeps adding reflections until ~0.47·d² entries are stored at
# d = 400 (go/no-go `04q64y5`). The user asked for a bound that is smallish by
# default and tunable.
const _DEFAULT_MAX_REFLECTIONS = 16
# How many of the bad block's leading gradient singular directions the loop tries
# before it stops (decision `01buaqu`). The top direction is reflected when it
# passes the 1-D check, as before. When it fails, the next ones are tried in
# singular order and the first that passes is reflected; 1 stops at the first
# failure, the earlier rule. The top direction fails often off the Gaussian: a
# coordinate whose scale varies across the window (a funnel's neck and mouth, a
# scale mixture) has the largest gradient spread and no single scale fits it, so
# the earlier rule left every correlation behind it unfitted (snag
# `adaptive-metric-ec8b47d3`). The search runs only on a failing top direction,
# and one truncated SVD of rank `n_directions` costs O(n_directions · m · n) per
# Lanczos step on an m × n block, so the fit stays linear in the dimension.
const _DEFAULT_N_DIRECTIONS = 10
update_loss!(t::SuccessiveReflections, p, g; threshold=log(2), v_f=grad_cov_ev, idx_f=v->argmax(v.^2), max_reflections=_DEFAULT_MAX_REFLECTIONS,
             n_directions=_DEFAULT_N_DIRECTIONS, kwargs...) = begin
    (;idxs, reflections, s1, s2, transformation_losses) = t
    dimension = LinearAlgebra.checksquare(t)
    s1 .= std.(eachrow(p))
    s2 .= std.(eachrow(g))
    @. transformation_losses = abs2(log(s1 * s2))
    bad_idxs = collect(1:dimension)
    # empty!(splits1)
    empty!(idxs)
    empty!(reflections)
    @views while length(bad_idxs) > 0
        filter!(i->transformation_losses[i]>=threshold, bad_idxs)
        length(bad_idxs) == 0 && break
        length(idxs) >= max_reflections && break

        # A contiguous copy of the bad block, so the SVD's and the 1-D checks'
        # products are BLAS ones (on a row view with an index vector they fall
        # back to generic ones). The reflected rows are written back below: the
        # diagonal fit reads the reflected window next.
        bad_p = copy(p[bad_idxs, :])
        bad_g = copy(g[bad_idxs, :])
        v, l = _reflection_direction(v_f, bad_p, bad_g, threshold, n_directions)
        # display((;n=length(bad_idxs),threshold,v_f) => l)
        l > threshold && break

        push!(idxs, copy(bad_idxs))
        v[idx_f(v)] -= -sign(v[idx_f(v)])
        normalize!(v)
        push!(reflections, v)
        vp = v' * bad_p
        vg = v' * bad_g
        bad_p .-= 2 .* v * vp
        bad_g .-= 2 .* v * vg
        p[bad_idxs, :] .= bad_p
        g[bad_idxs, :] .= bad_g
        s1[bad_idxs] .= std.(eachrow(bad_p))
        s2[bad_idxs] .= std.(eachrow(bad_g))
        @. transformation_losses[bad_idxs] = abs2(log(s1[bad_idxs] * s2[bad_idxs]))
    end
    t
end

# The 1-D check's loss of the unit direction `v` on the bad block: the loss the
# coordinate `v` is reflected onto will have.
_direction_loss(v, p, g) = abs2(log(std(v' * p) * std(v' * g)))

# The direction the reflection loop reflects next and its 1-D loss: the top left
# singular vector of the gradients (`v_f`) if it passes, else the first of the
# next `n_directions - 1` singular vectors that does. When none passes, the top
# one and its loss, and the loop stops.
_reflection_direction(v_f, p, g, threshold, n_directions) = begin
    v = v_f(p, g)
    l = _direction_loss(v, p, g)
    (l <= threshold || n_directions <= 1) && return v, l
    for u in Iterators.drop(_leading_directions(g, n_directions), 1)
        lu = _direction_loss(u, p, g)
        lu <= threshold && return u, lu
    end
    v, l
end

# The leading `k` left singular vectors of `g` (m × n), in singular order, or all
# `min(m, n)` of them when there are fewer. A block of at most `k + 1` rows or `3k`
# draws takes a dense SVD, linear in the larger dimension; a larger one a truncated
# SVD, O(k m n) per Lanczos step. `tsvd` must not be asked for more directions than
# the block has: 0.4.4 returns repeated ones, and the fix for its issue 47 throws,
# which would leave a short window with its top direction only. Each reflection uses
# up one direction of the draws, so the bound on `n` leaves room for the reflections
# before this search. If the truncated SVD fails, only the top direction is returned
# (power iteration), as in `grad_cov_ev`.
_leading_directions(g, k) = begin
    m, n = size(g)
    m == 1 && return [ones(1)]
    U = if m <= k + 1 || n <= 3k
        svd(Matrix(g)).U
    else
        try
            tsvd(_CheckedProducts(g), k; initvec=ones(m))[1]
        catch e
            @error "tsvd(..., $k) failed, searching the top direction only" size(g) exception=(e, catch_backtrace())
            reshape(_top_left_singular_vector(g), m, 1)
        end
    end
    [U[:, j] for j in 1:min(k, size(U, 2))]
end
# A diagonal scale entry the kinetic energy can use: DynamicHMC divides by it on
# every momentum draw (`rand_p` → `ldiv!`), so a zero is a `SingularException`, a
# value below `floatmin` overflows the momentum, and a non-finite one poisons
# every position the trajectory visits.
_usable_scale(s) = isfinite(s) && s >= floatmin(s)

# Per coordinate, the window's position spread `s1` and gradient spread `s2`
# estimate the scale `sqrt(s1/s2)` and the loss `s1*s2`: for a Gaussian
# coordinate with standard deviation σ, s1 ≈ σ and s2 ≈ 1/σ, so the estimate is σ
# and the loss is 1 when the frame fits. Degenerate evidence — non-finite spreads,
# an estimate that under- or overflows — yields no usable scale: the coordinate
# keeps its previous one. Any degenerate coordinate, including one whose recorded
# positions never moved (s1 = 0), makes the frame score `Inf`, so it can never
# look BETTER fitted than a frame with real evidence (s1 = 0 used to score 0, the
# best loss possible, and won).
update_loss!(t::Diagonal, p, g; tail_limits=nothing, kwargs...) = mean(1:LinearAlgebra.checksquare(t)) do i
    pi, gi = view(p, i, :), view(g, i, :)
    mean_gradient = mean(gi)
    s1, s2 = std(pi), std(gi; mean=mean_gradient)
    tail_scale = sqrt(2.) / abs(mean_gradient)
    scale, loss, limited = if s2 == 0
        # Constant gradient: assume Laplace.
        tail_scale, Inf, true
    elseif s1 == 0
        # The positions never moved, so the previous scale was too small to
        # resolve even one step there, and keeping it keeps the coordinate frozen
        # for good. The gradient still varied: size the coordinate from its spread
        # alone, 1/std(gradient) (the scale a Gaussian's gradient spread implies),
        # never below the scale that was already too small. A restart point, not
        # evidence of fit, so the frame still scores `Inf`.
        max(t[i,i], inv(s2)), Inf, false
    else
        curvature_scale = sqrt(s1 / s2)
        # On one side of a Laplace tail the slope sets a length scale even
        # when roundoff or slight curvature gives the gradients some spread.
        use_tail = isfinite(s1) && tail_scale < curvature_scale &&
            (all(>=(0), gi) || all(<=(0), gi))
        (use_tail ? tail_scale : curvature_scale), s1 * s2, use_tail
    end
    usable = _usable_scale(scale)
    # mean(f, axes) can evaluate f twice on the first axis.
    isnothing(tail_limits) || (tail_limits[i] = usable && limited)
    usable || return Inf
    t[i,i] = scale
    loss
end
update_loss!(t::MatrixFactorization, p, g; kwargs...) = update_loss!(t.m2, t.m1 \ p, t.m1' * g; kwargs...)
update_loss!(t::ScaleThenReflect, p, g; kwargs...) = _fit_scale_then_reflect!(t, p, g; kwargs...)
function _fit_scale_then_reflect!(t, p, g; max_reflections=_DEFAULT_MAX_REFLECTIONS,
             collective_reflection=true, tail_limits=nothing, kwargs...)
    # The reflection fit works in place; keep the caller's halo available to
    # subsequent candidates, and fit the diagonal on the reflected copies.
    bp, bg = copy(p), copy(g)
    update_loss!(t.m1, bp, bg; max_reflections, kwargs...)
    loss = update_loss!(t.m2, bp, bg; tail_limits, kwargs...)
    collective_reflection && max_reflections > 0 && isfinite(loss) || return loss
    # A distributed ridge can leave only one coordinate above the marginal
    # screen. Try the leading centered POSITION direction over all coordinates
    # as a second starting frame, then spend the remaining reflection budget on
    # the usual gradient search. TSVD uses the halo directly, never a d × d
    # covariance. Both fits stay O(d) for fixed halo size and reflection cap.
    # Keep the projected-direction check: reducing the mean loss alone can
    # conceal a strongly curved collective axis. Require a 10% whole-frame
    # improvement as well, the margin used for block centering candidates.
    threshold = get(kwargs, :threshold, log(2))
    ratios = std.(eachrow(p)) .* std.(eachrow(g))
    maximum(abs2 ∘ log, ratios) >= threshold || return loss
    all(isfinite, p) && all(isfinite, g) || return loss
    bp .= p .- mean(p; dims=2)
    v = grad_cov_ev(g, bp)
    _direction_loss(v, p, g) <= threshold || return loss
    pivot = argmax(abs2.(v))
    v[pivot] += copysign(one(eltype(v)), v[pivot])
    normalize!(v)
    bp .= p .- 2 .* v * (v' * p)
    bg .= g .- 2 .* v * (v' * g)
    candidate = SuccessiveReflections(size(p, 1))
    update_loss!(candidate, bp, bg; max_reflections=max_reflections-1, kwargs...)
    diagonal = copy(t.m2)
    candidate_limits = isnothing(tail_limits) ? nothing : similar(tail_limits)
    candidate_loss = update_loss!(diagonal, bp, bg; tail_limits=candidate_limits, kwargs...)
    if 1.1 * candidate_loss < loss
        empty!(t.m1.idxs)
        empty!(t.m1.reflections)
        push!(t.m1.idxs, collect(axes(p, 1)))
        push!(t.m1.reflections, v)
        append!(t.m1.idxs, candidate.idxs)
        append!(t.m1.reflections, candidate.reflections)
        t.m1.s1 .= candidate.s1
        t.m1.s2 .= candidate.s2
        t.m1.transformation_losses .= candidate.transformation_losses
        t.m2.diag .= diagonal.diag
        isnothing(tail_limits) || copyto!(tail_limits, candidate_limits)
        return candidate_loss
    end
    loss
end
