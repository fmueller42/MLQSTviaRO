"""
    ProductQMTSphereCache{T}

Holds the product POVM `spec`, the outcome probabilities `q = Tr(E_k rho)`, the
weight operator `Grho = grad_rho[L](rho)` (canonical: as if `negative=false`,
`include_trace_penalty=false`) and `radial = <U, 2*Grho*U>` -- everything the
factor-space Hessian-vector product needs that does not depend on the tCG
search direction `Xi`.
"""
mutable struct ProductQMTSphereCache{T,R<:Real}
    n::Int
    d::Int
    spec::ProductPOVM
    U::Matrix{T}
    q::Vector{R}
    Grho::Matrix{T}
    radial::Float64
    f::Any
    atol::Float64
    GrhoU::Matrix{T}
    mIdx::Union{Nothing,Vector{Int}}
end

function ProductQMTSphereCache(
    ::Type{T}, spec::ProductPOVM, n::Integer, k::Integer,
) where {T}
    n >= 1 || throw(ArgumentError("n must be at least 1."))

    d = _d_from_n(n)
    N = num_outcomes(spec, n)

    R = _realtype(T)

    return ProductQMTSphereCache{T,R}(
        Int(n),
        d,
        spec,
        Matrix{T}(undef, d, k),
        Vector{R}(undef, N),
        Matrix{T}(undef, d, d),
        0.0,
        nothing,
        1e-16,
        Matrix{T}(undef, d, k),
        nothing,
    )
end

function _resize_product_sphere_cache!(
    cache::ProductQMTSphereCache{T}, n::Integer, k::Integer,
) where {T}
    d = _d_from_n(n)
    N = num_outcomes(cache.spec, n)

    size(cache.U) == (d, k) || (cache.U = Matrix{T}(undef, d, k))
    length(cache.q) == N || resize!(cache.q, N)
    size(cache.Grho) == (d, d) || (cache.Grho = Matrix{T}(undef, d, d))
    size(cache.GrhoU) == (d, k) || (cache.GrhoU = Matrix{T}(undef, d, k))

    cache.n = Int(n)
    cache.d = d

    return cache
end

function _update_product_sphere_cache_from_q!(
    cache::ProductQMTSphereCache,
    q::AbstractVector,
    f,
    U::AbstractMatrix,
    d::Integer,
    n::Integer,
    mIdx::Union{Nothing,AbstractVector{<:Integer}};
    atol::Real=1e-16,
    work::Union{Nothing,ProductQMTWorkspace}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    size(U, 1) == d || throw(ArgumentError("U must have size d × k."))

    spec = cache.spec
    N = num_outcomes(spec, n)
    length(q) == N || throw(ArgumentError("q must have length $N."))

    Tout = promote_type(ComplexF64, eltype(q), eltype(f), eltype(U))
    localwork = _get_product_workspace(work, Tout, spec, n)

    _resize_product_sphere_cache!(cache, n, size(U, 2))
    _copy_real!(cache.q, q; config=config)

    idxs = _product_selection!(localwork, spec, n, mIdx)
    _product_gradient_weights!(localwork.qeta, cache.q, f, N, idxs; atol=atol, config=config)
    scale_grad = inv(_product_pnorm(spec, n, mIdx))
    _product_weighted_operator!(cache.Grho, localwork.qeta, localwork.qbuf, spec, localwork, n, config;
                                scale=scale_grad)

    copyto!(cache.U, U)

    mul!(cache.GrhoU, cache.Grho, cache.U)
    cache.radial = 2 * real(dot(cache.U, cache.GrhoU))

    cache.f = f
    cache.atol = Float64(atol)
    cache.mIdx = mIdx === nothing ? nothing : collect(Int, mIdx)

    return cache
end

"""
    qmt_update_sphere_cache!(cache, rho, f, U, mIdx=nothing; atol=1e-16,
                             work=nothing, config=DEFAULT_QMT_CONFIG)

Recompute `q`, `Grho`, `radial` (and snapshot `f`, `atol`, `U`) from the current
`(rho, f, U)`, using the product POVM the cache was built with. Call once per
accepted iterate -- not once per Hessian-vector product. `cache` is resized in
place if `n` or `size(U,2)` differ from what it currently holds.
"""
function qmt_update_sphere_cache!(
    cache::ProductQMTSphereCache,
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix,
    mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    atol::Real=1e-16,
    work::Union{Nothing,ProductQMTWorkspace}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f))
    localwork = _get_product_workspace(work, Tout, cache.spec, n)

    _product_expectations!(localwork.q, cache.spec, rho, localwork, n; config=config)

    return _update_product_sphere_cache_from_q!(
        cache, localwork.q, f, U, d, n, mIdx; atol=atol, work=localwork, config=config,
    )
end

"""
    qmt_update_sphere_cache_from_q!(cache, q, f, U, mIdx=nothing; atol=1e-16,
                                    work=nothing, config=DEFAULT_QMT_CONFIG)

Like `qmt_update_sphere_cache!`, but the outcome probabilities `q` are supplied
directly instead of recomputed from `rho` -- for a caller that already has them
from `qmt_kl_divergence_and_probabilities!` at the same `rho` (typically the
`rho` a trust-region step just proposed, once that step has been accepted).
`q` is copied into the cache, never aliased; the caller's buffer is left
untouched and reusable afterwards.
"""
function qmt_update_sphere_cache_from_q!(
    cache::ProductQMTSphereCache,
    q::AbstractVector,
    f,
    U::AbstractMatrix,
    mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    atol::Real=1e-16,
    work::Union{Nothing,ProductQMTWorkspace}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d = size(U, 1)
    ispow2(d) || throw(ArgumentError("size(U,1) must be a power of two."))
    n = trailing_zeros(d)

    return _update_product_sphere_cache_from_q!(
        cache, q, f, U, d, n, mIdx; atol=atol, work=work, config=config,
    )
end

function _product_rhess_sphere_core!(
    Y::AbstractMatrix,
    cache::ProductQMTSphereCache,
    Xi::AbstractMatrix;
    work::Union{Nothing,ProductQMTWorkspace},
    config::QMTConfig,
)
    size(Xi) == size(cache.U) || throw(ArgumentError("Xi must have the same size as U."))
    _check_pauli_action_output!(Y, cache.d, size(cache.U, 2))

    n = cache.n
    spec = cache.spec
    N = num_outcomes(spec, n)

    Tout = promote_type(eltype(cache.Grho), eltype(Xi), eltype(Y))
    localwork = _get_product_workspace(work, Tout, spec, n)

    mul!(localwork.Geta, Xi, cache.U')

    _pauli_expectations!(localwork.v2, localwork.Geta, localwork.shuffle, n; config=config)
    _product_analysis!(localwork.qeta, localwork.v2, spec, n, localwork.qbuf; config=config)

    idxs = _product_selection!(localwork, spec, n, cache.mIdx)
    _product_hessian_weights!(
        localwork.qbuf, localwork.qeta, cache.q, cache.f, N, idxs; atol=cache.atol, etascale=2, config=config,
    )
    scale_hess = -inv(_product_pnorm(spec, n, cache.mIdx))
    _product_weighted_operator!(localwork.G, localwork.qbuf, localwork.qeta, spec, localwork, n, config;
                                scale=scale_hess)

    mul!(Y, localwork.G, cache.U, 2, 0)
    mul!(Y, cache.Grho, Xi, 2, 1)

    return Y
end

"""
    qmt_rhess_sphere_cached!(Y, cache, Xi; negative=true, work=nothing,
                             config=DEFAULT_QMT_CONFIG)

`qmt_rhess_c_loglikelihood!` with `q`, `Grho`, `radial` taken from `cache`
instead of rebuilt from `(rho, f)` on every call. `cache` must have been built
from the same `(rho, f, U)` this Hessian-vector product is meant to be
evaluated at; mutating `rho`/`U`/`f` afterwards without refreshing leaves it
silently stale. `f` is stored by reference, so mutating it in place is worse
than stale: the Xi-dependent half would read the new `f` while `Grho` and
`radial` still reflect the old one.
"""
function qmt_rhess_sphere_cached!(
    Y::AbstractMatrix,
    cache::ProductQMTSphereCache,
    Xi::AbstractMatrix;
    negative::Bool=true,
    work::Union{Nothing,ProductQMTWorkspace}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    _product_rhess_sphere_core!(Y, cache, Xi; work=work, config=config)

    _project_tangent!(Y, cache.U)

    radial = cache.radial
    @inbounds @simd for i in eachindex(Y, Xi)
        Y[i] -= radial * Xi[i]
    end

    if negative
        @inbounds @simd for i in eachindex(Y)
            Y[i] = -Y[i]
        end
    end

    return Y
end

"""
    qmt_rgrad_sphere_cached!(grad, cache; negative=true)

`grad L(U) = P_U(2 * Grho * U)`, with `Grho` taken from `cache` instead of
rebuilt from `(rho, f)`.
"""
function qmt_rgrad_sphere_cached!(
    grad::AbstractMatrix,
    cache::ProductQMTSphereCache;
    negative::Bool=true,
)
    mul!(grad, cache.Grho, cache.U, 2, 0)
    _project_tangent!(grad, cache.U)

    if negative
        @inbounds @simd for i in eachindex(grad)
            grad[i] = -grad[i]
        end
    end

    return grad
end
