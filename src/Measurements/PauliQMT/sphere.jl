"""
    PauliQMTSphereCache{T}

Holds `x = transform(rho)`, `trv = Tr(rho)`, the weight operator
`Grho = grad_rho[L](rho)` (canonical: as if `negative=false`,
`include_trace_penalty=false`) and `radial = ⟨U, 2*Grho*U⟩`, everything the
U-space Hessian-vector product needs but that does not depend on the tCG
search direction Xi.
"""
mutable struct PauliQMTSphereCache{T}
    n::Int
    d::Int
    U::Matrix{T}
    x::Vector{T}
    trv::Float64
    Grho::Matrix{T}
    radial::Float64
    f::Any
    atol::Float64
    GrhoU::Matrix{T}
end

function PauliQMTSphereCache(::Type{T}, n::Integer, k::Integer) where {T}
    n >= 0 || throw(ArgumentError("n must be nonnegative."))

    M, d = _M_from_n(n), _d_from_n(n)

    return PauliQMTSphereCache{T}(
        Int(n),
        d,
        Matrix{T}(undef, d, k),
        Vector{T}(undef, M),
        0.0,
        Matrix{T}(undef, d, d),
        0.0,
        nothing,
        1e-16,
        Matrix{T}(undef, d, k),
    )
end

function _resize_sphere_cache!(cache::PauliQMTSphereCache{T}, n::Integer, k::Integer) where {T}
    M, d = _M_from_n(n), _d_from_n(n)

    size(cache.U) == (d, k) || (cache.U = Matrix{T}(undef, d, k))
    length(cache.x) == M || resize!(cache.x, M)
    size(cache.Grho) == (d, d) || (cache.Grho = Matrix{T}(undef, d, d))
    size(cache.GrhoU) == (d, k) || (cache.GrhoU = Matrix{T}(undef, d, k))

    cache.n = Int(n)
    cache.d = d

    return cache
end

"""
    _update_sphere_cache_from_x!(cache, x, trv, f, U, d, n; atol, work, config)

Shared core of `qmt_update_sphere_cache!` and `qmt_update_sphere_cache_from_x!`:
rebuild `Grho`/`radial` (and snapshot `x`, `trv`, `f`, `atol`, `U`) from an
already Pauli-transformed `x = transform(rho)` and `trv = Tr(rho)`, without
transforming `rho` itself -- the caller either just did that transform (this
function's own `x` argument is `localwork.v` in that case) or already had
`x`/`trv` on hand from a prior `qmt_kl_divergence_and_transform!` call at the
same `rho`. `copyto!(cache.x, x)` happens before `pauli_synthesis!` reuses
`work`'s scratch below, since `x` and that scratch may be the same buffer
when called from `qmt_update_sphere_cache!`.
"""
function _update_sphere_cache_from_x!(
    cache::PauliQMTSphereCache,
    x::AbstractVector,
    trv::Real,
    f,
    U::AbstractMatrix,
    d::Integer,
    n::Integer;
    atol::Real=1e-16,
    work::Union{Nothing,PauliQMTWorkspaceH}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    size(U, 1) == d || throw(ArgumentError("U must have size d × k."))

    M = _M_from_n(n)
    Tout = promote_type(ComplexF64, eltype(x), eltype(f), eltype(U))
    localwork = _get_workspaceH(work, Tout, n)

    cI_grad = _gradient_coefficients_from_x!(localwork.c, x, trv, f, 2:M, M, Tout; atol=atol, config=config)

    _resize_sphere_cache!(cache, n, size(U, 2))

    copyto!(cache.x, x)
    cache.trv = Float64(trv)

    cWmat_grad = reshape(localwork.c, _qmt_output_size(n))
    scale_grad = inv(2 * (M - 1))
    pauli_synthesis!(cache.Grho, cWmat_grad, n; work=localwork,
                     scale=scale_grad, shift=cI_grad * scale_grad, config=config)

    copyto!(cache.U, U)

    mul!(cache.GrhoU, cache.Grho, cache.U)
    cache.radial = 2 * real(dot(cache.U, cache.GrhoU))

    cache.f = f
    cache.atol = Float64(atol)

    return cache
end

"""
    qmt_update_sphere_cache!(cache, rho, f, U; atol=1e-16, trrho=nothing, work=nothing, config=DEFAULT_QMT_CONFIG)

Recompute `x`, `trv`, `Grho`, `radial` (and snapshot `f`, `atol`, `U`) from
the current `(rho, f, U)`. Call once per accepted iterate -- not once per
Hessian-vector product. `cache` is resized in place if `n` or `size(U,2)`
differ from what it currently holds.
"""
function qmt_update_sphere_cache!(
    cache::PauliQMTSphereCache,
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix;
    atol::Real=1e-16,
    trrho::Union{Nothing,Real}=nothing,
    work::Union{Nothing,PauliQMTWorkspaceH}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f))
    localwork = _get_workspaceH(work, Tout, n)

    _resize_sphere_cache!(cache, n, size(U, 2))
    x = cache.x
    trv = Float64(real(_trrho_value(rho, trrho)))
    _pauli_expectations!(x, rho, localwork.shuffle, n; config=config)

    return _update_sphere_cache_from_x!(
        cache, x, trv, f, U, d, n;
        atol=atol, work=localwork, config=config,
    )
end

"""
    qmt_kl_divergence_and_transform!(x, rho, f; atol=1e-16, trrho=nothing, work=nothing, config=DEFAULT_QMT_CONFIG) -> (kl, trv)

Pauli-transform `rho` into the caller-supplied `x` (length `4^n`) and return
its KL divergence against `f` in the same pass, alongside `trv = Tr(rho)`.
"""
function qmt_kl_divergence_and_transform!(
    x::AbstractVector,
    rho::AbstractMatrix,
    f;
    atol::Real=1e-16,
    trrho::Union{Nothing,Real}=nothing,
    work::Union{Nothing,PauliQMTWorkspaceH}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    _, n = _check_square_power2(rho; name="rho")
    n >= 1 || throw(ArgumentError("qmt_kl_divergence_and_transform! requires n >= 1."))

    M = _M_from_n(n)
    length(x) == M || throw(ArgumentError("x has wrong length."))

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f))
    localwork = _get_workspaceH(work, Tout, n)

    trv = Float64(real(_trrho_value(rho, trrho)))
    _pauli_expectations!(x, rho, localwork.shuffle, n; config=config)

    kl = _kl_term_from_x(x, trv, f, 2:M, M, Tout; atol=atol, config=config)::Float64

    return kl, trv
end

"""
    qmt_update_sphere_cache_from_x!(cache, x, trv, f, U; atol=1e-16, work=nothing, config=DEFAULT_QMT_CONFIG)

Like `qmt_update_sphere_cache!`, but `x = transform(rho)` and `trv = Tr(rho)`
are supplied directly instead of recomputed from `rho` -- for a caller that
already has them from a prior `qmt_kl_divergence_and_transform!` call at the
same `rho` (typically: the `rho` a trust-region step just proposed, once
that step has been accepted). `x` is copied into `cache.x`, never aliased,
matching `qmt_update_sphere_cache!`'s own contract; the caller's `x` buffer
is left untouched and reusable afterward.
"""
function qmt_update_sphere_cache_from_x!(
    cache::PauliQMTSphereCache,
    x::AbstractVector,
    trv::Real,
    f,
    U::AbstractMatrix;
    atol::Real=1e-16,
    work::Union{Nothing,PauliQMTWorkspaceH}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d = size(U, 1)
    ispow2(d) || throw(ArgumentError("size(U,1) must be a power of two."))
    n = trailing_zeros(d)
    length(x) == _M_from_n(n) || throw(ArgumentError("x has the wrong length for size(U,1)."))

    return _update_sphere_cache_from_x!(cache, x, trv, f, U, d, n; atol=atol, work=work, config=config)
end

"""
    _rhess_sphere_core!(Y, cache, Xi; work, config)

`_c_hessian_raw!`'s Xi-dependent half only, reading `x`/`trv`/`Grho`/`f`/`atol`
from `cache` instead of recomputing them; the ambient (Euclidean, canonical)
Hessian-vector product. Shared by `qmt_rhess_sphere_cached!` below.
"""
function _rhess_sphere_core!(
    Y::AbstractMatrix,
    cache::PauliQMTSphereCache,
    Xi::AbstractMatrix;
    work::Union{Nothing,PauliQMTWorkspaceH},
    config::QMTConfig,
)
    size(Xi) == size(cache.U) || throw(ArgumentError("Xi must have the same size as U."))
    _check_pauli_action_output!(Y, cache.d, size(cache.U, 2))

    n = cache.n
    M = _M_from_n(n)
    Tout = promote_type(eltype(cache.Grho), eltype(Xi), eltype(Y))
    localwork = _get_workspaceH(work, Tout, n)

    mul!(localwork.Geta, Xi, cache.U')

    tre = 2 * _realtrace(localwork.Geta)
    _pauli_expectations!(localwork.v2, localwork.Geta, localwork.shuffle, n; config=config)

    cI_hess = _hessian_coefficients_core!(
        localwork.c, cache.x, localwork.v2, cache.trv, tre, cache.f, M, Tout;
        atol=cache.atol, etascale=2, config=config,
    )::Tout

    scale_hess = inv(4 * (M - 1))
    cWmat_hess = reshape(localwork.c, _qmt_output_size(n))
    _pauli_synthesis_with_buffer!(localwork.G, cWmat_hess, n, localwork.v, localwork.shuffle;
                                  scale=scale_hess, shift=scale_hess * cI_hess, config=config)

    mul!(Y, localwork.G, cache.U, 2, 0)
    mul!(Y, cache.Grho, Xi, 2, 1)

    return Y
end

"""
    qmt_rhess_sphere_cached!(Y, cache, Xi; negative=true, work=nothing, config=DEFAULT_QMT_CONFIG)

`qmt_rhess_c_loglikelihood!` with `x`, `Grho`, `radial` taken from `cache`
instead of rebuilt from `(rho, f)` on every call -- see `_rhess_sphere_core!`
for the shared formula. `cache` must have been built from the same `(rho, f,
U)` this Hessian-vector product is meant to be evaluated at (via
`qmt_update_sphere_cache!`); mutating `rho`/`U`/`f` afterward without
refreshing `cache` leaves it silently stale, the same precondition
`_c_hessian_raw!` places on its own `(rho, f, U, Xi)` arguments. `f` is
stored by reference (not copied), so mutating it in place is doubly unsafe:
`_rhess_sphere_core!` reads `cache.f` fresh on every call, while `Grho` and
`radial` were already computed from whatever `f` held at update time -- an
in-place-mutated `f` produces a cache whose Hessian and gradient terms are
inconsistent with each other, not merely stale.
"""
function qmt_rhess_sphere_cached!(
    Y::AbstractMatrix,
    cache::PauliQMTSphereCache,
    Xi::AbstractMatrix;
    negative::Bool=true,
    work::Union{Nothing,PauliQMTWorkspaceH}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    _rhess_sphere_core!(Y, cache, Xi; work=work, config=config)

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

`grad L(U) = P_U(2 * Grho * U)`, with `Grho` taken from `cache` (already
current) instead of being rebuilt from `(rho, f)` the way
`qmt_egrad_c_loglikelihood!` does.
"""
function qmt_rgrad_sphere_cached!(
    grad::AbstractMatrix,
    cache::PauliQMTSphereCache;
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
