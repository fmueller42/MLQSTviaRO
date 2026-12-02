"""
    TikhonovSphereCache

Sphere trust-region cache for `KL_mIdx + γ‖rho - prior‖_F^2`: an
unregularized `base` cache (`PauliQMTSphereCache` or `ProductQMTSphereCache`)
whose `Grho`/`radial` additionally hold the regularizer, plus the setting
restriction `mIdx`, `γ`, `prior` and a `k × k` scratch matrix.
"""
mutable struct TikhonovSphereCache{C,T}
    base::C
    mIdx::Union{Nothing,Vector{Int}}
    γ::Float64
    prior::Matrix{T}
    kk::Matrix{T}
    sel::Vector{Bool}
end

function _tikhonov_sphere_cache(base, ::Type{T}, k::Integer, mIdx, γ::Real, prior::AbstractMatrix, sel) where {T}
    γ >= 0 || throw(ArgumentError("γ must be nonnegative."))
    size(prior) == (base.d, base.d) || throw(ArgumentError("prior must be d × d."))
    return TikhonovSphereCache{typeof(base),T}(
        base,
        mIdx === nothing ? nothing : collect(Int, mIdx),
        Float64(γ),
        Matrix{T}(prior),
        Matrix{T}(undef, k, k),
        sel,
    )
end

"""
    TikhonovSphereCache(spec, T, n, k, mIdx, γ, prior)

Cache for the binary-Pauli path (`BinaryPauliPOVM()`) or a `ProductPOVM`
family, on `n` qubits with a `d × k` factor.
"""
function TikhonovSphereCache(::BinaryPauliPOVM, ::Type{T}, n::Integer, k::Integer, mIdx, γ::Real, prior::AbstractMatrix) where {T}
    M = _M_from_n(n)
    sel = fill(false, M)
    sel[_binary_idxs(mIdx, M)] .= true
    sel[1] = false
    return _tikhonov_sphere_cache(PauliQMTSphereCache(T, n, k), T, k, mIdx, γ, prior, sel)
end

TikhonovSphereCache(spec::ProductPOVM, ::Type{T}, n::Integer, k::Integer, mIdx, γ::Real, prior::AbstractMatrix) where {T} =
    _tikhonov_sphere_cache(ProductQMTSphereCache(T, spec, n, k), T, k, mIdx, γ, prior, Bool[])

function _tikhonov_penalty(rho::AbstractMatrix, prior::AbstractMatrix, γ::Real)
    s = 0.0
    @inbounds @simd for j in eachindex(rho, prior)
        s += abs2(rho[j] - prior[j])
    end
    return γ * s
end

function _gemm_UUadj!(G::StridedMatrix{T}, U::StridedMatrix{T}, α::Real) where {T<:LinearAlgebra.BlasFloat}
    return LinearAlgebra.BLAS.gemm!('N', 'C', T(α), U, U, one(T), G)
end
_gemm_UUadj!(G::AbstractMatrix, U::AbstractMatrix, α::Real) = mul!(G, U, U', α, 1)

function _tikhonov_finish_grho!(tc::TikhonovSphereCache)
    c = tc.base
    γ = tc.γ
    if γ != 0
        _gemm_UUadj!(c.Grho, c.U, -2γ)
        axpy!(2γ, tc.prior, c.Grho)
    end
    mul!(c.GrhoU, c.Grho, c.U)
    c.radial = 2 * real(dot(c.U, c.GrhoU))
    return tc
end

function _tikhonov_hess_term!(Y::AbstractMatrix, tc::TikhonovSphereCache, Xi::AbstractMatrix)
    γ = tc.γ
    γ == 0 && return Y
    U = tc.base.U
    mul!(tc.kk, U', U)
    mul!(Y, Xi, tc.kk, -4γ, 1)
    mul!(tc.kk, Xi', U)
    mul!(Y, U, tc.kk, -4γ, 1)
    return Y
end

function _hessian_coefficients_core_idx!(
    cW::AbstractVector,
    x::AbstractVector,
    xeta::AbstractVector,
    trv,
    tre,
    f,
    sel::AbstractVector{Bool},
    M::Integer,
    ::Type{Tout};
    atol::Real=1e-16,
    etascale::Real=1,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
) where {Tout}
    F = _prepare_f(f, M)

    return _chunked_mapreduce(1:M, zero(Tout); config=config) do l
        if !sel[l]
            cW[l] = zero(Tout)
            return zero(Tout)
        end

        xe = etascale * real(xeta[l])
        denom_plus, denom_minus = _prob_denominators(real(x[l]), trv, atol)

        a = F[1, l] * (tre + xe) / denom_plus^2
        b = F[2, l] * (tre - xe) / denom_minus^2

        cW[l] = b - a
        -(a + b)
    end
end

_binary_idxs(mIdx, M) = mIdx === nothing ? (2:M) : mIdx
_binary_pnorm(mIdx, M) = mIdx === nothing ? M - 1 : length(mIdx)

function _update_tikhonov_cache_from_x!(
    tc::TikhonovSphereCache{<:PauliQMTSphereCache},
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
    cache = tc.base

    M = _M_from_n(n)
    Tout = promote_type(ComplexF64, eltype(x), eltype(f), eltype(U))
    localwork = _get_workspaceH(work, Tout, n)

    cI_grad = _gradient_coefficients_from_x!(
        localwork.c, x, trv, f, _binary_idxs(tc.mIdx, M), M, Tout; atol=atol, config=config,
    )

    _resize_sphere_cache!(cache, n, size(U, 2))
    size(tc.kk) == (size(U, 2), size(U, 2)) || (tc.kk = similar(tc.kk, size(U, 2), size(U, 2)))

    copyto!(cache.x, x)
    cache.trv = Float64(trv)

    cWmat_grad = reshape(localwork.c, _qmt_output_size(n))
    scale_grad = inv(2 * _binary_pnorm(tc.mIdx, M))
    pauli_synthesis!(cache.Grho, cWmat_grad, n; work=localwork,
                     scale=scale_grad, shift=cI_grad * scale_grad, config=config)

    copyto!(cache.U, U)
    _tikhonov_finish_grho!(tc)

    cache.f = f
    cache.atol = Float64(atol)

    return tc
end

function qmt_update_sphere_cache_tikhonov!(
    tc::TikhonovSphereCache{<:PauliQMTSphereCache},
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix;
    atol::Real=1e-16,
    work::Union{Nothing,PauliQMTWorkspaceH}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f))
    localwork = _get_workspaceH(work, Tout, n)

    cache = tc.base
    _resize_sphere_cache!(cache, n, size(U, 2))
    x = cache.x
    trv = Float64(real(_trrho_value(rho, nothing)))
    _pauli_expectations!(x, rho, localwork.shuffle, n; config=config)

    return _update_tikhonov_cache_from_x!(
        tc, x, trv, f, U, d, n; atol=atol, work=localwork, config=config,
    )
end

"""
    qmt_kl_tikhonov_and_transform!(tc, buf, rho, f; work) -> (L, aux)

Regularized objective `KL_mIdx + γ‖rho - prior‖_F^2` at a proposed `rho`,
with the measurement transform written into `buf` so an accepted step can
rebuild the cache from it (`qmt_update_sphere_cache_tikhonov_from_transform!`)
without transforming `rho` again. `aux` is `Tr(rho)` on the binary path and
`nothing` for a product family.
"""
function qmt_kl_tikhonov_and_transform!(
    tc::TikhonovSphereCache{<:PauliQMTSphereCache},
    x::AbstractVector,
    rho::AbstractMatrix,
    f;
    atol::Real=1e-16,
    work::Union{Nothing,PauliQMTWorkspaceH}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    _, n = _check_square_power2(rho; name="rho")
    M = _M_from_n(n)
    length(x) == M || throw(ArgumentError("x has wrong length."))

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f))
    localwork = _get_workspaceH(work, Tout, n)

    trv = Float64(real(_trrho_value(rho, nothing)))
    _pauli_expectations!(x, rho, localwork.shuffle, n; config=config)

    kl = _kl_term_from_x(x, trv, f, _binary_idxs(tc.mIdx, M), M, Tout; atol=atol, config=config)::Float64

    return kl + _tikhonov_penalty(rho, tc.prior, tc.γ), trv
end

function qmt_update_sphere_cache_tikhonov_from_transform!(
    tc::TikhonovSphereCache{<:PauliQMTSphereCache},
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

    return _update_tikhonov_cache_from_x!(tc, x, trv, f, U, d, n; atol=atol, work=work, config=config)
end

function _rhess_sphere_tikhonov_core!(
    Y::AbstractMatrix,
    tc::TikhonovSphereCache{<:PauliQMTSphereCache},
    Xi::AbstractMatrix;
    work::Union{Nothing,PauliQMTWorkspaceH},
    config::QMTConfig,
)
    cache = tc.base
    size(Xi) == size(cache.U) || throw(ArgumentError("Xi must have the same size as U."))
    _check_pauli_action_output!(Y, cache.d, size(cache.U, 2))

    n = cache.n
    M = _M_from_n(n)
    Tout = promote_type(eltype(cache.Grho), eltype(Xi), eltype(Y))
    localwork = _get_workspaceH(work, Tout, n)

    mul!(localwork.Geta, Xi, cache.U')

    tre = 2 * _realtrace(localwork.Geta)
    _pauli_expectations!(localwork.v2, localwork.Geta, localwork.shuffle, n; config=config)

    cI_hess = _hessian_coefficients_core_idx!(
        localwork.c, cache.x, localwork.v2, cache.trv, tre, cache.f,
        tc.sel, M, Tout;
        atol=cache.atol, etascale=2, config=config,
    )::Tout

    scale_hess = inv(4 * _binary_pnorm(tc.mIdx, M))
    cWmat_hess = reshape(localwork.c, _qmt_output_size(n))
    _pauli_synthesis_with_buffer!(localwork.G, cWmat_hess, n, localwork.v, localwork.shuffle;
                                  scale=scale_hess, shift=scale_hess * cI_hess, config=config)

    mul!(Y, localwork.G, cache.U, 2, 0)
    mul!(Y, cache.Grho, Xi, 2, 1)
    _tikhonov_hess_term!(Y, tc, Xi)

    return Y
end

function qmt_update_sphere_cache_tikhonov!(
    tc::TikhonovSphereCache{<:ProductQMTSphereCache},
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix;
    atol::Real=1e-16,
    work::Union{Nothing,ProductQMTWorkspace}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    qmt_update_sphere_cache!(tc.base, rho, f, U, tc.mIdx; atol=atol, work=work, config=config)
    size(tc.kk) == (size(U, 2), size(U, 2)) || (tc.kk = similar(tc.kk, size(U, 2), size(U, 2)))
    return _tikhonov_finish_grho!(tc)
end

function qmt_kl_tikhonov_and_transform!(
    tc::TikhonovSphereCache{<:ProductQMTSphereCache},
    q::AbstractVector,
    rho::AbstractMatrix,
    f;
    atol::Real=1e-16,
    work::Union{Nothing,ProductQMTWorkspace}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    kl = qmt_kl_divergence_and_probabilities!(
        q, tc.base.spec, rho, f, tc.mIdx; atol=atol, work=work, config=config,
    )
    return kl + _tikhonov_penalty(rho, tc.prior, tc.γ), nothing
end

function qmt_update_sphere_cache_tikhonov_from_transform!(
    tc::TikhonovSphereCache{<:ProductQMTSphereCache},
    q::AbstractVector,
    ::Nothing,
    f,
    U::AbstractMatrix;
    atol::Real=1e-16,
    work::Union{Nothing,ProductQMTWorkspace}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    qmt_update_sphere_cache_from_q!(tc.base, q, f, U, tc.mIdx; atol=atol, work=work, config=config)
    size(tc.kk) == (size(U, 2), size(U, 2)) || (tc.kk = similar(tc.kk, size(U, 2), size(U, 2)))
    return _tikhonov_finish_grho!(tc)
end

function _rhess_sphere_tikhonov_core!(
    Y::AbstractMatrix,
    tc::TikhonovSphereCache{<:ProductQMTSphereCache},
    Xi::AbstractMatrix;
    work::Union{Nothing,ProductQMTWorkspace},
    config::QMTConfig,
)
    _product_rhess_sphere_core!(Y, tc.base, Xi; work=work, config=config)
    _tikhonov_hess_term!(Y, tc, Xi)
    return Y
end

"""
    qmt_rhess_sphere_tikhonov!(Y, tc, Xi; negative=true, work=nothing, config=DEFAULT_QMT_CONFIG)

Riemannian Hessian-vector product of `KL_mIdx + γ‖rho - prior‖_F^2` on the
unit sphere, from a `TikhonovSphereCache` refreshed at the current iterate.
Same projection / curvature / sign handling as `qmt_rhess_sphere_cached!`.
"""
function qmt_rhess_sphere_tikhonov!(
    Y::AbstractMatrix,
    tc::TikhonovSphereCache,
    Xi::AbstractMatrix;
    negative::Bool=true,
    work=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    _rhess_sphere_tikhonov_core!(Y, tc, Xi; work=work, config=config)

    _project_tangent!(Y, tc.base.U)

    radial = tc.base.radial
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
    qmt_rgrad_sphere_tikhonov!(grad, tc; negative=true)

Riemannian gradient of `KL_mIdx + γ‖rho - prior‖_F^2` on the unit sphere:
`qmt_rgrad_sphere_cached!` on the wrapped cache, whose `Grho` already holds
the regularizer.
"""
qmt_rgrad_sphere_tikhonov!(grad::AbstractMatrix, tc::TikhonovSphereCache; negative::Bool=true) =
    qmt_rgrad_sphere_cached!(grad, tc.base; negative=negative)
