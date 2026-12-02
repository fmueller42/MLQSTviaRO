"""
    WeightedQMTSphereCache{T}

Sphere trust-region cache for shot-weighted data: the family `spec`, the
weighted probabilities `q` at the data entries, `Grho`, `GrhoU`, `radial`, and
a snapshot of the data / `mIdx` / `atol` it was built from.
"""
mutable struct WeightedQMTSphereCache{T}
    n::Int
    d::Int
    spec::QMTPOVM
    U::Matrix{T}
    q::Vector{Float64}
    Grho::Matrix{T}
    radial::Float64
    f::Any
    atol::Float64
    GrhoU::Matrix{T}
    mIdx::Union{Nothing,Vector{Int}}
end

function WeightedQMTSphereCache(::Type{T}, spec::QMTPOVM, n::Integer, k::Integer) where {T}
    n >= 1 || throw(ArgumentError("n must be at least 1."))
    d = _d_from_n(n)
    return WeightedQMTSphereCache{T}(
        Int(n), d, spec, Matrix{T}(undef, d, k), Float64[], Matrix{T}(undef, d, d),
        0.0, nothing, 1e-16, Matrix{T}(undef, d, k), nothing,
    )
end

function _resize_weighted_sphere_cache!(cache::WeightedQMTSphereCache{T}, k::Integer) where {T}
    d = cache.d
    size(cache.U) == (d, k) || (cache.U = Matrix{T}(undef, d, k))
    size(cache.GrhoU) == (d, k) || (cache.GrhoU = Matrix{T}(undef, d, k))
    return cache
end

function _wq_prepare_n(spec, work, n::Integer, f::WeightedQMTData, mIdx, ::Type{T}) where {T}
    _wq_check_spec(spec, f)
    f.n == n || throw(ArgumentError("data is for n = $(f.n) qubits, the cache for n = $n."))
    ws = _get_weighted_workspace(work, promote_type(ComplexF64, T), n)
    data = _weighted_restrict!(ws, f, mIdx)
    plan = _weighted_plan!(ws, data)
    return ws, data, plan
end

function _finish_weighted_sphere_cache!(cache::WeightedQMTSphereCache, ws, f, U, mIdx, atol, config)
    _wq_synthesize!(cache.Grho, ws, config)
    _resize_weighted_sphere_cache!(cache, size(U, 2))
    copyto!(cache.U, U)
    mul!(cache.GrhoU, cache.Grho, cache.U)
    cache.radial = 2 * real(dot(cache.U, cache.GrhoU))
    cache.f = f
    cache.atol = Float64(atol)
    cache.mIdx = mIdx === nothing ? nothing : collect(Int, mIdx)
    return cache
end

function qmt_update_sphere_cache!(
    cache::WeightedQMTSphereCache, rho::AbstractMatrix, f::WeightedQMTData, U::AbstractMatrix, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    atol::Real=1e-16, work=nothing, config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")
    n == cache.n && size(U, 1) == d || throw(ArgumentError("rho / U do not match the cache size."))
    ws, data, plan = _wq_prepare_n(cache.spec, work, n, f, mIdx, eltype(rho))
    _resize_vec!(cache.q, qmt_num_entries(data))
    x = _wq_transform!(ws, rho, config)
    _wq_grad_pass!(ws, plan, data, x, atol, config; store=cache.q)
    return _finish_weighted_sphere_cache!(cache, ws, f, U, mIdx, atol, config)
end

"""
    qmt_update_sphere_cache_from_q!(cache::WeightedQMTSphereCache, q, f, U, mIdx=nothing; ...)

Rebuild the cache from weighted probabilities `q` already computed at the new
iterate (by `qmt_kl_divergence_and_probabilities!`): one adjoint pass, no
forward. `q` is copied, never aliased.
"""
function qmt_update_sphere_cache_from_q!(
    cache::WeightedQMTSphereCache, q::AbstractVector, f::WeightedQMTData, U::AbstractMatrix, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    atol::Real=1e-16, work=nothing, config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    size(U, 1) == cache.d || throw(ArgumentError("U does not match the cache size."))
    ws, data, plan = _wq_prepare_n(cache.spec, work, cache.n, f, mIdx, eltype(U))
    length(q) == qmt_num_entries(data) || throw(ArgumentError("q must hold one value per data entry."))
    _resize_vec!(cache.q, length(q))
    copyto!(cache.q, q)
    _wq_grad_from_q!(ws, plan, data, cache.q, atol, config)
    return _finish_weighted_sphere_cache!(cache, ws, f, U, mIdx, atol, config)
end

function _weighted_rhess_sphere_core!(Y::AbstractMatrix, cache::WeightedQMTSphereCache, Xi::AbstractMatrix; work, config::QMTConfig)
    size(Xi) == size(cache.U) || throw(ArgumentError("Xi must have the same size as U."))
    _check_pauli_action_output!(Y, cache.d, size(cache.U, 2))
    ws, data, plan = _wq_prepare_n(cache.spec, work, cache.n, cache.f, cache.mIdx, eltype(Xi))

    mul!(ws.Geta, Xi, cache.U')
    xeta = _wq_transform!(ws, ws.Geta, config)
    _wq_hess_pass!(ws, plan, data, xeta, cache.q, cache.atol, config; etascale=2)
    _wq_synthesize!(ws.G, ws, config; scale=-1.0)

    mul!(Y, ws.G, cache.U, 2, 0)
    mul!(Y, cache.Grho, Xi, 2, 1)
    return Y
end

function qmt_rhess_sphere_cached!(
    Y::AbstractMatrix, cache::WeightedQMTSphereCache, Xi::AbstractMatrix;
    negative::Bool=true, work=nothing, config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    _weighted_rhess_sphere_core!(Y, cache, Xi; work=work, config=config)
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

function qmt_rgrad_sphere_cached!(grad::AbstractMatrix, cache::WeightedQMTSphereCache; negative::Bool=true)
    mul!(grad, cache.Grho, cache.U, 2, 0)
    _project_tangent!(grad, cache.U)
    if negative
        @inbounds @simd for i in eachindex(grad)
            grad[i] = -grad[i]
        end
    end
    return grad
end

"""
    TikhonovSphereCache(spec, T, n, k, mIdx, γ, prior, data::WeightedQMTData)

Tikhonov sphere cache over a `WeightedQMTSphereCache` (shot-weighted data).
"""
TikhonovSphereCache(spec::QMTPOVM, ::Type{T}, n::Integer, k::Integer, mIdx, γ::Real, prior::AbstractMatrix, ::WeightedQMTData) where {T} =
    _tikhonov_sphere_cache(WeightedQMTSphereCache(T, spec, n, k), T, k, mIdx, γ, prior, Bool[])

function qmt_update_sphere_cache_tikhonov!(
    tc::TikhonovSphereCache{<:WeightedQMTSphereCache}, rho::AbstractMatrix, f::WeightedQMTData, U::AbstractMatrix;
    atol::Real=1e-16, work=nothing, config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    qmt_update_sphere_cache!(tc.base, rho, f, U, tc.mIdx; atol=atol, work=work, config=config)
    size(tc.kk) == (size(U, 2), size(U, 2)) || (tc.kk = similar(tc.kk, size(U, 2), size(U, 2)))
    return _tikhonov_finish_grho!(tc)
end

function qmt_kl_tikhonov_and_transform!(
    tc::TikhonovSphereCache{<:WeightedQMTSphereCache}, q::AbstractVector, rho::AbstractMatrix, f::WeightedQMTData;
    atol::Real=1e-16, work=nothing, config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    kl = qmt_kl_divergence_and_probabilities!(q, tc.base.spec, rho, f, tc.mIdx; atol=atol, work=work, config=config)
    return kl + _tikhonov_penalty(rho, tc.prior, tc.γ), nothing
end

function qmt_update_sphere_cache_tikhonov_from_transform!(
    tc::TikhonovSphereCache{<:WeightedQMTSphereCache}, q::AbstractVector, ::Nothing, f::WeightedQMTData, U::AbstractMatrix;
    atol::Real=1e-16, work=nothing, config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    qmt_update_sphere_cache_from_q!(tc.base, q, f, U, tc.mIdx; atol=atol, work=work, config=config)
    size(tc.kk) == (size(U, 2), size(U, 2)) || (tc.kk = similar(tc.kk, size(U, 2), size(U, 2)))
    return _tikhonov_finish_grho!(tc)
end

function _rhess_sphere_tikhonov_core!(
    Y::AbstractMatrix, tc::TikhonovSphereCache{<:WeightedQMTSphereCache}, Xi::AbstractMatrix;
    work, config::QMTConfig,
)
    _weighted_rhess_sphere_core!(Y, tc.base, Xi; work=work, config=config)
    _tikhonov_hess_term!(Y, tc, Xi)
    return Y
end
