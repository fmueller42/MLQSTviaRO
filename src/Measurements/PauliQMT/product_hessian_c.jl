function _product_c_hessian_raw!(
    EHess::AbstractMatrix,
    spec::ProductPOVM,
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix,
    Xi::AbstractMatrix,
    mIdx::Union{Nothing,AbstractVector{<:Integer}};
    negative::Bool,
    atol::Real,
    work::Union{Nothing,ProductQMTWorkspace},
    config::QMTConfig,
)
    d, n = _check_square_power2(rho; name="rho")
    size(U) == size(Xi) || throw(ArgumentError("U and Xi must have the same size."))
    size(U, 1) == d || throw(ArgumentError("U must have size d × k."))
    _check_pauli_action_output!(EHess, d, size(U, 2))
    n >= 1 || throw(ArgumentError("product Hessian requires n >= 1."))

    N = num_outcomes(spec, n)
    pnorm = _product_pnorm(spec, n, mIdx)

    Tout = promote_type(
        ComplexF64, eltype(rho), eltype(f), eltype(U), eltype(Xi), eltype(EHess),
    )
    localwork = _get_product_workspace(work, Tout, spec, n)

    _product_expectations!(localwork.q, spec, rho, localwork, n; config=config)

    idxs = _product_selection!(localwork, spec, n, mIdx)

    _product_gradient_weights!(localwork.qeta, localwork.q, f, N, idxs; atol=atol, config=config)
    scale_grad = inv(pnorm)
    negative && (scale_grad = -scale_grad)
    _product_weighted_operator!(localwork.Grho, localwork.qeta, localwork.qbuf, spec, localwork, n, config;
                                scale=scale_grad)

    mul!(EHess, localwork.Grho, U)
    radial = 2 * real(dot(U, EHess))

    mul!(localwork.Geta, Xi, U')

    _pauli_expectations!(localwork.v2, localwork.Geta, localwork.shuffle, n; config=config)
    _product_analysis!(localwork.qeta, localwork.v2, spec, n, localwork.qbuf; config=config)

    _product_hessian_weights!(
        localwork.qbuf, localwork.qeta, localwork.q, f, N, idxs; atol=atol, etascale=2, config=config,
    )
    scale_hess = inv(pnorm)
    negative || (scale_hess = -scale_hess)
    _product_weighted_operator!(
        localwork.G, localwork.qbuf, localwork.qeta, spec, localwork, n, config; scale=scale_hess,
    )

    mul!(EHess, localwork.G, U, 2, 0)
    mul!(EHess, localwork.Grho, Xi, 2, 1)

    return radial
end

"""
    qmt_ehess_c_loglikelihood!(EHess, spec, rho, f, U, Xi, mIdx=nothing;
                               negative=true, atol=1e-16, work=nothing,
                               config=DEFAULT_QMT_CONFIG)

Ambient (Euclidean) Hessian-vector product in factor space at `U` in direction
`Xi`, for a product POVM. `mIdx` restricts the objective to a subset of
settings; see `qmt_kl_divergence`.
"""
function qmt_ehess_c_loglikelihood!(
    EHess::AbstractMatrix,
    spec::ProductPOVM,
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix,
    Xi::AbstractMatrix,
    mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    negative::Bool=true,
    atol::Real=1e-16,
    work::Union{Nothing,ProductQMTWorkspace}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    _product_c_hessian_raw!(
        EHess, spec, rho, f, U, Xi, mIdx;
        negative=negative, atol=atol, work=work, config=config,
    )
    return EHess
end

function qmt_ehess_c_loglikelihood(
    spec::ProductPOVM,
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix,
    Xi::AbstractMatrix,
    mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    negative::Bool=true,
    atol::Real=1e-16,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")
    size(U, 1) == d || throw(ArgumentError("U must have size d × k."))

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f), eltype(U), eltype(Xi))
    EHess = Matrix{Tout}(undef, d, size(U, 2))

    qmt_ehess_c_loglikelihood!(
        EHess, spec, rho, f, U, Xi, mIdx;
        negative=negative, atol=atol, work=ProductQMTWorkspace(Tout, spec, n), config=config,
    )

    return EHess
end

"""
    qmt_rhess_c_loglikelihood!(Y, spec, rho, f, U, Xi, mIdx=nothing;
                               negative=true, atol=1e-16, work=nothing,
                               config=DEFAULT_QMT_CONFIG)

Riemannian Hessian-vector product on the unit-Frobenius sphere
`{U : dot(U,U) = 1}` for a product POVM, using the same sphere formula as
`qmt_rhess_c_loglikelihood!` on the binary path (Absil, Mahony & Sepulchre,
Example 5.4.1):
"""
function qmt_rhess_c_loglikelihood!(
    Y::AbstractMatrix,
    spec::ProductPOVM,
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix,
    Xi::AbstractMatrix,
    mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    negative::Bool=true,
    atol::Real=1e-16,
    work::Union{Nothing,ProductQMTWorkspace}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    radial = _product_c_hessian_raw!(
        Y, spec, rho, f, U, Xi, mIdx;
        negative=negative, atol=atol, work=work, config=config,
    )

    _project_tangent!(Y, U)

    @inbounds @simd for i in eachindex(Y, Xi)
        Y[i] -= radial * Xi[i]
    end

    return Y
end

function qmt_rhess_c_loglikelihood(
    spec::ProductPOVM,
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix,
    Xi::AbstractMatrix,
    mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    negative::Bool=true,
    atol::Real=1e-16,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")
    size(U, 1) == d || throw(ArgumentError("U must have size d × k."))

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f), eltype(U), eltype(Xi))
    Y = Matrix{Tout}(undef, d, size(U, 2))

    qmt_rhess_c_loglikelihood!(
        Y, spec, rho, f, U, Xi, mIdx;
        negative=negative, atol=atol, work=ProductQMTWorkspace(Tout, spec, n), config=config,
    )

    return Y
end
