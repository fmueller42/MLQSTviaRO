function _c_hessian_raw!(
    EHess::AbstractMatrix,
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix,
    Xi::AbstractMatrix;
    negative::Bool,
    atol::Real,
    work::Union{Nothing,PauliQMTWorkspaceH},
    trrho::Union{Nothing,Real},
    config::QMTConfig,
)
    d, n = _check_square_power2(rho; name="rho")
    size(U) == size(Xi) || throw(ArgumentError("U and Xi must have the same size."))
    size(U, 1) == d || throw(ArgumentError("U must have size d × k."))
    _check_pauli_action_output!(EHess, d, size(U, 2))

    M = _M_from_n(n)
    Tout = promote_type(ComplexF64, eltype(rho), eltype(f), eltype(U), eltype(Xi), eltype(EHess))
    localwork = _get_workspaceH(work, Tout, n)

    _is_aliased(localwork) && throw(ArgumentError(
        "the U-space Hessian needs distinct workspace buffers; pass a " *
        "PauliQMTWorkspaceH built with aliased = false."
    ))

    cI_grad, _, _, pnorm_grad = _gradient_coefficients!(
        localwork.c, rho, f;
        atol=atol, work=localwork, trrho=trrho, config=config,
    )

    copyto!(localwork.tmp, localwork.v)

    scale_grad = inv(2 * pnorm_grad)
    if negative
        scale_grad = -scale_grad
    end

    cWmat_grad = reshape(localwork.c, _qmt_output_size(n))
    pauli_synthesis!(localwork.Grho, cWmat_grad, n; work=localwork,
                     scale=scale_grad, shift=cI_grad * scale_grad, config=config)

    mul!(EHess, localwork.Grho, U)
    radial = 2 * real(dot(U, EHess))

    mul!(localwork.Geta, Xi, U')

    trv = _trrho_value(rho, trrho)
    tre = 2 * _realtrace(localwork.Geta)
    _pauli_expectations!(localwork.v2, localwork.Geta, localwork.shuffle, n; config=config)

    cI_hess = _hessian_coefficients_core!(
        localwork.c, localwork.tmp, localwork.v2, trv, tre, f, M, Tout;
        atol=atol, etascale=2, config=config,
    )

    scale_hess = inv(4 * (M - 1))
    if negative
        scale_hess = -scale_hess
    end
    cWmat_hess = reshape(localwork.c, _qmt_output_size(n))
    _pauli_synthesis_with_buffer!(localwork.G, cWmat_hess, n, localwork.v, localwork.shuffle;
                                  scale=scale_hess, shift=scale_hess * cI_hess, config=config)

    mul!(EHess, localwork.G, U, 2, 0)
    mul!(EHess, localwork.Grho, Xi, 2, 1)

    return radial
end

function qmt_ehess_c_loglikelihood!(
    EHess::AbstractMatrix,
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix,
    Xi::AbstractMatrix;
    negative::Bool=true,
    atol::Real=1e-16,
    work::Union{Nothing,PauliQMTWorkspaceH}=nothing,
    trrho::Union{Nothing,Real}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    _c_hessian_raw!(
        EHess, rho, f, U, Xi;
        negative=negative, atol=atol, work=work, trrho=trrho, config=config,
    )
    return EHess
end

function qmt_ehess_c_loglikelihood(
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix,
    Xi::AbstractMatrix;
    negative::Bool=true,
    atol::Real=1e-16,
    trrho::Union{Nothing,Real}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")
    size(U, 1) == d || throw(ArgumentError("U must have size d × k."))

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f), eltype(U), eltype(Xi))
    EHess = Matrix{Tout}(undef, d, size(U, 2))
    work = PauliQMTWorkspaceH(Tout, n)

    qmt_ehess_c_loglikelihood!(
        EHess, rho, f, U, Xi;
        negative=negative, atol=atol, work=work, trrho=trrho, config=config,
    )

    return EHess
end

function qmt_rhess_c_loglikelihood!(
    Y::AbstractMatrix,
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix,
    Xi::AbstractMatrix;
    negative::Bool=true,
    atol::Real=1e-16,
    work::Union{Nothing,PauliQMTWorkspaceH}=nothing,
    trrho::Union{Nothing,Real}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    radial = _c_hessian_raw!(
        Y, rho, f, U, Xi;
        negative=negative, atol=atol, work=work, trrho=trrho, config=config,
    )

    _project_tangent!(Y, U)

    @inbounds @simd for i in eachindex(Y, Xi)
        Y[i] -= radial * Xi[i]
    end

    return Y
end

function qmt_rhess_c_loglikelihood(
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix,
    Xi::AbstractMatrix;
    negative::Bool=true,
    atol::Real=1e-16,
    trrho::Union{Nothing,Real}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")
    size(U, 1) == d || throw(ArgumentError("U must have size d × k."))

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f), eltype(U), eltype(Xi))
    Y = Matrix{Tout}(undef, d, size(U, 2))
    work = PauliQMTWorkspaceH(Tout, n)

    qmt_rhess_c_loglikelihood!(
        Y, rho, f, U, Xi;
        negative=negative, atol=atol, work=work, trrho=trrho, config=config,
    )

    return Y
end
