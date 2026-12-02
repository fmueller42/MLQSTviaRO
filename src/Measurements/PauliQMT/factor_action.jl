function _finalize_c_gradient!(
    Y::AbstractMatrix,
    U::AbstractMatrix,
    localwork::AbstractPauliQMTWorkspace,
    n::Integer,
    d::Integer,
    cI,
    pnorm::Integer,
    negative::Bool,
    include_trace_penalty::Bool,
    config::QMTConfig,
)
    cWmat = reshape(localwork.c, _qmt_output_size(n))

    diagscale = cI / pnorm

    if include_trace_penalty
        diagscale -= 2
    end

    sgn = negative ? -1 : 1

    pauli_synthesis!(
        localwork.G,
        cWmat,
        n;
        work=localwork,
        scale=sgn / pnorm,
        shift=sgn * diagscale,
        config=config,
    )

    mul!(Y, localwork.G, U)

    return Y
end

function qmt_egrad_c_loglikelihood!(
    Y::AbstractMatrix,
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix,
    mIdx::Union{Nothing,AbstractVector{Int}}=nothing;
    negative::Bool=true,
    atol::Real=1e-16,
    work::Union{Nothing,AbstractPauliQMTWorkspace}=nothing,
    trrho::Union{Nothing,Real}=nothing,
    include_trace_penalty::Bool=true,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")
    size(U, 1) == d || throw(ArgumentError("U must have size d × k."))
    _check_pauli_action_output!(Y, d, size(U, 2))

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f), eltype(U), eltype(Y))
    localwork = _get_workspace(work, Tout, n)

    cI, n, d, pnorm = _gradient_coefficients!(
        localwork.c,
        rho,
        f,
        mIdx;
        atol=atol,
        work=localwork,
        trrho=trrho,
        config=config,
    )

    return _finalize_c_gradient!(
        Y, U, localwork, n, d, cI, pnorm, negative, include_trace_penalty, config,
    )
end

function qmt_egrad_c_loglikelihood(
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix,
    mIdx::Union{Nothing,AbstractVector{Int}}=nothing;
    negative::Bool=true,
    atol::Real=1e-16,
    trrho::Union{Nothing,Real}=nothing,
    include_trace_penalty::Bool=true,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")
    size(U, 1) == d || throw(ArgumentError("U must have size d × k."))

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f), eltype(U))
    Y = Matrix{Tout}(undef, d, size(U, 2))
    work = PauliQMTWorkspace(Tout, n)

    qmt_egrad_c_loglikelihood!(
        Y,
        rho,
        f,
        U,
        mIdx;
        negative=negative,
        atol=atol,
        work=work,
        trrho=trrho,
        include_trace_penalty=include_trace_penalty,
        config=config,
    )

    return Y
end

function qmt_rgrad_c_loglikelihood!(
    Y::AbstractMatrix,
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix,
    mIdx::Union{Nothing,AbstractVector{Int}}=nothing;
    negative::Bool=true,
    atol::Real=1e-16,
    work::Union{Nothing,PauliQMTWorkspace}=nothing,
    trrho::Union{Nothing,Real}=nothing,
    include_trace_penalty::Bool=true,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    return qmt_egrad_c_loglikelihood!(
        Y,
        rho,
        f,
        U,
        mIdx;
        negative=negative,
        atol=atol,
        work=work,
        trrho=trrho,
        include_trace_penalty=include_trace_penalty,
        config=config,
    )
end

function qmt_rgrad_c_loglikelihood_tikhonov!(
    Y::AbstractMatrix,
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix,
    mIdx::AbstractVector{Int},
    γ::Real,
    prior::AbstractMatrix;
    negative::Bool=true,
    atol::Real=1e-16,
    work::Union{Nothing,PauliQMTWorkspace}=nothing,
    trrho::Union{Nothing,Real}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")
    size(U, 1) == d || throw(ArgumentError("U must have size d × k."))
    _check_pauli_action_output!(Y, d, size(U, 2))

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f), eltype(U), eltype(Y))
    localwork = _get_workspace(work, Tout, n)

    cI, n, d, pnorm = _gradient_coefficients!(
        localwork.c,
        rho,
        f,
        mIdx;
        atol=atol,
        work=localwork,
        trrho=trrho,
        config=config,
    )

    cWmat = reshape(localwork.c, _qmt_output_size(n))

    diagscale = cI / pnorm

    s = negative ? 1 : -1

    pauli_synthesis!(
        localwork.G,
        cWmat,
        n;
        work=localwork,
        scale=-s / pnorm,
        shift=-s * diagscale,
        config=config,
    )

    mul!(Y, localwork.G, U)
    mul!(Y, rho, U, 4 * γ * s, 1)
    mul!(Y, prior, U, -4 * γ * s, 1)

    _project_tangent!(Y, U)

    return Y
end

function qmt_rgrad_c_loglikelihood(
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix,
    mIdx::Union{Nothing,AbstractVector{Int}}=nothing;
    negative::Bool=true,
    atol::Real=1e-16,
    trrho::Union{Nothing,Real}=nothing,
    include_trace_penalty::Bool=true,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    return qmt_egrad_c_loglikelihood(
        rho,
        f,
        U,
        mIdx;
        negative=negative,
        atol=atol,
        trrho=trrho,
        include_trace_penalty=include_trace_penalty,
        config=config,
    )
end
