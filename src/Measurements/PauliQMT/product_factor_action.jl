function _finalize_product_c_gradient!(
    Y::AbstractMatrix,
    U::AbstractMatrix,
    G::AbstractMatrix,
    pnorm::Integer,
    negative::Bool,
    include_trace_penalty::Bool,
)
    mul!(Y, G, U)

    scale = 2 / pnorm
    shift = include_trace_penalty ? -2.0 : 0.0

    @inbounds @simd for i in eachindex(Y, U)
        Y[i] = scale * Y[i] + shift * U[i]
    end

    if negative
        @inbounds @simd for i in eachindex(Y)
            Y[i] = -Y[i]
        end
    end

    return Y
end

"""
    qmt_egrad_c_loglikelihood!(Y, spec, rho, f, U, mIdx=nothing; negative=true,
                               atol=1e-16, work=nothing,
                               include_trace_penalty=true,
                               config=DEFAULT_QMT_CONFIG)

Euclidean gradient with respect to the factor `U` (with `rho = U*U'`) of the
product-POVM log-likelihood, written into the `d x k` matrix `Y`. `mIdx`
restricts the objective to a subset of settings; see `qmt_kl_divergence`.
"""
function qmt_egrad_c_loglikelihood!(
    Y::AbstractMatrix,
    spec::ProductPOVM,
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix,
    mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    negative::Bool=true,
    atol::Real=1e-16,
    work::Union{Nothing,ProductQMTWorkspace}=nothing,
    include_trace_penalty::Bool=true,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")
    size(U, 1) == d || throw(ArgumentError("U must have size d × k."))
    _check_pauli_action_output!(Y, d, size(U, 2))
    n >= 1 || throw(ArgumentError("qmt_egrad_c_loglikelihood! requires n >= 1."))

    N = num_outcomes(spec, n)

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f), eltype(U), eltype(Y))
    localwork = _get_product_workspace(work, Tout, spec, n)

    _product_expectations!(localwork.q, spec, rho, localwork, n; config=config)

    idxs = _product_selection!(localwork, spec, n, mIdx)
    _product_gradient_weights!(localwork.qeta, localwork.q, f, N, idxs; atol=atol, config=config)
    _product_weighted_operator!(localwork.G, localwork.qeta, localwork.qbuf, spec, localwork, n, config)

    return _finalize_product_c_gradient!(
        Y, U, localwork.G, _product_pnorm(spec, n, mIdx), negative, include_trace_penalty,
    )
end

"""
    qmt_egrad_c_loglikelihood(spec, rho, f, U, mIdx=nothing; ...)

Allocating form of `qmt_egrad_c_loglikelihood!` for a product POVM.
"""
function qmt_egrad_c_loglikelihood(
    spec::ProductPOVM,
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix,
    mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    negative::Bool=true,
    atol::Real=1e-16,
    include_trace_penalty::Bool=true,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")
    size(U, 1) == d || throw(ArgumentError("U must have size d × k."))

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f), eltype(U))
    Y = Matrix{Tout}(undef, d, size(U, 2))

    qmt_egrad_c_loglikelihood!(
        Y, spec, rho, f, U, mIdx;
        negative=negative,
        atol=atol,
        work=ProductQMTWorkspace(Tout, spec, n),
        include_trace_penalty=include_trace_penalty,
        config=config,
    )

    return Y
end

function qmt_rgrad_c_loglikelihood!(
    Y::AbstractMatrix,
    spec::ProductPOVM,
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix,
    mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    negative::Bool=true,
    atol::Real=1e-16,
    work::Union{Nothing,ProductQMTWorkspace}=nothing,
    include_trace_penalty::Bool=true,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    return qmt_egrad_c_loglikelihood!(
        Y, spec, rho, f, U, mIdx;
        negative=negative,
        atol=atol,
        work=work,
        include_trace_penalty=include_trace_penalty,
        config=config,
    )
end

function qmt_rgrad_c_loglikelihood(
    spec::ProductPOVM,
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix,
    mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    negative::Bool=true,
    atol::Real=1e-16,
    include_trace_penalty::Bool=true,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    return qmt_egrad_c_loglikelihood(
        spec, rho, f, U, mIdx;
        negative=negative,
        atol=atol,
        include_trace_penalty=include_trace_penalty,
        config=config,
    )
end

"""
    qmt_rgrad_c_loglikelihood_tikhonov!(Y, spec, rho, f, U, γ, prior, mIdx=nothing; ...)

Riemannian gradient of the Tikhonov-regularized objective
`KL + γ*||rho - prior||_F^2` in factor space, projected onto the tangent space
at `U`. As on the binary path the trace barrier is omitted here: the projection
plus the regularizer already pin the trace.
"""
function qmt_rgrad_c_loglikelihood_tikhonov!(
    Y::AbstractMatrix,
    spec::ProductPOVM,
    rho::AbstractMatrix,
    f,
    U::AbstractMatrix,
    γ::Real,
    prior::AbstractMatrix,
    mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    negative::Bool=true,
    atol::Real=1e-16,
    work::Union{Nothing,ProductQMTWorkspace}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")
    size(U, 1) == d || throw(ArgumentError("U must have size d × k."))
    _check_pauli_action_output!(Y, d, size(U, 2))
    n >= 1 || throw(ArgumentError("qmt_rgrad_c_loglikelihood_tikhonov! requires n >= 1."))

    N = num_outcomes(spec, n)

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f), eltype(U), eltype(Y))
    localwork = _get_product_workspace(work, Tout, spec, n)

    _product_expectations!(localwork.q, spec, rho, localwork, n; config=config)

    idxs = _product_selection!(localwork, spec, n, mIdx)
    _product_gradient_weights!(localwork.qeta, localwork.q, f, N, idxs; atol=atol, config=config)
    _product_weighted_operator!(localwork.G, localwork.qeta, localwork.qbuf, spec, localwork, n, config)

    _finalize_product_c_gradient!(
        Y, U, localwork.G, _product_pnorm(spec, n, mIdx), true, false,
    )

    mul!(Y, rho, U, 4 * γ, 1)
    mul!(Y, prior, U, -4 * γ, 1)

    if !negative
        @inbounds @simd for i in eachindex(Y)
            Y[i] = -Y[i]
        end
    end

    _project_tangent!(Y, U)

    return Y
end
