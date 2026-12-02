function _product_hessian_weights!(
    w::AbstractVector,
    qe::AbstractVector,
    q::AbstractVector,
    f,
    N::Integer,
    idxs;
    atol::Real=1e-16,
    etascale::Real=1,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    F = _prepare_product_f(f, N)

    idxs isa AbstractUnitRange{<:Integer} || fill!(w, zero(eltype(w)))

    if _use_threads(config, length(idxs))
        Base.Threads.@threads for k in idxs
            @inbounds begin
                qk = _clamp_prob_denominator(q[k], atol)
                w[k] = etascale * F[k] * qe[k] / qk^2
            end
        end
    else
        @inbounds for k in idxs
            qk = _clamp_prob_denominator(q[k], atol)
            w[k] = etascale * F[k] * qe[k] / qk^2
        end
    end

    return w
end

"""
    qmt_ehess_loglikelihood!(H, spec, rho, eta, f, mIdx=nothing; negative=true,
                             atol=1e-16, work=nothing, config=DEFAULT_QMT_CONFIG)

Euclidean Hessian-vector product of the product-POVM log-likelihood at `rho` in
direction `eta`, written into the `d x d` matrix `H`. `mIdx` restricts the
objective to a subset of settings, so that the Hessian describes the same
restricted function the gradient does.
"""
function qmt_ehess_loglikelihood!(
    H::AbstractMatrix,
    spec::ProductPOVM,
    rho::AbstractMatrix,
    eta::AbstractMatrix,
    f,
    mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    negative::Bool=true,
    atol::Real=1e-16,
    work::Union{Nothing,ProductQMTWorkspace}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")
    _check_dense_output!(H, d)
    size(eta) == (d, d) || throw(ArgumentError("eta must have size ($d, $d)."))
    n >= 1 || throw(ArgumentError("qmt_ehess_loglikelihood! requires n >= 1."))

    N = num_outcomes(spec, n)

    Tout = promote_type(ComplexF64, eltype(rho), eltype(eta), eltype(f), eltype(H))
    localwork = _get_product_workspace(work, Tout, spec, n)

    _product_expectations!(localwork.q, spec, rho, localwork, n; config=config)

    _pauli_expectations!(localwork.v2, eta, localwork.shuffle, n; config=config)
    _product_analysis!(localwork.qeta, localwork.v2, spec, n, localwork.qbuf; config=config)

    idxs = _product_selection!(localwork, spec, n, mIdx)
    _product_hessian_weights!(
        localwork.qbuf, localwork.qeta, localwork.q, f, N, idxs; atol=atol, config=config,
    )
    scale = inv(_product_pnorm(spec, n, mIdx))
    negative || (scale = -scale)

    return _product_weighted_operator!(
        H, localwork.qbuf, localwork.qeta, spec, localwork, n, config; scale=scale,
    )
end

"""
    qmt_ehess_loglikelihood(spec, rho, eta, f, mIdx=nothing; ...)

Allocating form of `qmt_ehess_loglikelihood!` for a product POVM.
"""
function qmt_ehess_loglikelihood(
    spec::ProductPOVM,
    rho::AbstractMatrix,
    eta::AbstractMatrix,
    f,
    mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    negative::Bool=true,
    atol::Real=1e-16,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")

    Tout = promote_type(ComplexF64, eltype(rho), eltype(eta), eltype(f))
    H = Matrix{Tout}(undef, d, d)

    qmt_ehess_loglikelihood!(
        H, spec, rho, eta, f, mIdx;
        negative=negative,
        atol=atol,
        work=ProductQMTWorkspace(Tout, spec, n),
        config=config,
    )

    return H
end
