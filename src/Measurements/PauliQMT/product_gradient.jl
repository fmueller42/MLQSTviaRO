function _product_gradient_weights!(
    w::AbstractVector,
    q::AbstractVector,
    f,
    N::Integer,
    idxs;
    atol::Real=1e-16,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    F = _prepare_product_f(f, N)

    idxs isa AbstractUnitRange{<:Integer} || fill!(w, zero(eltype(w)))

    if _use_threads(config, length(idxs))
        Base.Threads.@threads for k in idxs
            @inbounds w[k] = F[k] / _clamp_prob_denominator(q[k], atol)
        end
    else
        @inbounds for k in idxs
            w[k] = F[k] / _clamp_prob_denominator(q[k], atol)
        end
    end

    return w
end

function _product_weighted_operator!(
    G::AbstractMatrix,
    w::AbstractVector,
    scratch::AbstractVector,
    spec::ProductPOVM,
    localwork::ProductQMTWorkspace,
    n::Integer,
    config::QMTConfig;
    scale::Number=true,
    shift::Number=false,
)
    _product_synthesis_coeffs!(localwork.c, w, spec, n, scratch; config=config)

    cmat = reshape(localwork.c, _qmt_output_size(n))

    return _pauli_synthesis_with_buffer!(
        G, cmat, n, localwork.tmp, localwork.shuffle; scale=scale, shift=shift, config=config,
    )
end

@inline function _product_gradient_scale_shift(pnorm::Integer, negative::Bool, include_trace_penalty::Bool)
    sgn = negative ? -1 : 1
    return sgn / pnorm, include_trace_penalty ? -sgn : 0
end

"""
    qmt_egrad_loglikelihood!(G, spec, rho, f, mIdx=nothing; negative=true,
                             atol=1e-16, work=nothing,
                             include_trace_penalty=true,
                             config=DEFAULT_QMT_CONFIG)

Euclidean gradient of the product-POVM log-likelihood with respect to `rho`,
written into the `d x d` matrix `G`. `mIdx` restricts the objective to a subset
of settings; see `qmt_kl_divergence`.
"""
function qmt_egrad_loglikelihood!(
    G::AbstractMatrix,
    spec::ProductPOVM,
    rho::AbstractMatrix,
    f,
    mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    negative::Bool=true,
    atol::Real=1e-16,
    work::Union{Nothing,ProductQMTWorkspace}=nothing,
    include_trace_penalty::Bool=true,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")
    _check_dense_output!(G, d)
    n >= 1 || throw(ArgumentError("qmt_egrad_loglikelihood! requires n >= 1."))

    N = num_outcomes(spec, n)

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f), eltype(G))
    localwork = _get_product_workspace(work, Tout, spec, n)

    _product_expectations!(localwork.q, spec, rho, localwork, n; config=config)

    idxs = _product_selection!(localwork, spec, n, mIdx)
    _product_gradient_weights!(localwork.qeta, localwork.q, f, N, idxs; atol=atol, config=config)
    sc, sh = _product_gradient_scale_shift(_product_pnorm(spec, n, mIdx), negative, include_trace_penalty)
    return _product_weighted_operator!(G, localwork.qeta, localwork.qbuf, spec, localwork, n, config;
                                       scale=sc, shift=sh)
end

"""
    qmt_egrad_loglikelihood(spec, rho, f, mIdx=nothing; ...)

Allocating form of `qmt_egrad_loglikelihood!` for a product POVM.
"""
function qmt_egrad_loglikelihood(
    spec::ProductPOVM,
    rho::AbstractMatrix,
    f,
    mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    negative::Bool=true,
    atol::Real=1e-16,
    include_trace_penalty::Bool=true,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f))
    G = Matrix{Tout}(undef, d, d)

    qmt_egrad_loglikelihood!(
        G, spec, rho, f, mIdx;
        negative=negative,
        atol=atol,
        work=ProductQMTWorkspace(Tout, spec, n),
        include_trace_penalty=include_trace_penalty,
        config=config,
    )

    return G
end

"""
    qmt_value_egrad_loglikelihood!(G, spec, rho, f, mIdx=nothing; ...) -> (value, G)

Objective value and Euclidean gradient from a single transform of `rho`, for
line searches that need both at the same point.
"""
function qmt_value_egrad_loglikelihood!(
    G::AbstractMatrix,
    spec::ProductPOVM,
    rho::AbstractMatrix,
    f,
    mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    negative::Bool=true,
    atol::Real=1e-16,
    work::Union{Nothing,ProductQMTWorkspace}=nothing,
    include_trace_penalty::Bool=true,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")
    _check_dense_output!(G, d)
    n >= 1 || throw(ArgumentError("qmt_value_egrad_loglikelihood! requires n >= 1."))

    N = num_outcomes(spec, n)
    pnorm = _product_pnorm(spec, n, mIdx)

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f), eltype(G))
    localwork = _get_product_workspace(work, Tout, spec, n)

    _product_expectations!(localwork.q, spec, rho, localwork, n; config=config)

    F = _prepare_product_f(f, N)
    q = localwork.q
    w = localwork.qeta
    idxs = _product_selection!(localwork, spec, n, mIdx)

    idxs isa AbstractUnitRange{<:Integer} || fill!(w, zero(Tout))

    ll = _chunked_mapreduce(1:length(idxs), zero(_realtype(Tout)); config=config) do i
        k = @inbounds idxs[i]
        qk = _clamp_prob_denominator(q[k], atol)
        w[k] = F[k] / qk
        real(F[k]) * log(qk)
    end

    value = ll / pnorm

    if include_trace_penalty
        value -= _realtrace(rho)
    end

    negative && (value = -value)

    sc, sh = _product_gradient_scale_shift(pnorm, negative, include_trace_penalty)
    _product_weighted_operator!(G, w, localwork.qbuf, spec, localwork, n, config; scale=sc, shift=sh)

    return value, G
end
