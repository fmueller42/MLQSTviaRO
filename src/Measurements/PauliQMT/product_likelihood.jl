"""
    _prepare_product_f(f, N)

Product-POVM counterpart of `_prepare_f`. Frequencies are a flat length-`K^n`
vector in *product* outcome order, not the `2 x 4^n` binary layout and not the
setting-major `FlatPOVM` order -- use `product_frequencies_from_flat` to
convert. Each setting's outcomes are expected to sum to one, so the whole
vector sums to `settings_per_site^n`, matching how the binary path normalizes
by `pnorm`.
"""
@inline function _prepare_product_f(f, N::Integer)
    length(f) == N || throw(ArgumentError(
        "f must have length $N in product outcome order (see product_frequencies_from_flat).",
    ))
    return f isa AbstractVector ? f : vec(f)
end

"""
    product_frequencies_from_flat(spec, n, f_flat)

Reorder a length-`K^n` frequency vector from the setting-major `FlatPOVM`
outcome order into the product order the functions in this file expect. The
inverse direction (reading `qmt_probabilities` output back in `FlatPOVM` order)
is `q[flat_outcome_permutation(spec, n)]`.
"""
function product_frequencies_from_flat(spec::ProductPOVM, n::Integer, f_flat::AbstractVector)
    N = num_outcomes(spec, n)
    length(f_flat) == N || throw(ArgumentError("f_flat must have length $N."))

    perm = flat_outcome_permutation(spec, n)
    out = similar(f_flat)

    @inbounds for i in 1:N
        out[perm[i]] = f_flat[i]
    end

    return out
end

function _product_kl_term_from_q(
    q::AbstractVector,
    f,
    N::Integer,
    idxs,
    pnorm::Integer,
    ::Type{Tout};
    atol::Real=1e-16,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
) where {Tout}
    invpnorm = inv(pnorm)

    F = _prepare_product_f(f, N)
    T = _realtype(Tout)

    return _chunked_mapreduce(1:length(idxs), zero(T); config=config) do i
        k = @inbounds idxs[i]
        qk = _clamp_prob_denominator(q[k], atol) * invpnorm
        _safe_kl_term(real(F[k]) * invpnorm, qk)
    end
end

"""
    qmt_kl_divergence(spec, rho, f, mIdx=nothing; atol=1e-16, work=nothing,
                      config=DEFAULT_QMT_CONFIG)

KL divergence of the product POVM's normalized outcome distribution against the
normalized frequencies `f`.
"""
function qmt_kl_divergence(
    spec::ProductPOVM,
    rho::AbstractMatrix,
    f,
    mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    atol::Real=1e-16,
    work::Union{Nothing,ProductQMTWorkspace}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    _, n = _check_square_power2(rho; name="rho")
    n >= 1 || throw(ArgumentError("qmt_kl_divergence requires n >= 1."))

    N = num_outcomes(spec, n)

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f))
    localwork = _get_product_workspace(work, Tout, spec, n)

    _product_expectations!(localwork.q, spec, rho, localwork, n; config=config)

    idxs = _product_selection!(localwork, spec, n, mIdx)

    return _product_kl_term_from_q(
        localwork.q, f, N, idxs, _product_pnorm(spec, n, mIdx), Tout; atol=atol, config=config,
    )
end

"""
    qmt_kl_divergence_tikhonov(spec, rho, f, γ, prior, mIdx=nothing; ...)

`qmt_kl_divergence` plus `γ * ||rho - prior||_F^2`.
"""
function qmt_kl_divergence_tikhonov(
    spec::ProductPOVM,
    rho::AbstractMatrix,
    f,
    γ::Real,
    prior::AbstractMatrix,
    mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    atol::Real=1e-16,
    work::Union{Nothing,ProductQMTWorkspace}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    kl = qmt_kl_divergence(spec, rho, f, mIdx; atol=atol, work=work, config=config)

    s = 0.0
    @inbounds @simd for j in eachindex(rho, prior)
        s += abs2(rho[j] - prior[j])
    end

    return kl + γ * s
end

"""
    qmt_loglikelihood(spec, rho, f, mIdx=nothing; negative=true, atol=1e-16,
                      work=nothing, include_trace_penalty=true,
                      config=DEFAULT_QMT_CONFIG)

`(1/pnorm) * sum_k f_k * log q_k` over the selected settings, optionally less the
trace barrier `Tr(rho)` and optionally negated, with `pnorm =
settings_per_site^n` or `length(mIdx)`.
"""
function qmt_loglikelihood(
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
    _, n = _check_square_power2(rho; name="rho")
    n >= 1 || throw(ArgumentError("qmt_loglikelihood requires n >= 1."))

    N = num_outcomes(spec, n)
    pnorm = _product_pnorm(spec, n, mIdx)

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f))
    localwork = _get_product_workspace(work, Tout, spec, n)

    _product_expectations!(localwork.q, spec, rho, localwork, n; config=config)

    F = _prepare_product_f(f, N)
    q = localwork.q
    idxs = _product_selection!(localwork, spec, n, mIdx)

    ll = _chunked_mapreduce(1:length(idxs), zero(_realtype(Tout)); config=config) do i
        k = @inbounds idxs[i]
        real(F[k]) * log(_clamp_prob_denominator(q[k], atol))
    end

    value = ll / pnorm

    if include_trace_penalty
        value -= _realtrace(rho)
    end

    return negative ? -value : value
end

"""
    qmt_kl_divergence_and_probabilities!(q, spec, rho, f; ...) -> kl

Transform `rho` into the caller-supplied outcome-probability buffer `q`
(length `K^n`) and return its KL divergence against `f` in the same pass.
"""
function qmt_kl_divergence_and_probabilities!(
    q::AbstractVector,
    spec::ProductPOVM,
    rho::AbstractMatrix,
    f,
    mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    atol::Real=1e-16,
    work::Union{Nothing,ProductQMTWorkspace}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    _, n = _check_square_power2(rho; name="rho")
    n >= 1 || throw(ArgumentError("qmt_kl_divergence_and_probabilities! requires n >= 1."))

    N = num_outcomes(spec, n)
    length(q) == N || throw(ArgumentError("q must have length $N."))

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f))
    localwork = _get_product_workspace(work, Tout, spec, n)

    _pauli_expectations!(localwork.v, rho, localwork.shuffle, n; config=config)
    _product_analysis!(q, localwork.v, spec, n, localwork.qbuf; config=config)

    idxs = _product_selection!(localwork, spec, n, mIdx)

    return _product_kl_term_from_q(
        q, f, N, idxs, _product_pnorm(spec, n, mIdx), Tout; atol=atol, config=config,
    )
end

"""
    qmt_kl_divergence_diff(spec, rho, f, p, mIdx=nothing; atol=1e-16, work=nothing,
                           config=DEFAULT_QMT_CONFIG)

`sum_k (p_k/pnorm) * (log f_k - log q_k)` over the selected settings, with
`q = Tr(E_k rho)`.
"""
function qmt_kl_divergence_diff(
    spec::ProductPOVM,
    rho::AbstractMatrix,
    f,
    p,
    mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    atol::Real=1e-16,
    work::Union{Nothing,ProductQMTWorkspace}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    _, n = _check_square_power2(rho; name="rho")
    n >= 1 || throw(ArgumentError("qmt_kl_divergence_diff requires n >= 1."))

    N = num_outcomes(spec, n)
    invpnorm = inv(_product_pnorm(spec, n, mIdx))

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f), eltype(p))
    localwork = _get_product_workspace(work, Tout, spec, n)

    _product_expectations!(localwork.q, spec, rho, localwork, n; config=config)

    F = _prepare_product_f(f, N)
    P = _prepare_product_f(p, N)
    q = localwork.q

    idxs = _product_selection!(localwork, spec, n, mIdx)

    return _chunked_mapreduce(1:length(idxs), zero(_realtype(Tout)); config=config) do i
        k = @inbounds idxs[i]
        Pk = real(P[k]) * invpnorm
        Pk > 0 || return zero(_realtype(Tout))
        Pk * (log(real(F[k])) - log(_clamp_prob_denominator(q[k], atol)))
    end
end
