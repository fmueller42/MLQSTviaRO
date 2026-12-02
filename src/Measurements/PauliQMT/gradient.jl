"""
    _gradient_coefficients_from_x!(cW, x, trv, f, idxs, M, ::Type{Tout}; atol=1e-16)

`_gradient_coefficients_over!`'s summation only, reading the already
Pauli-transformed `x = transform(rho)` directly rather than computing it --
so a caller that has already transformed `rho` for some other purpose (see
`qmt_update_sphere_cache_from_x!` in sphere.jl, which a trust-region solver
uses to rebuild the sphere cache from the same `x` its accepted-step
objective evaluation already produced, instead of repeating that O(n·4^n)
pass) can reuse it instead.
"""
function _gradient_coefficients_from_x!(
    cW::AbstractVector,
    x::AbstractVector,
    trv,
    f,
    idxs,
    M::Integer,
    ::Type{Tout};
    atol::Real=1e-16,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
) where {Tout}
    F = _prepare_f(f, M)

    if idxs isa AbstractUnitRange{<:Integer} && first(idxs) == 1 && last(idxs) == M
        cW[1] = zero(Tout)
    else
        fill!(cW, zero(Tout))
    end

    return _chunked_mapreduce(1:length(idxs), zero(Tout); config=config) do i
        l = @inbounds idxs[i]
        l == 1 && return zero(Tout)

        denom_plus, denom_minus = _prob_denominators(real(x[l]), trv, atol)

        alpha = F[1, l] / denom_plus
        beta = F[2, l] / denom_minus

        cW[l] = alpha - beta
        alpha + beta
    end
end

function _gradient_coefficients_over!(
    cW::AbstractVector,
    rho::AbstractMatrix,
    f,
    idxs,
    pnorm::Integer;
    atol::Real=1e-16,
    work::Union{Nothing,AbstractPauliQMTWorkspace}=nothing,
    trrho::Union{Nothing,Real}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")

    M = _M_from_n(n)
    length(cW) == M || throw(ArgumentError("cW has wrong length."))

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f))
    localwork = _get_workspace(work, Tout, n)

    x = localwork.v
    trv = _trrho_value(rho, trrho)

    _pauli_expectations!(x, rho, localwork.shuffle, n; config=config)

    cI = _gradient_coefficients_from_x!(cW, x, trv, f, idxs, M, Tout; atol=atol, config=config)

    return cI, n, d, pnorm
end

function _gradient_coefficients!(
    cW::AbstractVector,
    rho::AbstractMatrix,
    f,
    mIdx::Union{Nothing,AbstractVector{Int}}=nothing;
    kwargs...,
)
    if mIdx === nothing
        _, n = _check_square_power2(rho; name="rho")
        M = _M_from_n(n)
        idxs, pnorm = 1:M, M - 1
    else
        idxs, pnorm = mIdx, length(mIdx)
    end

    return _gradient_coefficients_over!(cW, rho, f, idxs, pnorm; kwargs...)
end

function _synthesize_scaled_gradient!(
    G::AbstractMatrix,
    cW::AbstractVector,
    n::Integer,
    d::Integer,
    cI,
    pnorm::Integer,
    negative::Bool,
    include_trace_penalty::Bool,
    localwork::AbstractPauliQMTWorkspace,
    config::QMTConfig,
)
    cWmat = reshape(cW, _qmt_output_size(n))

    scale = inv(2 * pnorm)
    diagshift = cI * scale

    if include_trace_penalty
        diagshift -= 1
    end

    sgn = negative ? -1 : 1

    pauli_synthesis!(
        G,
        cWmat,
        n;
        work=localwork,
        scale=sgn * scale,
        shift=sgn * diagshift,
        config=config,
    )

    return G
end

function qmt_egrad_loglikelihood!(
    G::AbstractMatrix,
    rho::AbstractMatrix,
    f;
    negative::Bool=true,
    atol::Real=1e-16,
    work::Union{Nothing,AbstractPauliQMTWorkspace}=nothing,
    trrho::Union{Nothing,Real}=nothing,
    include_trace_penalty::Bool=true,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")
    _check_dense_output!(G, d)

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f), eltype(G))
    localwork = _get_workspace(work, Tout, n)

    cI, n, d, pnorm = _gradient_coefficients!(
        localwork.c,
        rho,
        f;
        atol=atol,
        work=localwork,
        trrho=trrho,
        config=config,
    )

    return _synthesize_scaled_gradient!(
        G, localwork.c, n, d, cI, pnorm, negative, include_trace_penalty, localwork, config,
    )
end

function qmt_egrad_loglikelihood(
    rho::AbstractMatrix,
    f;
    negative::Bool=true,
    atol::Real=1e-16,
    trrho::Union{Nothing,Real}=nothing,
    include_trace_penalty::Bool=true,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f))
    G = Matrix{Tout}(undef, d, d)
    work = PauliQMTWorkspace(Tout, n)

    qmt_egrad_loglikelihood!(
        G,
        rho,
        f;
        negative=negative,
        atol=atol,
        work=work,
        trrho=trrho,
        include_trace_penalty=include_trace_penalty,
        config=config,
    )

    return G
end

function qmt_value_egrad_loglikelihood!(
    G::AbstractMatrix,
    rho::AbstractMatrix,
    f;
    negative::Bool=true,
    atol::Real=1e-16,
    work::Union{Nothing,AbstractPauliQMTWorkspace}=nothing,
    trrho::Union{Nothing,Real}=nothing,
    include_trace_penalty::Bool=true,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")
    _check_dense_output!(G, d)

    n >= 1 || throw(ArgumentError("qmt_value_egrad_loglikelihood! requires n >= 1."))

    M = _M_from_n(n)
    pnorm = M - 1

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f), eltype(G))
    localwork = _get_workspace(work, Tout, n)

    x = localwork.v
    cW = localwork.c
    trv = _trrho_value(rho, trrho)

    _pauli_expectations!(x, rho, localwork.shuffle, n; config=config)

    F = _prepare_f(f, M)

    cW[1] = zero(Tout)

    ll, cI = _chunked_mapreduce(2:M, (zero(_realtype(Tout)), zero(Tout)); config=config) do l
        pplus, pminus = _prob_denominators(real(x[l]), trv, atol)

        fp = F[1, l]
        fm = F[2, l]

        alpha = fp / pplus
        beta = fm / pminus
        cW[l] = alpha - beta

        (real(fp) * log(pplus) + real(fm) * log(pminus), alpha + beta)
    end

    value = ll / pnorm

    if include_trace_penalty
        value -= _realtrace(rho)
    end

    negative && (value = -value)

    _synthesize_scaled_gradient!(
        G, cW, n, d, cI, pnorm, negative, include_trace_penalty, localwork, config,
    )

    return value, G
end
