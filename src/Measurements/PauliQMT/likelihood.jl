function qmt_loglikelihood(
    rho::AbstractMatrix,
    f;
    negative::Bool=true,
    atol::Real=1e-16,
    work::Union{Nothing,AbstractPauliQMTWorkspace}=nothing,
    trrho::Union{Nothing,Real}=nothing,
    include_trace_penalty::Bool=true,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    _, n = _check_square_power2(rho; name="rho")
    n >= 1 || throw(ArgumentError("qmt_loglikelihood requires n >= 1."))

    M = _M_from_n(n)
    pnorm = M - 1

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f))
    localwork = _get_workspace(work, Tout, n)

    x = localwork.v
    trv = _trrho_value(rho, trrho)

    _pauli_expectations!(x, rho, localwork.shuffle, n; config=config)

    F = _prepare_f(f, M)

    ll = _chunked_mapreduce(2:M, zero(_realtype(Tout)); config=config) do l
        pplus, pminus = _prob_denominators(real(x[l]), trv, atol)
        real(F[1, l]) * log(pplus) + real(F[2, l]) * log(pminus)
    end

    value = ll / pnorm

    if include_trace_penalty
        value -= _realtrace(rho)
    end

    return negative ? -value : value
end

"""
    _kl_term_from_x(x, trv, f, idxs, M, ::Type{Tout}; atol=1e-16)

`_kl_divergence_over`'s summation only, reading the already Pauli-transformed
`x = transform(rho)` directly rather than computing it -- so a caller that
has already transformed `rho` for some other purpose (see
`qmt_kl_divergence_and_transform!` in sphere.jl, which a trust-region solver
uses to get both the objective value and a reusable `x` for the accepted-step
cache rebuild from one O(n·4^n) pass instead of two) can reuse it instead of
repeating that pass.
"""
function _kl_term_from_x(
    x::AbstractVector,
    trv,
    f,
    idxs,
    M::Integer,
    ::Type{Tout};
    atol::Real=1e-16,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
) where {Tout}
    pnorm = length(idxs)
    invpnorm = inv(pnorm)

    F = _prepare_f(f, M)

    return _chunked_mapreduce(1:length(idxs), zero(_realtype(Tout)); config=config) do i
        l = @inbounds idxs[i]
        pplus, pminus = _prob_denominators(real(x[l]), trv, atol)

        fplus = real(F[1, l]) * invpnorm
        fminus = real(F[2, l]) * invpnorm

        _safe_kl_term(fplus, pplus * invpnorm) + _safe_kl_term(fminus, pminus * invpnorm)
    end
end

function _kl_divergence_over(
    rho::AbstractMatrix,
    f,
    idxs;
    atol::Real=1e-16,
    work::Union{Nothing,AbstractPauliQMTWorkspace}=nothing,
    trrho::Union{Nothing,Real}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    _, n = _check_square_power2(rho; name="rho")
    n >= 1 || throw(ArgumentError("qmt_kl_divergence requires n >= 1."))

    M = _M_from_n(n)

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f))
    localwork = _get_workspace(work, Tout, n)

    x = localwork.v
    trv = _trrho_value(rho, trrho)

    _pauli_expectations!(x, rho, localwork.shuffle, n; config=config)

    return _kl_term_from_x(x, trv, f, idxs, M, Tout; atol=atol, config=config)
end

function qmt_kl_divergence(
    rho::AbstractMatrix,
    f,
    mIdx::Union{Nothing,AbstractVector{Int}}=nothing;
    atol::Real=1e-16,
    work::Union{Nothing,AbstractPauliQMTWorkspace}=nothing,
    trrho::Union{Nothing,Real}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    if mIdx === nothing
        _, n = _check_square_power2(rho; name="rho")
        idxs = 2:_M_from_n(n)
    else
        idxs = mIdx
    end

    return _kl_divergence_over(
        rho, f, idxs;
        atol=atol, work=work, trrho=trrho, config=config,
    )
end

function qmt_kl_divergence_tikhonov(
    rho::AbstractMatrix,
    f,
    mIdx::AbstractVector{Int},
    γ::Real,
    prior::AbstractMatrix;
    atol::Real=1e-16,
    work::Union{Nothing,AbstractPauliQMTWorkspace}=nothing,
    trrho::Union{Nothing,Real}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    kl = _kl_divergence_over(
        rho, f, mIdx;
        atol=atol, work=work, trrho=trrho, config=config,
    )

    s = 0.0
    @inbounds @simd for j in eachindex(rho, prior)
        s += abs2(rho[j] - prior[j])
    end

    return kl + γ * s
end

"""
    qmt_kl_divergence_diff_from_x(x_den, trv_den, x_num, trv_num, p, n; atol)

`KL(p, q(x_den)) - KL(p, q(x_num))`, computed term by term from two already
Pauli-transformed states rather than as the difference of two separately
accumulated KL values.
"""
function qmt_kl_divergence_diff_from_x(
    x_den::AbstractVector,
    trv_den,
    x_num::AbstractVector,
    trv_num,
    p,
    n::Integer;
    atol::Real=1e-16,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    M = _M_from_n(n)
    invpnorm = inv(M - 1)
    P = _prepare_f(p, M)

    return _chunked_mapreduce(2:M, 0.0; config=config) do l
        val = 0.0
        dplus, dminus = _prob_denominators(real(x_den[l]), trv_den, atol)
        nplus, nminus = _prob_denominators(real(x_num[l]), trv_num, atol)

        Pp = real(P[1, l]) * invpnorm
        Pm = real(P[2, l]) * invpnorm

        if Pp > 0
            val += Pp * log1p((nplus - dplus) / dplus)
        end

        if Pm > 0
            val += Pm * log1p((nminus - dminus) / dminus)
        end

        val
    end
end

function qmt_kl_divergence_diff(
    rho::AbstractMatrix,
    f,
    p;
    atol::Real=1e-16,
    work::Union{Nothing,AbstractPauliQMTWorkspace}=nothing,
    trrho::Union{Nothing,Real}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    _, n = _check_square_power2(rho; name="rho")
    n >= 1 || throw(ArgumentError("qmt_kl_divergence_diff requires n >= 1."))

    M = _M_from_n(n)
    pnorm = M - 1
    invpnorm = inv(pnorm)

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f), eltype(p))
    localwork = _get_workspace(work, Tout, n)

    x = localwork.v
    trv = _trrho_value(rho, trrho)

    _pauli_expectations!(x, rho, localwork.shuffle, n; config=config)

    F = _prepare_f(f, M)
    P = _prepare_f(p, M)

    return _chunked_mapreduce(2:M, zero(_realtype(Tout)); config=config) do l
        val = zero(_realtype(Tout))
        xl = real(x[l])

        pplus, pminus = _prob_denominators(xl, trv, atol)
        pplus *= invpnorm
        pminus *= invpnorm

        Fp = real(F[1, l]) * invpnorm
        Fm = real(F[2, l]) * invpnorm
        Pp = real(P[1, l]) * invpnorm
        Pm = real(P[2, l]) * invpnorm

        if Pp > 0
            val += Pp * (log(Fp) - log(pplus))
        end

        if Pm > 0
            val += Pm * (log(Fm) - log(pminus))
        end

        val
    end
end
