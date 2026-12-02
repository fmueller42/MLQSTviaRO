function _hessian_coefficients_core!(
    cW::AbstractVector,
    x::AbstractVector,
    xeta::AbstractVector,
    trv,
    tre,
    f,
    M::Integer,
    ::Type{Tout};
    atol::Real=1e-16,
    etascale::Real=1,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
) where {Tout}
    F = _prepare_f(f, M)
    cW[1] = zero(Tout)

    return _chunked_mapreduce(2:M, zero(Tout); config=config) do l
        xe = etascale * real(xeta[l])
        denom_plus, denom_minus = _prob_denominators(real(x[l]), trv, atol)

        a = F[1, l] * (tre + xe) / denom_plus^2
        b = F[2, l] * (tre - xe) / denom_minus^2

        cW[l] = b - a
        -(a + b)
    end
end

function _hessian_coefficients!(
    cW::AbstractVector,
    rho::AbstractMatrix,
    eta::AbstractMatrix,
    f;
    atol::Real=1e-16,
    work::Union{Nothing,PauliQMTWorkspaceH}=nothing,
    trrho::Union{Nothing,Real}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")
    size(eta) == (d, d) || throw(ArgumentError("eta must have size ($d, $d)."))

    M = _M_from_n(n)
    length(cW) == M || throw(ArgumentError("cW has wrong length."))

    Tout = promote_type(ComplexF64, eltype(rho), eltype(eta), eltype(f))
    localwork = _get_workspaceH(work, Tout, n)

    x = localwork.v
    xeta = localwork.v2

    xeta === x && throw(ArgumentError(
        "the non-cached σ-space Hessian needs `v2` distinct from `v`; build the " *
        "PauliQMTWorkspaceH with aliased = false, or aliased = true and distinct_v2 = true."
    ))

    trv = _trrho_value(rho, trrho)
    tre = _realtrace(eta)

    _pauli_expectations!(x, rho, localwork.shuffle, n; config=config)
    _pauli_expectations!(xeta, eta, localwork.shuffle, n; config=config)

    cI = _hessian_coefficients_core!(cW, x, xeta, trv, tre, f, M, Tout; atol=atol, config=config)

    return cI, n, d, M - 1
end

"""
    qmt_ehess_loglikelihood_cached!(H, x, trv, eta, f, n; negative, atol, work, config)

`qmt_ehess_loglikelihood!` with `x = transform(rho)` and `trv = Tr(rho)`
supplied by the caller instead of recomputed, so the `O(n 4^n)` butterfly
pass over `rho` is not repeated on every Hessian-vector product taken at a
fixed `rho`.
"""
function qmt_ehess_loglikelihood_cached!(
    H::AbstractMatrix,
    x::AbstractVector,
    trv,
    eta::AbstractMatrix,
    f,
    n::Integer;
    negative::Bool=true,
    atol::Real=1e-16,
    work::Union{Nothing,PauliQMTWorkspaceH}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d = _d_from_n(n)
    _check_dense_output!(H, d)
    size(eta) == (d, d) || throw(ArgumentError("eta must have size ($d, $d)."))

    M = _M_from_n(n)
    Tout = promote_type(ComplexF64, eltype(x), eltype(eta), eltype(f), eltype(H))
    localwork = _get_workspaceH(work, Tout, n)

    xeta = localwork.v2
    tre = _realtrace(eta)
    _pauli_expectations!(xeta, eta, localwork.shuffle, n; config=config)

    cI = _hessian_coefficients_core!(
        localwork.c, x, xeta, trv, tre, f, M, Tout; atol=atol, config=config,
    )::Tout

    scale = inv(4 * (M - 1))
    negative && (scale = -scale)

    cWmat = reshape(localwork.c, _qmt_output_size(n))
    _pauli_synthesis_with_buffer!(H, cWmat, n, localwork.tmp, localwork.shuffle;
                                  scale=scale, shift=scale * cI, config=config)

    return H
end

function qmt_ehess_loglikelihood!(
    H::AbstractMatrix,
    rho::AbstractMatrix,
    eta::AbstractMatrix,
    f;
    negative::Bool=true,
    atol::Real=1e-16,
    work::Union{Nothing,PauliQMTWorkspaceH}=nothing,
    trrho::Union{Nothing,Real}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")
    _check_dense_output!(H, d)

    Tout = promote_type(ComplexF64, eltype(rho), eltype(eta), eltype(f), eltype(H))
    localwork = _get_workspaceH(work, Tout, n)

    cI, n, d, pnorm = _hessian_coefficients!(
        localwork.c,
        rho,
        eta,
        f;
        atol=atol,
        work=localwork,
        trrho=trrho,
        config=config,
    )

    cWmat = reshape(localwork.c, _qmt_output_size(n))

    scale = inv(4 * pnorm)

    if negative
        scale = -scale
    end

    _pauli_synthesis_with_buffer!(
        H,
        cWmat,
        n,
        localwork.tmp,
        localwork.shuffle;
        scale=scale,
        shift=scale * cI,
        config=config,
    )

    return H
end

function qmt_ehess_loglikelihood(
    rho::AbstractMatrix,
    eta::AbstractMatrix,
    f;
    negative::Bool=true,
    atol::Real=1e-16,
    trrho::Union{Nothing,Real}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    d, n = _check_square_power2(rho; name="rho")

    Tout = promote_type(ComplexF64, eltype(rho), eltype(eta), eltype(f))
    H = Matrix{Tout}(undef, d, d)
    work = PauliQMTWorkspaceH(Tout, n)

    qmt_ehess_loglikelihood!(
        H,
        rho,
        eta,
        f;
        negative=negative,
        atol=atol,
        work=work,
        trrho=trrho,
        config=config,
    )

    return H
end
