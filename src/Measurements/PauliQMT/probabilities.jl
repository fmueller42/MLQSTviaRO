function qmt_probabilities!(
    p::AbstractMatrix,
    rho::AbstractMatrix;
    atol::Real=1e-16,
    work::Union{Nothing,AbstractPauliQMTWorkspace}=nothing,
    trrho::Union{Nothing,Real}=1.0,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    _, n = _check_square_power2(rho; name="rho")

    M = _M_from_n(n)
    size(p) == (2, M) || throw(ArgumentError("p must have size (2, 4^n)."))

    Tout = promote_type(ComplexF64, eltype(rho), eltype(p))
    localwork = _get_workspace(work, Tout, n)

    x = localwork.v
    trv = _trrho_value(rho, trrho)
    _pauli_expectations!(x, rho, localwork.shuffle, n; config=config)

    max_imag = zero(_realtype(Tout))

    @inbounds for z in x
        ai = abs(imag(z))
        max_imag = ifelse(ai > max_imag, ai, max_imag)
    end

    max_imag <= atol || throw(ArgumentError("qmt_pauli(rho) has non-negligible imaginary part: max_imag = $max_imag."))

    @inbounds @simd for l in 1:M
        xl = real(x[l])
        p[1, l] = _clamp_probability((trv + xl) / 2, atol)
        p[2, l] = _clamp_probability((trv - xl) / 2, atol)
    end

    return p
end

function qmt_probabilities(
    rho::AbstractMatrix;
    atol::Real=1e-16,
    work::Union{Nothing,AbstractPauliQMTWorkspace}=nothing,
    trrho::Union{Nothing,Real}=1.0,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    _, n = _check_square_power2(rho; name="rho")

    M = _M_from_n(n)
    p = Matrix{Float64}(undef, 2, M)

    qmt_probabilities!(
        p,
        rho;
        atol=atol,
        work=work,
        trrho=trrho,
        config=config,
    )

    return p
end

"""
    qmt_probabilities(rho, mIdx; kwargs...)

`qmt_probabilities(rho; kwargs...)` with every setting (column) outside `mIdx`
overwritten by `-1`. Exact probabilities for the settings an `mIdx`-restricted
solver is meant to see, and an invalid sentinel everywhere else -- so any read
of an unselected setting shows up as a wrong result instead of silently using
data that was never "measured".
"""
function qmt_probabilities(
    rho::AbstractMatrix,
    mIdx::AbstractVector{<:Integer};
    kwargs...,
)
    p = qmt_probabilities(rho; kwargs...)
    M = size(p, 2)
    all(l -> 1 <= l <= M, mIdx) || throw(ArgumentError("mIdx entries must lie in 1:$M."))

    keep = falses(M)
    keep[mIdx] .= true
    @inbounds for l in 1:M
        keep[l] || (p[1, l] = p[2, l] = -1.0)
    end

    return p
end
