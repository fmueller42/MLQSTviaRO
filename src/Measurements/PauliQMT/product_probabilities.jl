"""
    qmt_probabilities!(q, spec, rho; atol=1e-16, work=nothing, config=DEFAULT_QMT_CONFIG)

Outcome probabilities `q_k = Tr(E_k rho)` of the product POVM `spec`, written
into the length-`K^n` vector `q` in product outcome order (see
`flat_outcome_permutation` to read them back in `FlatPOVM` order).
"""
function qmt_probabilities!(
    q::AbstractVector,
    spec::ProductPOVM,
    rho::AbstractMatrix;
    atol::Real=1e-16,
    work::Union{Nothing,ProductQMTWorkspace}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    _, n = _check_square_power2(rho; name="rho")
    n >= 1 || throw(ArgumentError("qmt_probabilities! requires n >= 1."))

    N = num_outcomes(spec, n)
    length(q) == N || throw(ArgumentError("q must have length $N."))

    Tout = promote_type(ComplexF64, eltype(rho))
    localwork = _get_product_workspace(work, Tout, spec, n)

    _product_expectations!(localwork.q, spec, rho, localwork, n; config=config)

    max_imag = zero(_realtype(Tout))

    @inbounds for l in eachindex(localwork.v)
        ai = abs(imag(localwork.v[l]))
        max_imag = ifelse(ai > max_imag, ai, max_imag)
    end

    max_imag <= atol || throw(ArgumentError(
        "product POVM probabilities have non-negligible imaginary part: max_imag = $max_imag.",
    ))

    @inbounds @simd for k in 1:N
        q[k] = _clamp_probability(localwork.q[k], atol)
    end

    return q
end

"""
    qmt_probabilities(spec, rho; atol=1e-16, work=nothing, config=DEFAULT_QMT_CONFIG)

Allocating form of `qmt_probabilities!` for a product POVM.
"""
function qmt_probabilities(
    spec::ProductPOVM,
    rho::AbstractMatrix;
    atol::Real=1e-16,
    work::Union{Nothing,ProductQMTWorkspace}=nothing,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    _, n = _check_square_power2(rho; name="rho")
    n >= 1 || throw(ArgumentError("qmt_probabilities requires n >= 1."))

    q = Vector{Float64}(undef, num_outcomes(spec, n))

    return qmt_probabilities!(q, spec, rho; atol=atol, work=work, config=config)
end

"""
    qmt_probabilities(spec, rho, mIdx; kwargs...)

Product-POVM counterpart of the binary `qmt_probabilities(rho, mIdx)`: the
outcomes of every setting outside `mIdx` are overwritten by `-1`. Setting
indices follow the same ordering as the solvers' `mIdx`.
"""
function qmt_probabilities(
    spec::ProductPOVM,
    rho::AbstractMatrix,
    mIdx::AbstractVector{<:Integer};
    kwargs...,
)
    _, n = _check_square_power2(rho; name="rho")
    q = qmt_probabilities(spec, rho; kwargs...)

    _check_mIdx(spec, n, mIdx)
    offsets = Vector{Int}(undef, spec.outcomes_per_site^n)
    _setting_outcome_offsets!(offsets, spec, n)

    keep = falses(length(q))
    @inbounds for si in mIdx
        base = _setting_base(spec, n, si)
        for off in offsets
            keep[base + off + 1] = true
        end
    end
    @inbounds for k in eachindex(q)
        keep[k] || (q[k] = -1.0)
    end

    return q
end
