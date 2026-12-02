function qst_linear_inversion(
    f::Vector{Float64},
    povms::Vector{Matrix{ComplexF64}}
)
    d = length(povms[1])

    A = zeros(ComplexF64, d, length(povms))

    @views @inbounds for j in eachindex(povms)
        A[:, j] .= vec(povms[j])
    end

    ρ = A' \ f

    ρ = reshape(ρ, size(povms[1]))
    @. ρ = (ρ + ρ') / 2

    F = eigen!(ρ)
    λ = F.values

    clamp!(λ, 0, 1)
    a = inv(sum(λ))
    λ .*= a

    return F.vectors * Diagonal(λ) * F.vectors', 1
end

"""
    qst_qmt_linear_inversion(p, nq; spec = BinaryPauliPOVM(), mIdx = nothing)

`qst_linear_inversion` against a QMT measurement family: the binary-Pauli fast
path (`BinaryPauliPOVM()`) or a `ProductPOVM` (tetrahedral / local-Pauli).
Builds that family's explicit effect operators and hands them to
`qst_linear_inversion` as `povms` -- the same wrapper strategy `qst_qmt_sdp`
uses above, since linear inversion likewise needs the explicit d x d effect
operators rather than the butterfly-transform machinery the other `qst_qmt_*`
solvers use.
"""
function qst_qmt_linear_inversion(
    p::QMTData,
    nq::Integer;
    spec::QMTPOVM = BinaryPauliPOVM(),
    mIdx::Union{Nothing,AbstractVector{<:Integer}} = nothing,
)
    if p isa WeightedQMTData
        y, Ms = _qmt_weighted_ls_system(mIdx === nothing ? p : qmt_weighted(p, mIdx))
        return qst_linear_inversion(y, Ms)
    end

    if spec isa BinaryPauliPOVM
        size(p, 1) == 2 || throw(ArgumentError(
            "p must be a 2 x 4^nq matrix (as returned by qmt_probabilities) for the binary-Pauli path."
        ))

        Ms = binary_pauli_povms(nq).povms
        y = vec(p[:, 2:end])

        if mIdx !== nothing
            outidx = reduce(vcat, ([2i - 3, 2i - 2] for i in mIdx))
            Ms = Ms[outidx]
            y = y[outidx]
        end
    else
        Ms = product_effects(spec, nq)
        y = Float64.(vec(p))

        if mIdx !== nothing
            work = ProductQMTWorkspace(ComplexF64, spec, nq)
            outidx = PauliQMT._product_selection!(work, spec, nq, collect(Int, mIdx))
            Ms = Ms[outidx]
            y = y[outidx]
        end
    end

    return qst_linear_inversion(y, Ms)
end
