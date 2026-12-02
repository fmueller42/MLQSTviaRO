function apply_B!(
    Bη::Vector{ComplexF64},
    mem::MemorySLBFGS,
    x::Vector{ComplexF64},
)
    γ = mem.γ
    r = mem.r
    n = length(x)

    if r == 0
        Bη .= γ .* x
        return Bη
    end

    Λ   = mem.Λ

    Pv   = @view mem.P[:, 1:r]
    xpcv = @view  mem.xpc[1:r]
    xpv  = @view mem.xp[1:r]

    mul!(xpcv, adjoint(Pv), x)

    @inbounds @simd for j in 1:r
        xpv[j] = (Λ[j] - γ) * real(xpcv[j])
    end

    Bη .= γ .* x

    mul!(Bη, Pv, xpv, 1.0, 1.0)

    return Bη
end
