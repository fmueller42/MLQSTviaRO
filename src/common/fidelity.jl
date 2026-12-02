function fidelity(ρ::Matrix{ComplexF64}, σ::Matrix{ComplexF64})
    sqσ = sqrt(Hermitian(σ))

    A = sqσ * ρ * sqσ

    vals = eigvals(Hermitian(A))

    vals = clamp.(real(vals), 0, Inf)

    F = sum(sqrt.(vals))^2

    return clamp(real(F), 0, 1)
end

function infidelity(ρ::Matrix{ComplexF64}, σ::Matrix{ComplexF64})
    return 1 - fidelity(ρ, σ)
end

function fidelity_cholesky(ρ::Matrix{ComplexF64}, u::Matrix{ComplexF64})

    A = u' * ρ * u

    vals = eigvals!(Hermitian(A))

    vals = clamp.(real(vals), 0, Inf)

    F = sum(sqrt.(vals))^2

    return clamp(real(F), 0, 1)
end
