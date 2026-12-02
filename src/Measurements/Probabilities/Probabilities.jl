module Probabilities

using LinearAlgebra
using Random
using Distributions

using ..FlatPOVMs: FlatPOVM

export
    probabilities!,
    probabilities,
    normalize_probabilities!,
    multinomial_noise

function probabilities!(p::Vector{Float64}, rho::Matrix{ComplexF64}, povm::FlatPOVM)
    povms = povm.povms

    @inbounds for i in eachindex(p, povms)
        p[i] = real(dot(rho, povms[i]))
    end

    return p
end

function probabilities(rho::Matrix{ComplexF64}, povm::FlatPOVM)
    p = Vector{Float64}(undef, length(povm.povms))

    probabilities!(p, rho, povm)

    return p
end

function normalize_probabilities!(p::Vector{Float64})
    a = sum(p)

    inva = inv(a)
    @inbounds @simd for i in eachindex(p)
        p[i] *= inva
    end

    return p
end

function multinomial_noise(
    rng::AbstractRNG,
    p::Vector{Float64},
    N::Int,
    povm::FlatPOVM;
    normalize::Bool = false
)
    fmat = zeros(Float64, povm.outcome_dim, povm.num_povms)

    scale = 1
    if povm.normalized
        scale = povm.num_povms
    end

    @views for (colidx, P) in enumerate(eachcol(reshape(p, povm.outcome_dim, povm.num_povms)))
        fmat[:, colidx] .= rand(rng, Multinomial(N, scale .* P)) ./ N
    end

    f = collect(Iterators.flatten(fmat))

    if normalize
        normalize_probabilities!(f)
    end

    return f
end

function multinomial_noise(
    p::Vector{Float64},
    povm::FlatPOVM;
    normalize::Bool = false
)
    return multinomial_noise(default_rng(), p, povm; normalize = normalize)
end

function multinomial_noise(
    rng::AbstractRNG,
    rho::Matrix{ComplexF64},
    povm::FlatPOVM;
    normalize::Bool = false
)
    p = probabilities(rho, povm)
    return multinomial_noise(rng, p, povm; normalize = normalize)
end

function multinomial_noise(
    rho::Matrix{ComplexF64},
    povm::FlatPOVM;
    normalize::Bool = false
)
    p = probabilities(rho, povm)
    return multinomial_noise(p, povm; normalize = normalize)
end

function multinomial_noise(
    rng::AbstractRNG,
    p::Matrix{Float64},
    N::Int
)
    f = zeros(Float64, size(p))

    @views for (colidx, P) in enumerate(eachcol(p))
        f[:, colidx] .= rand(rng, Multinomial(N, P)) ./ N
    end

    f[:, 1] = [1,1]

    return f
end

end
