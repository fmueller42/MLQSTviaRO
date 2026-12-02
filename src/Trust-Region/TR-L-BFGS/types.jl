mutable struct MemorySLBFGS
    S::Matrix{ComplexF64}
    Y::Matrix{ComplexF64}

    Crot::Matrix{ComplexF64}

    K::Matrix{Float64}
    G::Matrix{Float64}

    γ::Float64
    γ0::Float64

    SS::Matrix{Float64}
    SY::Matrix{Float64}
    YY::Matrix{Float64}

    Kwork::Matrix{Float64}
    Xwork::Matrix{Float64}
    Twork::Matrix{Float64}

    A::Matrix{Float64}
    C::Matrix{ComplexF64}

    Λ::Vector{Float64}
    P::Matrix{ComplexF64}

    xpc::Vector{ComplexF64}
    xp::Vector{Float64}

    gp_work::Vector{Float64}

    m::Int
    mc::Int
    mmax::Int
    r::Int
end

function MemorySLBFGS(n::Int, mmax::Int)
    S = zeros(ComplexF64, n, mmax)
    Y = zeros(ComplexF64, n, mmax)

    Crot = zeros(ComplexF64, 2mmax, 2mmax)

    K = zeros(Float64, 2mmax, 2mmax)
    G = zeros(Float64, 2mmax, 2mmax)

    SS = zeros(Float64, mmax, mmax)
    SY = zeros(Float64, mmax, mmax)
    YY = zeros(Float64, mmax, mmax)

    Kwork = zeros(Float64, 2mmax, 2mmax)
    Xwork = zeros(Float64, 2mmax, 2mmax)
    Twork = zeros(Float64, 2mmax, 2mmax)

    A = zeros(Float64, 2mmax, 2mmax)
    C = zeros(ComplexF64, 2mmax, 2mmax)

    Λ = zeros(Float64, 2mmax)
    P = zeros(ComplexF64, n, 2mmax)

    xpc = zeros(ComplexF64, 2mmax)
    xp = zeros(Float64, 2mmax)

    gp_work = zeros(Float64, 2mmax)

    return MemorySLBFGS(S, Y, Crot, K, G, 1.0, 1.0, SS, SY, YY, Kwork, Xwork, Twork, A, C, Λ, P, xpc, xp, gp_work, 0, 0, mmax, 0)
end
