"""
    dirichlet_alpha_distribution(d; ϵ=1e-5, ngrid=200, αmin=1e-3)

Uniform mixture over Dirichlet concentrations `α` whose mean purity spans
`(1/d, 1)`. The grid values are clamped to `[αmin, 5]`; `αmin = 0.0` disables
the lower clamp.
"""
function dirichlet_alpha_distribution(
    d::Int;
    ϵ::Float64 = 1e-5,
    ngrid::Int = 200,
    αmin::Float64 = 0.0,
)
    if d < 2
        error("d must be at least 2.")
    end

    if !(0.0 < ϵ < 1.0)
        error("ϵ must satisfy 0 < ϵ < 1.")
    end

    if !(0.0 <= αmin <= 5.0)
        error("αmin must satisfy 0 <= αmin <= 5.")
    end

    if ngrid < 1
        error("ngrid must be positive.")
    end

    pmin = 1 / d + ϵ
    pmax = 1 - ϵ

    if pmin >= pmax
        error("Invalid purity range. Choose smaller ϵ or larger d.")
    end

    purities = range(pmin, pmax; length = ngrid)

    alphas = Vector{Float64}(undef, length(purities))

    @inbounds for i in eachindex(purities)
        P = purities[i]

        denom = d * P - 1

        if denom <= 0.0
            alphas[i] = 5.0
        else
            alphas[i] = (1 - P) / denom
        end
    end

    alphas = clamp.(alphas, αmin, 5.0)

    alpha_probs = fill(1.0 / length(alphas), length(alphas))

    return alphas, alpha_probs
end

"""
    haar_unitary(rng, N; real=false)

Generate a Haar-random orthogonal matrix if `real=true`,
or a Haar-random unitary matrix if `real=false`.
"""
function haar_unitary(rng::AbstractRNG, N::Int; real::Bool = false)
    if N < 1
        error("N must be positive.")
    end

    if real
        Z = randn(rng, N, N)
        F = qr(Z)

        Q = Matrix(F.Q)
        R = Matrix(F.R)

        s = Vector{Float64}(undef, N)

        @inbounds for i in 1:N
            rii = R[i, i]
            s[i] = rii == 0.0 ? 1.0 : sign(rii)
        end

        Q = Q * Diagonal(s)

        return Q
    else
        Z = randn(rng, N, N) .+ im .* randn(rng, N, N)
        F = qr(Z)

        Q = Matrix(F.Q)
        R = Matrix(F.R)

        phases = Vector{ComplexF64}(undef, N)

        @inbounds for i in 1:N
            rii = R[i, i]
            absrii = abs(rii)

            if absrii == 0.0 || !isfinite(absrii)
                phases[i] = 1.0 + 0.0im
            else
                phases[i] = rii / absrii
            end
        end

        Q = Q * Diagonal(phases)

        return Q
    end
end

"""
    choose_alpha(alphas, alpha_probs)

Choose one alpha value from `alphas` according to probabilities `alpha_probs`.
"""
function choose_alpha(
    rng::AbstractRNG,
    alphas::AbstractVector,
    alpha_probs::AbstractVector
)
    if length(alphas) != length(alpha_probs)
        error("alphas and alpha_probs must have the same length.")
    end

    if any(a -> a <= 0.0 || !isfinite(a), alphas)
        error("All alpha values must be positive and finite.")
    end

    if any(p -> p < 0.0 || !isfinite(p), alpha_probs)
        error("alpha_probs must be non-negative and finite.")
    end

    s = sum(alpha_probs)

    if !(s > 0.0) || !isfinite(s)
        error("sum(alpha_probs) must be positive and finite.")
    end

    probs = alpha_probs ./ s

    idx = rand(rng, Categorical(probs))

    return Float64(alphas[idx])
end

@inline function loggamma_sample_small_alpha(rng::AbstractRNG, α::Float64)

    y = rand(rng, Gamma(α + 1.0, 1.0))
    u = rand(rng)

    u = max(u, floatmin(Float64))

    return log(y) + log(u) / α
end

@inline function loggamma_sample(rng::AbstractRNG, α::Float64)
    if α <= 0.0 || !isfinite(α)
        error("Dirichlet alpha must be positive and finite.")
    end

    if α < 1.0
        return loggamma_sample_small_alpha(rng, α)
    else
        x = rand(rng, Gamma(α, 1.0))

        x = max(x, floatmin(Float64))

        return log(x)
    end
end

function stable_symmetric_dirichlet(
    rng::AbstractRNG,
    k::Int,
    α::Float64
)
    if k < 1
        error("Dirichlet dimension k must be positive.")
    end

    if α <= 0.0 || !isfinite(α)
        error("Dirichlet alpha must be positive and finite.")
    end

    logx = Vector{Float64}(undef, k)

    @inbounds for i in 1:k
        logx[i] = loggamma_sample(rng, α)
    end

    m = maximum(logx)

    if !isfinite(m)
        λ = zeros(Float64, k)
        λ[rand(rng, 1:k)] = 1.0
        return λ
    end

    λ = exp.(logx .- m)
    s = sum(λ)

    if !(s > 0.0) || !isfinite(s)
        fill!(λ, 0.0)
        λ[rand(rng, 1:k)] = 1.0
        return λ
    end

    λ ./= s

    return λ
end

"""
    random_dirichlet_state(rng, N;
                           rank=N,
                           alphas=[1.0],
                           alpha_probs=[1.0],
                           realS=false,
                           return_info=true)

Generate a random quantum state using a Dirichlet-distributed spectrum.
"""
function random_dirichlet_state(
    rng::AbstractRNG,
    N::Int;
    rank::Int = N,
    alphas::AbstractVector = [1.0],
    alpha_probs::AbstractVector = [1.0],
    realS::Bool = false,
    return_info::Bool = true
)
    if N < 1
        error("N must be positive.")
    end

    if rank < 1 || rank > N
        error("rank must satisfy 1 <= rank <= N.")
    end

    alpha = choose_alpha(rng, alphas, alpha_probs)

    λ_nonzero = stable_symmetric_dirichlet(rng, rank, alpha)

    λ = zeros(Float64, N)
    λ[1:rank] .= λ_nonzero

    shuffle!(rng, λ)

    U = haar_unitary(rng, N; real = realS)

    if realS
        ρ = U * Diagonal(λ) * transpose(U)
        ρ = 0.5 * (ρ + transpose(ρ))
    else
        ρ = U * Diagonal(λ) * adjoint(U)
        ρ = 0.5 * (ρ + adjoint(ρ))
    end

    if !realS
        @inbounds for i in 1:N
            ρ[i, i] = real(ρ[i, i]) + 0.0im
        end
    end

    trρ = real(tr(ρ))

    if !(trρ > 0.0) || !isfinite(trρ)
        error("Generated density matrix has invalid trace.")
    end

    ρ ./= trρ

    purity = real(tr(ρ * ρ))

    if !all(isfinite, ρ)
        error("Generated density matrix contains non-finite entries.")
    end

    info = (
        alpha = alpha,
        eigenvalues = λ,
        rank = rank,
        purity = purity,
        trace = real(tr(ρ))
    )

    if return_info
        return ρ, info
    else
        return ρ
    end
end
