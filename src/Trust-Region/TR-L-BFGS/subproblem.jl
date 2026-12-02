function solve_tr_subproblem_safe!(
    η::Vector{ComplexF64},
    mem::MemorySLBFGS,
    g::Vector{ComplexF64},
    Δ::Float64
)

    solve_tr_subproblem!(η, mem, g, Δ)

    if any(!isfinite, η) || rnorm(η) > Δ * (1.0 + 1e-8)
        return cauchy_step!(η, mem, g, Δ)
    end

    return η
end

function solve_tr_subproblem!(
    p::Vector{ComplexF64},
    mem::MemorySLBFGS,
    g::Vector{ComplexF64},
    Δ::Float64;
    max_bisect::Int = 30,
    σ_tol::Float64 = 1e-4,
)::Vector{ComplexF64}

    n = length(g)
    γ = mem.γ
    r = mem.r

    P = mem.P
    Λ = mem.Λ

    gp = mem.gp_work
    zc = mem.xp

    if Δ <= 0.0
        fill!(p, 0)
        return p
    end

    if mem.m == 0 || r == 0
        ng2 = 0.0

        @inbounds @simd for i in 1:n
            gi = g[i]
            gr = real(gi)
            gim = imag(gi)
            ng2 += gr * gr + gim * gim
        end

        if ng2 == 0.0
            fill!(p, 0)
            return p
        end

        if γ > 0.0
            invγ = 1.0 / γ

            if ng2 * invγ * invγ <= Δ * Δ
                @inbounds @simd for i in 1:n
                    p[i] = -g[i] * invγ
                end

                return p
            end
        end

        α = -Δ / sqrt(ng2)

        @inbounds @simd for i in 1:n
            p[i] = α * g[i]
        end

        return p
    end

    gnorm2 = 0.0

    @inbounds @simd for i in 1:n
        gi = g[i]
        gr = real(gi)
        gim = imag(gi)
        gnorm2 += gr * gr + gim * gim
    end

    gpnorm2 = 0.0

    @inbounds for j in 1:r
        sj = 0.0

        @simd for i in 1:n
            pij = P[i, j]
            gi = g[i]

            sj += real(pij) * real(gi) + imag(pij) * imag(gi)
        end

        gp[j] = sj
        gpnorm2 += sj * sj
    end

    ngo2 = max(0.0, gnorm2 - gpnorm2)

    λmin = γ
    maxabsΛ = 0.0

    @inbounds @simd for j in 1:r
        λj = Λ[j]
        λmin = ifelse(λj < λmin, λj, λmin)

        absλj = abs(λj)
        maxabsΛ = ifelse(absλj > maxabsΛ, absλj, maxabsΛ)
    end

    scale = max(1.0, abs(γ), maxabsΛ)
    σ_lower = λmin < 0.0 ? -λmin + 1e-12 * scale : 0.0

    Δ2 = Δ * Δ

    if λmin > 0.0
        norm2 = 0.0

        @inbounds @simd for j in 1:r
            d = Λ[j]
            gj = gp[j]
            norm2 += gj * gj / (d * d)
        end

        norm2 += ngo2 / (γ * γ)

        if norm2 <= Δ2
            invγ = 1.0 / γ

            @inbounds @simd for i in 1:n
                p[i] = -g[i] * invγ
            end

            @inbounds for j in 1:r
                β = -gp[j] / Λ[j] + gp[j] * invγ
                zc[j] = β

                @simd for i in 1:n
                    p[i] += P[i, j] * β
                end
            end

            return p
        end
    end

    _solve_constraint_problem!(p, mem, g, Δ, σ_lower, ngo2; max_bisect = max_bisect, σ_tol = σ_tol)

    np2 = 0.0

    @inbounds @simd for i in 1:n
        pi = p[i]
        pr = real(pi)
        pim = imag(pi)
        np2 += pr * pr + pim * pim
    end

    Δsafe = Δ * (1.0 + 1e-10)

    if np2 > Δsafe * Δsafe
        α = Δ / sqrt(np2)

        @inbounds @simd for i in 1:n
            p[i] *= α
        end
    end

    return p
end

function cauchy_step!(
    η::Vector{ComplexF64},
    mem::MemorySLBFGS,
    g::Vector{ComplexF64},
    Δ::Float64
)
    ng = rnorm(g)

    if ng == 0.0 || Δ <= 0.0
        fill!(η, 0)
        return η
    end

    Bg = similar(g)
    apply_B!(Bg, mem, g)
    gBg = rdot(g, Bg)

    if gBg <= 0.0
        α = Δ / ng
        @inbounds @. η = -α * g
        return η
    end

    α = rdot(g, g) / gBg
    α = min(α, Δ / ng)

    @inbounds @. η = -α * g

    return η
end

function _solve_constraint_problem!(
    p::Vector{ComplexF64},
    mem::MemorySLBFGS,
    g::Vector{ComplexF64},
    Δ::Float64,
    σ_lower::Float64,
    ngo2::Float64;
    max_bisect::Int = 30,
    max_newton::Int = max_bisect,
    σ_tol::Float64 = 1e-9,
)

    n = length(g)
    γ = mem.γ
    r = mem.r

    P = mem.P
    Λ = mem.Λ

    gp = mem.gp_work
    zc = mem.xp

    Δ2 = Δ * Δ

    maxscale = max(1.0, abs(γ), abs(σ_lower))
    σ_floor = max(σ_lower, -γ)

    @inbounds for j in 1:r
        λj = Λ[j]
        σ_floor = max(σ_floor, -λj)
        maxscale = max(maxscale, abs(λj))
    end

    denom_margin = sqrt(eps(Float64)) * maxscale
    σ_min = σ_floor + denom_margin

    σ = max(σ_lower, σ_min)

    target_tol = σ_tol * max(1.0, Δ)
    target_tol2 = 2.0 * Δ * target_tol + target_tol * target_tol

    @inbounds for _ in 1:max_newton
        norm2 = 0.0
        dnorm2 = 0.0

        @simd for j in 1:r
            d = Λ[j] + σ
            gj = gp[j]
            gj2 = gj * gj

            invd = 1.0 / d
            invd2 = invd * invd

            norm2 += gj2 * invd2
            dnorm2 -= 2.0 * gj2 * invd2 * invd
        end

        dγ = γ + σ
        invdγ = 1.0 / dγ
        invdγ2 = invdγ * invdγ

        norm2 += ngo2 * invdγ2
        dnorm2 -= 2.0 * ngo2 * invdγ2 * invdγ

        f = norm2 - Δ2

        if abs(f) <= target_tol2
            break
        end

        if f < 0.0 && σ <= σ_min + denom_margin
            σ = σ_min
            break
        end

        step = -f / dnorm2

        if !(isfinite(step)) || !(isfinite(dnorm2)) || dnorm2 >= 0.0
            if f > 0.0
                step = 0.5 * max(1.0, abs(σ))
            else
                step = -0.5 * max(0.0, σ - σ_min)
            end
        end

        max_step = 10.0 * max(1.0, abs(σ))
        if abs(step) > max_step
            step = copysign(max_step, step)
        end

        σ_new = σ + step

        if σ_new <= σ_min || !(isfinite(σ_new))
            σ_new = 0.5 * (σ + σ_min)
        end

        if abs(σ_new - σ) <= eps(Float64) * max(1.0, abs(σ))
            σ = σ_new
            break
        end

        σ = σ_new
    end

    σopt = σ

    invγσ = 1.0 / (γ + σopt)

    @inbounds @simd for i in 1:n
        p[i] = -g[i] * invγσ
    end

    @inbounds for j in 1:r
        β = -gp[j] / (Λ[j] + σopt) + gp[j] * invγσ
        zc[j] = β

        @simd for i in 1:n
            p[i] += P[i, j] * β
        end
    end

    return p
end
