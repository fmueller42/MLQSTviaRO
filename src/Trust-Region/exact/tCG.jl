function _tcg_loop!(η, r, δ, H_mul, rdot, Δ;
        maxiter = min(100, length(η)), κ::Float64 = 0.1, θ::Float64 = 1.0,
        ng0::Float64 = sqrt(rdot(r, r)), Hδ1 = nothing)
    r2 = rdot(r, r)
    tol = min(κ, ng0^θ) * ng0
    tol2 = tol * tol
    Δ2 = Δ * Δ

    if r2 <= tol2
        return η, :converged, 0
    end

    ηη = rdot(η, η)
    for j in 1:maxiter
        Hδ = j == 1 && Hδ1 !== nothing ? Hδ1 : H_mul(δ)
        curv = rdot(δ, Hδ)
        ηδ = rdot(η, δ)
        δδ = rdot(δ, δ)

        if curv <= 0
            axpy!(tau_to_boundary(ηη, ηδ, δδ, Δ2), δ, η)
            return η, :negative_curvature, j
        end

        α = r2 / curv
        ηη_new = ηη + 2α * ηδ + α^2 * δδ

        if ηη_new >= Δ2
            axpy!(tau_to_boundary(ηη, ηδ, δδ, Δ2), δ, η)
            return η, :boundary, j
        end

        axpy!(α, δ, η)
        ηη = ηη_new
        axpy!(α, Hδ, r)

        r2_old = r2
        r2 = rdot(r, r)

        if r2 <= tol2
            return η, :converged, j
        end

        β = r2 / r2_old
        if β > 10
            @. δ = -r
        else
            axpby!(-1, r, β, δ)
        end
    end

    return η, :maxiter, maxiter
end

"""
    truncated_cg!(η, g, H_mul, Δ; maxiter, κ, θ)

Steihaug-Toint truncated CG for the trust-region subproblem, using the ambient
`rdot`/`rnorm` (`common/utilities.jl`). Allocates `r`, `δ` once per call;
`H_mul(δ)` returns the Hessian-vector product, typically by mutating and
returning a buffer the caller owns.
"""
function truncated_cg!(η, g, H_mul, Δ;
        maxiter = min(100, length(g)), κ::Float64 = 0.1, θ::Float64 = 1.0)
    fill!(η, 0)
    r = copy(g)
    δ = copy(-r)
    return _tcg_loop!(η, r, δ, H_mul, rdot, Δ; maxiter, κ, θ)
end

"""
    truncated_cg!(η, r, δ, Hδ, g, H_mul!, Δ; maxiter, κ, θ)

Same algorithm, allocation-free: `r`, `δ`, `Hδ` are caller-supplied buffers
shaped like `g`, and `H_mul!(Hδ, δ)` mutates `Hδ` in place instead of
returning a fresh value.
"""
function truncated_cg!(η, r, δ, Hδ, g, H_mul!, Δ;
        maxiter = min(100, length(g)), κ::Float64 = 0.1, θ::Float64 = 1.0)
    fill!(η, 0.0)
    copyto!(r, g)
    copyto!(δ, r)
    rmul!(δ, -1)

    H_mul(ξ) = (H_mul!(Hδ, ξ); Hδ)
    return _tcg_loop!(η, r, δ, H_mul, rdot, Δ; maxiter, κ, θ)
end

"""
    truncated_cg_warm!(η, r, δ, Hδ, g, H_mul!, Δ; ζ, cos_min, test, maxiter, κ, θ)
        -> (η, stop_reason, iters, warm)

Allocation-free truncated CG like the 7-argument `truncated_cg!`, but started
from a guess direction `v` that `η` holds on entry (typically the previous
outer step, parallel-transported to the current point) instead of from 0,
when two safeguards allow it. `warm` is `:used`, or says which safeguard
refused the guess (`:angle`, `:decrease`); if refused, the result is the cold
`truncated_cg!` solve.
"""
function truncated_cg_warm!(η, r, δ, Hδ, g, H_mul!, Δ; ζ::Float64 = 0.9,
        cos_min::Float64 = 0.1, test::Symbol = :cauchy, reuse_Hg::Bool = true,
        loop = _tcg_loop!,
        maxiter = min(100, length(g)), κ::Float64 = 0.1, θ::Float64 = 1.0)
    test in (:cauchy, :angle) || throw(ArgumentError("unknown warm-start test $test"))
    H_mul(ξ) = (H_mul!(Hδ, ξ); Hδ)
    function cold(why, Hδ1 = nothing)
        fill!(η, 0.0)
        copyto!(r, g)
        copyto!(δ, r)
        rmul!(δ, -1)
        return (loop(η, r, δ, H_mul, rdot, Δ; maxiter, κ, θ, Hδ1)..., why)
    end

    nv = sqrt(rdot(η, η))
    g2 = rdot(g, g)
    ng = sqrt(g2)
    a = rdot(g, η)
    if !(abs(a) >= cos_min * ng * nv) || !(nv > 0)
        return cold(:angle)
    end

    H_mul!(r, η)
    b = rdot(η, r)
    αmax = ζ * Δ / nv
    α = b > 0 ? clamp(-a / b, -αmax, αmax) : -sign(a) * αmax
    m_warm = α * a + α^2 * b / 2

    if test === :cauchy
        H_mul!(Hδ, g)
        c = rdot(g, Hδ)
        τ = Δ / ng
        c > 0 && (τ = min(τ, g2 / c))
        m_cauchy = -τ * g2 + τ^2 * c / 2
        if !(m_warm <= m_cauchy)
            reuse_Hg || return cold(:decrease)
            rmul!(Hδ, -1)
            return cold(:decrease, Hδ)
        end
    end

    rmul!(η, α)
    axpby!(1, g, α, r)
    copyto!(δ, r)
    rmul!(δ, -1)

    return (loop(η, r, δ, H_mul, rdot, Δ; maxiter, κ, θ, ng0 = ng)..., :used)
end

function tau_to_boundary(ηη, ηδ, δδ, Δ2)
    discriminant = ηδ^2 + δδ * (Δ2 - ηη)
    return (-ηδ + sqrt(max(discriminant, zero(discriminant)))) / δδ
end
