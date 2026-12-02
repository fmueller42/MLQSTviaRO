function _tncg_loop!(η, r, δ, H_mul, rdot, Δ;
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
        rHo = rdot(Hδ, r)
        axpy!(α, Hδ, r)

        r2_old = r2
        r2 = rdot(r, r)

        if r2 <= tol2
            return η, :converged, j
        end

        β = max((r2 - r2_old - α * rHo) / r2_old, 0.0)
        if β > 10
            @. δ = -r
        else
            axpby!(-1, r, β, δ)
        end
    end

    return η, :maxiter, maxiter
end

"""
    truncated_ncg!(η, g, H_mul, rdot, rnorm, Δ; maxiter, κ, θ)

Truncated nonlinear CG (Steihaug-Toint truncation, Polak-Ribière+ β) for the
trust-region subproblem, with the caller supplying the inner product
`rdot(a,b)` and its induced norm `rnorm(a)` (required to satisfy
`rnorm(a) == sqrt(rdot(a,a))`; only used once, for the initial residual norm,
since `_tncg_loop!` derives every other norm check from `rdot` directly).
Allocates `r`, `δ` once per call; `H_mul(δ)` returns the Hessian-vector
product, typically by mutating and returning a buffer the caller owns.
"""
function truncated_ncg!(η, g, H_mul, rdot, rnorm, Δ;
        maxiter = min(100, length(g)), κ::Float64 = 0.1, θ::Float64 = 1.0)
    fill!(η, 0)
    r = copy(g)
    δ = copy(-r)
    return _tncg_loop!(η, r, δ, H_mul, rdot, Δ; maxiter, κ, θ)
end

"""
    truncated_ncg!(η, g, H_mul, Δ; maxiter, κ, θ)

Same as the 6-argument method, using the ambient `rdot`/`rnorm`
(`common/utilities.jl`) instead of caller-supplied ones.
"""
function truncated_ncg!(η, g, H_mul, Δ;
        maxiter = min(100, length(g)), κ::Float64 = 0.1, θ::Float64 = 1.0)
    fill!(η, 0)
    r = copy(g)
    δ = copy(-r)
    return _tncg_loop!(η, r, δ, H_mul, rdot, Δ; maxiter, κ, θ)
end

"""
    truncated_ncg!(η, r, δ, Hδ, g, H_mul!, Δ; maxiter, κ, θ)

Same algorithm, allocation-free: `r`, `δ`, `Hδ` are caller-supplied buffers
shaped like `g`, and `H_mul!(Hδ, δ)` mutates `Hδ` in place instead of
returning a fresh value.
"""
function truncated_ncg!(η, r, δ, Hδ, g, H_mul!, Δ;
        maxiter = min(100, length(g)), κ::Float64 = 0.1, θ::Float64 = 1.0)
    fill!(η, 0.0)
    copyto!(r, g)
    copyto!(δ, r)
    rmul!(δ, -1)

    H_mul(ξ) = (H_mul!(Hδ, ξ); Hδ)
    return _tncg_loop!(η, r, δ, H_mul, rdot, Δ; maxiter, κ, θ)
end

"""
    truncated_ncg_warm!(η, r, δ, Hδ, g, H_mul!, Δ; kwargs...) -> (η, stop_reason, iters, warm)

`truncated_cg_warm!` (tCG.jl) with the Polak-Ribière+ loop of this file: same
guess handling, safeguards and keywords.
"""
truncated_ncg_warm!(η, r, δ, Hδ, g, H_mul!, Δ; kw...) =
    truncated_cg_warm!(η, r, δ, Hδ, g, H_mul!, Δ; kw..., loop = _tncg_loop!)
