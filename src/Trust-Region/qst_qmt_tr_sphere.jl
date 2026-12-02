"""
    _qmt_sphere_default_cg_maxiter(spec) -> Int

Default `cg_maxiter`: 25 for `BinaryPauliPOVM`, 200 for `ProductPOVM` families.
"""
_qmt_sphere_default_cg_maxiter(spec) = spec isa BinaryPauliPOVM ? 25 : 200

_qmt_sphere_default_θ(spec) = spec isa BinaryPauliPOVM ? 0.5 : 0.25

_qmt_sphere_default_Δ0(spec) = spec isa BinaryPauliPOVM ? 0.25 : 0.05

_qmt_sphere_default_grad_accept(spec) = spec isa BinaryPauliPOVM ? false : true

"""
    qst_qmt_tr_sphere(p, u0; kwargs...) -> (σ, niter)

Riemannian trust-region MLE on the unit-Frobenius sphere with the exact
Pauli-domain Hessian, for QMT frequency data `p`.
"""
function qst_qmt_tr_sphere(
    p::QMTData,
    u0::Matrix{ComplexF64};
    koff::Int = 0,
    kmax::Int = 2000,
    Δmax::Float64 = 3.1,
    Δ0::Union{Nothing,Float64} = nothing,
    g_tol::Float64 = 1e-9,
    f_reltol::Float64 = 1e-15,
    f_abstol::Float64 = 1e-15,
    f_abs::Float64 = 0.0,
    grad_norm = Inf,
    cg_maxiter::Union{Nothing,Int} = nothing,
    κ::Float64 = 0.1,
    θ::Union{Nothing,Float64} = nothing,
    visible::Bool = false,
    max_reject::Int = 5,
    ρ_accept::Float64 = 0.1,
    ρ_shrink::Float64 = 0.25,
    ρ_grow::Float64 = 0.75,
    shrink::Float64 = 4.0,
    grow::Float64 = 2.0,
    Δmin::Float64 = 5e-10,
    grad_accept::Union{Nothing,Bool} = nothing,
    spec::QMTPOVM = BinaryPauliPOVM(),
    warm_start::Bool = false,
    warm_ζ::Float64 = 0.9,
    warm_cos_min::Float64 = 0.1,
    warm_on::Tuple{Vararg{Symbol}} = (:negative_curvature, :boundary),
    warm_test::Symbol = :cauchy,
    trace::Union{Nothing,IterationTrace} = nothing,
    t0::Float64 = time(),
)
    cg_maxiter = something(cg_maxiter, _qmt_sphere_default_cg_maxiter(spec))
    θ = something(θ, _qmt_sphere_default_θ(spec))
    Δ0 = something(Δ0, _qmt_sphere_default_Δ0(spec))
    grad_accept = something(grad_accept, _qmt_sphere_default_grad_accept(spec))

    d, kU = size(u0)

    u = copy(u0)
    rmul!(u, inv(norm(u)))
    un = similar(u)
    grad = similar(u)
    η = similar(u)
    r = similar(u)
    δ = similar(u)
    Hδ = similar(u)
    Hη = similar(u)

    σ = Matrix{ComplexF64}(undef, d, d)
    mul!(σ, u, adjoint(u))
    σn = similar(σ)

    _, n = PauliQMT._check_square_power2(σ)
    work = _qmt_workspaceH(spec, ComplexF64, n, p; aliased = true)
    cache = _qmt_sphere_cache(spec, ComplexF64, n, kU, p)
    xn = _qmt_transform_buffer(spec, ComplexF64, n, p)
    Gn = grad_accept ? similar(σ) : σ
    Vn = grad_accept ? similar(u) : u

    @inline ll(s) = _qmt_kl(spec, s, p; work = work)

    hess!(out, ξ) = qmt_rhess_sphere_cached!(out, cache, ξ; work = work)

    _qmt_update_cache!(spec, cache, σ, p, u; work = work)

    Δ = Δ0
    k = 1
    llold = ll(σ)
    absf_step = Inf
    relf_step = Inf
    n_reject = 0
    have_prev = false

    qmt_rgrad_sphere_cached!(grad, cache)

    if trace !== nothing && koff == 0
        record!(trace, 0, time() - t0, llold, u)
    end

    try
    while k <= kmax
        gnorm = norm(grad, grad_norm)
        if gnorm < g_tol || Δ < Δmin || absf_step < f_abstol ||
           relf_step < f_reltol || llold < f_abs || n_reject >= max_reject
            break
        end

        _, stop_reason, tcgiters, warm = have_prev ?
            truncated_cg_warm!(η, r, δ, Hδ, grad, hess!, Δ; ζ = warm_ζ,
                cos_min = warm_cos_min, test = warm_test, maxiter = cg_maxiter, κ = κ, θ = θ) :
            (truncated_cg!(η, r, δ, Hδ, grad, hess!, Δ;
                maxiter = cg_maxiter, κ = κ, θ = θ)..., :none)

        exp_map!(un, u, η)
        mul!(σn, un, adjoint(un))
        llnew, trvn = _qmt_kl_and_transform!(spec, xn, σn, p; work = work)

        absf_step = abs(llold - llnew)
        relf_step = absf_step / max(1, abs(llold))

        hess!(Hη, η)
        pred = -(rdot(grad, η) + rdot(η, Hη) / 2)
        ρ = (!isfinite(pred) || pred <= 0.0) ? -Inf : (llold - llnew) / pred

        Δold = Δ
        nη = norm(η)

        accepted = ρ > ρ_accept
        if ρ <= 0 && grad_accept
            _qmt_egrad!(spec, Gn, σn, p; work = work)
            mul!(Vn, Gn, un, 2, false)
            project_tangent!(Vn, un)
            accepted = norm(Vn, grad_norm) < gnorm
        end

        if ρ < ρ_shrink
            Δ = stop_reason in (:negative_curvature, :boundary) ? min(Δ / shrink, 0.8 * nη) : Δ / shrink
        elseif ρ > ρ_grow && stop_reason in (:negative_curvature, :boundary)
            Δ = min(grow * Δ, Δmax)
        end

        if accepted
            u, un = un, u
            σ, σn = σn, σ
            _qmt_update_cache_from_transform!(spec, cache, xn, trvn, p, u; work = work)
            qmt_rgrad_sphere_cached!(grad, cache)
            llold = llnew
            n_reject = 0
            warm_start && transport_sphere!(η, un, η, u)
        else
            absf_step = Inf
            relf_step = Inf
            n_reject += 1
        end

        if trace !== nothing
            record!(trace, k + koff, time() - t0, llold, u)
        end

        if visible
            println("iter $(k + koff): f = $llold, ||grad|| = $gnorm, Δ = $Δold, " *
                    "r = $(nη / Δold), ρ = $ρ, tCG: ($stop_reason, $tcgiters" *
                    (warm === :used ? " + warm)" : warm === :none ? ")" : ", warm refused: $warm)") *
                    (warm === :used ? "[hvp+$(warm_test === :cauchy ? 2 : 1)]" :
                     warm === :decrease ? "[hvp+1]" : "") *
                    (accepted && ρ <= ρ_accept ? " [grad-accept]" : ""))
        end

        have_prev = warm_start && stop_reason in warm_on
        k += 1
    end
    finally
        trace !== nothing && trace_result(trace)
    end

    return σ, k - 1
end

function qst_qmt_tr_sphere_opt(
    p::QMTData,
    u0::Matrix{ComplexF64};
    warm_start::Bool = true,
    warm_on::Tuple{Vararg{Symbol}} = (:negative_curvature, :boundary, :maxiter),
    warm_test::Symbol = :angle,
    kw...,
)
    return qst_qmt_tr_sphere(p, u0; warm_start, warm_on, warm_test, kw...)
end
