"""
    qst_qmt_tr_sphere(p, u0, mIdx; kwargs...) -> (σ, niter)

`qst_qmt_tr_sphere(p, u0; kwargs...)` restricted to the measurement settings
`mIdx` (Pauli indices on the binary path, setting indices for a `ProductPOVM`
`spec`; `nothing` uses every setting). Same keywords and defaults.
"""
function qst_qmt_tr_sphere(
    p::QMTData,
    u0::Matrix{ComplexF64},
    mIdx::Union{Nothing,Vector{Int}};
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
    prior = zeros(ComplexF64, d, d)
    cache = _qmt_tikhonov_cache(spec, ComplexF64, n, kU, mIdx, 0.0, prior, p)
    xn = _qmt_transform_buffer(spec, ComplexF64, n, p)
    Vn = grad_accept ? similar(u) : u
    gwork = grad_accept ? _qmt_workspace(spec, ComplexF64, n, p) : nothing
    mIdx_g = mIdx === nothing && spec isa BinaryPauliPOVM && !(p isa WeightedQMTData) ? collect(2:4^n) : mIdx

    hess!(out, ξ) = qmt_rhess_sphere_tikhonov!(out, cache, ξ; work = work)

    qmt_update_sphere_cache_tikhonov!(cache, σ, p, u; work = work)

    Δ = Δ0
    k = 1
    llold, _ = qmt_kl_tikhonov_and_transform!(cache, xn, σ, p; work = work)
    absf_step = Inf
    relf_step = Inf
    n_reject = 0
    have_prev = false

    qmt_rgrad_sphere_tikhonov!(grad, cache)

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
        llnew, auxn = qmt_kl_tikhonov_and_transform!(cache, xn, σn, p; work = work)

        absf_step = abs(llold - llnew)
        relf_step = absf_step / max(1, abs(llold))

        hess!(Hη, η)
        pred = -(rdot(grad, η) + rdot(η, Hη) / 2)
        ρ = (!isfinite(pred) || pred <= 0.0) ? -Inf : (llold - llnew) / pred

        Δold = Δ
        nη = norm(η)

        accepted = ρ > ρ_accept
        if ρ <= 0 && grad_accept
            _qmt_rgrad_c_tikhonov!(spec, Vn, σn, p, un, mIdx_g, 0.0, prior; work = gwork)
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
            qmt_update_sphere_cache_tikhonov_from_transform!(cache, xn, auxn, p, u; work = work)
            qmt_rgrad_sphere_tikhonov!(grad, cache)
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
    u0::Matrix{ComplexF64},
    mIdx::Union{Nothing,Vector{Int}};
    warm_start::Bool = true,
    warm_on::Tuple{Vararg{Symbol}} = (:negative_curvature, :boundary, :maxiter),
    warm_test::Symbol = :angle,
    kw...,
)
    return qst_qmt_tr_sphere(p, u0, mIdx; warm_start, warm_on, warm_test, kw...)
end
