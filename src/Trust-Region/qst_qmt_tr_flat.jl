function qst_qmt_tr_flat(
    p::QMTData,
    σ::Matrix{ComplexF64};
    kmax::Int = 2000,
    Δmax::Float64 = sqrt(length(σ)),
    Δ0::Float64 = Δmax / 4,
    g_tol::Float64 = 1e-9,
    f_reltol::Float64 = 1e-15,
    f_abstol::Float64 = 1e-15,
    f_abs::Float64 = 0.0,
    κ::Float64 = 0.1,
    θ::Float64 = 1.0,
    λmin::Float64 = 0.0,
    cg_maxiter::Union{Nothing,Int} = nothing,
    ρ_accept::Float64 = 0.1,
    ρ_shrink::Float64 = 0.25,
    ρ_grow::Float64 = 0.75,
    shrink::Float64 = 4.0,
    grow::Float64 = 2.0,
    Δmin::Float64 = 5e-10,
    boundary_clamp_only::Bool = false,
    max_reject::Int = typemax(Int),
    stop_on_boundary::Bool = false,
    status::Union{Nothing,Base.RefValue{Symbol}} = nothing,
    grad_norm = Inf,
    visible=false,
    spec::QMTPOVM = BinaryPauliPOVM(),
    trace::Union{Nothing,IterationTrace} = nothing,
    t0::Float64 = time(),
)
    _, nq = PauliQMT._check_square_power2(σ)
    work = _qmt_workspaceH(spec, ComplexF64, nq, p; aliased = true, distinct_v2 = true)

    @inline ll(s) = _qmt_kl(spec, s, p; work=work)
    @inline egrad!(rg, s) = _qmt_egrad!(spec, rg, s, p; work=work)
    @inline ehess!(h, ξ, s) = _qmt_ehess!(spec, h, s, ξ, p; work=work)

    grad = similar(σ)
    hess = similar(σ)
    σn = similar(σ)
    η = similar(σ)

    Ffac = similar(σ)
    Fcand = similar(σ)
    sfac = Vector{Float64}(undef, size(σ, 1))

    Δ = Δ0

    k = 1
    llold = ll(σ)
    llnew = llold
    n_reject = 0
    exit = :kmax
    absf_step = Inf
    relf_step = Inf
    egrad!(grad, σ)

    if trace !== nothing
        λi, ui = eigen(Hermitian(σ))
        clamp!(λi, 0, 1)
        sfac .= sqrt.(λi ./ sum(λi))
        mul!(Ffac, ui, Diagonal(sfac))
        record!(trace, 0, time() - t0, llold, Ffac)
    end

    while k <= kmax
        H(ξ) = ehess!(hess, ξ, σ)

        if norm(grad, grad_norm) < g_tol || Δ < Δmin || absf_step < f_abstol || relf_step < f_reltol || llnew < f_abs
            exit = norm(grad, grad_norm) < g_tol ? :g_tol : Δ < Δmin ? :Δmin : :f_tol
            break
        end
        if n_reject >= max_reject
            exit = :max_reject
            break
        end

        _, stop_reason, tcgiters = cg_maxiter === nothing ?
            truncated_cg!(η, grad, H, Δ, κ = κ, θ = θ) :
            truncated_cg!(η, grad, H, Δ, κ = κ, θ = θ, maxiter = cg_maxiter)

        @. σn = σ + η

        λ, u = eigen!(Hermitian(σn))
        clamp!(λ, λmin, 1)

        if trace !== nothing
            sfac .= sqrt.(λ ./ sum(λ))
            mul!(Fcand, u, Diagonal(sfac))
        end

        σn .= u * Diagonal(λ) * u'

        σn ./= sum(λ)
        @. η = σn - σ

        llnew = ll(σn)
        ΔL = llold - llnew

        absf_step = abs(llold - llnew)
        relf_step = absf_step / max(1, abs(llold))

        H(η)
        pred = -(rdot(grad, η) + rdot(η, hess)/2)

        if !isfinite(pred) || pred <= 0.0
            ρ = -Inf
            if stop_on_boundary
                exit = :boundary
                trace !== nothing && record!(trace, k, time() - t0, llold, Ffac)
                k += 1
                break
            end
        else
            ρ = ΔL / pred
        end

        Δold = Δ

        if ρ < ρ_shrink
            Δ = (!boundary_clamp_only || stop_reason in (:negative_curvature, :boundary)) ?
                min(Δ / shrink, 0.8 * norm(η)) : Δ / shrink
        elseif ρ > ρ_grow && stop_reason in (:negative_curvature, :boundary)
            Δ = min(grow * Δ, Δmax)
        end

        if ρ > ρ_accept
            σ, σn = σn, σ
            egrad!(grad, σ)
            llold = llnew
            trace !== nothing && copyto!(Ffac, Fcand)
            n_reject = 0
        else
            absf_step = Inf
            relf_step = Inf
            n_reject += 1
        end

        if trace !== nothing
            record!(trace, k, time() - t0, llold, Ffac)
        end

        if visible
            println("iter $k: f(x) = $(llold), ||∇L|| = $(norm(grad, grad_norm)), Δ = $Δold, r = $(norm(η) / Δold), ρ = $ρ, tCG: ($stop_reason, $tcgiters)")
        end

        k += 1
    end

    status !== nothing && (status[] = exit)
    return σ, k - 1
end
