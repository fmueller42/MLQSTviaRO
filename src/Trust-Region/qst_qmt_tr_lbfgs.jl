function qst_qmt_tr_lbfgs(
    p::QMTData,
    u0::Matrix{ComplexF64};
    koff::Int = 0,
    kmax::Int = 5000,
    Δmax::Float64 = 1.5,
    Δ0::Float64 = 0.5,
    g_tol::Float64 = 1e-9,
    f_reltol::Float64 = 1e-15,
    f_abstol::Float64 = 1e-15,
    f_abs::Float64 = 0.0,
    mmax::Int = 15,
    max_rej_accept::Int = max(3, fld(mmax, 2)),
    grad_norm = Inf,
    grad_accept::Bool = true,
    scale::Bool = true,
    visible=false,
    spec::QMTPOVM = BinaryPauliPOVM(),
    trace::Union{Nothing,IterationTrace} = nothing,
    t0::Float64 = time(),
)
    d = size(u0)[1]

    u = copy(u0)
    un = similar(u)
    η = similar(u)

    rgrad = similar(u)
    y = similar(u)
    rhess = similar(u)

    σ = zeros(ComplexF64, d, d)
    σn = similar(σ)

    mul!(σ, u, adjoint(u))

    _, nq = PauliQMT._check_square_power2(σ)
    work = _qmt_workspace(spec, ComplexF64, nq, p)

    @inline ll(s) = _qmt_kl(spec, s, p; work=work)
    @inline rgrad!(rg, u, s) = _qmt_rgrad_c!(spec, rg, s, p, u; work=work)

    rgrad!(rgrad, u, σ)

    if scale
        ng0 = rnorm(rgrad)
        iγ0 = ng0 > 0 ? clamp(Δ0 / ng0, 1e-8, 1e8) : 1.0
    else
        iγ0 = 1
    end

    memLBFGS = MemorySLBFGS(length(σ), mmax)
    update_lbfgs!(memLBFGS, 1 / iγ0)

    Δ = Δ0

    k = 1
    rej_count = 0
    llold = ll(σ)
    llnew = llold
    absf_step = Inf
    relf_step = Inf

    if trace !== nothing && koff == 0
        record!(trace, 0, time() - t0, llold, u)
    end

    try
    while k <= kmax

        if norm(rgrad, grad_norm) < g_tol || Δ < 5e-10 || absf_step < f_abstol || relf_step < f_reltol || llnew < f_abs
            break
        end

        solve_tr_subproblem_safe!(vec(η), memLBFGS, vec(rgrad), Δ)

        nη = norm(η)

        r = nη / Δ

        exp_map_approx!(un, u, η)

        mul!(σn, un, adjoint(un))
        σn ./= tr(σn)

        llnew = ll(σn)
        ΔL = llold - llnew

        absf_step = abs(llold - llnew)
        relf_step = absf_step / max(1, abs(llold))

        apply_B!(vec(rhess), memLBFGS, vec(η))
        pred = -(rdot(rgrad, η) + rdot(η, rhess)/2)

        if !isfinite(pred) || pred <= 0.0
            ρ = -Inf
        else
            ρ = ΔL / pred
        end

        Δold = Δ

        if ρ < .25
            Δ = min(Δ / 4, 0.8 * nη)
        elseif ρ > .75 && nη > .9 * Δ
            Δ = min(2 * Δ, Δmax)
        end

        η_accept = 0.1
        if ρ > η_accept
            if ρ > .1
                rgrad!(y, un, σn)

                @inbounds @simd for i in eachindex(rgrad, y)
                    rgrad[i] = y[i] - rgrad[i]
                end

                rgrad, y = y, rgrad

                add_step!(memLBFGS, vec(η), vec(y))
            else
                rgrad!(rgrad, un, σn)
            end

            u, un = un, u
            σ, σn = σn, σ

            llold = llnew
        else
            absf_step = Inf
            relf_step = Inf
        end

        if ρ < 0
            rej_count += 1
        elseif ρ < 1e-4 && nη < 0.9 * Δ
            rej_count += 1
        else
            rej_count = max(0, rej_count - 1)
        end

        if rej_count > max_rej_accept
            rej_count = 0

            ng = rnorm(rgrad)
            iγ0 = ng > 0 ? clamp(Δ / ng, 1e-8, 1e8) : 1.0
            reset!(memLBFGS, 1 / iγ0)
        end

        if trace !== nothing
            record!(trace, k + koff, time() - t0, llold, u)
        end

        if visible
            println("iter $(k + koff): f(x) = $(llold), ||∇L|| = $(norm(rgrad)), Δ = $Δold, r = $r, ρ = $ρ")
        end

        k += 1
    end
    finally
        trace !== nothing && trace_result(trace)
    end

    return σ, k - 1
end

function qst_qmt_tr_lbfgs(
    p::QMTData,
    u0::Matrix{ComplexF64},
    mIdx::Vector{Int};
    koff::Int = 0,
    kmax::Int = 5000,
    Δmax::Float64 = 1.5,
    Δ0::Float64 = 0.5,
    g_tol::Float64 = 1e-9,
    f_reltol::Float64 = 1e-15,
    f_abstol::Float64 = 1e-15,
    f_abs::Float64 = 0.0,
    mmax::Int = 15,
    max_rej_accept::Int = max(3, fld(mmax, 2)),
    grad_norm = Inf,
    scale::Bool = true,
    visible=false,
    spec::QMTPOVM = BinaryPauliPOVM(),
    trace::Union{Nothing,IterationTrace} = nothing,
    t0::Float64 = time(),
)
    d = size(u0)[1]

    u = copy(u0)
    un = similar(u)
    η = similar(u)

    rgrad = similar(u)
    y = similar(u)
    rhess = similar(u)

    σ = zeros(ComplexF64, d, d)
    σn = similar(σ)

    mul!(σ, u, adjoint(u))

    _, nq = PauliQMT._check_square_power2(σ)
    work = _qmt_workspace(spec, ComplexF64, nq, p)

    @inline ll(s) = _qmt_kl(spec, s, p, mIdx; work=work)
    @inline rgrad!(rg, u, s) = _qmt_rgrad_c!(spec, rg, s, p, u, mIdx; work=work)

    rgrad!(rgrad, u, σ)

    if scale
        ng0 = rnorm(rgrad)
        iγ0 = ng0 > 0 ? clamp(Δ0 / ng0, 1e-8, 1e8) : 1.0
    else
        iγ0 = 1
    end

    memLBFGS = MemorySLBFGS(length(σ), mmax)
    update_lbfgs!(memLBFGS, 1 / iγ0)

    Δ = Δ0

    k = 1
    rej_count = 0
    llold = ll(σ)
    llnew = llold
    absf_step = Inf
    relf_step = Inf

    if trace !== nothing && koff == 0
        record!(trace, 0, time() - t0, llold, u)
    end

    try
    while k <= kmax

        if norm(rgrad, grad_norm) < g_tol || Δ < 5e-10 || absf_step < f_abstol || relf_step < f_reltol || llnew < f_abs
            break
        end

        solve_tr_subproblem_safe!(vec(η), memLBFGS, vec(rgrad), Δ)

        nη = norm(η)

        r = nη / Δ

        exp_map_approx!(un, u, η)

        mul!(σn, un, adjoint(un))
        σn ./= tr(σn)

        llnew = ll(σn)
        ΔL = llold - llnew

        absf_step = abs(llold - llnew)
        relf_step = absf_step / max(1, abs(llold))

        apply_B!(vec(rhess), memLBFGS, vec(η))
        pred = -(rdot(rgrad, η) + rdot(η, rhess)/2)

        if !isfinite(pred) || pred <= 0.0
            ρ = -Inf
        else
            ρ = ΔL / pred
        end

        Δold = Δ

        if ρ < .25
            Δ = min(Δ / 4, 0.8 * nη)
        elseif ρ > .75 && nη > .9 * Δ
            Δ = min(2 * Δ, Δmax)
        end

        η_accept = 0.1
        if ρ > η_accept
            if ρ > .1
                rgrad!(y, un, σn)

                @inbounds @simd for i in eachindex(rgrad, y)
                    rgrad[i] = y[i] - rgrad[i]
                end

                rgrad, y = y, rgrad

                add_step!(memLBFGS, vec(η), vec(y))
            else
                rgrad!(rgrad, un, σn)
            end

            u, un = un, u
            σ, σn = σn, σ

            llold = llnew
        else
            absf_step = Inf
            relf_step = Inf
        end

        if ρ < 0
            rej_count += 1
        elseif ρ < 1e-4 && nη < 0.9 * Δ
            rej_count += 1
        else
            rej_count = max(0, rej_count - 1)
        end

        if rej_count > max_rej_accept
            rej_count = 0

            ng = rnorm(rgrad)
            iγ0 = ng > 0 ? clamp(Δ / ng, 1e-8, 1e8) : 1.0
            reset!(memLBFGS, 1 / iγ0)
        end

        if trace !== nothing
            record!(trace, k + koff, time() - t0, llold, u)
        end

        if visible
            println("iter $(k + koff): f(x) = $(llold), ||∇L|| = $(norm(rgrad)), Δ = $Δold, r = $r, ρ = $ρ")
        end

        k += 1
    end
    finally
        trace !== nothing && trace_result(trace)
    end

    return σ, k - 1
end
