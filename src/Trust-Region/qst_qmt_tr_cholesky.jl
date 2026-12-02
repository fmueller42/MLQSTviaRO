"""
    _qmt_cholesky_default_cg_maxiter(spec) -> Int

`cg_maxiter` for this solver: 15 on the binary path, 200 on the product
families. Kept as a separate function from `qst_qmt_tr_sphere`'s so the two
can diverge on evidence rather than by accident -- and because two attempts
to diverge them have now been made, one rejected and one accepted, which is
worth recording.
"""
_qmt_cholesky_default_cg_maxiter(spec) = spec isa BinaryPauliPOVM ? 15 : 200

"""
    _qmt_cholesky_default_θ(spec) -> Float64

`θ` for this solver, which sets the truncated-CG stopping tolerance
`tol = min(κ, ‖g‖^θ)‖g‖`: 0.5 on every measurement family, down from the 1.0
that `qst_qmt_tr_sphere` uses.
"""
_qmt_cholesky_default_θ(spec) = 0.5

_qmt_cholesky_default_Δ0(spec) = spec isa BinaryPauliPOVM ? 0.1 : 0.025

"""
    qst_qmt_tr_cholesky(p, u0; kwargs...) -> (σ, niter)

Trust-region MLE over a Cholesky factor `U` (σ = U U') for QMT frequency
data `p`, solving each subproblem over `δ` in the tangent space at `U` with
the σ-space quadratic model of `qst_qmt_tr_flat` composed with the exact
exponential map `σ(δ) = Exp(U,δ)Exp(U,δ)'` -- see the file header.
"""
function qst_qmt_tr_cholesky(
    p::QMTData,
    u0::Matrix{ComplexF64};
    koff::Int = 0,
    kmax::Int = 2000,
    Δmax::Float64 = 0.5,
    Δ0::Union{Nothing,Float64} = nothing,
    g_tol::Float64 = 1e-9,
    f_reltol::Float64 = 1e-15,
    f_abstol::Float64 = 1e-15,
    f_abs::Float64 = 0.0,
    grad_norm = Inf,
    cg_maxiter::Union{Nothing,Int} = nothing,
    κ::Float64 = 0.1,
    θ::Union{Nothing,Float64} = nothing,
    cg::Symbol = :nonlinear,
    fd_eps::Float64 = 1e-6,
    max_reject::Int = 5,
    grad_accept::Bool = true,
    visible::Bool = false,
    spec::QMTPOVM = BinaryPauliPOVM(),
    warm_start::Bool = false,
    warm_ζ::Float64 = 0.9,
    warm_cos_min::Float64 = 0.1,
    warm_on::Tuple{Vararg{Symbol}} = (:negative_curvature, :boundary),
    warm_test::Symbol = :cauchy,
    trace::Union{Nothing,IterationTrace} = nothing,
    t0::Float64 = time(),
)
    cg === :classical || cg === :nonlinear ||
        throw(ArgumentError("cg must be :classical or :nonlinear, got $(repr(cg))"))
    tcg! = cg === :nonlinear ? truncated_ncg! : truncated_cg!
    tcg_warm! = cg === :nonlinear ? truncated_ncg_warm! : truncated_cg_warm!
    cg_maxiter = something(cg_maxiter, _qmt_cholesky_default_cg_maxiter(spec))
    θ = something(θ, _qmt_cholesky_default_θ(spec))
    Δ0 = something(Δ0, _qmt_cholesky_default_Δ0(spec))

    d, kU = size(u0)

    u = copy(u0)
    rmul!(u, inv(norm(u)))
    un = similar(u)
    grad = similar(u)
    η = similar(u)
    r = similar(u)
    δ = similar(u)
    Hδ = similar(u)
    V = similar(u)
    ξs = similar(u)

    σ = Matrix{ComplexF64}(undef, d, d)
    Δσ = Matrix{ComplexF64}(undef, d, d)
    egrad_σ = Matrix{ComplexF64}(undef, d, d)
    hess_σ = Matrix{ComplexF64}(undef, d, d)
    GplusH = Matrix{ComplexF64}(undef, d, d)

    _gram!(σ, u)

    _, n = PauliQMT._check_square_power2(σ)
    work = _qmt_workspaceH(spec, ComplexF64, n, p; aliased = true)

    xσ = _qmt_ehess_x_buffer(spec, ComplexF64, n, p)
    trvσ = _qmt_ehess_x!(spec, xσ, σ, n, p; work = work)

    xn = _qmt_ehess_x_buffer(spec, ComplexF64, n, p)
    trvn = trvσ

    need_value = !(spec isa BinaryPauliPOVM) || f_abs > 0 || f_abstol > 0 || f_reltol > 0 ||
                 trace !== nothing

    @inline ll(s) = _qmt_kl(spec, s, p; work = work)

    @inline gram_into_Δσ!(W) = _gram!(Δσ, W)

    @inline function model_terms!()
        axpy!(-1, σ, Δσ)
        _qmt_ehess_cached!(spec, hess_σ, xσ, trvσ, σ, Δσ, p, n; work = work)
        return nothing
    end

    @inline model_value() = rdot(egrad_σ, Δσ) + rdot(Δσ, hess_σ) / 2

    @inline function model_grad!(out, W)
        @. GplusH = egrad_σ + hess_σ
        mul!(out, GplusH, W, 2, false)
        project_tangent!(out, u)
        return out
    end

    _qmt_egrad!(spec, egrad_σ, σ, p; work = work)

    Δ = Δ0
    k = 1
    llold = ll(σ)
    absf_step = Inf
    relf_step = Inf
    n_reject = 0
    have_prev = false

    fill!(hess_σ, 0)
    model_grad!(grad, u)

    if trace !== nothing && koff == 0
        record!(trace, 0, time() - t0, llold, u)
    end

    hess!(out, ξ) = begin
        nξ = norm(ξ)
        if nξ == 0
            fill!(out, 0)
            return out
        end

        s = fd_eps / nξ
        @. ξs = s * ξ
        exp_map!(V, u, ξs)

        gram_into_Δσ!(V)
        model_terms!()
        model_grad!(out, V)

        axpy!(-1, grad, out)
        rmul!(out, inv(s))
        return out
    end

    try
    while k <= kmax
        gnorm = norm(grad, grad_norm)
        if gnorm < g_tol || Δ < 5e-10 || absf_step < f_abstol ||
           relf_step < f_reltol || llold < f_abs || n_reject >= max_reject
            break
        end

        _, stop_reason, tcgiters, warm = have_prev ?
            tcg_warm!(η, r, δ, Hδ, grad, hess!, Δ; ζ = warm_ζ, cos_min = warm_cos_min,
                test = warm_test, reuse_Hg = false, maxiter = cg_maxiter, κ = κ, θ = θ) :
            (tcg!(η, r, δ, Hδ, grad, hess!, Δ; maxiter = cg_maxiter, κ = κ, θ = θ)..., :none)

        exp_map!(un, u, η)

        gram_into_Δσ!(un)

        trvn = _qmt_ehess_x!(spec, xn, Δσ, n, p; work = work)
        llnew = need_value ? ll(Δσ) : llold
        ΔL = _qmt_kl_diff_from_x(spec, xσ, trvσ, xn, trvn, p, n, llold, llnew)
        need_value || (llnew = llold - ΔL)

        model_terms!()
        pred = -model_value()

        absf_step = abs(ΔL)
        relf_step = absf_step / max(1, abs(llold))

        Δold = Δ
        nη = norm(η)

        predtol = 1e-12 * gnorm * nη
        ρ = (!isfinite(pred) || pred <= predtol) ? -Inf : ΔL / pred

        accepted = ρ > 0.1

        if ρ <= 0 && grad_accept
            axpy!(1, σ, Δσ)
            _qmt_egrad!(spec, GplusH, Δσ, p; work = work)
            axpy!(-1, σ, Δσ)

            mul!(V, GplusH, un, 2, false)
            project_tangent!(V, un)

            accepted = norm(V, grad_norm) < gnorm
        end

        if ρ < 0.25
            Δ = stop_reason in (:negative_curvature, :boundary) ? min(Δ / 4, 0.8 * nη) : Δ / 4
        elseif ρ > 0.75 && stop_reason in (:negative_curvature, :boundary)
            Δ = min(2 * Δ, Δmax)
        end

        if accepted
            u, un = un, u
            _gram!(σ, u)
            xσ, xn = xn, xσ
            trvσ = trvn
            _qmt_egrad!(spec, egrad_σ, σ, p; work = work)
            fill!(hess_σ, 0)
            model_grad!(grad, u)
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
                    "r = $(nη / Δold), ρ = $ρ, $cg tCG: ($stop_reason, $tcgiters" *
                    (warm === :used ? " + warm)" : warm === :none ? ")" : ", warm refused: $warm)") *
                    (warm === :used ? "[hvp+$(warm_test === :cauchy ? 2 : 1)]" :
                     warm === :decrease ? "[hvp+2]" : "") *
                    (accepted && ρ <= 0.1 ? " [grad-accept]" : ""))
        end

        have_prev = warm_start && stop_reason in warm_on
        k += 1
    end
    finally
        trace !== nothing && trace_result(trace)
    end

    return σ, k - 1
end

function qst_qmt_tr_cholesky_opt(
    p::QMTData,
    u0::Matrix{ComplexF64};
    warm_start::Bool = true,
    warm_on::Tuple{Vararg{Symbol}} = (:negative_curvature, :boundary, :maxiter),
    warm_test::Symbol = :angle,
    kw...,
)
    return qst_qmt_tr_cholesky(p, u0; warm_start, warm_on, warm_test, kw...)
end
