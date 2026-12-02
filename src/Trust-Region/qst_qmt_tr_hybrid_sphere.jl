function qst_qmt_tr_hybrid_sphere_opt(
    p::QMTData,
    σ::Matrix{ComplexF64};
    kinimax::Int = 100,
    kmax::Int = 2000,
    Δmax::Float64 = sqrt(length(σ)),
    Δ0::Float64 = Δmax / 4,
    g_tol::Float64 = 1e-9,
    f_reltol::Float64 = 1e-15,
    f_abstol::Float64 = 1e-15,
    f_abs::Float64 = 0.0,
    grad_norm = Inf,
    visible=false,
    spec::QMTPOVM = BinaryPauliPOVM(),
    trace::Union{Nothing,IterationTrace} = nothing,
    sphere_Δ0::Float64 = 0.05,
    switch::Symbol = :boundary,
    flat_max_reject::Int = 3,
    switch_gtol::Float64 = 1e-8,
    handoff_eigtol::Float64 = 0.0,
    handoff_mix::Float64 = 1e-6,
    flat_kw::NamedTuple = (;),
    sphere_kw::NamedTuple = (;),
    warm_start::Bool = true,
    warm_on::Tuple{Vararg{Symbol}} = (:negative_curvature, :boundary, :maxiter),
    warm_test::Symbol = :angle,
)
    switch in (:kinimax, :unless_converged, :boundary) ||
        throw(ArgumentError("switch must be :kinimax, :unless_converged or :boundary, got $(repr(switch))"))
    status = Ref(:none)
    adaptive = switch === :boundary ?
        (; stop_on_boundary = true, max_reject = flat_max_reject, status = status) : (;)
    t0 = time()

    try
        σ, iters = qst_qmt_tr_flat(p, σ; kmax = kinimax, Δmax = Δmax, Δ0 = Δ0, grad_norm=grad_norm, visible = visible, g_tol = g_tol, f_abstol = f_abstol, f_reltol = f_reltol, f_abs = f_abs, spec = spec, trace = trace, t0 = t0, adaptive..., flat_kw...)

        go = switch === :kinimax ? iters == kinimax :
            switch === :boundary ? (status[] in (:boundary, :kmax) ||
                (status[] !== :g_tol && _qmt_sphere_grad_norm(spec, p, σ, grad_norm) > switch_gtol)) :
            !_qmt_flat_converged(spec, p, σ, g_tol, grad_norm)
        if go
            skw = merge(_hybrid_sphere_default_kw(spec, size(σ, 1)), sphere_kw)
            σ, iters_trlbfgs = qst_qmt_tr_sphere(p, _hybrid_sphere_handoff(σ, handoff_eigtol, handoff_mix); grad_norm=grad_norm, Δ0 = sphere_Δ0, koff = iters, kmax = kmax - iters, visible = visible, g_tol = g_tol, f_abstol = f_abstol, f_reltol = f_reltol, f_abs = f_abs, spec = spec, trace = trace, t0 = t0, warm_start = warm_start, warm_test = warm_test, warm_on = warm_on, skw...)

            iters += iters_trlbfgs
        end

        return σ, iters
    finally
        trace !== nothing && trace_result(trace)
    end
end

"""
    _hybrid_sphere_default_kw(spec, d) -> NamedTuple

Phase-2 settings this hybrid uses unless `sphere_kw` overrides them. They
differ from `qst_qmt_tr_sphere`'s standalone defaults because phase 2 starts
from phase 1's boundary-stalled iterate, not from the maximally mixed state.
"""
_hybrid_sphere_default_kw(::BinaryPauliPOVM, d) = (; cg_maxiter = 25)
_hybrid_sphere_default_kw(::ProductPOVM, d) = (; cg_maxiter = min(200, d^2), θ = 0.25, grad_accept = true)

function _qmt_flat_converged(spec, p, σ, g_tol, grad_norm)
    _, nq = PauliQMT._check_square_power2(σ)
    G = similar(σ)
    _qmt_egrad!(spec, G, σ, p; work = _qmt_workspaceH(spec, ComplexF64, nq, p))
    return norm(G, grad_norm) < g_tol
end

function _qmt_sphere_grad_norm(spec, p, σ, grad_norm)
    _, nq = PauliQMT._check_square_power2(σ)
    G = similar(σ)
    _qmt_egrad!(spec, G, σ, p; work = _qmt_workspaceH(spec, ComplexF64, nq, p))
    λ, V = eigen(Hermitian(σ))
    U = V * Diagonal(sqrt.(max.(λ, 0)))
    rmul!(U, inv(norm(U)))
    R = 2 * G * U
    project_tangent!(R, U)
    return norm(R, grad_norm)
end

function _hybrid_sphere_handoff(σ, eigtol, mix = 0.0)
    if mix > 0
        σ = (1 - mix) * σ
        d = size(σ, 1)
        for i in 1:d
            σ[i, i] += mix / d
        end
    end
    eigtol > 0 || return Matrix{ComplexF64}(sqrt(Hermitian(σ)))
    λ, V = eigen(Hermitian(σ))
    keep = findall(>(eigtol * λ[end]), λ)
    return Matrix{ComplexF64}(V[:, keep] * Diagonal(sqrt.(λ[keep])))
end
