function qst_qmt_tr_hybrid(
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
            σ, iters_trlbfgs = qst_qmt_tr_lbfgs(p, _hybrid_sphere_handoff(σ, handoff_eigtol, handoff_mix); grad_norm=grad_norm, Δ0 = sphere_Δ0, koff = iters, kmax = kmax - iters, visible = visible, g_tol = g_tol, f_abstol = f_abstol, f_reltol = f_reltol, f_abs = f_abs, spec = spec, trace = trace, t0 = t0)

            iters += iters_trlbfgs
        end

        return σ, iters
    finally
        trace !== nothing && trace_result(trace)
    end
end
