function qst_qmt_rlbfgs(
    p::QMTData,
    u0::Matrix{ComplexF64};
    koff::Int = 0,
    kmax::Int = 10_000,
    mmax::Int = 10,
    g_tol::Float64 = 1e-9,
    f_reltol::Float64 = 1e-14,
    f_abstol::Float64 = 1e-14,
    f_abs::Float64 = 0.0,
    visible::Bool=false,
    trace::Union{Nothing,IterationTrace} = nothing,
    spec::QMTPOVM = BinaryPauliPOVM(),
    linesearch = LineSearches.MoreThuente(),
    alphaguess = LineSearches.InitialStatic(),
    scaleinvH0::Bool = true,
    options_kw = (;),
    callback = nothing,
    t0::Float64 = time(),
)
    d = size(u0, 1)
    r = size(u0, 2)

    cb = _lbfgs_callback(d, r, trace, f_abs, t0; on_iter = callback, koff = koff)
    opt, options = _riemann_lbfgs_opt(kmax, mmax, g_tol, f_reltol, f_abstol, visible, cb;
        linesearch, alphaguess, scaleinvH0, options_kw)

    try
        σ, iters = _qst_qmt_rlbfgs(p, u0, opt, options, spec)
        return σ, iters
    finally
        trace !== nothing && trace_result(trace)
    end
end

function _qst_qmt_rlbfgs(
    p::QMTData,
    u0::Matrix{ComplexF64},
    opt::Optim.LBFGS,
    options::Optim.Options,
    spec::QMTPOVM = BinaryPauliPOVM(),
)
    d = size(u0)[1]
    r = size(u0)[2]

    σ = zeros(ComplexF64, d, d)
    _, nq = PauliQMT._check_square_power2(σ)
    work = _qmt_workspace(spec, ComplexF64, nq, p)

    function fg!(F, G, x)
        u = reshape(x, d, r)
        mul!(σ, u, adjoint(u))
        σ ./= tr(σ)

        if !isnothing(G)
            _qmt_egrad_c!(spec, reshape(G, size(u)), σ, p, u; work=work)
        end

        if !isnothing(F)
            F = _qmt_kl(spec, σ, p; work = work) + (sum(abs2, u) - 1)
            return F
        end
    end

    res = optimize(NLSolversBase.only_fg!(fg!), vec(u0), opt, options)

    u = reshape(Optim.minimizer(res), d, r)

    mul!(σ, u, adjoint(u))
    σ ./= tr(σ)

    return σ, res.iterations
end
