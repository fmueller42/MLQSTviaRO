function _lbfgs_callback(d::Int, r::Int, trace::Union{Nothing,IterationTrace}, f_abs::Float64, t0::Float64;
    on_iter = nothing, koff::Int = 0)
    iter = Ref(0)

    return function callback(state)
        if trace !== nothing
            u = reshape(state.x, d, r)
            record!(trace, iter[] + koff, time() - t0, state.f_x, u)
        end
        stop_user = on_iter === nothing ? false : on_iter(iter[] + koff, time() - t0, state) === true
        iter[] += 1

        return stop_user || state.f_x <= f_abs
    end
end

function _riemann_lbfgs_opt(
    kmax::Int,
    mmax::Int,
    g_tol::Float64,
    f_reltol::Float64,
    f_abstol::Float64,
    visible::Bool,
    callback;
    linesearch = LineSearches.MoreThuente(),
    alphaguess = LineSearches.InitialStatic(),
    scaleinvH0::Bool = true,
    options_kw = (;),
)
    opt = Optim.LBFGS(
        m = mmax,
        alphaguess = alphaguess,
        linesearch = linesearch,
        manifold = Optim.Sphere(),
        scaleinvH0 = scaleinvH0,
    )

    options = Optim.Options(;
        show_trace = visible,
        iterations = kmax,
        g_tol = g_tol,
        f_reltol = f_reltol,
        f_abstol = f_abstol,
        callback = callback,
        options_kw...,
    )

    return opt, options
end

function _lagrange_lbfgs_opt(
    kmax::Int,
    mmax::Int,
    g_tol::Float64,
    f_reltol::Float64,
    f_abstol::Float64,
    visible::Bool,
    callback;
    linesearch = LineSearches.MoreThuente(),
    alphaguess = LineSearches.InitialStatic(),
    scaleinvH0::Bool = true,
    options_kw = (;),
)
    opt = Optim.LBFGS(
        m = mmax,
        alphaguess = alphaguess,
        linesearch = linesearch,
        scaleinvH0 = scaleinvH0,
    )

    options = Optim.Options(;
        show_trace = visible,
        iterations = kmax,
        g_tol = g_tol,
        f_reltol = f_reltol,
        f_abstol = f_abstol,
        callback = callback,
        options_kw...,
    )

    return opt, options
end
