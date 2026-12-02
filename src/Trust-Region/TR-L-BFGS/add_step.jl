function add_step!(
    mem::MemorySLBFGS,
    s::Vector{ComplexF64},
    y::Vector{ComplexF64};
    curvature_tol::Float64 = 1e-10,
)
    return _add_step_identity!(mem, s, y, curvature_tol)
end

function add_step!(
    mem::MemorySLBFGS,
    s::Vector{ComplexF64},
    y::Vector{ComplexF64},
    ::Nothing;
    curvature_tol::Float64 = 1e-10,
)
    return _add_step_identity!(mem, s, y, curvature_tol)
end

function add_step!(
    mem::MemorySLBFGS,
    s::Vector{ComplexF64},
    y::Vector{ComplexF64},
    transport!::F;
    curvature_tol::Float64 = 1e-10,
) where {F}
    return _add_step_transport!(mem, s, y, transport!, curvature_tol)
end

function _add_step_identity!(
    mem::MemorySLBFGS,
    s::Vector{ComplexF64},
    y::Vector{ComplexF64},
    curvature_tol::Float64,
)
    ok, invscale = _curvature_data(s, y, curvature_tol)

    if !ok
        return mem
    end

    n = length(s)

    S = mem.S
    Y = mem.Y

    mold = mem.m
    mmax = mem.mmax

    mem.mc = mem.mc % mmax + 1
    mc = mem.mc

    if mold < mmax
        m = mold + 1
        mem.m = m
    end

    @inbounds @simd for i in 1:n
        S[i, mc] = s[i] * invscale
        Y[i, mc] = y[i] * invscale
    end

    _update_SS!(mem)
    _update_SY!(mem)
    _update_YY!(mem)

    update_lbfgs!(mem)

    return mem
end

function _add_step_transport!(
    mem::MemorySLBFGS,
    s::Vector{ComplexF64},
    y::Vector{ComplexF64},
    transport!::F,
    curvature_tol::Float64,
) where {F}

    ok, invscale = _curvature_data(s, y, curvature_tol)

    if !ok
        return mem
    end

    n = length(s)

    S = mem.S
    Y = mem.Y

    mold = mem.m
    mmax = mem.mmax

    mem.mc = mem.mc % mmax + 1
    mc = mem.mc

    if mold < mmax
        m = mold + 1
        mem.m = m
    end

    @inbounds for j in 1:mold
        Sj = @view S[:, j]
        Yj = @view Y[:, j]

        transport!(Sj, Sj)
        transport!(Yj, Yj)
    end

    @inbounds @simd for i in 1:n
        S[i, mc] = s[i] * invscale
        Y[i, mc] = y[i] * invscale
    end

    _update_SS!(mem)
    _update_SY!(mem)
    _update_YY!(mem)

    update_lbfgs!(mem)

    return mem
end

@inline function _curvature_data(
    s::Vector{ComplexF64},
    y::Vector{ComplexF64},
    curvature_tol::Float64,
)
    n = length(s)

    sy  = 0.0
    ns2 = 0.0
    ny2 = 0.0

    @inbounds @simd for i in 1:n
        si = s[i]
        yi = y[i]

        sr = real(si)
        si_im = imag(si)

        yr = real(yi)
        yi_im = imag(yi)

        sy  += sr * yr + si_im * yi_im
        ns2 += sr * sr + si_im * si_im
        ny2 += yr * yr + yi_im * yi_im
    end

    if !isfinite(sy) || !isfinite(ns2) || !isfinite(ny2)
        return false, 0.0
    end

    nsny2 = ns2 * ny2

    if nsny2 <= 0.0
        return false, 0.0
    end

    cos_sy = sy / sqrt(nsny2)

    if cos_sy <= curvature_tol
        return false, 0.0
    end

    ns = sqrt(ns2)
    ny = sqrt(ny2)

    scale = max(ns, ny, eps(Float64))
    invscale = 1.0 / scale

    return true, invscale
end

function _update_SS!(mem::MemorySLBFGS)
    m = mem.m
    mc = mem.mc
    SS = @view mem.SS[1:m, 1:m]
    Sm = @view mem.S[:, mc]

    @inbounds for (j, Sj) in enumerate(eachcol(mem.S))
        j > m && break
        tmp = real(dot(Sm, Sj))
        SS[mc, j] = tmp
        SS[j, mc] = tmp
    end
end

function _update_SY!(mem::MemorySLBFGS)
    m  = mem.m
    mc = mem.mc
    S  = mem.S
    Y  = mem.Y
    SY = mem.SY

    Sm = @view S[:, mc]
    Ym = @view Y[:, mc]

    @inbounds for j in 1:m
        if j == mc
            continue
        end

        SY[mc, j] = real(dot(Sm, @view Y[:, j]))
        SY[j, mc] = real(dot(Ym, @view S[:, j]))
    end

    SY[mc, mc] = real(dot(Sm, Ym))

    return nothing
end

function _update_YY!(mem::MemorySLBFGS)
    m = mem.m
    mc = mem.mc
    YY = @view mem.YY[1:m, 1:m]
    Ym = @view mem.Y[:, mc]

    @inbounds for (j, Yj) in enumerate(eachcol(mem.Y))
        j > m && break
        tmp = real(dot(Ym, Yj))
        YY[mc, j] = tmp
        YY[j, mc] = tmp
    end
end
