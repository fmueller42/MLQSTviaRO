const _BLOCK_AXES = 7
const _GROUP_AXES = 3
const _GROUP_RUN = 128

@inline function _block_axes!(bf!::F, v::AbstractVector, o::Int, b::Int) where {F}
    len = 1 << (2 * b)
    @inbounds for ax in 1:b
        s = 1 << (2 * (ax - 1))
        for base in o:(4 * s):(o + len - 1)
            @simd for off in 0:(s - 1)
                bf!(v, base + off + 1, s)
            end
        end
    end
    return nothing
end

@inline function _group_task!(bf!::F, v::AbstractVector, base::Int, s::Int, g::Int, l0::Int, run::Int) where {F}
    @inbounds for k in 0:(g - 1)
        sk = s << (2 * k)
        for blk in 0:((1 << (2 * (g - k - 1))) - 1), low in 0:((1 << (2 * k)) - 1)
            start = base + blk * 4 * sk + low * s + l0
            @simd for l in 0:(run - 1)
                bf!(v, start + l + 1, sk)
            end
        end
    end
    return nothing
end

function _high_axes!(bf!::F, v::AbstractVector, n::Int, b::Int, config::QMTConfig) where {F}
    M = 1 << (2 * n)
    threaded = _use_threads(config, M)
    a = b + 1
    while a <= n
        g = min(_GROUP_AXES, n - a + 1)
        s = 1 << (2 * (a - 1))
        span = s << (2 * g)
        run = min(_GROUP_RUN, s)
        nruns = s ÷ run
        ntask = (M ÷ span) * nruns
        if threaded
            Base.Threads.@threads for t in 0:(ntask - 1)
                hi, ri = divrem(t, nruns)
                _group_task!(bf!, v, hi * span, s, g, ri * run, run)
            end
        else
            for t in 0:(ntask - 1)
                hi, ri = divrem(t, nruns)
                _group_task!(bf!, v, hi * span, s, g, ri * run, run)
            end
        end
        a += g
    end
    return v
end

@inline function _tile_block_start(spread::AbstractVector{<:Integer}, R::Int, C::Int, tb::Int)
    @inbounds return Int(spread[R * tb + 1]) + (Int(spread[C * tb + 1]) << 1)
end

@inline function _gather_tile_low!(v, rv, spread, R::Int, C::Int, tb::Int, d::Int, b::Int)
    o = _tile_block_start(spread, R, C, tb)
    @inbounds for c in 0:(tb - 1)
        colbase = (C * tb + c) * d + R * tb
        sc = (Int(spread[c + 1]) << 1) + o + 1
        @simd for r in 0:(tb - 1)
            v[Int(spread[r + 1]) + sc] = rv[colbase + r + 1]
        end
    end
    _block_axes!(_pdag_butterfly!, v, o, b)
    return nothing
end

@inline function _scatter_tile_low!(gv, v, spread, R::Int, C::Int, tb::Int, d::Int, b::Int)
    o = _tile_block_start(spread, R, C, tb)
    _block_axes!(_p_butterfly!, v, o, b)
    @inbounds for c in 0:(tb - 1)
        colbase = (C * tb + c) * d + R * tb
        sc = (Int(spread[c + 1]) << 1) + o + 1
        @simd for r in 0:(tb - 1)
            gv[colbase + r + 1] = v[Int(spread[r + 1]) + sc]
        end
    end
    return nothing
end

"""
    _pauli_expectations_blocked!(x, rho, spread, n; config)

`x = transform(rho)` (the shuffle followed by the `P'` butterfly on every
axis) in 1 + ceil((n - b)/3) passes; every element sees axes 1..n in order.
(The synthesis applies the high axes first so the low ones can fuse with the
scatter.)
"""
function _pauli_expectations_blocked!(
    x::AbstractVector,
    rho::AbstractMatrix,
    spread::AbstractVector{<:Integer},
    n::Integer;
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    n = Int(n)
    d = _check_shuffle_args(length(rho), length(x), spread)
    b = min(n, _BLOCK_AXES)
    tb = 1 << b
    nt = d >> b
    rv = vec(rho)

    if _use_threads(config, length(x)) && nt * nt > 1
        Base.Threads.@threads for t in 0:(nt * nt - 1)
            C, R = divrem(t, nt)
            _gather_tile_low!(x, rv, spread, R, C, tb, d, b)
        end
    else
        for t in 0:(nt * nt - 1)
            C, R = divrem(t, nt)
            _gather_tile_low!(x, rv, spread, R, C, tb, d, b)
        end
    end

    _high_axes!(_pdag_butterfly!, x, n, b, config)
    return x
end

"""
    _pauli_synthesis_blocked!(G, v, spread, n; config)

`G = synthesis(v)`: the `P` butterfly on every axis, then the inverse shuffle,
in the blocked schedule. `v` holds the coefficients on entry and is used as
scratch.
"""
function _pauli_synthesis_blocked!(
    G::AbstractMatrix,
    v::AbstractVector,
    spread::AbstractVector{<:Integer},
    n::Integer;
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    n = Int(n)
    d = _check_shuffle_args(length(v), length(G), spread)
    b = min(n, _BLOCK_AXES)
    tb = 1 << b
    nt = d >> b
    gv = vec(G)

    _high_axes!(_p_butterfly!, v, n, b, config)

    if _use_threads(config, length(v)) && nt * nt > 1
        Base.Threads.@threads for t in 0:(nt * nt - 1)
            C, R = divrem(t, nt)
            _scatter_tile_low!(gv, v, spread, R, C, tb, d, b)
        end
    else
        for t in 0:(nt * nt - 1)
            C, R = divrem(t, nt)
            _scatter_tile_low!(gv, v, spread, R, C, tb, d, b)
        end
    end
    return G
end
