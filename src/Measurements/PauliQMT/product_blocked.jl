const _PROD_BLOCK_ELEMS = 1 << 16
const _PROD_GROUP = 3

function _prod_low_depth(K::Int, n::Int)
    r = max(K, 4)
    b = 0
    while b < n && r^(b + 1) <= _PROD_BLOCK_ELEMS
        b += 1
    end
    return max(b, 1)
end

const _PROD_SCRATCH_POOL = Vector{Vector{Float64}}()
const _PROD_SCRATCH_LOCK = ReentrantLock()

function _scratch_take!()
    lock(_PROD_SCRATCH_LOCK) do
        isempty(_PROD_SCRATCH_POOL) ? Vector{Float64}(undef, _PROD_BLOCK_ELEMS) : pop!(_PROD_SCRATCH_POOL)
    end
end

function _scratch_give!(bufs::Vector{Float64}...)
    lock(_PROD_SCRATCH_LOCK) do
        for v in bufs
            push!(_PROD_SCRATCH_POOL, v)
        end
    end
    return nothing
end

function _foreach_chunk(f::F, ntask::Int, threaded::Bool) where {F}
    if threaded && ntask > 1
        nt = min(Base.Threads.nthreads(), ntask)
        Base.Threads.@threads for c in 0:(nt - 1)
            f((c * ntask ÷ nt):(((c + 1) * ntask ÷ nt) - 1))
        end
    else
        f(0:(ntask - 1))
    end
    return nothing
end

@inline function _stage_exec!(out, obase::Int, ostr_h::Int, orow::Int,
                              inp, ibase::Int, istr_h::Int, irow::Int,
                              terms, coefs, nrow::Int, hi::Int, len::Int, ld::L) where {L}
    lr = 1:len
    @inbounds for h in 0:(hi - 1), j in 1:nrow
        _stage_rows!(out, obase + ostr_h * h + orow * (j - 1), inp, ibase + istr_h * h,
                     terms[j], coefs[j], irow, lr, ld, false)
    end
    return nothing
end

_analysis_terms(A, irow::Int, K::Int) = [_stage_terms(view(A, j, :), irow) for j in 1:K]
_synthesis_terms(A, irow::Int) = [_stage_terms(view(A, :, mu), irow) for mu in 1:4]
_analysis_coefs(A, K::Int) = [view(A, j, :) for j in 1:K]
_synthesis_coefs(A) = [view(A, :, mu) for mu in 1:4]

function _prod_run(K::Int, g::Int, lo_in::Int)
    r = max(K, 4)^g
    R = 1
    while R * K <= lo_in && R * K * r <= _PROD_BLOCK_ELEMS
        R *= K
    end
    return R
end

function _analysis_low_pass!(dst, x, A, K::Int, b::Int, nblocks::Int, threaded::Bool)
    coefs = _analysis_coefs(A, K)
    lterms = [_analysis_terms(A, K^(ax - 1), K) for ax in 1:b]
    _foreach_chunk(nblocks, threaded) do hr
        s1, s2 = _scratch_take!(), _scratch_take!()
        for h in hr
            _analysis_low_block!(dst, x, s1, s2, h, lterms, coefs, K, b)
        end
        _scratch_give!(s1, s2)
    end
    return dst
end

function _analysis_low_block!(dst, x, s1, s2, h::Int, lterms, coefs, K::Int, b::Int)
    _stage_exec!(b == 1 ? dst : s1, b == 1 ? h * K : 0, K, 1, x, h * 4^b, 4, 1, lterms[1], coefs, K, 4^(b - 1), 1, real)
    for ax in 2:b
        lo = K^(ax - 1)
        inb = isodd(ax) ? s2 : s1
        if ax == b
            _stage_exec!(dst, h * K^b, lo * K, lo, inb, 0, lo * 4, lo, lterms[ax], coefs, K, 4^(b - ax), lo, real)
        else
            _stage_exec!(isodd(ax) ? s1 : s2, 0, lo * K, lo, inb, 0, lo * 4, lo, lterms[ax], coefs, K, 4^(b - ax), lo, real)
        end
    end
    return nothing
end

function _analysis_high_pass!(out, src, A, K::Int, a::Int, g::Int, nouter::Int, threaded::Bool)
    coefs = _analysis_coefs(A, K)
    lo_in = K^(a - 1)
    R = _prod_run(K, g, lo_in)
    nruns = lo_in ÷ R
    tterms = [k == 1 ? _analysis_terms(A, lo_in, K) : _analysis_terms(A, R * K^(k - 1), K) for k in 1:g]
    _foreach_chunk(nouter * nruns, threaded) do tr
        s1, s2 = _scratch_take!(), _scratch_take!()
        for t in tr
            oi, ri = divrem(t, nruns)
            _analysis_high_tile!(out, src, s1, s2, oi, ri, tterms, coefs, K, g, lo_in, R)
        end
        _scratch_give!(s1, s2)
    end
    return out
end

function _analysis_high_tile!(out, src, s1, s2, oi::Int, ri::Int, tterms, coefs, K::Int, g::Int, lo_in::Int, R::Int)
    _stage_exec!(s1, 0, R * K, R, src, oi * lo_in * 4^g + ri * R, lo_in * 4, lo_in, tterms[1], coefs, K, 4^(g - 1), R, real)
    for k in 2:g
        lo = R * K^(k - 1)
        _stage_exec!(iseven(k) ? s2 : s1, 0, lo * K, lo, iseven(k) ? s1 : s2, 0, lo * 4, lo, tterms[k], coefs, K, 4^(g - k), lo, real)
    end
    res = isodd(g) ? s1 : s2
    obase = oi * lo_in * K^g + ri * R
    @inbounds for dig in 0:(K^g - 1)
        ob = obase + dig * lo_in
        tb = dig * R
        @simd for l in 1:R
            out[ob + l] = res[tb + l]
        end
    end
    return nothing
end

"""
    _product_analysis_blocked!(q, x, spec, n, scratch; config)

`q = A^{otimes n} x` (real parts of `x`) with the blocked schedule; same contract
as `_product_analysis!`.
"""
function _product_analysis_blocked!(q::AbstractVector, x::AbstractVector, spec::ProductPOVM, n::Integer,
                                    scratch::AbstractVector; config::QMTConfig=DEFAULT_QMT_CONFIG)
    K = local_dim(spec)
    return _blocked_analysis!(q, x, spec.A, K, Int(n), 1, scratch, _use_threads(config, K^n))
end

"""
    _blocked_analysis!(q, x, A, K, nst, outer, scratch, threaded)

Analysis stages 1..nst of an array laid out as (nst radix-4 digits) x `outer`
(further digits the stages leave alone: in the weighted engine, the fused
radix-4 digits and the prefix outcomes). Result in `q`; `scratch` is the
ping-pong partner; `x` is read only.
"""
function _blocked_analysis!(q, x, A, K::Int, nst::Int, outer::Int, scratch, threaded::Bool)
    b = min(_prod_low_depth(K, nst), nst)
    ngroups = cld(nst - b, _PROD_GROUP)
    bufs = (q, scratch)
    cur = iseven(ngroups) ? 1 : 2
    _analysis_low_pass!(bufs[cur], x, A, K, b, 4^(nst - b) * outer, threaded)
    a = b + 1
    while a <= nst
        g = min(_PROD_GROUP, nst - a + 1)
        _analysis_high_pass!(bufs[3 - cur], bufs[cur], A, K, a, g, 4^(nst - a - g + 1) * outer, threaded)
        cur = 3 - cur
        a += g
    end
    return q
end

function _synthesis_high_pass!(out, src, A, K::Int, a::Int, g::Int, nouter::Int, threaded::Bool)
    coefs = _synthesis_coefs(A)
    lo_in = K^(a - 1)
    R = _prod_run(K, g, lo_in)
    nruns = lo_in ÷ R
    tterms = [_synthesis_terms(A, R * K^(g - k)) for k in 1:g]
    _foreach_chunk(nouter * nruns, threaded) do tr
        s0, s1, s2 = _scratch_take!(), _scratch_take!(), _scratch_take!()
        for t in tr
            oi, ri = divrem(t, nruns)
            _synthesis_high_tile!(out, src, s0, s1, s2, oi, ri, tterms, coefs, K, g, lo_in, R)
        end
        _scratch_give!(s0, s1, s2)
    end
    return out
end

function _synthesis_high_tile!(out, src, s0, s1, s2, oi::Int, ri::Int, tterms, coefs, K::Int, g::Int, lo_in::Int, R::Int)
    ibase = oi * lo_in * K^g + ri * R
    @inbounds for dig in 0:(K^g - 1)
        ib = ibase + dig * lo_in
        tb = dig * R
        @simd for l in 1:R
            s0[tb + l] = src[ib + l]
        end
    end
    for k in 1:(g - 1)
        lo = R * K^(g - k)
        inb = k == 1 ? s0 : (iseven(k) ? s1 : s2)
        _stage_exec!(isodd(k) ? s1 : s2, 0, lo * 4, lo, inb, 0, lo * K, lo, tterms[k], coefs, 4, 4^(k - 1), lo, identity)
    end
    inb = g == 1 ? s0 : (isodd(g - 1) ? s1 : s2)
    _stage_exec!(out, oi * lo_in * 4^g + ri * R, lo_in * 4, lo_in, inb, 0, R * K, R, tterms[g], coefs, 4, 4^(g - 1), R, identity)
    return nothing
end

function _synthesis_low_pass!(c, src, A, K::Int, b::Int, nblocks::Int, threaded::Bool)
    coefs = _synthesis_coefs(A)
    lterms = [_synthesis_terms(A, K^(ax - 1)) for ax in 1:b]
    _foreach_chunk(nblocks, threaded) do hr
        s1, s2 = _scratch_take!(), _scratch_take!()
        for h in hr
            _synthesis_low_block!(c, src, s1, s2, h, lterms, coefs, K, b)
        end
        _scratch_give!(s1, s2)
    end
    return c
end

function _synthesis_low_block!(c, src, s1, s2, h::Int, lterms, coefs, K::Int, b::Int)
    for (step, ax) in enumerate(b:-1:1)
        lo = K^(ax - 1)
        inb, ib = step == 1 ? (src, h * K^b) : (iseven(step) ? s1 : s2, 0)
        if ax == 1
            _stage_exec!(c, h * 4^b, lo * 4, lo, inb, ib, lo * K, lo, lterms[ax], coefs, 4, 4^(b - ax), lo, identity)
        else
            _stage_exec!(isodd(step) ? s1 : s2, 0, lo * 4, lo, inb, ib, lo * K, lo, lterms[ax], coefs, 4, 4^(b - ax), lo, identity)
        end
    end
    return nothing
end

"""
    _product_synthesis_blocked!(c, w, spec, n, scratch; config)

`c = (A^T)^{otimes n} w` with the blocked schedule; same contract as
`_product_synthesis_coeffs!` (`w` is consumed as scratch).
"""
function _product_synthesis_blocked!(c::AbstractVector, w::AbstractVector, spec::ProductPOVM, n::Integer,
                                     scratch::AbstractVector; config::QMTConfig=DEFAULT_QMT_CONFIG)
    K = local_dim(spec)
    return _blocked_synthesis!(c, w, spec.A, K, Int(n), 1, scratch, _use_threads(config, K^n))
end

"""
    _blocked_synthesis!(c, w, A, K, nst, outer, scratch, threaded)

Synthesis stages nst..1 (radix K -> 4) of an array laid out as (nst radix-K
digits) x `outer`; result in `c`. `w` (the input) and `scratch` are the
ping-pong buffers of the high passes; with nst <= the low depth there are none
and `scratch` is untouched.
"""
function _blocked_synthesis!(c, w, A, K::Int, nst::Int, outer::Int, scratch, threaded::Bool)
    b = min(_prod_low_depth(K, nst), nst)
    bufs = (w, scratch)
    cur = 1
    top = nst
    while top > b
        g = min(_PROD_GROUP, top - b)
        _synthesis_high_pass!(bufs[3 - cur], bufs[cur], A, K, top - g + 1, g, 4^(nst - top) * outer, threaded)
        cur = 3 - cur
        top -= g
    end
    _synthesis_low_pass!(c, bufs[cur], A, K, b, 4^(nst - b) * outer, threaded)
    return c
end
