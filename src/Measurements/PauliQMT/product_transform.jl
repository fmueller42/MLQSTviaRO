@inline function _wq_foreach_block(f::F, nb::Int, lo::Int, config::QMTConfig) where {F}
    if _use_threads(config, lo * nb)
        nt = Base.Threads.nthreads()
        if nb >= nt
            Base.Threads.@threads for t in 0:(nb - 1)
                f(t, 1:lo)
            end
        else
            nch = cld(nt, nb)
            csz = cld(lo, nch)
            Base.Threads.@threads for u in 0:(nb * nch - 1)
                t, k = divrem(u, nch)
                lr = (k * csz + 1):min(lo, (k + 1) * csz)
                isempty(lr) || f(t, lr)
            end
        end
    else
        for t in 0:(nb - 1)
            f(t, 1:lo)
        end
    end
    return nothing
end

const _STAGE_CHUNK = 1024

function _stage_terms(coef, istride::Int)
    nz = 0
    as = (0.0, 0.0, 0.0, 0.0)
    rs = (0, 0, 0, 0)
    for t in eachindex(coef)
        a = Float64(coef[t])
        iszero(a) && continue
        nz += 1
        if nz <= 4
            as = Base.setindex(as, a, nz)
            rs = Base.setindex(rs, (t - 1) * istride, nz)
        end
    end
    return (nz, as, rs)
end

"""
    _stage_rows!(out, ob, inp, ib, terms, coef, istride, lr, ld, accumulate)

`out[ob + l] (+)= sum_t coef[t] * ld(inp[ib + (t - 1) * istride + l])` for `l` in
`lr`, over the nonzero coefficients only. With up to four nonzero terms (every
analysis row; every synthesis column except the identity column of local
Pauli) each output is one fused expression, read once and written once. With
more, the terms are accumulated in `_STAGE_CHUNK`-sized chunks so the partial
sums stay in L1. (Sweeping the whole block once per term instead streams the
output through memory up to K + 1 times: the old synthesis kernel did that,
at 90% of its runtime.)
"""
@inline function _stage_rows!(out, ob::Int, inp, ib::Int, terms, coef, istride::Int, lr::UnitRange{Int}, ld::L, accumulate::Bool) where {L}
    nz, (a1, a2, a3, a4), (r1, r2, r3, r4) = terms
    o1, o2, o3, o4 = ib + r1, ib + r2, ib + r3, ib + r4

    T = eltype(out)
    @inbounds if nz == 0
        accumulate || (@simd for l in lr; out[ob + l] = zero(T); end)
    elseif nz == 1
        @simd for l in lr
            out[ob + l] = (accumulate ? out[ob + l] : zero(T)) + a1 * ld(inp[o1 + l])
        end
    elseif nz == 2
        @simd for l in lr
            out[ob + l] = (accumulate ? out[ob + l] : zero(T)) + a1 * ld(inp[o1 + l]) + a2 * ld(inp[o2 + l])
        end
    elseif nz == 3
        @simd for l in lr
            out[ob + l] = (accumulate ? out[ob + l] : zero(T)) + a1 * ld(inp[o1 + l]) + a2 * ld(inp[o2 + l]) +
                          a3 * ld(inp[o3 + l])
        end
    elseif nz == 4
        @simd for l in lr
            out[ob + l] = (accumulate ? out[ob + l] : zero(T)) + a1 * ld(inp[o1 + l]) + a2 * ld(inp[o2 + l]) +
                          a3 * ld(inp[o3 + l]) + a4 * ld(inp[o4 + l])
        end
    else
        for c0 in first(lr):_STAGE_CHUNK:last(lr)
            cr = c0:min(c0 + _STAGE_CHUNK - 1, last(lr))
            assign = !accumulate
            for t in eachindex(coef)
                a = coef[t]
                iszero(a) && continue
                ioff = ib + (t - 1) * istride
                if assign
                    @simd for l in cr
                        out[ob + l] = a * ld(inp[ioff + l])
                    end
                    assign = false
                else
                    @simd for l in cr
                        out[ob + l] += a * ld(inp[ioff + l])
                    end
                end
            end
        end
    end
    return nothing
end

"""
    _product_analysis!(q, x, spec, n, scratch; config)

`q = A^{otimes n} x`: outcome probabilities (unnormalized -- each setting's
outcomes sum to `Tr(rho)`) from the Pauli expectations `x`. `scratch` must be a
`K^n`-length buffer distinct from `q`; `x` is left untouched.
"""
function _product_analysis!(
    q::AbstractVector,
    x::AbstractVector,
    spec::ProductPOVM,
    n::Integer,
    scratch::AbstractVector;
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    n >= 1 || throw(ArgumentError("n must be at least 1."))
    K = local_dim(spec)
    length(x) >= _M_from_n(n) || throw(ArgumentError("x has wrong length."))
    length(q) >= K^n || throw(ArgumentError("q has wrong length."))
    length(scratch) >= K^n || throw(ArgumentError("scratch has wrong length."))

    return _product_analysis_blocked!(q, x, spec, n, scratch; config=config)
end

"""
    _product_synthesis_coeffs!(c, w, spec, n, scratch; config)

`c = (A^T)^{otimes n} w`: the Pauli coefficients of `sum_k w_k E_k`, ready for
`_pauli_synthesis_with_buffer!`. `scratch` must be a `K^n`-length buffer
distinct from `w`; `w` is consumed as scratch after the first stage, so it must
not be needed afterwards.
"""
function _product_synthesis_coeffs!(
    c::AbstractVector,
    w::AbstractVector,
    spec::ProductPOVM,
    n::Integer,
    scratch::AbstractVector;
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    n >= 1 || throw(ArgumentError("n must be at least 1."))
    K = local_dim(spec)
    length(c) >= _M_from_n(n) || throw(ArgumentError("c has wrong length."))
    length(w) >= K^n || throw(ArgumentError("w has wrong length."))
    length(scratch) >= K^n || throw(ArgumentError("scratch has wrong length."))

    return _product_synthesis_blocked!(c, w, spec, n, scratch; config=config)
end

"""
    _product_expectations!(q, spec, rho, work, n; config)

Pauli-transform `rho` into `work.v` and contract it down to outcome
probabilities `q`. Leaves `work.v == x = transform(rho)` intact, which the
gradient/Hessian paths and the sphere cache all read afterwards.
"""
function _product_expectations!(
    q::AbstractVector,
    spec::ProductPOVM,
    rho::AbstractMatrix,
    work::ProductQMTWorkspace,
    n::Integer;
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    _pauli_expectations!(work.v, rho, work.shuffle, n; config=config)
    return _product_analysis!(q, work.v, spec, n, work.qbuf; config=config)
end
