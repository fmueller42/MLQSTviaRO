struct QMTConfig
    threaded::Bool
    thread_threshold::Int
end

const DEFAULT_QMT_CONFIG = QMTConfig(true, 1_000_000)

@inline function _use_threads(config::QMTConfig, len::Integer)
    return config.threaded &&
           Base.Threads.nthreads() > 1 &&
           len >= config.thread_threshold
end

const _REDUCE_CHUNK = 1 << 14

const _REDUCE_COST = 8

@inline _acc_add(a::Number, b::Number) = a + b
@inline _acc_add(a::Tuple, b::Tuple) = map(+, a, b)

@inline function _serial_mapreduce(f::F, lo::Int, hi::Int, init) where {F}
    acc = init
    @inbounds for i in lo:hi
        acc = _acc_add(acc, f(i))
    end
    return acc
end

"""
    _chunked_mapreduce(f, r, init; config) -> sum of f(i) over i in r

`init` must be the additive identity (a zero, or a tuple of zeros for loops
that accumulate several sums). `f` may also write per-index outputs (each
index is visited exactly once).
"""
function _chunked_mapreduce(
    f::F,
    r::AbstractUnitRange{<:Integer},
    init::S;
    config::QMTConfig=DEFAULT_QMT_CONFIG,
) where {F,S}
    len = length(r)
    r0, r1 = Int(first(r)), Int(last(r))
    len <= _REDUCE_CHUNK && return _serial_mapreduce(f, r0, r1, init)

    nch = cld(len, _REDUCE_CHUNK)
    parts = Vector{S}(undef, nch)

    if _use_threads(config, _REDUCE_COST * len)
        Base.Threads.@threads for ic in 1:nch
            lo = r0 + (ic - 1) * _REDUCE_CHUNK
            @inbounds parts[ic] = _serial_mapreduce(f, lo, min(lo + _REDUCE_CHUNK - 1, r1), init)
        end
    else
        for ic in 1:nch
            lo = r0 + (ic - 1) * _REDUCE_CHUNK
            @inbounds parts[ic] = _serial_mapreduce(f, lo, min(lo + _REDUCE_CHUNK - 1, r1), init)
        end
    end

    acc = init
    @inbounds for p in parts
        acc = _acc_add(acc, p)
    end
    return acc
end

function _copy_real!(dst::AbstractVector, src::AbstractVector; config::QMTConfig=DEFAULT_QMT_CONFIG)
    len = length(src)
    length(dst) == len || throw(ArgumentError("dst and src must have the same length."))
    if _use_threads(config, len)
        nch = cld(len, _REDUCE_CHUNK)
        Base.Threads.@threads for ic in 1:nch
            lo = (ic - 1) * _REDUCE_CHUNK + 1
            hi = min(ic * _REDUCE_CHUNK, len)
            @inbounds @simd for i in lo:hi
                dst[i] = real(src[i])
            end
        end
    else
        @inbounds @simd for i in 1:len
            dst[i] = real(src[i])
        end
    end
    return dst
end

function _fill_threaded!(A::AbstractArray, x; config::QMTConfig=DEFAULT_QMT_CONFIG)
    len = length(A)
    _use_threads(config, len) || return fill!(A, x)
    nch = cld(len, _REDUCE_CHUNK)
    Base.Threads.@threads for ic in 1:nch
        lo = (ic - 1) * _REDUCE_CHUNK + 1
        hi = min(ic * _REDUCE_CHUNK, len)
        @inbounds @simd for i in lo:hi
            A[i] = x
        end
    end
    return A
end

@inline _realtype(::Type{T}) where {T} = typeof(real(zero(T)))

function _check_square_power2(A::AbstractMatrix; name::AbstractString="matrix")
    d1, d2 = size(A)
    d1 == d2 || throw(ArgumentError("$name must be square."))
    ispow2(d1) || throw(ArgumentError("size($name,1) must be a power of two."))
    return d1, trailing_zeros(d1)
end

@inline function _qmt_output_size(n::Integer)
    n == 0 && return (1, 1)
    return (4^(n - 1), 4)
end

@inline _M_from_n(n::Integer) = 1 << (2 * n)
@inline _d_from_n(n::Integer) = 1 << n

@inline function _check_dense_output!(G, d::Integer)
    size(G) == (d, d) || throw(ArgumentError("G must have size ($d, $d)."))
    return nothing
end

@inline function _check_pauli_action_output!(Y, d::Integer, k::Integer)
    size(Y) == (d, k) || throw(ArgumentError("Y must have size ($d, $k)."))
    return nothing
end

@inline function _clamp_prob_denominator(y, atol::Real)
    yr = real(y)
    yr < atol && return float(atol)
    return yr
end

@inline _clamp_probability(y, atol::Real) = min(_clamp_prob_denominator(y, atol), 1.0)

@inline function _prob_denominators(xl, trv, atol::Real)
    denom_plus = _clamp_prob_denominator((trv + xl) / 2, atol)
    denom_minus = _clamp_prob_denominator((trv - xl) / 2, atol)
    return denom_plus, denom_minus
end

@inline function _realtrace(A::AbstractMatrix)
    d = size(A, 1)
    s = zero(_realtype(eltype(A)))

    @inbounds for i in 1:d
        s += real(A[i, i])
    end

    return s
end

@inline function _trrho_value(rho, trrho)
    trrho === nothing && return _realtrace(rho)
    return trrho
end

@inline function _safe_kl_term(f, p)
    fr = real(f)
    fr <= 0 && return zero(fr)
    return fr * (log(fr) - log(p))
end

function _pauli_expectations!(
    x::AbstractVector,
    rho::AbstractMatrix,
    shuffle::AbstractVector{<:Integer},
    n::Integer;
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    return _pauli_expectations_blocked!(x, rho, shuffle, n; config=config)
end

@inline function _project_tangent!(Y::AbstractMatrix, U::AbstractMatrix)
    α = -real(dot(U, Y))
    axpy!(α, U, Y)
    return Y
end

function _prepare_f(f, M::Integer)
    if f isa AbstractVector
        length(f) == 2 * M || throw(ArgumentError("f must have length 2 * 4^n."))
        return reshape(f, 2, M)
    elseif f isa AbstractMatrix
        size(f) == (2, M) || throw(ArgumentError("f must have size 2 × 4^n."))
        return f
    else
        throw(ArgumentError("f must be a vector or a 2 × 4^n matrix."))
    end
end
