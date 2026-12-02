function _scaled_copy!(v::AbstractVector, c::AbstractArray, scale::Number; config::QMTConfig=DEFAULT_QMT_CONFIG)
    len = length(c)
    if _use_threads(config, len)
        nch = cld(len, _REDUCE_CHUNK)
        Base.Threads.@threads for ic in 1:nch
            lo = (ic - 1) * _REDUCE_CHUNK + 1
            hi = min(ic * _REDUCE_CHUNK, len)
            @inbounds @simd for i in lo:hi
                v[i] = scale * c[i]
            end
        end
    else
        @inbounds @simd for i in 1:len
            v[i] = scale * c[i]
        end
    end
    return v
end

function _pauli_synthesis_with_buffer!(
    G::AbstractMatrix,
    c::AbstractMatrix,
    n::Integer,
    v::AbstractVector,
    shuffle::AbstractVector{<:Integer};
    scale::Number=true,
    shift::Number=false,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    n >= 0 || throw(ArgumentError("n must be nonnegative."))
    length(c) == _M_from_n(n) || throw(ArgumentError("Expected exactly 4^n coefficients."))

    d = _d_from_n(n)
    _check_dense_output!(G, d)
    length(v) == _M_from_n(n) || throw(ArgumentError("buffer has wrong length."))

    _scaled_copy!(v, c, scale; config=config)
    iszero(shift) || (@inbounds v[1] += shift)

    return _pauli_synthesis_blocked!(G, v, shuffle, n; config=config)
end

function pauli_synthesis!(
    G::AbstractMatrix,
    c::AbstractMatrix,
    n::Integer;
    work::Union{Nothing,AbstractPauliQMTWorkspace}=nothing,
    scale::Number=true,
    shift::Number=false,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    n >= 0 || throw(ArgumentError("n must be nonnegative."))

    d = _d_from_n(n)
    _check_dense_output!(G, d)

    Tout = promote_type(ComplexF64, eltype(G), eltype(c))
    localwork = _get_workspace(work, Tout, n)

    return _pauli_synthesis_with_buffer!(
        G,
        c,
        n,
        localwork.v,
        localwork.shuffle;
        scale=scale,
        shift=shift,
        config=config,
    )
end
