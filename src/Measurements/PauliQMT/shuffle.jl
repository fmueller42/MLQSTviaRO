"""
    _make_shuffle_indices(n) -> Vector{Int}

Factored form of the permutation between the column-major `d x d` layout and
the qubit-interleaved `4^n` layout the Pauli butterflies run on. Entry
`(row, col)` (1-based) maps to
"""
function _make_shuffle_indices(n::Integer)
    n >= 0 || throw(ArgumentError("n must be nonnegative."))

    d = _d_from_n(n)
    spread = Vector{Int}(undef, d)

    @inbounds for r in 0:(d - 1)
        code = 0

        for q in 0:(n - 1)
            code |= ((r >> q) & 1) << (2 * q)
        end

        spread[r + 1] = code
    end

    return spread
end

@inline function _check_shuffle_args(n_elems::Integer, other::Integer, spread::AbstractVector{<:Integer})
    n_elems == other || throw(ArgumentError("workspace has wrong length."))
    length(spread)^2 == n_elems || throw(ArgumentError("shuffle has wrong length."))
    return length(spread)
end
