function pauli_from_index(idx::Int, n::Int)
    n >= 1 || throw(ArgumentError("n must be at least 1."))
    idx >= 0 || throw(ArgumentError("idx must be nonnegative."))

    ops = Vector{Matrix{ComplexF64}}(undef, n)
    x = idx

    @inbounds for q in n:-1:1
        digit = x % 4
        x ÷= 4
        ops[q] = PAULI_SINGLE[digit + 1]
    end

    return kron_all(ops)
end

"""
    binary_pauli_povms(n; normalize=false)

Return flattened binary POVMs for all non-identity n-qubit Pauli matrices.
"""
function binary_pauli_povms(n::Int; normalize::Bool = false)
    n >= 1 || throw(ArgumentError("n must be at least 1."))

    d = 2^n
    I_d = Id(d)

    num_paulis = 4^n - 1
    effects = Vector{Matrix{ComplexF64}}(undef, 2 * num_paulis)

    @inbounds for idx in 1:num_paulis
        W = pauli_from_index(idx, n)
        effects[2 * idx - 1] = (I_d + W) / 2
        effects[2 * idx]     = (I_d - W) / 2
    end

    maybe_normalize!(effects, num_paulis, normalize)

    return FlatPOVM(effects, 2, num_paulis, normalize, "binary pauli")
end
