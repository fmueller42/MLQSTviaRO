"""
    QMTPOVM

Abstract supertype of the measurement families the PauliQMT fast paths
evaluate: `BinaryPauliPOVM` and `ProductPOVM`. Every `qst_qmt_*` solver takes
a `spec::QMTPOVM`.
"""
abstract type QMTPOVM end

"""
    BinaryPauliPOVM()

The binary-Pauli family: for every non-identity Pauli string `P_l`
(`l = 2:4^n`) a two-outcome projective measurement `{(I + P_l)/2, (I - P_l)/2}`.
Dense frequencies are a `2 x 4^n` matrix (row 1 = eigenvalue +1, row 2 = -1,
column `l` = setting `l`, column 1 unused).
"""
struct BinaryPauliPOVM <: QMTPOVM end

Base.show(io::IO, ::BinaryPauliPOVM) = print(io, "BinaryPauliPOVM()")

@inline num_settings(::BinaryPauliPOVM, n::Integer) = _M_from_n(n) - 1
@inline outcomes_per_setting(::BinaryPauliPOVM, n::Integer) = 2
@inline num_outcomes(::BinaryPauliPOVM, n::Integer) = 2 * _M_from_n(n)

"""
    qmt_settings(spec, n)

Range of valid setting indices of `spec` on `n` qubits, in the family's
`mIdx` convention: `2:4^n` for `BinaryPauliPOVM`, `1:settings_per_site^n`
for a `ProductPOVM`.
"""
qmt_settings(::BinaryPauliPOVM, n::Integer) = 2:_M_from_n(n)

function _pauli_index_digits(n::Integer, l::Integer)
    1 <= l <= _M_from_n(n) || throw(ArgumentError("Pauli index $l out of range 1:$(_M_from_n(n))."))

    digits = Vector{Int}(undef, n)
    x = l - 1

    @inbounds for q in n:-1:1
        digits[q] = x & 3
        x >>= 2
    end

    return digits
end

"""
    pauli_string_index(s)

Pauli index `l` (1-based, the binary-Pauli setting index) of a Pauli string
such as `"XIZ"` (qubit 1 first).
"""
function pauli_string_index(s::AbstractString)
    isempty(s) && throw(ArgumentError("Pauli string must not be empty."))

    l = 0
    for c in s
        u = uppercase(c)
        digit = u == 'I' ? 0 : u == 'X' ? 1 : u == 'Y' ? 2 : u == 'Z' ? 3 :
            throw(ArgumentError("Pauli strings may only contain I, X, Y, Z; got '$c'."))
        l = 4 * l + digit
    end

    return l + 1
end

function _kron_local_operators(local_coeffs)
    sigma = pauli_P(ComplexF64)

    E = ones(ComplexF64, 1, 1)
    for a in local_coeffs
        E = kron(E, reshape(sigma * ComplexF64.(a), 2, 2))
    end

    return E
end

"""
    qmt_setting_effects(spec, n, s)

Dense `2^n x 2^n` effects of setting `s` of `spec` on `n` qubits, ordered by
the 0-based outcome index (`[1]` = outcome 0). Exponentially expensive; meant
for tests and small-n reference computations.
"""
function qmt_setting_effects(::BinaryPauliPOVM, n::Integer, s::Integer)
    s in qmt_settings(BinaryPauliPOVM(), n) ||
        throw(ArgumentError("binary-Pauli setting $s out of range 2:$(_M_from_n(n))."))

    unit = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    P = _kron_local_operators([collect(unit[dg + 1]) for dg in _pauli_index_digits(n, s)])
    Id = Matrix{ComplexF64}(LinearAlgebra.I, size(P)...)

    return [(Id + P) / 2, (Id - P) / 2]
end
