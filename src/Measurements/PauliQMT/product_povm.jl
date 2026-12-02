"""
    ProductPOVM

A POVM family whose effects are tensor products of single-qubit effects, given
by the per-site coefficient matrix `A` (`K x 4`) with
"""
struct ProductPOVM <: QMTPOVM
    name::String
    outcomes_per_site::Int
    settings_per_site::Int
    A::Matrix{Float64}
end

function ProductPOVM(
    name::AbstractString,
    outcomes_per_site::Integer,
    settings_per_site::Integer,
    A::AbstractMatrix{<:Real},
)
    outcomes_per_site >= 1 || throw(ArgumentError("outcomes_per_site must be at least 1."))
    settings_per_site >= 1 || throw(ArgumentError("settings_per_site must be at least 1."))
    size(A, 2) == 4 || throw(ArgumentError("A must have 4 columns (I, X, Y, Z)."))
    size(A, 1) == outcomes_per_site * settings_per_site ||
        throw(ArgumentError("A must have outcomes_per_site * settings_per_site rows."))

    return ProductPOVM(
        String(name), Int(outcomes_per_site), Int(settings_per_site), Matrix{Float64}(A),
    )
end

Base.:(==)(a::ProductPOVM, b::ProductPOVM) =
    a.name == b.name && a.outcomes_per_site == b.outcomes_per_site &&
    a.settings_per_site == b.settings_per_site && a.A == b.A
Base.hash(a::ProductPOVM, h::UInt) = hash((a.name, a.outcomes_per_site, a.settings_per_site, a.A), h)

@inline local_dim(spec::ProductPOVM) = size(spec.A, 1)
@inline num_outcomes(spec::ProductPOVM, n::Integer) = local_dim(spec)^n
@inline num_settings(spec::ProductPOVM, n::Integer) = spec.settings_per_site^n
@inline outcomes_per_setting(spec::ProductPOVM, n::Integer) = spec.outcomes_per_site^n

qmt_settings(spec::ProductPOVM, n::Integer) = 1:num_settings(spec, n)

function qmt_setting_effects(spec::ProductPOVM, n::Integer, s::Integer)
    sd = setting_index_digits(spec, n, s)
    o = spec.outcomes_per_site
    effects = Vector{Matrix{ComplexF64}}(undef, o^n)

    @inbounds for b in 0:(o^n - 1)
        rows = [sd[q] * o + ((b ÷ o^(n - q)) % o) + 1 for q in 1:n]
        effects[b + 1] = _kron_local_operators([spec.A[j, :] for j in rows])
    end

    return effects
end

"""
    tetrahedral_qmt_povm()

The single-qubit tetrahedral (SIC) POVM as a `ProductPOVM`:
`A_k = (I + e_k . sigma / sqrt(3)) / 4` for the four tetrahedron vertices
`e_k`. One setting with four outcomes per site, so the `n`-qubit family is a
single POVM with `4^n` outcomes.
"""
function tetrahedral_qmt_povm()
    e = (
        ( 1,  1,  1),
        (-1, -1,  1),
        (-1,  1, -1),
        ( 1, -1, -1),
    )

    s = inv(4 * sqrt(3.0))
    A = Matrix{Float64}(undef, 4, 4)

    @inbounds for k in 1:4
        A[k, 1] = 0.25
        A[k, 2] = s * e[k][1]
        A[k, 3] = s * e[k][2]
        A[k, 4] = s * e[k][3]
    end

    return ProductPOVM("tetrahedral", 4, 1, A)
end

"""
    local_pauli_qmt_povm()

The local X/Y/Z projective measurements as a `ProductPOVM`: three settings of
two outcomes each per site, `P_pm^S = (I pm S) / 2`. Local index `j` runs
`(X+, X-, Y+, Y-, Z+, Z-)`, so the `n`-qubit family has `3^n` settings of `2^n`
outcomes, laid out per-site rather than setting-major (see
`flat_outcome_permutation`).
"""
function local_pauli_qmt_povm()
    A = zeros(Float64, 6, 4)

    @inbounds for basis in 1:3
        for (b, sign) in enumerate((1.0, -1.0))
            j = 2 * (basis - 1) + b
            A[j, 1] = 0.5
            A[j, basis + 1] = 0.5 * sign
        end
    end

    return ProductPOVM("local pauli", 2, 3, A)
end

"""
    flat_outcome_permutation(spec, n)

Permutation `perm` translating the setting-major `FlatPOVM` outcome order into
this module's per-site product order:
"""
function flat_outcome_permutation(spec::ProductPOVM, n::Integer)
    n >= 1 || throw(ArgumentError("n must be at least 1."))

    K = local_dim(spec)
    o = spec.outcomes_per_site
    s = spec.settings_per_site

    total = K^n
    perm = Vector{Int}(undef, total)

    onp = o^n

    @inbounds for setting in 0:(s^n - 1)
        for outcome in 0:(onp - 1)
            product_idx = 0
            place = 1
            st = setting
            oc = outcome

            for _ in 1:n
                sd = st % s
                od = oc % o
                st ÷= s
                oc ÷= o

                product_idx += (sd * o + od) * place
                place *= K
            end

            perm[setting * onp + outcome + 1] = product_idx + 1
        end
    end

    return perm
end

"""
    setting_index_digits(spec, n, si)

Base-`settings_per_site` digits of the 1-based setting index `si`, most
significant (qubit 1) first.
"""
function setting_index_digits(spec::ProductPOVM, n::Integer, si::Integer)
    sp = spec.settings_per_site
    1 <= si <= sp^n || throw(ArgumentError("setting index $si out of range 1:$(sp^n)."))

    digits = Vector{Int}(undef, n)
    x = si - 1

    @inbounds for q in n:-1:1
        digits[q] = x % sp
        x ÷= sp
    end

    return digits
end

@inline function _setting_base(spec::ProductPOVM, n::Integer, si::Integer)
    K = local_dim(spec)
    o = spec.outcomes_per_site
    sp = spec.settings_per_site

    base = 0
    place = 1
    x = si - 1

    @inbounds for _ in 1:n
        base += (x % sp) * o * place
        x ÷= sp
        place *= K
    end

    return base
end

function _setting_outcome_offsets!(offsets::Vector{Int}, spec::ProductPOVM, n::Integer)
    K = local_dim(spec)
    o = spec.outcomes_per_site

    total = o^n

    @inbounds for t in 0:(total - 1)
        v = 0
        place = 1
        x = t

        for _ in 1:n
            v += (x % o) * place
            x ÷= o
            place *= K
        end

        offsets[t + 1] = v
    end

    return offsets
end

_setting_outcome_offsets(spec::ProductPOVM, n::Integer) =
    _setting_outcome_offsets!(Vector{Int}(undef, spec.outcomes_per_site^n), spec, n)

function _check_mIdx(spec::ProductPOVM, n::Integer, mIdx)
    isempty(mIdx) && throw(ArgumentError("mIdx must not be empty."))

    total = num_settings(spec, n)
    for si in mIdx
        1 <= si <= total ||
            throw(ArgumentError("mIdx entry $si out of range 1:$total."))
    end

    return mIdx
end

"""
    local_pauli_setting_index(setting)

Setting index (1-based) of a local-Pauli basis string such as `"XYZ"`: qubit 1
is the most significant base-3 digit, so `n = 2` runs `XX, XY, XZ, YX, ...`.
"""
function local_pauli_setting_index(setting::AbstractString)
    n = length(setting)
    n >= 1 || throw(ArgumentError("setting must not be empty."))

    si = 0
    @inbounds for c in setting
        digit = pauli_digit_xyz(c)
        si = si * 3 + digit
    end

    return si + 1
end

@inline function pauli_digit_xyz(c::Char)
    u = uppercase(c)
    u == 'X' && return 0
    u == 'Y' && return 1
    u == 'Z' && return 2
    throw(ArgumentError("Basis settings may only contain X, Y, or Z; got '$c'."))
end

"""
    product_effects(spec, n)

Materialize all `local_dim(spec)^n` effects as dense `2^n x 2^n` matrices, in
the product outcome order. Exponentially expensive by construction -- this
exists to check the transform-based path against an explicit POVM in tests,
not for use in a solve.
"""
function product_effects(spec::ProductPOVM, n::Integer)
    n >= 1 || throw(ArgumentError("n must be at least 1."))

    K = local_dim(spec)
    sigma = pauli_P(ComplexF64)

    local_effects = [reshape(sigma * ComplexF64.(spec.A[j, :]), 2, 2) for j in 1:K]

    d = _d_from_n(n)
    effects = Vector{Matrix{ComplexF64}}(undef, K^n)

    @inbounds for k in 0:(K^n - 1)
        E = Matrix{ComplexF64}(undef, 1, 1)
        E[1, 1] = 1

        for q in 1:n
            digit = (k ÷ K^(n - q)) % K
            E = kron(E, local_effects[digit + 1])
        end

        effects[k + 1] = reshape(E, d, d)
    end

    return effects
end
