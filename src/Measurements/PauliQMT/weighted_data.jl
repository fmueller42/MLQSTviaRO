"""
    WeightedQMTData{S<:QMTPOVM,O<:Unsigned}

Shot-weighted, sparsely stored measurement data for the family `spec` on `n`
qubits. Built by `qmt_weighted`.
"""
struct WeightedQMTData{S<:QMTPOVM,O<:Unsigned}
    spec::S
    n::Int
    settings::Vector{Int}
    weights::Vector{Float64}
    shots::Vector{Int}
    ptr::Vector{Int}
    outcomes::Vector{O}
    wfreqs::Vector{Float64}
end

"""
    qmt_num_entries(data)

Number of stored (setting, outcome) entries, i.e. observed outcomes.
"""
qmt_num_entries(data::WeightedQMTData) = length(data.wfreqs)

num_settings(data::WeightedQMTData) = length(data.settings)

function Base.show(io::IO, data::WeightedQMTData)
    print(io, "WeightedQMTData(", data.spec, ", n = ", data.n, ", ",
        length(data.settings), " settings, ", qmt_num_entries(data), " entries)")
end

function _outcome_type(spec::QMTPOVM, n::Integer)
    m = outcomes_per_setting(spec, n) - 1
    m <= typemax(UInt8) && return UInt8
    m <= typemax(UInt16) && return UInt16
    m <= typemax(UInt32) && return UInt32
    return UInt64
end

function _check_settings_range(spec::QMTPOVM, n::Integer, settings)
    r = qmt_settings(spec, n)
    for s in settings
        s in r || throw(ArgumentError("setting index $s out of range $(first(r)):$(last(r))."))
    end
    return settings
end

function _build_weighted(
    spec::QMTPOVM,
    n::Integer,
    settings::AbstractVector{<:Integer},
    outcomes::AbstractVector{<:Integer},
    vals::AbstractVector{<:Real},
    setting_weight,
    shots_of,
)
    length(settings) == length(outcomes) == length(vals) ||
        throw(ArgumentError("settings, outcomes and values must have equal length."))
    n >= 1 || throw(ArgumentError("n must be at least 1."))

    _check_settings_range(spec, n, settings)
    nout = outcomes_per_setting(spec, n)

    for (b, v) in zip(outcomes, vals)
        0 <= b < nout || throw(ArgumentError("outcome index $b out of range 0:$(nout - 1)."))
        (isfinite(v) && v >= 0) || throw(ArgumentError("values must be finite and nonnegative; got $v."))
    end

    key = Vector{Int64}(undef, length(vals))
    @inbounds for i in eachindex(key)
        key[i] = Int64(settings[i]) * nout + outcomes[i]
    end
    perm = issorted(key) ? eachindex(key) : sortperm(key)

    O = _outcome_type(spec, n)
    us = Int[]; ptr = Int[]; outs = O[]; v = Float64[]
    sizehint!(outs, length(vals)); sizehint!(v, length(vals))

    i = 1
    @inbounds while i <= length(perm)
        s = Int(settings[perm[i]])
        start = length(v) + 1
        while i <= length(perm) && settings[perm[i]] == s
            k = key[perm[i]]
            acc = 0.0
            while i <= length(perm) && key[perm[i]] == k
                acc += vals[perm[i]]
                i += 1
            end
            acc > 0 && (push!(outs, O(k - Int64(s) * nout)); push!(v, acc))
        end
        if length(v) >= start
            push!(us, s); push!(ptr, start)
        end
    end
    push!(ptr, length(v) + 1)

    isempty(us) && throw(ArgumentError("data contains no positive entries."))

    totals = [sum(@view v[ptr[i]:(ptr[i + 1] - 1)]) for i in eachindex(us)]
    raw = [Float64(setting_weight(us[i], totals[i])) for i in eachindex(us)]
    W = sum(raw)
    weights = raw ./ W
    shots = [Int(shots_of(us[i], totals[i])) for i in eachindex(us)]

    @inbounds for i in eachindex(us), e in ptr[i]:(ptr[i + 1] - 1)
        v[e] = weights[i] * v[e] / totals[i]
    end

    return WeightedQMTData{typeof(spec),O}(spec, Int(n), us, weights, shots, ptr, outs, v)
end

"""
    qmt_weighted(spec, n, settings, outcomes, counts)

Shot-weighted data from raw counts: entry `i` says that outcome `outcomes[i]`
(0-based, see `WeightedQMTData`) of setting `settings[i]` was observed
`counts[i]` times. Duplicated pairs are merged and zero counts dropped. Each
setting's weight is its share of the total count, `w_s = N_s / N`.
"""
function qmt_weighted(
    spec::QMTPOVM,
    n::Integer,
    settings::AbstractVector{<:Integer},
    outcomes::AbstractVector{<:Integer},
    counts::AbstractVector{<:Real},
)
    return _build_weighted(spec, n, settings, outcomes, counts, (s, tot) -> tot, (s, tot) -> round(Int, tot))
end

_setting_from_label(::BinaryPauliPOVM, n::Integer, label::AbstractString) =
    (length(label) == n || throw(ArgumentError("Pauli label \"$label\" must have $n characters.")); pauli_string_index(label))
_setting_from_label(spec::QMTPOVM, n::Integer, s::Integer) = Int(s)

function _setting_from_label(spec::ProductPOVM, n::Integer, label::AbstractString)
    spec.settings_per_site == 3 ||
        throw(ArgumentError("string setting labels are only defined for local Pauli; pass integer setting indices."))
    length(label) == n || throw(ArgumentError("setting label \"$label\" must have $n characters."))
    return local_pauli_setting_index(label)
end

function _outcome_from_key(::BinaryPauliPOVM, n::Integer, key; little_endian::Bool=false)
    key isa Integer && (key in (0, 1) || throw(ArgumentError("binary outcome must be 0 or 1; got $key.")); return Int(key))
    k = strip(string(key))
    k in ("0", "+", "+1") && return 0
    k in ("1", "-", "-1") && return 1
    throw(ArgumentError("binary outcome key \"$key\" not understood (use 0/1, \"+\"/\"-\")."))
end

function _outcome_from_key(spec::ProductPOVM, n::Integer, key; little_endian::Bool=false)
    o = spec.outcomes_per_site
    key isa Integer && return Int(key)
    str = replace(string(key), " " => "")
    length(str) == n || throw(ArgumentError("outcome bitstring \"$key\" must have $n digits."))
    little_endian && (str = reverse(str))

    b = 0
    for c in str
        dg = c - '0'
        0 <= dg < o || throw(ArgumentError("outcome digit '$c' out of range 0:$(o - 1)."))
        b = b * o + dg
    end
    return b
end

"""
    qmt_weighted(spec, counts::AbstractDict; little_endian=false)

Shot-weighted data from a nested count dictionary
`setting label => (outcome key => count)`, the shape a hardware run produces.
"""
function qmt_weighted(spec::QMTPOVM, counts::AbstractDict; little_endian::Bool=false, n::Union{Nothing,Integer}=nothing)
    isempty(counts) && throw(ArgumentError("counts must not be empty."))

    if n === nothing
        lab = first(keys(counts))
        n = lab isa AbstractString ? length(lab) :
            throw(ArgumentError("pass n explicitly when settings are given as integers."))
    end

    S = Int[]; B = Int[]; C = Float64[]
    for (label, inner) in counts
        s = _setting_from_label(spec, n, label)
        for (key, c) in inner
            push!(S, s)
            push!(B, _outcome_from_key(spec, n, key; little_endian=little_endian))
            push!(C, c)
        end
    end

    return qmt_weighted(spec, n, S, B, C)
end

function _dense_n(::BinaryPauliPOVM, p)
    M = p isa AbstractMatrix ? size(p, 2) : length(p) ÷ 2
    n = round(Int, log(4, M))
    (4^n == M && (p isa AbstractVector || size(p, 1) == 2)) ||
        throw(ArgumentError("binary-Pauli frequencies must be 2 x 4^n."))
    return n
end

function _dense_n(spec::ProductPOVM, p)
    K = local_dim(spec)
    N = length(p)
    n = round(Int, log(K, N))
    K^n == N || throw(ArgumentError("product frequencies must have length K^n = $(K)^n."))
    return n
end

function _dense_setting_values(::BinaryPauliPOVM, n, p, s)
    P = _prepare_f(p, _M_from_n(n))
    return ((0, Float64(real(P[1, s]))), (1, Float64(real(P[2, s]))))
end

function _dense_setting_values(spec::ProductPOVM, n, p, s, offsets)
    base = _setting_base(spec, n, s)
    return ((b, Float64(real(p[base + offsets[b + 1] + 1]))) for b in 0:(length(offsets) - 1))
end

"""
    qmt_weighted(spec, p; mIdx=nothing, shots=nothing, rtol=1e-6)

Shot-weighted data from dense frequencies in the family's dense layout
(`2 x 4^n` binary Pauli, length-`K^n` product order), each setting normalized
to one. `mIdx` selects the measured settings (default: every setting; for
binary Pauli, columns carrying the `-1` "unmeasured" sentinel are skipped).
`shots` is `nothing` (equal weights, the dense path's `pnorm` convention), an
integer (the same count for every setting) or a vector with one count per
selected setting, in ascending setting order.
"""
function qmt_weighted(
    spec::QMTPOVM,
    p::AbstractVecOrMat{<:Real};
    mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing,
    shots::Union{Nothing,Integer,AbstractVector{<:Integer}}=nothing,
    rtol::Real=1e-6,
)
    n = _dense_n(spec, p)
    sel = mIdx === nothing ? collect(qmt_settings(spec, n)) : sort!(unique(collect(Int, mIdx)))
    _check_settings_range(spec, n, sel)

    offsets = spec isa ProductPOVM ? _setting_outcome_offsets(spec, n) : nothing
    vals_of(s) = spec isa ProductPOVM ? _dense_setting_values(spec, n, p, s, offsets) :
        _dense_setting_values(spec, n, p, s)

    if mIdx === nothing && spec isa BinaryPauliPOVM
        filter!(s -> all(v >= 0 for (_, v) in vals_of(s)), sel)
    end

    shot_vec = shots === nothing ? zeros(Int, length(sel)) :
        shots isa Integer ? fill(Int(shots), length(sel)) : collect(Int, shots)
    length(shot_vec) == length(sel) ||
        throw(ArgumentError("shots must have one entry per selected setting ($(length(sel)))."))
    shots === nothing || all(>(0), shot_vec) ||
        throw(ArgumentError("shots must be positive for every selected setting."))

    S = Int[]; B = Int[]; V = Float64[]
    for s in sel
        tot = 0.0
        for (b, v) in vals_of(s)
            v >= 0 || throw(ArgumentError("setting $s has a negative frequency; it is not measured -- leave it out of mIdx."))
            tot += v
            v > 0 && (push!(S, s); push!(B, b); push!(V, v))
        end
        abs(tot - 1) <= rtol ||
            throw(ArgumentError("frequencies of setting $s sum to $tot, not 1 (dense frequencies must be normalized per setting)."))
    end

    shot_of = Dict(zip(sel, shot_vec))
    weight = shots === nothing ? ((s, tot) -> 1.0) : ((s, tot) -> shot_of[s])

    return _build_weighted(spec, n, S, B, V, weight, (s, tot) -> shot_of[s])
end

"""
    qmt_weighted(data, mIdx)

Restrict weighted data to the settings in `mIdx` (all of which must be
measured in `data`), renormalizing the weights over the subset.
"""
function qmt_weighted(data::WeightedQMTData{S,O}, mIdx::AbstractVector{<:Integer}) where {S,O}
    keep = sort!(unique(collect(Int, mIdx)))
    isempty(keep) && throw(ArgumentError("mIdx must not be empty."))

    pos = Vector{Int}(undef, length(keep))
    for (j, s) in enumerate(keep)
        r = searchsorted(data.settings, s)
        isempty(r) && throw(ArgumentError("setting $s is not measured in the data."))
        pos[j] = first(r)
    end

    W = sum(data.weights[pos])
    ptr = Int[1]; outs = O[]; v = Float64[]
    for i in pos
        rng = data.ptr[i]:(data.ptr[i + 1] - 1)
        append!(outs, @view data.outcomes[rng])
        append!(v, @view(data.wfreqs[rng]) ./ W)
        push!(ptr, length(v) + 1)
    end

    return WeightedQMTData{S,O}(data.spec, data.n, keep, data.weights[pos] ./ W, data.shots[pos], ptr, outs, v)
end

qmt_weighted(data::WeightedQMTData, ::Nothing) = data
