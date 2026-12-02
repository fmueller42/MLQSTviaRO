"""
    ProductQMTWorkspace{T}

Reusable scratch for the `ProductPOVM` path. Alongside the `4^n` Pauli-domain
buffers the binary path already needs (`v` = `transform(rho)`, `v2` =
`transform(eta)`, `c` = synthesis coefficients, `tmp` = synthesis butterfly
scratch) it owns three `K^n` outcome-domain buffers:
"""
mutable struct ProductQMTWorkspace{T,R<:Real} <: AbstractPauliQMTWorkspace{T}
    n::Int
    K::Int
    o::Int
    v::Vector{T}
    v2::Vector{T}
    c::Vector{T}
    tmp::Vector{T}
    q::Vector{R}
    qeta::Vector{R}
    qbuf::Vector{R}
    G::Matrix{T}
    Geta::Matrix{T}
    Grho::Matrix{T}
    shuffle::Vector{Int}
    sel::Vector{Int}
    offsets::Vector{Int}
    offsets_n::Int
end

function ProductQMTWorkspace(::Type{T}, spec::ProductPOVM, n::Integer) where {T}
    n >= 1 || throw(ArgumentError("n must be at least 1."))

    M = _M_from_n(n)
    d = _d_from_n(n)
    K = local_dim(spec)
    N = K^n

    R = _realtype(T)

    return ProductQMTWorkspace{T,R}(
        Int(n),
        K,
        spec.outcomes_per_site,
        Vector{T}(undef, M),
        Vector{T}(undef, M),
        Vector{T}(undef, M),
        Vector{T}(undef, M),
        Vector{R}(undef, N),
        Vector{R}(undef, N),
        Vector{R}(undef, N),
        Matrix{T}(undef, d, d),
        Matrix{T}(undef, d, d),
        Matrix{T}(undef, d, d),
        _make_shuffle_indices(n),
        Int[],
        Int[],
        -1,
    )
end

"""
    _product_selection!(work, spec, n, mIdx)

The outcome indices an objective should sum over: `1:K^n` when `mIdx === nothing`
(every setting), otherwise the `length(mIdx) * outcomes_per_site^n` product-layout
indices belonging to the selected settings, materialized into `work.sel`.
"""
function _product_selection!(
    work::ProductQMTWorkspace,
    spec::ProductPOVM,
    n::Integer,
    mIdx::Union{Nothing,AbstractVector{<:Integer}},
)
    mIdx === nothing && return 1:num_outcomes(spec, n)

    _check_mIdx(spec, n, mIdx)

    per = spec.outcomes_per_site^n

    if work.offsets_n != n || length(work.offsets) != per
        resize!(work.offsets, per)
        _setting_outcome_offsets!(work.offsets, spec, n)
        work.offsets_n = Int(n)
    end

    offsets = work.offsets

    resize!(work.sel, length(mIdx) * per)

    pos = 1
    @inbounds for si in mIdx
        base = _setting_base(spec, n, si)

        for off in offsets
            work.sel[pos] = base + off + 1
            pos += 1
        end
    end

    return work.sel
end

@inline _product_pnorm(spec::ProductPOVM, n::Integer, ::Nothing) = num_settings(spec, n)
@inline _product_pnorm(::ProductPOVM, ::Integer, mIdx::AbstractVector) = length(mIdx)

function _resize_workspace!(work::ProductQMTWorkspace{T}, n::Integer) where {T}
    M = _M_from_n(n)
    d = _d_from_n(n)
    N = work.K^n

    _resize_vec!(work.v, M)
    _resize_vec!(work.v2, M)
    _resize_vec!(work.c, M)
    _resize_vec!(work.tmp, M)
    _resize_vec!(work.q, N)
    _resize_vec!(work.qeta, N)
    _resize_vec!(work.qbuf, N)

    work.G = _resized_matrix(work.G, d)
    work.Geta = _resized_matrix(work.Geta, d)
    work.Grho = _resized_matrix(work.Grho, d)

    _resize_shuffle!(work, n, M)

    return work
end

_get_product_workspace(::Nothing, ::Type{T}, spec::ProductPOVM, n::Integer) where {T} =
    ProductQMTWorkspace(T, spec, n)

function _get_product_workspace(
    work::ProductQMTWorkspace{T},
    ::Type{T},
    spec::ProductPOVM,
    n::Integer,
) where {T}
    (work.K == local_dim(spec) && work.o == spec.outcomes_per_site) ||
        throw(ArgumentError("work was built for a different ProductPOVM."))
    return _resize_workspace!(work, n)
end

_get_product_workspace(
    ::ProductQMTWorkspace,
    ::Type{T},
    spec::ProductPOVM,
    n::Integer,
) where {T} = ProductQMTWorkspace(T, spec, n)
