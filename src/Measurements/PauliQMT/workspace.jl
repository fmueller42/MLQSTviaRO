abstract type AbstractPauliQMTWorkspace{T} end

@inline function _resize_vec!(v::Vector{T}, M::Integer) where {T}
    length(v) == M || resize!(v, M)
    return v
end

@inline function _resized_matrix(G::Matrix{T}, d::Integer) where {T}
    size(G) == (d, d) && return G
    return Matrix{T}(undef, d, d)
end

@inline function _resize_shuffle!(work::AbstractPauliQMTWorkspace, n::Integer, M::Integer)
    if work.n != n || length(work.shuffle)^2 != M
        work.n = Int(n)
        work.shuffle = _make_shuffle_indices(n)
    end
    return work
end

mutable struct PauliQMTWorkspace{T} <: AbstractPauliQMTWorkspace{T}
    n::Int
    v::Vector{T}
    c::Vector{T}
    G::Matrix{T}
    shuffle::Vector{Int}
end

function PauliQMTWorkspace(::Type{T}, n::Integer) where {T}
    n >= 0 || throw(ArgumentError("n must be nonnegative."))

    M = _M_from_n(n)
    d = _d_from_n(n)

    return PauliQMTWorkspace{T}(
        Int(n),
        Vector{T}(undef, M),
        Vector{T}(undef, M),
        Matrix{T}(undef, d, d),
        _make_shuffle_indices(n),
    )
end

function _resize_workspace!(work::PauliQMTWorkspace{T}, n::Integer) where {T}
    M = _M_from_n(n)
    d = _d_from_n(n)

    _resize_vec!(work.v, M)
    _resize_vec!(work.c, M)
    work.G = _resized_matrix(work.G, d)
    _resize_shuffle!(work, n, M)

    return work
end

mutable struct PauliQMTWorkspaceH{T} <: AbstractPauliQMTWorkspace{T}
    n::Int
    v::Vector{T}
    v2::Vector{T}
    c::Vector{T}
    tmp::Vector{T}
    G::Matrix{T}
    Geta::Matrix{T}
    Grho::Matrix{T}
    shuffle::Vector{Int}
end

"""
    PauliQMTWorkspaceH(T, n; aliased = false, distinct_v2 = false)

With `aliased = true`, the four `4^n` vectors (`v`, `v2`, `c`, `tmp`) are one
array and the three `d x d` matrices (`G`, `Geta`, `Grho`) are one matrix. At
n = 14 that is 8 GiB of buffers instead of 28.
"""
function PauliQMTWorkspaceH(::Type{T}, n::Integer; aliased::Bool = false, distinct_v2::Bool = false) where {T}
    n >= 0 || throw(ArgumentError("n must be nonnegative."))

    M = _M_from_n(n)
    d = _d_from_n(n)

    vec_buf() = Vector{T}(undef, M)
    mat_buf() = Matrix{T}(undef, d, d)

    if aliased
        v = vec_buf()
        v2 = distinct_v2 ? vec_buf() : v
        G = mat_buf()
        return PauliQMTWorkspaceH{T}(Int(n), v, v2, v, v, G, G, G, _make_shuffle_indices(n))
    end

    return PauliQMTWorkspaceH{T}(
        Int(n),
        vec_buf(),
        vec_buf(),
        vec_buf(),
        vec_buf(),
        mat_buf(),
        mat_buf(),
        mat_buf(),
        _make_shuffle_indices(n),
    )
end

"""
    _is_aliased(work::PauliQMTWorkspaceH) -> Bool

Whether `work` was built with `aliased = true` (with or without
`distinct_v2`). Only reading the layout tells you, since an aliased workspace
is the same type as a regular one. `c === v` holds in both aliased layouts and
never in a regular one.
"""
_is_aliased(work::PauliQMTWorkspaceH) = work.c === work.v

_layout_kwargs(work::PauliQMTWorkspaceH) =
    (aliased = _is_aliased(work), distinct_v2 = work.v2 !== work.v)

function _resize_workspace!(work::PauliQMTWorkspaceH{T}, n::Integer) where {T}
    n >= 0 || throw(ArgumentError("n must be nonnegative."))

    M = _M_from_n(n)
    d = _d_from_n(n)

    aliased = _is_aliased(work)

    _resize_vec!(work.v, M)
    _resize_vec!(work.v2, M)
    _resize_vec!(work.c, M)
    _resize_vec!(work.tmp, M)
    work.G = _resized_matrix(work.G, d)

    if aliased
        work.Geta = work.G
        work.Grho = work.G
    else
        work.Geta = _resized_matrix(work.Geta, d)
        work.Grho = _resized_matrix(work.Grho, d)
    end

    _resize_shuffle!(work, n, M)

    return work
end

_rebuild_workspace(::PauliQMTWorkspace, ::Type{T}, n::Integer) where {T} =
    PauliQMTWorkspace(T, n)
_rebuild_workspace(work::PauliQMTWorkspaceH, ::Type{T}, n::Integer) where {T} =
    PauliQMTWorkspaceH(T, n; _layout_kwargs(work)...)

_get_workspace(::Nothing, ::Type{T}, n::Integer) where {T} =
    PauliQMTWorkspace(T, n)

function _get_workspace(work::AbstractPauliQMTWorkspace{T}, ::Type{T}, n::Integer) where {T}
    return _resize_workspace!(work, n)
end

function _get_workspace(work::AbstractPauliQMTWorkspace, ::Type{T}, n::Integer) where {T}
    return _rebuild_workspace(work, T, n)
end

_get_workspaceH(::Nothing, ::Type{T}, n::Integer) where {T} =
    PauliQMTWorkspaceH(T, n)

function _get_workspaceH(work::PauliQMTWorkspaceH{T}, ::Type{T}, n::Integer) where {T}
    return _resize_workspace!(work, n)
end

function _get_workspaceH(work::PauliQMTWorkspaceH, ::Type{T}, n::Integer) where {T}
    return PauliQMTWorkspaceH(T, n; _layout_kwargs(work)...)
end
