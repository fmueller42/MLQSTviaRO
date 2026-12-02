const WEIGHTED_BLOCK_TARGET = 1 << 25

abstract type AbstractWeightedPlan end

struct BinaryWeightedPlan <: AbstractWeightedPlan
    n::Int
    maxblock::Int
end

struct ProductWeightedPlan <: AbstractWeightedPlan
    n::Int
    K::Int
    o::Int
    S::Int
    m::Int
    A::Matrix{Float64}
    prefixes::Vector{Vector{Int}}
    blocks::Vector{UnitRange{Int}}
    lbase::Vector{Int}
    lowtab::Vector{Int}
    nlow::Int
    highstride::Int
    blocklen::Int
    maxblock::Int
    g::Int
    lowdiv::Int
    fstride::Int
    ftab_ptr::Vector{Int}
    ftab_off::Vector{Int}
    ftab_coef::Vector{Float64}
end

_weighted_plan(data::WeightedQMTData{BinaryPauliPOVM}; block_target::Integer=WEIGHTED_BLOCK_TARGET) =
    BinaryWeightedPlan(data.n, qmt_num_entries(data))

function _weighted_plan(
    data::WeightedQMTData{ProductPOVM};
    block_target::Integer=WEIGHTED_BLOCK_TARGET,
    fused::Union{Nothing,Integer}=nothing,
)
    spec, n = data.spec, data.n
    K = local_dim(spec)
    o = spec.outcomes_per_site
    S = spec.settings_per_site

    m = 0
    if S > 1
        while m < n && o^m * K^(n - m) > block_target
            m += 1
        end
    end

    lowsettings = S^(n - m)
    prefixes = Vector{Vector{Int}}()
    blocks = UnitRange{Int}[]

    i = 1
    ns = length(data.settings)
    while i <= ns
        pid = (data.settings[i] - 1) ÷ lowsettings
        j = i
        while j < ns && (data.settings[j + 1] - 1) ÷ lowsettings == pid
            j += 1
        end
        pd = Vector{Int}(undef, m)
        x = pid
        for q in m:-1:1
            pd[q] = x % S
            x ÷= S
        end
        push!(prefixes, pd)
        push!(blocks, i:j)
        i = j + 1
    end

    lbase = Vector{Int}(undef, ns)
    @inbounds for (k, s) in enumerate(data.settings)
        x = s - 1
        base = 0
        place = 1
        for _ in (m + 1):n
            base += (x % S) * o * place
            x ÷= S
            place *= K
        end
        lbase[k] = base
    end

    nlow = o^(n - m)
    lowtab = Int[]
    if S > 1
        lowtab = Vector{Int}(undef, nlow)
        @inbounds for bl in 0:(nlow - 1)
            v = 0
            place = 1
            x = bl
            for _ in (m + 1):n
                v += (x % o) * place
                x ÷= o
                place *= K
            end
            lowtab[bl + 1] = v
        end
    end

    maxblock = 0
    for r in blocks
        maxblock = max(maxblock, data.ptr[last(r) + 1] - data.ptr[first(r)])
    end

    L = n - m
    r = maximum(count(!iszero, @view spec.A[j, :]) for j in 1:K)
    avg = qmt_num_entries(data) / length(blocks)
    stagecost(ax) = Float64(K)^ax * Float64(4)^(L - ax) * o^m
    gmax = 0
    while gmax < L && Float64(K * r)^(gmax + 1) <= 2^22
        gmax += 1
    end
    g = if fused === nothing
        argmin(gg -> sum(stagecost(ax) for ax in 1:(L - gg); init=0.0) + 2 * avg * Float64(r)^gg, 0:gmax)
    else
        0 <= fused <= L || throw(ArgumentError("fused must lie in 0:$L."))
        Int(fused)
    end

    nzrow = [[(mu - 1, spec.A[j, mu]) for mu in 1:4 if !iszero(spec.A[j, mu])] for j in 1:K]

    lowdiv = K^(L - g)
    ftab_ptr = Vector{Int}(undef, K^g + 1)
    ftab_off = Int[]
    ftab_coef = Float64[]
    js = zeros(Int, g)
    for top in 0:(K^g - 1)
        ftab_ptr[top + 1] = length(ftab_off) + 1
        t = top
        for i in 1:g
            js[i] = t % K
            t ÷= K
        end
        for combo in Iterators.product((nzrow[js[i] + 1] for i in 1:g)...)
            off = 0
            c = 1.0
            place = 1
            for (mu, a) in combo
                off += mu * place
                c *= a
                place *= 4
            end
            push!(ftab_off, lowdiv * off)
            push!(ftab_coef, c)
        end
    end
    ftab_ptr[end] = length(ftab_off) + 1

    return ProductWeightedPlan(
        n, K, o, S, m, spec.A, prefixes, blocks, lbase, lowtab, nlow, K^(n - m),
        o^m * K^(n - m), maxblock, g, lowdiv, lowdiv * 4^g, ftab_ptr, ftab_off, ftab_coef,
    )
end

"""
    WeightedQMTWorkspace(T, n)

Workspace for the shot-weighted kernels on `n` qubits: the Pauli-domain
buffers (`v`, complex, length 4^n; `c`, real, length 4^n), `d x d` scratch
matrices, and the engine's prefix stack, prefix accumulators and block
buffers (sized on first use for the data it is handed). Caches the
evaluation plan and the `mIdx` restriction of the data it last saw.
"""
mutable struct WeightedQMTWorkspace{T} <: AbstractPauliQMTWorkspace{T}
    n::Int
    v::Vector{T}
    c::Vector{Float64}
    G::Matrix{T}
    Geta::Matrix{T}
    shuffle::Vector{Int}
    stack::Vector{Vector{Float64}}
    acc::Vector{Vector{Float64}}
    blk1::Vector{Float64}
    blk2::Vector{Float64}
    qt::Vector{Float64}
    wb::Vector{Float64}
    q::Vector{Float64}
    qe::Vector{Float64}
    plan::Any
    plan_data::Any
    plan2::Any
    plan_data2::Any
    restrict_src::Any
    restrict_mIdx::Any
    restricted::Any
    block_target::Int
    fused::Union{Nothing,Int}
end

function WeightedQMTWorkspace(
    ::Type{T}, n::Integer;
    block_target::Integer=WEIGHTED_BLOCK_TARGET,
    fused::Union{Nothing,Integer}=nothing,
) where {T}
    n >= 1 || throw(ArgumentError("n must be at least 1."))
    M = _M_from_n(n)
    d = _d_from_n(n)
    return WeightedQMTWorkspace{T}(
        Int(n), Vector{T}(undef, M), Vector{Float64}(undef, M),
        Matrix{T}(undef, d, d), Matrix{T}(undef, d, d), _make_shuffle_indices(n),
        Vector{Float64}[], Vector{Float64}[], Float64[], Float64[], Float64[], Float64[],
        Float64[], Float64[], nothing, nothing, nothing, nothing, nothing, nothing, nothing, Int(block_target),
        fused === nothing ? nothing : Int(fused),
    )
end

function _get_weighted_workspace(work, ::Type{T}, n::Integer) where {T}
    work isa WeightedQMTWorkspace{T} && work.n == n && return work
    work === nothing || work isa WeightedQMTWorkspace ||
        throw(ArgumentError("shot-weighted data needs a WeightedQMTWorkspace; got $(typeof(work))."))
    work isa WeightedQMTWorkspace &&
        return WeightedQMTWorkspace(T, n; block_target=work.block_target, fused=work.fused)
    return WeightedQMTWorkspace(T, n)
end

function _weighted_restrict!(ws::WeightedQMTWorkspace, data::WeightedQMTData, mIdx)
    mIdx === nothing && return data
    if ws.restrict_src === data && ws.restricted !== nothing && ws.restrict_mIdx == mIdx
        return ws.restricted
    end
    r = qmt_weighted(data, mIdx)
    ws.restrict_src = data
    ws.restrict_mIdx = collect(Int, mIdx)
    ws.restricted = r
    return r
end

function _weighted_plan!(ws::WeightedQMTWorkspace, data::WeightedQMTData)
    data.n == ws.n || throw(ArgumentError("data is for n = $(data.n) qubits, workspace for n = $(ws.n)."))
    ws.plan_data === data && return ws.plan

    plan = if ws.plan_data2 === data
        ws.plan2
    elseif data isa WeightedQMTData{ProductPOVM}
        _weighted_plan(data; block_target=ws.block_target, fused=ws.fused)
    else
        _weighted_plan(data; block_target=ws.block_target)
    end
    ws.plan2, ws.plan_data2 = ws.plan, ws.plan_data

    if plan isa ProductWeightedPlan
        n, o, m = plan.n, plan.o, plan.m
        sizes = [o^j * 4^(n - j) for j in 1:m]
        map(length, ws.stack) == sizes ||
            (ws.stack = [Vector{Float64}(undef, z) for z in sizes])
        map(length, ws.acc) == sizes[1:max(m - 1, 0)] ||
            (ws.acc = [Vector{Float64}(undef, z) for z in sizes[1:max(m - 1, 0)]])
        len = max(plan.blocklen, o^m * 4^(n - m))
        _resize_vec!(ws.blk1, len)
        _resize_vec!(ws.blk2, len)
    end
    _resize_vec!(ws.qt, plan.maxblock)
    _resize_vec!(ws.wb, plan.maxblock)

    ws.plan = plan
    ws.plan_data = data
    return plan
end

function _wq_analysis_axis!(out, inp, A, r0::Int, r::Int, lo::Int, hi::Int, config::QMTConfig)
    terms = [_stage_terms(view(A, r0 + jj + 1, :), lo) for jj in 0:(r - 1)]
    _wq_foreach_block(hi * r, lo, config) do t, lr
        h, jj = divrem(t, r)
        _stage_rows!(out, lo * r * h + lo * jj, inp, lo * 4 * h, terms[jj + 1], view(A, r0 + jj + 1, :), lo, lr, real, false)
    end
    return out
end

function _wq_synthesis_axis!(out, inp, A, r0::Int, r::Int, lo::Int, hi::Int, accumulate::Bool, config::QMTConfig)
    terms = [_stage_terms(view(A, (r0 + 1):(r0 + r), mu), lo) for mu in 1:4]
    _wq_foreach_block(hi * 4, lo, config) do t, lr
        h, mu0 = divrem(t, 4)
        _stage_rows!(out, lo * 4 * h + lo * mu0, inp, lo * r * h, terms[mu0 + 1], view(A, (r0 + 1):(r0 + r), mu0 + 1), lo, lr, identity, accumulate)
    end
    return out
end

function _wq_traverse!(leaf!::F, ws::WeightedQMTWorkspace, plan::BinaryWeightedPlan, data::WeightedQMTData,
                       x::AbstractVector, adjoint::Bool, config::QMTConfig; forward::Bool=true) where {F}
    qt = ws.qt
    ne = qmt_num_entries(data)

    forward && @inbounds for (i, s) in enumerate(data.settings)
        trv = real(x[1])
        w = data.weights[i]
        xs = real(x[s])
        for e in data.ptr[i]:(data.ptr[i + 1] - 1)
            qt[e] = data.outcomes[e] == 0 ? w * (trv + xs) / 2 : w * (trv - xs) / 2
        end
    end

    leaf!(1, ne, qt, ws.wb)

    if adjoint
        c = ws.c
        _fill_threaded!(c, 0.0; config=config)
        cI = 0.0
        @inbounds for (i, s) in enumerate(data.settings)
            w = data.weights[i] / 2
            acc = 0.0
            for e in data.ptr[i]:(data.ptr[i + 1] - 1)
                val = w * ws.wb[e]
                cI += val
                acc += data.outcomes[e] == 0 ? val : -val
            end
            c[s] += acc
        end
        c[1] += cI
    end

    return nothing
end

function _wq_traverse!(leaf!::F, ws::WeightedQMTWorkspace, plan::ProductWeightedPlan, data::WeightedQMTData,
                       x::AbstractVector, adjoint::Bool, config::QMTConfig; forward::Bool=true,
                       blockhook=nothing) where {F}
    n, K, o, m = plan.n, plan.K, plan.o, plan.m
    A = plan.A
    L = n - m
    hiblk = o^m
    cur = fill(-1, m)

    adjoint && _fill_threaded!(ws.c, 0.0; config=config)
    for a in ws.acc
        _fill_threaded!(a, 0.0; config=config)
    end

    flush!(j, d) = begin
        src = j == m ? _wq_lowout(ws, L) : ws.acc[j]
        dst = j == 1 ? ws.c : ws.acc[j - 1]
        _wq_synthesis_axis!(dst, src, A, d * o, o, 4^(n - j), o^(j - 1), true, config)
        j < m && _fill_threaded!(src, 0.0; config=config)
    end

    for (bi, pd) in enumerate(plan.prefixes)
        j0 = 1
        while j0 <= m && pd[j0] == cur[j0]
            j0 += 1
        end

        if adjoint && m >= 1 && cur[1] >= 0
            for j in (m - 1):-1:j0
                flush!(j, cur[j])
            end
        end

        forward && for j in j0:m
            src = j == 1 ? x : ws.stack[j - 1]
            _wq_analysis_axis!(ws.stack[j], src, A, pd[j] * o, o, 4^(n - j), o^(j - 1), config)
        end
        copyto!(cur, pd)

        r = plan.blocks[bi]
        e0 = data.ptr[first(r)]
        e1 = data.ptr[last(r) + 1] - 1
        qt = ws.qt
        if forward
            blk = _wq_low_forward!(ws, plan, m == 0 ? x : ws.stack[m], config)
            blockhook === nothing || blockhook(blk, r)
            _wq_gather!(qt, blk, plan, data, r, e0, config)
        end

        leaf!(e0, e1, qt, ws.wb)

        if adjoint
            out = _wq_low_adjoint!(ws, plan, data, r, e0, config)
            if m == 0
                @inbounds @simd for i in eachindex(ws.c)
                    ws.c[i] = out[i]
                end
            else
                flush!(m, pd[m])
            end
        end
    end

    if adjoint && m >= 1
        for j in (m - 1):-1:1
            flush!(j, cur[j])
        end
    end

    return nothing
end

_wq_lowout(ws::WeightedQMTWorkspace, L::Int) = ws.blk1

function _wq_low_forward!(ws::WeightedQMTWorkspace, plan::ProductWeightedPlan, src, config::QMTConfig)
    n, K, m = plan.n, plan.K, plan.m
    L = n - m
    hiblk = plan.o^m
    L == plan.g && return src

    nst = L - plan.g
    return _blocked_analysis!(ws.blk1, src, plan.A, K, nst, 4^plan.g * hiblk, ws.blk2,
                              _use_threads(config, plan.blocklen))
end

function _wq_low_adjoint!(ws::WeightedQMTWorkspace, plan::ProductWeightedPlan, data::WeightedQMTData,
                          r::UnitRange{Int}, e0::Int, config::QMTConfig)
    n, K, m = plan.n, plan.K, plan.m
    L = n - m
    hiblk = plan.o^m

    Ls = L - plan.g
    Ls == 0 && return _wq_low_adjoint_unfused!(ws, plan, data, r, e0, config)

    b = min(_prod_low_depth(K, Ls), Ls)
    h = cld(Ls - b, _PROD_GROUP)
    scat, other = iseven(h) ? (ws.blk2, ws.blk1) : (ws.blk1, ws.blk2)
    _fill_threaded!(view(scat, 1:(plan.fstride * hiblk)), 0.0; config=config)
    _wq_scatter!(scat, ws.wb, plan, data, r, e0, config)
    return _blocked_synthesis!(ws.blk1, scat, plan.A, K, Ls, 4^plan.g * hiblk, other,
                               _use_threads(config, plan.blocklen))
end

function _wq_low_adjoint_unfused!(ws::WeightedQMTWorkspace, plan::ProductWeightedPlan, data::WeightedQMTData,
                                  r::UnitRange{Int}, e0::Int, config::QMTConfig)
    _fill_threaded!(view(ws.blk1, 1:(plan.fstride * plan.o^plan.m)), 0.0; config=config)
    _wq_scatter!(ws.blk1, ws.wb, plan, data, r, e0, config)
    return ws.blk1
end

@inline function _wq_entry_pos(plan::ProductWeightedPlan, lbase::Int, b::Integer)
    bh, bl = divrem(Int(b), plan.nlow)
    l = lbase + (isempty(plan.lowtab) ? bl : plan.lowtab[bl + 1])
    top, lp = divrem(l, plan.lowdiv)
    return lp + plan.fstride * bh + 1, top + 1
end

_wq_entry_work(plan::ProductWeightedPlan, data::WeightedQMTData, r::UnitRange{Int}) =
    (data.ptr[last(r) + 1] - data.ptr[first(r)]) * (plan.ftab_ptr[2] - plan.ftab_ptr[1])

@inline function _wq_gather_setting!(qt, blk, plan::ProductWeightedPlan, data::WeightedQMTData, i::Int, e0::Int,
                                     er::UnitRange{Int}=data.ptr[i]:(data.ptr[i + 1] - 1))
    w = data.weights[i]
    lb = plan.lbase[i]
    @inbounds for e in er
        pos, word = _wq_entry_pos(plan, lb, data.outcomes[e])
        acc = 0.0
        for k in plan.ftab_ptr[word]:(plan.ftab_ptr[word + 1] - 1)
            acc += plan.ftab_coef[k] * real(blk[pos + plan.ftab_off[k]])
        end
        qt[e - e0 + 1] = w * acc
    end
    return nothing
end

function _wq_gather!(qt, blk, plan::ProductWeightedPlan, data::WeightedQMTData, r::UnitRange{Int}, e0::Int,
                     config::QMTConfig=DEFAULT_QMT_CONFIG)
    if length(r) < Base.Threads.nthreads() && _use_threads(config, _wq_entry_work(plan, data, r))
        for i in r
            ea, eb = data.ptr[i], data.ptr[i + 1] - 1
            nch = cld(eb - ea + 1, _REDUCE_CHUNK)
            Base.Threads.@threads for c in 0:(nch - 1)
                lo = ea + c * _REDUCE_CHUNK
                _wq_gather_setting!(qt, blk, plan, data, i, e0, lo:min(lo + _REDUCE_CHUNK - 1, eb))
            end
        end
    elseif length(r) > 1 && _use_threads(config, _wq_entry_work(plan, data, r))
        Base.Threads.@threads for i in r
            _wq_gather_setting!(qt, blk, plan, data, i, e0)
        end
    else
        for i in r
            _wq_gather_setting!(qt, blk, plan, data, i, e0)
        end
    end
    return qt
end

function _wq_scatter_class!(blk, wb, plan::ProductWeightedPlan, data::WeightedQMTData, r::UnitRange{Int},
                            e0::Int, cls::Int, nclass::Int)
    outs = data.outcomes
    nbh = plan.o^plan.m
    @inbounds for i in r
        w = data.weights[i]
        lb = plan.lbase[i]
        ea, eb = data.ptr[i], data.ptr[i + 1] - 1
        for bh in cls:nclass:(nbh - 1)
            e1 = nclass == 1 ? ea : _wq_first_outcome_ge(outs, ea, eb, bh * plan.nlow)
            e2 = nclass == 1 ? eb : _wq_first_outcome_ge(outs, e1, eb, (bh + 1) * plan.nlow) - 1
            for e in e1:e2
                pos, word = _wq_entry_pos(plan, lb, outs[e])
                val = w * wb[e - e0 + 1]
                for k in plan.ftab_ptr[word]:(plan.ftab_ptr[word + 1] - 1)
                    blk[pos + plan.ftab_off[k]] += plan.ftab_coef[k] * val
                end
            end
            nclass == 1 && break
        end
    end
    return nothing
end

@inline function _wq_first_outcome_ge(outs, ea::Int, eb::Int, b::Int)
    lo, hi = ea, eb + 1
    @inbounds while lo < hi
        mid = (lo + hi) >>> 1
        Int(outs[mid]) < b ? (lo = mid + 1) : (hi = mid)
    end
    return lo
end

function _wq_scatter_lprange!(blk, wb, plan::ProductWeightedPlan, data::WeightedQMTData, i::Int, e0::Int,
                              lp0::Int, lp1::Int)
    outs = data.outcomes
    ea, eb = data.ptr[i], data.ptr[i + 1] - 1
    ea > eb && return nothing
    lb = plan.lbase[i]
    ld = plan.lowdiv
    w = data.weights[i]
    @inbounds for top in ((lb + Int(outs[ea])) ÷ ld):((lb + Int(outs[eb])) ÷ ld)
        e1 = _wq_first_outcome_ge(outs, ea, eb, top * ld + lp0 - lb)
        e2 = _wq_first_outcome_ge(outs, e1, eb, top * ld + lp1 - lb) - 1
        for e in e1:e2
            pos, word = _wq_entry_pos(plan, lb, outs[e])
            val = w * wb[e - e0 + 1]
            for k in plan.ftab_ptr[word]:(plan.ftab_ptr[word + 1] - 1)
                blk[pos + plan.ftab_off[k]] += plan.ftab_coef[k] * val
            end
        end
    end
    return nothing
end

function _wq_scatter!(blk, wb, plan::ProductWeightedPlan, data::WeightedQMTData, r::UnitRange{Int}, e0::Int,
                      config::QMTConfig=DEFAULT_QMT_CONFIG)
    nclass = min(Base.Threads.nthreads(), plan.o^plan.m)
    nt = Base.Threads.nthreads()
    if nclass == 1 && plan.m == 0 && isempty(plan.lowtab) && length(r) == 1 && nt > 1 &&
       plan.lowdiv >= nt && _use_threads(config, _wq_entry_work(plan, data, r) * 4)
        i = first(r)
        W = cld(plan.lowdiv, nt)
        Base.Threads.@threads for t in 0:(nt - 1)
            _wq_scatter_lprange!(blk, wb, plan, data, i, e0, t * W, min((t + 1) * W, plan.lowdiv))
        end
    elseif nclass > 1 && _use_threads(config, _wq_entry_work(plan, data, r) * 4)
        Base.Threads.@threads for cls in 0:(nclass - 1)
            _wq_scatter_class!(blk, wb, plan, data, r, e0, cls, nclass)
        end
    else
        _wq_scatter_class!(blk, wb, plan, data, r, e0, 0, 1)
    end
    return blk
end

function _wq_transform!(ws::WeightedQMTWorkspace, A::AbstractMatrix, config::QMTConfig; trrho=nothing)
    _pauli_expectations!(ws.v, A, ws.shuffle, ws.n; config=config)
    trrho === nothing || (ws.v[1] = trrho)
    return ws.v
end

function _wq_forward!(q::AbstractVector, ws::WeightedQMTWorkspace, plan, data::WeightedQMTData,
                      x::AbstractVector, config::QMTConfig)
    _resize_vec!(q, qmt_num_entries(data))
    _wq_traverse!(ws, plan, data, x, false, config) do e0, e1, qt, wb
        @inbounds for k in 1:(e1 - e0 + 1)
            q[e0 + k - 1] = qt[k]
        end
    end
    return q
end
