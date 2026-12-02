function _wq_check_spec(spec::QMTPOVM, f::WeightedQMTData)
    spec == f.spec || throw(ArgumentError("data was built for $(f.spec), not for $spec."))
    return nothing
end

function _wq_prepare(spec, work, rho::AbstractMatrix, f::WeightedQMTData, mIdx, extra::AbstractArray...)
    _wq_check_spec(spec, f)
    d, n = _check_square_power2(rho; name="rho")
    f.n == n || throw(ArgumentError("data is for n = $(f.n) qubits, rho for n = $n."))
    Tout = promote_type(ComplexF64, eltype(rho), map(eltype, extra)...)
    ws = _get_weighted_workspace(work, Tout, n)
    data = _weighted_restrict!(ws, f, mIdx)
    plan = _weighted_plan!(ws, data)
    return ws, data, plan, d, n
end

function _wq_value(ws, plan, data, x, atol::Real, config::QMTConfig; kl::Bool=false)
    acc = Ref(0.0)
    _wq_traverse!(ws, plan, data, x, false, config) do e0, e1, qt, wb
        acc[] += _chunked_mapreduce(1:(e1 - e0 + 1), 0.0; config=config) do k
            fe = @inbounds data.wfreqs[e0 + k - 1]
            q = _clamp_prob_denominator(@inbounds(qt[k]), atol)
            kl ? fe * (log(fe) - log(q)) : fe * log(q)
        end
    end
    return acc[]
end

function _wq_grad_pass!(ws, plan, data, x, atol::Real, config::QMTConfig; store::Union{Nothing,AbstractVector}=nothing)
    acc = Ref(0.0)
    _wq_traverse!(ws, plan, data, x, true, config) do e0, e1, qt, wb
        acc[] += _chunked_mapreduce(1:(e1 - e0 + 1), 0.0; config=config) do k
            @inbounds begin
                fe = data.wfreqs[e0 + k - 1]
                store === nothing || (store[e0 + k - 1] = qt[k])
                q = _clamp_prob_denominator(qt[k], atol)
                wb[k] = fe / q
            end
            fe * log(q)
        end
    end
    return acc[]
end

function _wq_hess_pass!(ws, plan, data, xeta, q::AbstractVector, atol::Real, config::QMTConfig; etascale::Real=1)
    _wq_traverse!(ws, plan, data, xeta, true, config) do e0, e1, qt, wb
        @inbounds for k in 1:(e1 - e0 + 1)
            e = e0 + k - 1
            qk = _clamp_prob_denominator(q[e], atol)
            wb[k] = etascale * data.wfreqs[e] * qt[k] / qk^2
        end
    end
    return ws.c
end

function _wq_grad_from_q!(ws, plan, data, q::AbstractVector, atol::Real, config::QMTConfig)
    _wq_traverse!(ws, plan, data, ws.v, true, config; forward=false) do e0, e1, qt, wb
        @inbounds for k in 1:(e1 - e0 + 1)
            e = e0 + k - 1
            wb[k] = data.wfreqs[e] / _clamp_prob_denominator(q[e], atol)
        end
    end
    return ws.c
end

function _wq_synthesize!(G::AbstractMatrix, ws::WeightedQMTWorkspace, config::QMTConfig; scale::Real=1.0, shift::Real=0.0)
    _pauli_synthesis_with_buffer!(G, reshape(ws.c, _qmt_output_size(ws.n)), ws.n, ws.v, ws.shuffle;
                                  scale=scale, shift=shift, config=config)
    return G
end

function _wq_penalty_value(ll, rho, include_trace_penalty::Bool, negative::Bool)
    value = include_trace_penalty ? ll - _realtrace(rho) : ll
    return negative ? -value : value
end

function _wq_egrad!(G, ws, plan, data, rho, atol, trrho, negative, include_trace_penalty, config)
    x = _wq_transform!(ws, rho, config; trrho=trrho)
    ll = _wq_grad_pass!(ws, plan, data, x, atol, config)
    s = negative ? -1.0 : 1.0
    _wq_synthesize!(G, ws, config; scale=s, shift=include_trace_penalty ? -s : 0.0)
    return ll
end

function _wq_c_hessian_raw!(EHess, ws, plan, data, rho, U, Xi, atol, negative, config)
    size(U) == size(Xi) || throw(ArgumentError("U and Xi must have the same size."))
    _check_pauli_action_output!(EHess, size(rho, 1), size(U, 2))

    _resize_vec!(ws.q, qmt_num_entries(data))
    x = _wq_transform!(ws, rho, config)
    _wq_grad_pass!(ws, plan, data, x, atol, config; store=ws.q)
    Grho = ws.G
    _wq_synthesize!(Grho, ws, config; scale=negative ? -1.0 : 1.0)

    mul!(EHess, Grho, U)
    radial = 2 * real(dot(U, EHess))

    mul!(ws.Geta, Xi, U')
    xeta = _wq_transform!(ws, ws.Geta, config)
    _wq_hess_pass!(ws, plan, data, xeta, ws.q, atol, config; etascale=2)
    _wq_synthesize!(ws.Geta, ws, config; scale=negative ? 1.0 : -1.0)

    mul!(EHess, ws.Geta, U, 2, 0)
    mul!(EHess, Grho, Xi, 2, 1)
    return radial
end

const _WQ_SPECS = (:BinaryPauliPOVM, :ProductPOVM)

for S in _WQ_SPECS
    @eval begin
        function qmt_loglikelihood(
            spec::$S, rho::AbstractMatrix, f::WeightedQMTData, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
            negative::Bool=true, atol::Real=1e-16, work=nothing,
            trrho::Union{Nothing,Real}=nothing, include_trace_penalty::Bool=true,
            config::QMTConfig=DEFAULT_QMT_CONFIG,
        )
            ws, data, plan = _wq_prepare(spec, work, rho, f, mIdx)
            x = _wq_transform!(ws, rho, config; trrho=trrho)
            ll = _wq_value(ws, plan, data, x, atol, config)
            return _wq_penalty_value(ll, rho, include_trace_penalty, negative)
        end

        function qmt_kl_divergence(
            spec::$S, rho::AbstractMatrix, f::WeightedQMTData, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
            atol::Real=1e-16, work=nothing, trrho::Union{Nothing,Real}=nothing,
            config::QMTConfig=DEFAULT_QMT_CONFIG,
        )
            ws, data, plan = _wq_prepare(spec, work, rho, f, mIdx)
            x = _wq_transform!(ws, rho, config; trrho=trrho)
            return _wq_value(ws, plan, data, x, atol, config; kl=true)
        end

        function qmt_kl_divergence_tikhonov(
            spec::$S, rho::AbstractMatrix, f::WeightedQMTData, γ::Real, prior::AbstractMatrix, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
            kwargs...,
        )
            return qmt_kl_divergence(spec, rho, f, mIdx; kwargs...) + _tikhonov_penalty(rho, prior, γ)
        end

        function qmt_kl_divergence_and_probabilities!(
            q::AbstractVector, spec::$S, rho::AbstractMatrix, f::WeightedQMTData, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
            atol::Real=1e-16, work=nothing, config::QMTConfig=DEFAULT_QMT_CONFIG,
        )
            ws, data, plan = _wq_prepare(spec, work, rho, f, mIdx)
            x = _wq_transform!(ws, rho, config)
            _wq_forward!(q, ws, plan, data, x, config)
            return _chunked_mapreduce(1:length(q), 0.0; config=config) do e
                fe = @inbounds data.wfreqs[e]
                fe * (log(fe) - log(_clamp_prob_denominator(@inbounds(q[e]), atol)))
            end
        end

        function qmt_kl_divergence_diff(
            spec::$S, rho::AbstractMatrix, f::WeightedQMTData, p::WeightedQMTData, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
            atol::Real=1e-16, work=nothing, config::QMTConfig=DEFAULT_QMT_CONFIG,
        )
            _wq_check_spec(spec, p)
            ws, P, plan = _wq_prepare(spec, work, rho, p, mIdx)
            F = mIdx === nothing ? f : qmt_weighted(f, mIdx)
            P.settings == F.settings || throw(ArgumentError("f and p must cover the same settings."))
            x = _wq_transform!(ws, rho, config)
            q = _wq_forward!(ws.qe, ws, plan, P, x, config)
            return _chunked_mapreduce(1:length(P.settings), 0.0; config=config) do i
                val = 0.0
                k = F.ptr[i]
                kend = F.ptr[i + 1]
                @inbounds for e in P.ptr[i]:(P.ptr[i + 1] - 1)
                    b = P.outcomes[e]
                    while k < kend && F.outcomes[k] < b
                        k += 1
                    end
                    (k < kend && F.outcomes[k] == b) ||
                        throw(ArgumentError("p has an outcome that f never observed."))
                    val += P.wfreqs[e] * (log(F.wfreqs[k]) - log(_clamp_prob_denominator(q[e], atol)))
                end
                val
            end
        end

        function qmt_egrad_loglikelihood!(
            G::AbstractMatrix, spec::$S, rho::AbstractMatrix, f::WeightedQMTData, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
            negative::Bool=true, atol::Real=1e-16, work=nothing,
            trrho::Union{Nothing,Real}=nothing, include_trace_penalty::Bool=true,
            config::QMTConfig=DEFAULT_QMT_CONFIG,
        )
            ws, data, plan, d = _wq_prepare(spec, work, rho, f, mIdx, G)
            _check_dense_output!(G, d)
            _wq_egrad!(G, ws, plan, data, rho, atol, trrho, negative, include_trace_penalty, config)
            return G
        end

        function qmt_egrad_loglikelihood(spec::$S, rho::AbstractMatrix, f::WeightedQMTData, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing; kwargs...)
            d = size(rho, 1)
            G = Matrix{promote_type(ComplexF64, eltype(rho))}(undef, d, d)
            return qmt_egrad_loglikelihood!(G, spec, rho, f, mIdx; kwargs...)
        end

        function qmt_value_egrad_loglikelihood!(
            G::AbstractMatrix, spec::$S, rho::AbstractMatrix, f::WeightedQMTData, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
            negative::Bool=true, atol::Real=1e-16, work=nothing,
            trrho::Union{Nothing,Real}=nothing, include_trace_penalty::Bool=true,
            config::QMTConfig=DEFAULT_QMT_CONFIG,
        )
            ws, data, plan, d = _wq_prepare(spec, work, rho, f, mIdx, G)
            _check_dense_output!(G, d)
            ll = _wq_egrad!(G, ws, plan, data, rho, atol, trrho, negative, include_trace_penalty, config)
            return _wq_penalty_value(ll, rho, include_trace_penalty, negative), G
        end

        function qmt_ehess_loglikelihood!(
            H::AbstractMatrix, spec::$S, rho::AbstractMatrix, eta::AbstractMatrix, f::WeightedQMTData, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
            negative::Bool=true, atol::Real=1e-16, work=nothing,
            trrho::Union{Nothing,Real}=nothing, config::QMTConfig=DEFAULT_QMT_CONFIG,
        )
            ws, data, plan, d = _wq_prepare(spec, work, rho, f, mIdx, eta, H)
            _check_dense_output!(H, d)
            size(eta) == (d, d) || throw(ArgumentError("eta must have size ($d, $d)."))
            x = _wq_transform!(ws, rho, config; trrho=trrho)
            _resize_vec!(ws.q, qmt_num_entries(data))
            _wq_forward!(ws.q, ws, plan, data, x, config)
            xeta = _wq_transform!(ws, eta, config)
            _wq_hess_pass!(ws, plan, data, xeta, ws.q, atol, config)
            return _wq_synthesize!(H, ws, config; scale=negative ? 1.0 : -1.0)
        end

        function qmt_ehess_loglikelihood(spec::$S, rho::AbstractMatrix, eta::AbstractMatrix, f::WeightedQMTData, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing; kwargs...)
            d = size(rho, 1)
            H = Matrix{promote_type(ComplexF64, eltype(rho), eltype(eta))}(undef, d, d)
            return qmt_ehess_loglikelihood!(H, spec, rho, eta, f, mIdx; kwargs...)
        end

        function qmt_egrad_c_loglikelihood!(
            Y::AbstractMatrix, spec::$S, rho::AbstractMatrix, f::WeightedQMTData, U::AbstractMatrix, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
            negative::Bool=true, atol::Real=1e-16, work=nothing,
            trrho::Union{Nothing,Real}=nothing, include_trace_penalty::Bool=true,
            config::QMTConfig=DEFAULT_QMT_CONFIG,
        )
            ws, data, plan, d = _wq_prepare(spec, work, rho, f, mIdx, U, Y)
            size(U, 1) == d || throw(ArgumentError("U must have size d × k."))
            _check_pauli_action_output!(Y, d, size(U, 2))
            x = _wq_transform!(ws, rho, config; trrho=trrho)
            _wq_grad_pass!(ws, plan, data, x, atol, config)
            _wq_synthesize!(ws.G, ws, config)
            return _finalize_product_c_gradient!(Y, U, ws.G, 1, negative, include_trace_penalty)
        end

        function qmt_egrad_c_loglikelihood(spec::$S, rho::AbstractMatrix, f::WeightedQMTData, U::AbstractMatrix, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing; kwargs...)
            Y = Matrix{promote_type(ComplexF64, eltype(rho), eltype(U))}(undef, size(U)...)
            return qmt_egrad_c_loglikelihood!(Y, spec, rho, f, U, mIdx; kwargs...)
        end

        qmt_rgrad_c_loglikelihood!(Y::AbstractMatrix, spec::$S, rho::AbstractMatrix, f::WeightedQMTData, U::AbstractMatrix, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing; kwargs...) =
            qmt_egrad_c_loglikelihood!(Y, spec, rho, f, U, mIdx; kwargs...)
        qmt_rgrad_c_loglikelihood(spec::$S, rho::AbstractMatrix, f::WeightedQMTData, U::AbstractMatrix, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing; kwargs...) =
            qmt_egrad_c_loglikelihood(spec, rho, f, U, mIdx; kwargs...)

        function qmt_rgrad_c_loglikelihood_tikhonov!(
            Y::AbstractMatrix, spec::$S, rho::AbstractMatrix, f::WeightedQMTData, U::AbstractMatrix,
            γ::Real, prior::AbstractMatrix, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
            negative::Bool=true, atol::Real=1e-16, work=nothing,
            trrho::Union{Nothing,Real}=nothing, config::QMTConfig=DEFAULT_QMT_CONFIG,
        )
            ws, data, plan, d = _wq_prepare(spec, work, rho, f, mIdx, U, Y)
            size(U, 1) == d || throw(ArgumentError("U must have size d × k."))
            _check_pauli_action_output!(Y, d, size(U, 2))
            x = _wq_transform!(ws, rho, config; trrho=trrho)
            _wq_grad_pass!(ws, plan, data, x, atol, config)
            _wq_synthesize!(ws.G, ws, config)
            _finalize_product_c_gradient!(Y, U, ws.G, 1, true, false)
            diff = ws.G
            @inbounds @simd for j in eachindex(rho, prior)
                diff[j] = rho[j] - prior[j]
            end
            mul!(Y, diff, U, 4 * γ, 1)
            if !negative
                @inbounds @simd for i in eachindex(Y)
                    Y[i] = -Y[i]
                end
            end
            return _project_tangent!(Y, U)
        end

        function qmt_ehess_c_loglikelihood!(
            EHess::AbstractMatrix, spec::$S, rho::AbstractMatrix, f::WeightedQMTData, U::AbstractMatrix,
            Xi::AbstractMatrix, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
            negative::Bool=true, atol::Real=1e-16, work=nothing, config::QMTConfig=DEFAULT_QMT_CONFIG,
        )
            ws, data, plan = _wq_prepare(spec, work, rho, f, mIdx, U, Xi, EHess)
            _wq_c_hessian_raw!(EHess, ws, plan, data, rho, U, Xi, atol, negative, config)
            return EHess
        end

        function qmt_ehess_c_loglikelihood(spec::$S, rho::AbstractMatrix, f::WeightedQMTData, U::AbstractMatrix, Xi::AbstractMatrix, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing; kwargs...)
            Y = Matrix{promote_type(ComplexF64, eltype(rho), eltype(U), eltype(Xi))}(undef, size(U)...)
            return qmt_ehess_c_loglikelihood!(Y, spec, rho, f, U, Xi, mIdx; kwargs...)
        end

        function qmt_rhess_c_loglikelihood!(
            Y::AbstractMatrix, spec::$S, rho::AbstractMatrix, f::WeightedQMTData, U::AbstractMatrix,
            Xi::AbstractMatrix, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
            negative::Bool=true, atol::Real=1e-16, work=nothing, config::QMTConfig=DEFAULT_QMT_CONFIG,
        )
            ws, data, plan = _wq_prepare(spec, work, rho, f, mIdx, U, Xi, Y)
            radial = _wq_c_hessian_raw!(Y, ws, plan, data, rho, U, Xi, atol, negative, config)
            _project_tangent!(Y, U)
            @inbounds @simd for i in eachindex(Y, Xi)
                Y[i] -= radial * Xi[i]
            end
            return Y
        end

        function qmt_rhess_c_loglikelihood(spec::$S, rho::AbstractMatrix, f::WeightedQMTData, U::AbstractMatrix, Xi::AbstractMatrix, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing; kwargs...)
            Y = Matrix{promote_type(ComplexF64, eltype(rho), eltype(U), eltype(Xi))}(undef, size(U)...)
            return qmt_rhess_c_loglikelihood!(Y, spec, rho, f, U, Xi, mIdx; kwargs...)
        end
    end
end

"""
    qmt_weighted_probabilities!(q, spec, rho, f; work=nothing, config=DEFAULT_QMT_CONFIG)

Weighted probabilities `q~_e = w_s Tr(E_{s,b} rho)` at every entry of `f`, in
entry order (`q` is resized). Used by the cached Hessian-vector product of
`qst_qmt_tr_cholesky` and by the KL-difference ratio test.
"""
function qmt_weighted_probabilities!(
    q::AbstractVector, spec::QMTPOVM, rho::AbstractMatrix, f::WeightedQMTData, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    work=nothing, trrho::Union{Nothing,Real}=nothing, config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    ws, data, plan = _wq_prepare(spec, work, rho, f, mIdx)
    x = _wq_transform!(ws, rho, config; trrho=trrho)
    return _wq_forward!(q, ws, plan, data, x, config)
end

"""
    qmt_weighted_ehess_cached!(H, q, eta, spec, f, mIdx=nothing; negative=true, atol=1e-16, work=nothing)

Hessian-vector product with the weighted probabilities `q` at `rho` supplied
(from `qmt_weighted_probabilities!` at the same `rho`) -- the weighted
counterpart of `qmt_ehess_loglikelihood_cached!`.
"""
function qmt_weighted_ehess_cached!(
    H::AbstractMatrix, q::AbstractVector, eta::AbstractMatrix, spec::QMTPOVM, f::WeightedQMTData, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
    negative::Bool=true, atol::Real=1e-16, work=nothing, config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    ws, data, plan, d = _wq_prepare(spec, work, eta, f, mIdx, H)
    length(q) == qmt_num_entries(data) || throw(ArgumentError("q must hold one value per data entry."))
    xeta = _wq_transform!(ws, eta, config)
    _wq_hess_pass!(ws, plan, data, xeta, q, atol, config)
    return _wq_synthesize!(H, ws, config; scale=negative ? 1.0 : -1.0)
end

"""
    qmt_weighted_kl_diff(q_den, q_num, f, spec, mIdx=nothing; atol=1e-16, work=nothing)

`KL(f, q_den) - KL(f, q_num) = sum_e f~_e log1p((q_num,e - q_den,e) / q_den,e)`
from two sets of per-entry weighted probabilities -- the cancellation-free
trust-region ratio numerator (see `qmt_kl_divergence_diff_from_x`).
"""
function qmt_weighted_kl_diff(q_den::AbstractVector, q_num::AbstractVector, f::WeightedQMTData, mIdx::Union{Nothing,AbstractVector{<:Integer}}=nothing;
                              atol::Real=1e-16, work=nothing, config::QMTConfig=DEFAULT_QMT_CONFIG)
    data = work isa WeightedQMTWorkspace ? _weighted_restrict!(work, f, mIdx) : qmt_weighted(f, mIdx)
    length(q_den) == length(q_num) == qmt_num_entries(data) ||
        throw(ArgumentError("q_den and q_num must hold one value per data entry."))
    return _chunked_mapreduce(1:length(q_den), 0.0; config=config) do e
        d = _clamp_prob_denominator(@inbounds(q_den[e]), atol)
        nn = _clamp_prob_denominator(@inbounds(q_num[e]), atol)
        @inbounds(data.wfreqs[e]) * log1p((nn - d) / d)
    end
end
