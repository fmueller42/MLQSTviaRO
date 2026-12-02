_qmt_workspace(::BinaryPauliPOVM, ::Type{T}, nq::Integer) where {T} =
    PauliQMTWorkspace(T, nq)
_qmt_workspace(spec::ProductPOVM, ::Type{T}, nq::Integer) where {T} =
    ProductQMTWorkspace(T, spec, nq)

_qmt_workspaceH(::BinaryPauliPOVM, ::Type{T}, nq::Integer; aliased::Bool = false, distinct_v2::Bool = false) where {T} =
    PauliQMTWorkspaceH(T, nq; aliased = aliased, distinct_v2 = distinct_v2)
_qmt_workspaceH(spec::ProductPOVM, ::Type{T}, nq::Integer; aliased::Bool = false, distinct_v2::Bool = false) where {T} =
    ProductQMTWorkspace(T, spec, nq)

"""
    qmt_num_settings(spec, nq)

Number of measurement settings the family has on `nq` qubits: `d^2 - 1`
non-identity Pauli strings for the binary path, `settings_per_site^nq` for a
product family (`3^nq` local Pauli, `1` tetrahedral). Used to split a fixed
total shot budget evenly across settings.
"""
qmt_num_settings(::BinaryPauliPOVM, nq::Integer) = 4^nq - 1
qmt_num_settings(spec::ProductPOVM, nq::Integer) = PauliQMT.num_settings(spec, nq)

_qmt_kl(::BinaryPauliPOVM, rho, p, mIdx = nothing; work, trrho = nothing) =
    qmt_kl_divergence(rho, p, mIdx; work = work, trrho = trrho)
_qmt_kl(spec::ProductPOVM, rho, p, mIdx = nothing; work, trrho = nothing) =
    qmt_kl_divergence(spec, rho, p, mIdx; work = work)

_qmt_kl_tikhonov(::BinaryPauliPOVM, rho, p, mIdx, γ, prior; work) =
    qmt_kl_divergence_tikhonov(rho, p, mIdx, γ, prior; work = work)
_qmt_kl_tikhonov(spec::ProductPOVM, rho, p, mIdx, γ, prior; work) =
    qmt_kl_divergence_tikhonov(spec, rho, p, γ, prior, mIdx; work = work)

_qmt_kl_diff(::BinaryPauliPOVM, rho, f, p, mIdx = nothing; work = nothing) =
    qmt_kl_divergence_diff(rho, f, p; work = work)
_qmt_kl_diff(spec::ProductPOVM, rho, f, p, mIdx = nothing; work = nothing) =
    qmt_kl_divergence_diff(spec, rho, f, p, mIdx; work = work)

_qmt_egrad!(::BinaryPauliPOVM, G, rho, p; work) =
    qmt_egrad_loglikelihood!(G, rho, p; work = work)
_qmt_egrad!(spec::ProductPOVM, G, rho, p; work) =
    qmt_egrad_loglikelihood!(G, spec, rho, p; work = work)

_qmt_ehess!(::BinaryPauliPOVM, H, rho, η, p; work) =
    qmt_ehess_loglikelihood!(H, rho, η, p; work = work)
_qmt_ehess!(spec::ProductPOVM, H, rho, η, p; work) =
    qmt_ehess_loglikelihood!(H, spec, rho, η, p; work = work)

_qmt_ehess_cached!(::BinaryPauliPOVM, H, x, trv, rho, η, p, n; work) =
    qmt_ehess_loglikelihood_cached!(H, x, trv, η, p, n; work = work)
_qmt_ehess_cached!(spec::ProductPOVM, H, x, trv, rho, η, p, n; work) =
    qmt_ehess_loglikelihood!(H, spec, rho, η, p; work = work)

function _qmt_ehess_x!(::BinaryPauliPOVM, x, rho, n; work)
    PauliQMT._pauli_expectations!(x, rho, work.shuffle, n)
    return real(PauliQMT._realtrace(rho))
end
_qmt_ehess_x!(::ProductPOVM, x, rho, n; work) = nothing

_qmt_ehess_x_buffer(::BinaryPauliPOVM, ::Type{T}, n::Integer) where {T} = Vector{T}(undef, 4^n)
_qmt_ehess_x_buffer(::ProductPOVM, ::Type{T}, n::Integer) where {T} = T[]

_qmt_kl_diff_from_x(::BinaryPauliPOVM, x_den, trv_den, x_num, trv_num, p, n, ll_den, ll_num) =
    qmt_kl_divergence_diff_from_x(x_den, trv_den, x_num, trv_num, p, n)
_qmt_kl_diff_from_x(::ProductPOVM, x_den, trv_den, x_num, trv_num, p, n, ll_den, ll_num) =
    ll_den - ll_num

_qmt_egrad_c!(::BinaryPauliPOVM, Y, rho, p, u, mIdx = nothing; work, trrho = nothing) =
    qmt_egrad_c_loglikelihood!(Y, rho, p, u, mIdx; work = work, trrho = trrho)
_qmt_egrad_c!(spec::ProductPOVM, Y, rho, p, u, mIdx = nothing; work, trrho = nothing) =
    qmt_egrad_c_loglikelihood!(Y, spec, rho, p, u, mIdx; work = work)

_qmt_rgrad_c!(::BinaryPauliPOVM, Y, rho, p, u, mIdx = nothing; work, trrho = nothing) =
    qmt_rgrad_c_loglikelihood!(Y, rho, p, u, mIdx; work = work, trrho = trrho)
_qmt_rgrad_c!(spec::ProductPOVM, Y, rho, p, u, mIdx = nothing; work, trrho = nothing) =
    qmt_rgrad_c_loglikelihood!(Y, spec, rho, p, u, mIdx; work = work)

_qmt_rgrad_c_tikhonov!(::BinaryPauliPOVM, Y, rho, p, u, mIdx, γ, prior; work) =
    qmt_rgrad_c_loglikelihood_tikhonov!(Y, rho, p, u, mIdx, γ, prior; work = work)
_qmt_rgrad_c_tikhonov!(spec::ProductPOVM, Y, rho, p, u, mIdx, γ, prior; work) =
    qmt_rgrad_c_loglikelihood_tikhonov!(Y, spec, rho, p, u, γ, prior, mIdx; work = work)

_qmt_sphere_cache(::BinaryPauliPOVM, ::Type{T}, n::Integer, kU::Integer) where {T} =
    PauliQMTSphereCache(T, n, kU)
_qmt_sphere_cache(spec::ProductPOVM, ::Type{T}, n::Integer, kU::Integer) where {T} =
    ProductQMTSphereCache(T, spec, n, kU)

_qmt_transform_buffer(::BinaryPauliPOVM, ::Type{T}, n::Integer) where {T} =
    Vector{T}(undef, 4^n)
_qmt_transform_buffer(spec::ProductPOVM, ::Type{T}, n::Integer) where {T} =
    Vector{real(T)}(undef, PauliQMT.num_outcomes(spec, n))

_qmt_update_cache!(::BinaryPauliPOVM, cache, rho, p, u, mIdx = nothing; work) =
    qmt_update_sphere_cache!(cache, rho, p, u; work = work)
_qmt_update_cache!(spec::ProductPOVM, cache, rho, p, u, mIdx = nothing; work) =
    qmt_update_sphere_cache!(cache, rho, p, u, mIdx; work = work)

function _qmt_kl_and_transform!(::BinaryPauliPOVM, buf, rho, p, mIdx = nothing; work)
    return qmt_kl_divergence_and_transform!(buf, rho, p; work = work)
end

function _qmt_kl_and_transform!(spec::ProductPOVM, buf, rho, p, mIdx = nothing; work)
    kl = qmt_kl_divergence_and_probabilities!(buf, spec, rho, p, mIdx; work = work)
    return kl, nothing
end

_qmt_update_cache_from_transform!(::BinaryPauliPOVM, cache, buf, aux, p, u, mIdx = nothing; work) =
    qmt_update_sphere_cache_from_x!(cache, buf, aux, p, u; work = work)
_qmt_update_cache_from_transform!(
    spec::ProductPOVM, cache, buf, aux, p, u, mIdx = nothing; work,
) = qmt_update_sphere_cache_from_q!(cache, buf, p, u, mIdx; work = work)

"""
    qmt_multinomial_noise(rng, spec, p, N, nq)

Multinomially resample `N` shots per measurement *setting* and return relative
frequencies in the same layout as `p`.
"""
qmt_multinomial_noise(rng::AbstractRNG, ::BinaryPauliPOVM, p, N::Integer, nq::Integer) =
    multinomial_noise(rng, p, Int(N))

function qmt_multinomial_noise(
    rng::AbstractRNG, spec::ProductPOVM, p, N::Integer, nq::Integer,
)
    perm = flat_outcome_permutation(spec, nq)

    outcomes = spec.outcomes_per_site^nq
    settings = spec.settings_per_site^nq

    pflat = reshape(Vector{Float64}(real.(vec(p))[perm]), outcomes, settings)
    fflat = similar(pflat)

    @views for j in 1:settings
        col = pflat[:, j]
        col ./= sum(col)
        fflat[:, j] .= rand(rng, Multinomial(Int(N), col)) ./ N
    end

    return product_frequencies_from_flat(spec, nq, vec(fflat))
end

"""
    QMTData

Measurement data a `qst_qmt_*` solver accepts: dense frequencies in the
family's layout (`2 x 4^n` binary Pauli, length-`K^n` product) or
`WeightedQMTData` from `qmt_weighted`.
"""
const QMTData = Union{AbstractVecOrMat{Float64},WeightedQMTData}

_qmt_workspace(spec::QMTPOVM, ::Type{T}, nq::Integer, p) where {T} = _qmt_workspace(spec, T, nq)
_qmt_workspace(spec::QMTPOVM, ::Type{T}, nq::Integer, ::WeightedQMTData) where {T} =
    WeightedQMTWorkspace(T, nq)

_qmt_workspaceH(spec::QMTPOVM, ::Type{T}, nq::Integer, p; kwargs...) where {T} = _qmt_workspaceH(spec, T, nq; kwargs...)
_qmt_workspaceH(spec::QMTPOVM, ::Type{T}, nq::Integer, ::WeightedQMTData; kwargs...) where {T} =
    WeightedQMTWorkspace(T, nq)

_qmt_sphere_cache(spec::QMTPOVM, ::Type{T}, n::Integer, kU::Integer, p) where {T} = _qmt_sphere_cache(spec, T, n, kU)
_qmt_sphere_cache(spec::QMTPOVM, ::Type{T}, n::Integer, kU::Integer, ::WeightedQMTData) where {T} =
    WeightedQMTSphereCache(T, spec, n, kU)

_qmt_transform_buffer(spec::QMTPOVM, ::Type{T}, n::Integer, p) where {T} = _qmt_transform_buffer(spec, T, n)
_qmt_transform_buffer(spec::QMTPOVM, ::Type{T}, n::Integer, ::WeightedQMTData) where {T} = Float64[]

_qmt_ehess_x_buffer(spec::QMTPOVM, ::Type{T}, n::Integer, p) where {T} = _qmt_ehess_x_buffer(spec, T, n)
_qmt_ehess_x_buffer(spec::QMTPOVM, ::Type{T}, n::Integer, ::WeightedQMTData) where {T} = Float64[]

_qmt_ehess_x!(spec::QMTPOVM, x, rho, n, p; work) = _qmt_ehess_x!(spec, x, rho, n; work = work)
function _qmt_ehess_x!(spec::QMTPOVM, x, rho, n, p::WeightedQMTData; work)
    qmt_weighted_probabilities!(x, spec, rho, p; work = work)
    return real(PauliQMT._realtrace(rho))
end

_qmt_tikhonov_cache(spec::QMTPOVM, ::Type{T}, n, k, mIdx, γ, prior, p) where {T} =
    TikhonovSphereCache(spec, T, n, k, mIdx, γ, prior)
_qmt_tikhonov_cache(spec::QMTPOVM, ::Type{T}, n, k, mIdx, γ, prior, p::WeightedQMTData) where {T} =
    TikhonovSphereCache(spec, T, n, k, mIdx, γ, prior, p)

for S in (:BinaryPauliPOVM, :ProductPOVM)
    @eval begin
        _qmt_kl(spec::$S, rho, p::WeightedQMTData, mIdx = nothing; work, trrho = nothing) =
            qmt_kl_divergence(spec, rho, p, mIdx; work = work, trrho = trrho)
        _qmt_kl_tikhonov(spec::$S, rho, p::WeightedQMTData, mIdx, γ, prior; work) =
            qmt_kl_divergence_tikhonov(spec, rho, p, γ, prior, mIdx; work = work)
        _qmt_kl_diff(spec::$S, rho, f::WeightedQMTData, p::WeightedQMTData, mIdx = nothing; work = nothing) =
            qmt_kl_divergence_diff(spec, rho, f, p, mIdx; work = work)

        _qmt_egrad!(spec::$S, G, rho, p::WeightedQMTData; work) =
            qmt_egrad_loglikelihood!(G, spec, rho, p; work = work)
        _qmt_ehess!(spec::$S, H, rho, η, p::WeightedQMTData; work) =
            qmt_ehess_loglikelihood!(H, spec, rho, η, p; work = work)
        _qmt_ehess_cached!(spec::$S, H, x, trv, rho, η, p::WeightedQMTData, n; work) =
            qmt_weighted_ehess_cached!(H, x, η, spec, p; work = work)
        _qmt_kl_diff_from_x(spec::$S, x_den, trv_den, x_num, trv_num, p::WeightedQMTData, n, ll_den, ll_num) =
            qmt_weighted_kl_diff(x_den, x_num, p)

        _qmt_egrad_c!(spec::$S, Y, rho, p::WeightedQMTData, u, mIdx = nothing; work, trrho = nothing) =
            qmt_egrad_c_loglikelihood!(Y, spec, rho, p, u, mIdx; work = work, trrho = trrho)
        _qmt_rgrad_c!(spec::$S, Y, rho, p::WeightedQMTData, u, mIdx = nothing; work, trrho = nothing) =
            qmt_rgrad_c_loglikelihood!(Y, spec, rho, p, u, mIdx; work = work, trrho = trrho)
        _qmt_rgrad_c_tikhonov!(spec::$S, Y, rho, p::WeightedQMTData, u, mIdx, γ, prior; work) =
            qmt_rgrad_c_loglikelihood_tikhonov!(Y, spec, rho, p, u, γ, prior, mIdx; work = work)

        _qmt_update_cache!(spec::$S, cache, rho, p::WeightedQMTData, u, mIdx = nothing; work) =
            qmt_update_sphere_cache!(cache, rho, p, u, mIdx; work = work)
        function _qmt_kl_and_transform!(spec::$S, buf, rho, p::WeightedQMTData, mIdx = nothing; work)
            kl = qmt_kl_divergence_and_probabilities!(buf, spec, rho, p, mIdx; work = work)
            return kl, nothing
        end
        _qmt_update_cache_from_transform!(spec::$S, cache, buf, aux, p::WeightedQMTData, u, mIdx = nothing; work) =
            qmt_update_sphere_cache_from_q!(cache, buf, p, u, mIdx; work = work)
    end
end

qmt_num_settings(data::WeightedQMTData) = length(data.settings)

function _qmt_weighted_ls_system(data::WeightedQMTData)
    y = Float64[]
    Ms = Matrix{ComplexF64}[]
    for (i, s) in enumerate(data.settings)
        Es = qmt_setting_effects(data.spec, data.n, s)
        sw = sqrt(data.weights[i])
        f = zeros(length(Es))
        for e in data.ptr[i]:(data.ptr[i + 1] - 1)
            f[Int(data.outcomes[e]) + 1] = data.wfreqs[e] / data.weights[i]
        end
        for b in eachindex(Es)
            push!(Ms, sw .* Es[b])
            push!(y, sw * f[b])
        end
    end
    return y, Ms
end
