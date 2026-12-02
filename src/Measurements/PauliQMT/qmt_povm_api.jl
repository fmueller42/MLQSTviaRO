_binary_midx(::Nothing) = nothing
_binary_midx(mIdx::AbstractVector{Int}) = mIdx
_binary_midx(mIdx::AbstractVector{<:Integer}) = collect(Int, mIdx)
_binary_midx_full(::Nothing, n::Integer) = 2:_M_from_n(n)
_binary_midx_full(mIdx, n::Integer) = _binary_midx(mIdx)

function _binary_no_midx(mIdx, name::AbstractString)
    mIdx === nothing || throw(ArgumentError(
        "$name: the dense binary-Pauli kernel has no setting restriction; pass " *
        "mIdx = nothing, or restrict through qmt_weighted(BinaryPauliPOVM(), p; mIdx = mIdx).",
    ))
    return nothing
end

qmt_probabilities(::BinaryPauliPOVM, rho::AbstractMatrix; kwargs...) =
    qmt_probabilities(rho; kwargs...)
qmt_probabilities(::BinaryPauliPOVM, rho::AbstractMatrix, mIdx::AbstractVector{<:Integer}; kwargs...) =
    qmt_probabilities(rho, mIdx; kwargs...)
qmt_probabilities!(p::AbstractMatrix, ::BinaryPauliPOVM, rho::AbstractMatrix; kwargs...) =
    qmt_probabilities!(p, rho; kwargs...)

function qmt_loglikelihood(::BinaryPauliPOVM, rho::AbstractMatrix, f, mIdx=nothing; kwargs...)
    _binary_no_midx(mIdx, "qmt_loglikelihood")
    return qmt_loglikelihood(rho, f; kwargs...)
end

qmt_kl_divergence(::BinaryPauliPOVM, rho::AbstractMatrix, f, mIdx=nothing; kwargs...) =
    qmt_kl_divergence(rho, f, _binary_midx(mIdx); kwargs...)

function qmt_kl_divergence_tikhonov(
    ::BinaryPauliPOVM, rho::AbstractMatrix, f, γ::Real, prior::AbstractMatrix, mIdx=nothing; kwargs...,
)
    _, n = _check_square_power2(rho; name="rho")
    return qmt_kl_divergence_tikhonov(rho, f, _binary_midx_full(mIdx, n), γ, prior; kwargs...)
end

qmt_kl_divergence_diff(::BinaryPauliPOVM, rho::AbstractMatrix, f, p, mIdx=nothing; kwargs...) =
    qmt_kl_divergence_diff(rho, f, p; kwargs...)

function qmt_egrad_loglikelihood!(
    G::AbstractMatrix,
    ::BinaryPauliPOVM,
    rho::AbstractMatrix,
    f,
    mIdx=nothing;
    negative::Bool=true,
    atol::Real=1e-16,
    work::Union{Nothing,AbstractPauliQMTWorkspace}=nothing,
    trrho::Union{Nothing,Real}=nothing,
    include_trace_penalty::Bool=true,
    config::QMTConfig=DEFAULT_QMT_CONFIG,
)
    mIdx === nothing && return qmt_egrad_loglikelihood!(
        G, rho, f;
        negative=negative, atol=atol, work=work, trrho=trrho,
        include_trace_penalty=include_trace_penalty, config=config,
    )

    d, n = _check_square_power2(rho; name="rho")
    _check_dense_output!(G, d)

    Tout = promote_type(ComplexF64, eltype(rho), eltype(f), eltype(G))
    localwork = _get_workspace(work, Tout, n)

    cI, n, d, pnorm = _gradient_coefficients!(
        localwork.c, rho, f, _binary_midx(mIdx);
        atol=atol, work=localwork, trrho=trrho, config=config,
    )

    return _synthesize_scaled_gradient!(
        G, localwork.c, n, d, cI, pnorm, negative, include_trace_penalty, localwork, config,
    )
end

function qmt_egrad_loglikelihood(spec::BinaryPauliPOVM, rho::AbstractMatrix, f, mIdx=nothing; kwargs...)
    d, n = _check_square_power2(rho; name="rho")
    Tout = promote_type(ComplexF64, eltype(rho), eltype(f))
    G = Matrix{Tout}(undef, d, d)
    return qmt_egrad_loglikelihood!(G, spec, rho, f, mIdx; work=PauliQMTWorkspace(Tout, n), kwargs...)
end

function qmt_value_egrad_loglikelihood!(G::AbstractMatrix, ::BinaryPauliPOVM, rho::AbstractMatrix, f, mIdx=nothing; kwargs...)
    _binary_no_midx(mIdx, "qmt_value_egrad_loglikelihood!")
    return qmt_value_egrad_loglikelihood!(G, rho, f; kwargs...)
end

function qmt_ehess_loglikelihood!(H::AbstractMatrix, ::BinaryPauliPOVM, rho::AbstractMatrix, eta::AbstractMatrix, f, mIdx=nothing; kwargs...)
    _binary_no_midx(mIdx, "qmt_ehess_loglikelihood!")
    return qmt_ehess_loglikelihood!(H, rho, eta, f; kwargs...)
end

function qmt_ehess_loglikelihood(::BinaryPauliPOVM, rho::AbstractMatrix, eta::AbstractMatrix, f, mIdx=nothing; kwargs...)
    _binary_no_midx(mIdx, "qmt_ehess_loglikelihood")
    return qmt_ehess_loglikelihood(rho, eta, f; kwargs...)
end

qmt_egrad_c_loglikelihood!(Y::AbstractMatrix, ::BinaryPauliPOVM, rho::AbstractMatrix, f, U::AbstractMatrix, mIdx=nothing; kwargs...) =
    qmt_egrad_c_loglikelihood!(Y, rho, f, U, _binary_midx(mIdx); kwargs...)
qmt_egrad_c_loglikelihood(::BinaryPauliPOVM, rho::AbstractMatrix, f, U::AbstractMatrix, mIdx=nothing; kwargs...) =
    qmt_egrad_c_loglikelihood(rho, f, U, _binary_midx(mIdx); kwargs...)
qmt_rgrad_c_loglikelihood!(Y::AbstractMatrix, ::BinaryPauliPOVM, rho::AbstractMatrix, f, U::AbstractMatrix, mIdx=nothing; kwargs...) =
    qmt_rgrad_c_loglikelihood!(Y, rho, f, U, _binary_midx(mIdx); kwargs...)
qmt_rgrad_c_loglikelihood(::BinaryPauliPOVM, rho::AbstractMatrix, f, U::AbstractMatrix, mIdx=nothing; kwargs...) =
    qmt_rgrad_c_loglikelihood(rho, f, U, _binary_midx(mIdx); kwargs...)

function qmt_rgrad_c_loglikelihood_tikhonov!(
    Y::AbstractMatrix, ::BinaryPauliPOVM, rho::AbstractMatrix, f, U::AbstractMatrix,
    γ::Real, prior::AbstractMatrix, mIdx=nothing; kwargs...,
)
    _, n = _check_square_power2(rho; name="rho")
    return qmt_rgrad_c_loglikelihood_tikhonov!(Y, rho, f, U, _binary_midx_full(mIdx, n), γ, prior; kwargs...)
end

for name in (:qmt_ehess_c_loglikelihood!, :qmt_rhess_c_loglikelihood!)
    @eval function $name(Y::AbstractMatrix, ::BinaryPauliPOVM, rho::AbstractMatrix, f, U::AbstractMatrix, Xi::AbstractMatrix, mIdx=nothing; kwargs...)
        _binary_no_midx(mIdx, $(string(name)))
        return $name(Y, rho, f, U, Xi; kwargs...)
    end
end

for name in (:qmt_ehess_c_loglikelihood, :qmt_rhess_c_loglikelihood)
    @eval function $name(::BinaryPauliPOVM, rho::AbstractMatrix, f, U::AbstractMatrix, Xi::AbstractMatrix, mIdx=nothing; kwargs...)
        _binary_no_midx(mIdx, $(string(name)))
        return $name(rho, f, U, Xi; kwargs...)
    end
end
