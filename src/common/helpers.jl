function add_experiment!(
    qs::StatsQST,
    name::String,
    idx::Integer,
    f::Vector{Float64},
    ρ,
    p,
    σ,
    niter,
    runtime,
    povm,
)
    Δ = ρ - σ
    q = probabilities(σ, povm)

    qs.methods[name].relEntropy[idx] = kl_divergence_diff(f, q, p)
    qs.methods[name].infidelity[idx] = infidelity(ρ, σ)
    qs.methods[name].L1[idx] = norm(Δ, 1)
    qs.methods[name].L2[idx] = norm(Δ)
    qs.methods[name].nIter[idx] = niter
    qs.methods[name].runtime[idx] = runtime

    return qs.methods[name].relEntropy[idx]
end

function add_experiment!(
    qs::StatsQST,
    name::String,
    idx::Integer,
    ρ0::Matrix{ComplexF64},
    f,
    ρ,
    p,
    σ,
    niter,
    runtime,
    povm,
)
    Δ = ρ - σ
    q = probabilities(σ, povm)

    qs.methods[name].relEntropy[idx] = kl_divergence_diff(f, q, p)
    qs.methods[name].infidelity[idx] = infidelity(ρ, σ)
    qs.methods[name].L1[idx] = norm(Δ, 1)
    qs.methods[name].L2[idx] = norm(Δ)
    qs.methods[name].nIter[idx] = niter
    qs.methods[name].runtime[idx] = runtime

    qs.methods[name].real_infidelity[idx] = infidelity(ρ0, σ)

    return qs.methods[name].relEntropy[idx]
end

function add_experiment!(
    qs::StatsQST,
    name::String,
    idx::Integer,
    f::Vector{Float64},
    ρ,
    p,
    σ,
    niter,
    runtime;
    spec = BinaryPauliPOVM(),
)
    Δ = ρ - σ

    qs.methods[name].relEntropy[idx] = _qmt_kl_diff(spec, σ, p, f)
    qs.methods[name].infidelity[idx] = infidelity(ρ, σ)
    qs.methods[name].L1[idx] = norm(Δ, 1)
    qs.methods[name].L2[idx] = norm(Δ)
    qs.methods[name].nIter[idx] = niter
    qs.methods[name].runtime[idx] = runtime

    return qs.methods[name].relEntropy[idx]
end

function add_experiment!(
    qs::StatsQST,
    name::String,
    idx::Integer,
    ρ0::Matrix{ComplexF64},
    f,
    ρ,
    p,
    σ,
    niter,
    runtime;
    spec = BinaryPauliPOVM(),
)
    Δ = ρ - σ

    qs.methods[name].relEntropy[idx] = _qmt_kl_diff(spec, σ, p, f)
    qs.methods[name].infidelity[idx] = infidelity(ρ, σ)
    qs.methods[name].L1[idx] = norm(Δ, 1)
    qs.methods[name].L2[idx] = norm(Δ)
    qs.methods[name].nIter[idx] = niter
    qs.methods[name].runtime[idx] = runtime

    qs.methods[name].real_infidelity[idx] = infidelity(ρ0, σ)

    return qs.methods[name].relEntropy[idx]
end
