using QST
using LinearAlgebra
using Random
using JLD2
using Printf

VERSION.major == 1 && VERSION.minor == 13 ||
    @warn "data/states was generated with Julia 1.13; Julia $VERSION may not reproduce it."

# random seed
seed = 42537
const SEED_TRUE_STATE  = seed + 10_000

nSample = 60;
nBins = 10;

histogram = [3, 4, 5, 6, 6, 6, 6, 7, 8, 9];

nSample_hq = 15;
nBins_hq = 5;
histogram_hq = [3, 3, 3, 3, 3];

nSample_shq = 3;
nBins_shq = 3;
histogram_shq = [1, 1, 1];

data_root = "data/states";

function create_fname(nq::Int, k::Int)
    return joinpath(data_root, "states_nq$(@sprintf("%02d", nq))_$(@sprintf("%02d", k)).jld2")
end

function create_tmp_fname(nq::Int, k::Int)
    return joinpath(data_root, "states_nq$(@sprintf("%02d", nq))_$(@sprintf("%02d", k)).tmp.jld2")
end

function def_bins(nq::Int, nBins::Int)
    d = 2^nq
    min_p = 1 / d
    max_p = 1

    delta_p = max_p - min_p
    dp = delta_p / nBins

    return (min=min_p, delta=dp)
end

function get_bin(nq::Int, bins, p)
    p_norm = clamp(p, 0, 1) - bins.min
    return Int(ceil(p_norm / bins.delta))
end

function save_tmp_state(nq::Int, k::Int, psi::AbstractVector)
    rho = psi * psi'
    purity::Float64 = 1.0
    entropy::Float64 = 0.0

    @save create_tmp_fname(nq, k) rho purity entropy
end

function save_tmp_state(nq::Int, k::Int, rho::AbstractMatrix, info)
    purity = info.purity
    entropy = -sum(@. info.eigenvalues * log(clamp(info.eigenvalues, 1e-16, Inf)))

    @save create_tmp_fname(nq, k) rho purity entropy
end


for nq in 1:9
    d = 2^nq
    k::Int = 1
    counter = 1

    history = []

    alphas, alpha_probs = dirichlet_alpha_distribution(d, αmin = 0.0)

    bins = def_bins(nq, nBins)
    target = copy(histogram)


    # create 3 pure states
    for _ in 1:3
        rng_true_state  = MersenneTwister(SEED_TRUE_STATE  + counter)
        counter += 1

        psi = randn(rng_true_state, ComplexF64, d)
        psi /= norm(psi)

        save_tmp_state(nq, k, psi)
        push!(history, (k, 1.0))
        k += 1
        target[nBins] -= 1
        println(target)
    end

    while sum(target) != 0
        rng_true_state  = MersenneTwister(SEED_TRUE_STATE  + counter)
        counter += 1

        ρ, info = random_dirichlet_state(
            rng_true_state,
            d;
            alphas = alphas,
            alpha_probs = alpha_probs,
            )

        bin = get_bin(nq, bins, info.purity)

        if target[bin] > 0
            save_tmp_state(nq, k, ρ, info)
            push!(history, (k, info.purity))
            k += 1
            target[bin] -= 1
            println(target)
        end
    end

    sort!(history, by=x -> x[2])

    for j in eachindex(history)
        mv(create_tmp_fname(nq, history[j][1]), create_fname(nq, j); force=true)
    end
end

for nq in 10:12
    d = 2^nq
    k::Int = 1
    counter = 1

    history = []

    alphas, alpha_probs = dirichlet_alpha_distribution(d, αmin = 0.0)

    bins = def_bins(nq, nBins_hq)
    target = copy(histogram_hq)


    # create 3 pure states
    for _ in 1:3
        rng_true_state  = MersenneTwister(SEED_TRUE_STATE  + counter)
        counter += 1

        psi = randn(rng_true_state, ComplexF64, d)
        psi /= norm(psi)

        save_tmp_state(nq, k, psi)
        push!(history, (k, 1.0))
        k += 1
        target[nBins_hq] -= 1
        println(target)
    end

    while sum(target) != 0
        rng_true_state  = MersenneTwister(SEED_TRUE_STATE  + counter)
        counter += 1

        ρ, info = random_dirichlet_state(
            rng_true_state,
            d;
            alphas = alphas,
            alpha_probs = alpha_probs,
            )

        bin = get_bin(nq, bins, info.purity)

        if target[bin] > 0
            save_tmp_state(nq, k, ρ, info)
            push!(history, (k, info.purity))
            k += 1
            target[bin] -= 1
            println(target)
        end
    end

    sort!(history, by=x -> x[2])

    for j in eachindex(history)
        mv(create_tmp_fname(nq, history[j][1]), create_fname(nq, j); force=true)
    end
end

for nq in 13:13
    d = 2^nq
    k::Int = 1
    counter = 1

    history = []

    alphas, alpha_probs = dirichlet_alpha_distribution(d, αmin = 0.0)

    bins = def_bins(nq, nBins_shq)
    target = copy(histogram_shq)


    # create 1 pure states
    for _ in 1:1
        rng_true_state  = MersenneTwister(SEED_TRUE_STATE  + counter)
        counter += 1

        psi = randn(rng_true_state, ComplexF64, d)
        psi /= norm(psi)

        save_tmp_state(nq, k, psi)
        push!(history, (k, 1.0))
        k += 1
        target[nBins_shq] -= 1
        println(target)
    end

    while sum(target) != 0
        rng_true_state  = MersenneTwister(SEED_TRUE_STATE  + counter)
        counter += 1

        ρ, info = random_dirichlet_state(
            rng_true_state,
            d;
            alphas = alphas,
            alpha_probs = alpha_probs,
            )

        bin = get_bin(nq, bins, info.purity)

        if target[bin] > 0
            save_tmp_state(nq, k, ρ, info)
            push!(history, (k, info.purity))
            k += 1
            target[bin] -= 1
            println(target)
        end
    end

    sort!(history, by=x -> x[2])

    for j in eachindex(history)
        mv(create_tmp_fname(nq, history[j][1]), create_fname(nq, j); force=true)
    end
end


