#!/usr/bin/env julia

using QST
using LinearAlgebra
using Printf
using Random
using JLD2
using Dates

Base.@kwdef struct SolverOptions
    kmax::Int         = 10_000
    mmax::Int         = 10
    g_tol::Float64    = 1e-14
    f_reltol::Float64 = 0.0
    f_abstol::Float64 = -Inf
end

warmup_options(o::SolverOptions) = SolverOptions(
    kmax = 2, mmax = 2, g_tol = 1e-6,
    f_reltol = o.f_reltol, f_abstol = o.f_abstol,
)

const DEFAULT_LAMBDAS = [1e-2, 5e-4, 1e-5]

Base.@kwdef struct TikhonovConfig
    nq::Int
    nSample::Int
    nStates::Int
    output_root::String      = "data"
    random_prior::Bool       = false
    lambdas::Vector{Float64} = copy(DEFAULT_LAMBDAS)
    seed::Int                = 42_537
    ϵ_true::Float64          = 0.0
    ϵ_init::Float64          = 0.0
    kmax::Int                = 10_000
    mmax::Int                = 10
    g_tol::Float64           = 1e-14
    save_states::Bool        = false
end

dimension(cfg::TikhonovConfig) = 2^cfg.nq
prior_tag(cfg::TikhonovConfig) = cfg.random_prior ? "randomprior" : "maxmixedprior"
solver_options(cfg::TikhonovConfig) =
    SolverOptions(kmax = cfg.kmax, mmax = cfg.mmax, g_tol = cfg.g_tol)

seed_true_state(cfg, state_idx) = cfg.seed + 10_000 + state_idx
seed_prior_state(cfg, state_idx) = cfg.seed + 50_000 + state_idx
seed_init_state(cfg, state_idx, sample_idx) =
    cfg.seed + 20_000 + (state_idx - 1) * cfg.nSample + sample_idx

"""
config_namedtuple(cfg)
"""
function config_namedtuple(cfg::TikhonovConfig)
    fields = fieldnames(TikhonovConfig)
    base = NamedTuple{fields}(map(f -> getfield(cfg, f), fields))
    return merge(base, (
            d                     = dimension(cfg),
            prior_tag             = prior_tag(cfg),
            tikhonov_lambda       = cfg.lambdas,
            probability_model     = "exact Born probabilities",
            initial_state_policy  = "different deterministic initial states for fixed target and prior",
            compared_methods      = ("tikhonov", "unregularized"),
            solver                = "qst_qmt_tr_sphere_tikhonov (TRSO); unregularized = same solver at γ = 0",
            warm_start_policy     = "each λ starts from the Hermitian square root of the previous λ's estimate",
            pair_infidelity_policy = (
                tikhonov = "all pairs of Tikhonov reconstructions for each fixed target and prior",
                unregularized = "all pairs of unregularized reconstructions for each fixed target and prior",
                cross = "all Tikhonov-unregularized reconstruction pairs for each fixed target and prior",
            ),
            seed_offsets = (true_state = 10_000, prior_state = 50_000, init_state = 20_000),
            julia_version = string(VERSION),
            started_at    = string(now()),
        ))
end

const USAGE = """
    Usage:
    julia qst_qmt_tikhonov.jl <nq> <nSample> <nStates> [options]

    Arguments:
    nq                  Number of qubits (Int)
    nSample             Number of initial-state samples per target (Int)
    nStates             Number of target states (Int)

    Options:
    -o, --outdir DIR       Output folder                    (default: data)
    --random-prior [B] Random prior state                (default: false)
    --maxmixed-prior   Maximally mixed prior state        (default)
    --lambda L,...     Tikhonov regularization strengths, swept in order and
                       warm-started from each other        (default: $(join(DEFAULT_LAMBDAS, ",")))
    --seed S           Master seed                          (default: 42537)
    --eps-true X       Depolarizing noise, target state     (default: 0.0)
    --eps-init X       Depolarizing noise, prior state       (default: 0.0)
    --kmax K           Iteration budget                      (default: 10000)
    --mmax M           L-BFGS memory; ignored by the TRSO solver,
                       accepted for CLI compatibility        (default: 10)
    --save-states      Store target/prior/initial/reconstructed density
                       matrices, not just their derived statistics. Costs
                       d^2 * 16 bytes per matrix, times
                       nStates * (1 + nSample * (1 + nLambda)).
    --no-save-states   Do not store them (default -- this driver targets
                       large nq, where that cost adds up
                       fast).
    -h, --help             Show this message

    Examples:
    julia qst_qmt_tikhonov.jl 6 20 10
    julia qst_qmt_tikhonov.jl 8 10 5 --random-prior --lambda 1e-2,1e-4
    julia qst_qmt_tikhonov.jl 10 5 5 --save-states -o results
    """

die(msg) = (println(stderr, "error: ", msg); println(stderr); println(stderr, USAGE); exit(1))

function parse_bool_arg(s::AbstractString)
    t = lowercase(strip(s))
    t in ("true", "t", "1", "yes", "y", "sampled", "sample") && return true
    t in ("false", "f", "0", "no", "n", "exact")             && return false
    die("could not parse Boolean argument: $s")
end

function parse_int_arg(s::AbstractString, name)
    v = tryparse(Float64, s)
    (v === nothing || !isinteger(v)) && die("$name expects an integer, got: $s")
    return Int(v)
end

function parse_float_arg(s::AbstractString, name)
    v = tryparse(Float64, s)
    v === nothing && die("$name expects a real number, got: $s")
    return v
end

function parse_floats_arg(s::AbstractString, name)
    parts = [String(strip(x)) for x in split(s, ",") if !isempty(strip(x))]
    isempty(parts) && die("$name expects at least one comma-separated value")
    return [parse_float_arg(x, name) for x in parts]
end

function parse_args(args)::TikhonovConfig
    ("--help" in args || "-h" in args) && (println(USAGE); exit(0))
    length(args) < 3 && die("missing positional arguments")

    nq      = parse_int_arg(args[1], "nq")
    nSample = parse_int_arg(args[2], "nSample")
    nStates = parse_int_arg(args[3], "nStates")
    nq      > 0 || die("nq must be positive")
    nSample > 0 || die("nSample must be positive")
    nStates > 0 || die("nStates must be positive")

    kw = Dict{Symbol,Any}()
    need(i, flag) = i <= length(args) || die("missing argument after $flag")

    i = 4
    while i <= length(args)
        arg = args[i]
        if arg in ("--outdir", "-o")
            need(i + 1, arg); kw[:output_root] = args[i + 1]; i += 2

        elseif arg == "--random-prior"
            if i < length(args) && !startswith(args[i + 1], "-")
                kw[:random_prior] = parse_bool_arg(args[i + 1]); i += 2
            else
                kw[:random_prior] = true; i += 1
            end

        elseif arg == "--maxmixed-prior"
            kw[:random_prior] = false; i += 1

        elseif arg == "--save-states"
            kw[:save_states] = true; i += 1
        elseif arg == "--no-save-states"
            kw[:save_states] = false; i += 1

        elseif arg == "--lambda"
            need(i + 1, arg); kw[:lambdas] = parse_floats_arg(args[i + 1], arg); i += 2
        elseif arg == "--seed"
            need(i + 1, arg); kw[:seed] = parse_int_arg(args[i + 1], arg); i += 2
        elseif arg == "--kmax"
            need(i + 1, arg); kw[:kmax] = parse_int_arg(args[i + 1], arg); i += 2
        elseif arg == "--mmax"
            need(i + 1, arg); kw[:mmax] = parse_int_arg(args[i + 1], arg); i += 2
        elseif arg == "--eps-true"
            need(i + 1, arg); kw[:ϵ_true] = parse_float_arg(args[i + 1], arg); i += 2
        elseif arg == "--eps-init"
            need(i + 1, arg); kw[:ϵ_init] = parse_float_arg(args[i + 1], arg); i += 2
        else
            die("unknown argument: $arg")
        end
    end

    cfg = TikhonovConfig(; nq, nSample, nStates, kw...)
    isempty(cfg.lambdas) && die("--lambda requires at least one value")
    return cfg
end

sci_tag(x) = replace(@sprintf("%.0e", x), "+" => "")

function benchmark_filename(cfg::TikhonovConfig)
    parts = ["qst_qmt_tikhonov", "trso", "nq$(cfg.nq)", "nstates$(cfg.nStates)",
        "nsample$(cfg.nSample)", prior_tag(cfg)]

    cfg.ϵ_true != 0 && push!(parts, "epsrho$(sci_tag(cfg.ϵ_true))")
    cfg.ϵ_init != 0 && push!(parts, "epsinit$(sci_tag(cfg.ϵ_init))")
    push!(parts, "seed$(cfg.seed)")

    return joinpath(cfg.output_root, join(parts, "_") * ".jld2")
end

"""
unique_filename(path)
"""
function unique_filename(path)
    isfile(path) || return path
    root, ext = splitext(path)
    stamp = Dates.format(now(), "yyyymmdd_HHMMSS")
    candidate = "$(root)_$(stamp)$(ext)"
    k = 1
    while isfile(candidate)
        candidate = "$(root)_$(stamp)_$(k)$(ext)"
        k += 1
    end
    return candidate
end

maximally_mixed(d) = Matrix{ComplexF64}(I, d, d) ./ d

"""
depolarize!(ρ, ϵ)
"""
function depolarize!(ρ::AbstractMatrix, ϵ::Real)
    ϵ == 0 && return ρ
    d = size(ρ, 1)
    ρ .*= (1 - ϵ)
    @inbounds for i in 1:d
        ρ[i, i] += ϵ / d
    end
    return ρ
end

"""
truncated_pauli_mIdx(nq)
"""
function truncated_pauli_mIdx(nq::Integer)
    d = 2^nq
    # Fix Matich wording of the paper at the moment
    # nSettings = Int(d^2 / 8)
    # return collect(shuffle(MersenneTwister(12354), 1:d^2)[1:nSettings])

    # what the figure is created with ...
    nSettings = Int(d^2 / 4)
    return collect(1:nSettings)
end

"""
symmetric_pair_infidelities(states)
"""
function symmetric_pair_infidelities(states::AbstractVector{<:AbstractMatrix})
    n = length(states)
    result = zeros(Float64, n, n)
    for i in 1:n, j in (i + 1):n
        v = Float64(real(infidelity(states[i], states[j])))
        result[i, j] = v
        result[j, i] = v
    end
    return result
end

"""
cross_pair_infidelities(states_a, states_b)
"""
function cross_pair_infidelities(states_a::AbstractVector{<:AbstractMatrix},
        states_b::AbstractVector{<:AbstractMatrix})
    result = Matrix{Float64}(undef, length(states_a), length(states_b))
    for i in eachindex(states_a), j in eachindex(states_b)
        result[i, j] = Float64(real(infidelity(states_a[i], states_b[j])))
    end
    return result
end

function generate_target(cfg::TikhonovConfig, state_idx::Int, alphas, alpha_probs)
    ρ, _ = random_dirichlet_state(MersenneTwister(seed_true_state(cfg, state_idx)),
        dimension(cfg); alphas = alphas, alpha_probs = alpha_probs)
    depolarize!(ρ, cfg.ϵ_true)
    return ρ, real(tr(ρ * ρ))
end

function generate_prior(cfg::TikhonovConfig, state_idx::Int, alphas, alpha_probs)
    if cfg.random_prior
        σ0, _ = random_dirichlet_state(MersenneTwister(seed_prior_state(cfg, state_idx)),
            dimension(cfg); alphas = alphas, alpha_probs = alpha_probs)
        depolarize!(σ0, cfg.ϵ_init)
        return σ0
    end
    σ0 = maximally_mixed(dimension(cfg))
    depolarize!(σ0, cfg.ϵ_init)
    return σ0
end

function generate_initial_states(cfg::TikhonovConfig, state_idx::Int, alphas, alpha_probs)
    d = dimension(cfg)
    states = Vector{Matrix{ComplexF64}}(undef, cfg.nSample)
    for sample_idx in 1:cfg.nSample
        rng = MersenneTwister(seed_init_state(cfg, state_idx, sample_idx))
        ρ0, _ = random_dirichlet_state(rng, d; alphas = alphas, alpha_probs = alpha_probs)
        states[sample_idx] = ρ0
    end
    return states
end

const Result = NamedTuple{
    (:initialInfidelity, :pInfidelity, :sInfidelity, :niter, :runtime),
    Tuple{Float64,Float64,Float64,Int,Float64},
}

make_result(initial_infidelity, σ, σ0, ρ, niter, runtime) = (
    initialInfidelity = Float64(initial_infidelity),
    pInfidelity        = Float64(real(infidelity(σ, σ0))),
    sInfidelity         = Float64(real(infidelity(σ, ρ))),
    niter               = Int(niter),
    runtime             = Float64(runtime),
)

"""
run_tikhonov_sweep(p, factor0, mIdx, σ0, lambdas, opts)
"""
function run_tikhonov_sweep(p, factor0, mIdx, σ0, lambdas, opts::SolverOptions)
    nLambda = length(lambdas)
    states     = Vector{Matrix{ComplexF64}}(undef, nLambda)
    relEntropy = Vector{Float64}(undef, nLambda)
    niters     = Vector{Int}(undef, nLambda)
    runtimes   = Vector{Float64}(undef, nLambda)

    u = copy(factor0)
    for (lambda_idx, λ) in enumerate(lambdas)
        timed = @timed qst_qmt_tr_sphere_tikhonov(p, copy(u), mIdx, λ, σ0;
            kmax = opts.kmax,
            g_tol = opts.g_tol, f_reltol = opts.f_reltol, f_abstol = opts.f_abstol)
        σ, niter = timed.value
        u = Matrix{ComplexF64}(sqrt(Hermitian(σ)))

        states[lambda_idx]     = Matrix{ComplexF64}(σ)
        niters[lambda_idx]     = niter
        runtimes[lambda_idx]   = timed.time
        relEntropy[lambda_idx] = Float64(qmt_kl_divergence(σ, p, mIdx))
    end

    return (; states, relEntropy, niters, runtimes,
        total_niter = sum(niters), total_runtime = sum(runtimes))
end

run_unregularized(p, factor0, mIdx, σ0, opts::SolverOptions) =
    @timed qst_qmt_tr_sphere_tikhonov(p, copy(factor0), mIdx, 0.0, σ0;
        kmax = opts.kmax, g_tol = opts.g_tol,
        f_reltol = opts.f_reltol, f_abstol = opts.f_abstol)

function print_header(cfg::TikhonovConfig, outfile)
    println("\nQST Tikhonov convergence benchmark\n===================================")
    for f in fieldnames(TikhonovConfig)
        v = getfield(cfg, f)
        @printf("%-20s = %s\n", String(f), v isa Vector ? join(v, ", ") : v)
    end
    @printf("%-20s = %s\n", "d", dimension(cfg))
    @printf("%-20s = %s\n", "outfile", outfile)
    println()
    flush(stdout)
end

function print_state_header(state_idx, nStates, purity, σ0, ρ)
    println("Target state $state_idx/$nStates")
    @printf("  purity = %.8f, prior-target infidelity = %.8e\n",
        purity, Float64(real(infidelity(σ0, ρ))))
end

function print_sample_result(; sample_idx, nSample, initial_infidelity,
        tikhonov::Result, unregularized::Result, lambdas, sweep)
    lambda_info = join(
        (@sprintf("λ=%.0e KL=%.3e (%d it., %.3fs)", lambdas[k], sweep.relEntropy[k],
            sweep.niters[k], sweep.runtimes[k]) for k in eachindex(lambdas)),
        " | ")
    @printf("  initial %3d/%3d | initial %.3e | Tikhonov %.6e (%5d it., %.3f s) | none %.6e (%5d it., %.3f s)| %s\n",
        sample_idx, nSample, initial_infidelity,
        tikhonov.sInfidelity, tikhonov.niter, tikhonov.runtime,
        unregularized.sInfidelity, unregularized.niter, unregularized.runtime,
        lambda_info)
end

function print_state_summary(nSample, lambdas, pair_tikhonov, pair_unregularized)
    nSample > 1 || return
    upper = [CartesianIndex(i, j) for i in 1:(nSample - 1) for j in (i + 1):nSample]

    mean_unreg = sum(pair_unregularized[k] for k in upper) / length(upper)
    for (lambda_idx, λ) in enumerate(lambdas)
        pm = pair_tikhonov[lambda_idx]
        mean_tik = sum(pm[k] for k in upper) / length(upper)
        @printf("  λ = %.3e | mean pair infidelity %.6e | max %.6e\n",
            λ, mean_tik, maximum(pm))
    end
    @printf("  mean pair infidelity | none %.6e\n", mean_unreg)
    @printf("  max pair infidelity | none %.6e\n", maximum(pair_unregularized))
end

function warmup!(cfg::TikhonovConfig, mIdx, σ0, opts::SolverOptions)
    println("Warm-up run...")
    ρ0 = maximally_mixed(dimension(cfg))
    p0 = qmt_probabilities(ρ0)
    factor0 = Matrix{ComplexF64}(sqrt(Hermitian(ρ0)))
    wopts = warmup_options(opts)

    run_tikhonov_sweep(p0, factor0, mIdx, σ0, cfg.lambdas[1:1], wopts)
    run_unregularized(p0, factor0, mIdx, σ0, wopts)

    println("Warm-up done.\n")
    flush(stdout)
end

"""
run_state!(cfg, state_idx, alphas, alpha_probs, mIdx, opts)
"""
function run_state!(cfg::TikhonovConfig, state_idx::Int, alphas, alpha_probs,
        mIdx, opts::SolverOptions)
    nLambda = length(cfg.lambdas)
    ρ, purity = generate_target(cfg, state_idx, alphas, alpha_probs)
    σ0 = generate_prior(cfg, state_idx, alphas, alpha_probs)
    initial_states = generate_initial_states(cfg, state_idx, alphas, alpha_probs)
    p = qmt_probabilities(ρ)

    print_state_header(state_idx, cfg.nStates, purity, σ0, ρ)

    stats_tikhonov       = Vector{Result}(undef, cfg.nSample)
    stats_unregularized  = Vector{Result}(undef, cfg.nSample)
    recon_tikhonov       = [Vector{Matrix{ComplexF64}}(undef, cfg.nSample) for _ in 1:nLambda]
    recon_unregularized  = Vector{Matrix{ComplexF64}}(undef, cfg.nSample)
    relEntropy_tikhonov  = [Vector{Float64}(undef, cfg.nSample) for _ in 1:nLambda]
    relEntropy_unreg     = Vector{Float64}(undef, cfg.nSample)
    runtime_tikhonov     = [Vector{Float64}(undef, cfg.nSample) for _ in 1:nLambda]
    niter_tikhonov       = [Vector{Int}(undef, cfg.nSample) for _ in 1:nLambda]

    for sample_idx in 1:cfg.nSample
        ρ0 = initial_states[sample_idx]
        factor0 = Matrix{ComplexF64}(sqrt(Hermitian(ρ0)))
        initial_infidelity = real(infidelity(ρ0, ρ))

        sweep = run_tikhonov_sweep(p, factor0, mIdx, σ0, cfg.lambdas, opts)
        for k in 1:nLambda
            recon_tikhonov[k][sample_idx]      = sweep.states[k]
            relEntropy_tikhonov[k][sample_idx] = sweep.relEntropy[k]
            runtime_tikhonov[k][sample_idx]    = sweep.runtimes[k]
            niter_tikhonov[k][sample_idx]      = sweep.niters[k]
        end
        stats_tikhonov[sample_idx] = make_result(initial_infidelity, sweep.states[end],
            σ0, ρ, sweep.total_niter, sweep.total_runtime)

        timed = run_unregularized(p, factor0, mIdx, σ0, opts)
        σ_unreg, niter_unreg = timed.value
        recon_unregularized[sample_idx] = Matrix{ComplexF64}(σ_unreg)
        relEntropy_unreg[sample_idx]    = Float64(qmt_kl_divergence(σ_unreg, p, mIdx))
        stats_unregularized[sample_idx] = make_result(initial_infidelity, σ_unreg,
            σ0, ρ, niter_unreg, timed.time)

        print_sample_result(sample_idx = sample_idx, nSample = cfg.nSample,
            initial_infidelity = initial_infidelity, tikhonov = stats_tikhonov[sample_idx],
            unregularized = stats_unregularized[sample_idx], lambdas = cfg.lambdas, sweep = sweep)
    end

    pair_tikhonov = [symmetric_pair_infidelities(recon_tikhonov[k]) for k in 1:nLambda]
    pair_unregularized = symmetric_pair_infidelities(recon_unregularized)
    pair_cross = [cross_pair_infidelities(recon_tikhonov[k], recon_unregularized) for k in 1:nLambda]

    print_state_summary(cfg.nSample, cfg.lambdas, pair_tikhonov, pair_unregularized)

    return (; ρ, σ0, purity, initial_states, stats_tikhonov, stats_unregularized,
        recon_tikhonov, recon_unregularized, relEntropy_tikhonov, relEntropy_unreg,
        runtime_tikhonov, niter_tikhonov, pair_tikhonov, pair_unregularized, pair_cross)
end

function main(args = ARGS)
    cfg = parse_args(args)
    mkpath(cfg.output_root)

    d = dimension(cfg)
    alphas, alpha_probs = dirichlet_alpha_distribution(d)
    mIdx = truncated_pauli_mIdx(cfg.nq)
    opts = solver_options(cfg)

    outfile = unique_filename(benchmark_filename(cfg))
    print_header(cfg, outfile)

    warmup!(cfg, mIdx, maximally_mixed(d), opts)

    qstat_tikhonov      = Vector{Vector{Result}}(undef, cfg.nStates)
    qstat_unregularized = Vector{Vector{Result}}(undef, cfg.nStates)
    purities             = Vector{Float64}(undef, cfg.nStates)

    target_states   = Matrix{ComplexF64}[]
    prior_states    = Matrix{ComplexF64}[]
    initial_states  = Vector{Matrix{ComplexF64}}[]
    recon_tikhonov  = Vector{Vector{Matrix{ComplexF64}}}[]
    recon_unreg     = Vector{Matrix{ComplexF64}}[]
    if cfg.save_states
        resize!(target_states, cfg.nStates)
        resize!(prior_states, cfg.nStates)
        resize!(initial_states, cfg.nStates)
        resize!(recon_tikhonov, cfg.nStates)
        resize!(recon_unreg, cfg.nStates)
    end

    state_relEntropy_tikhonov  = Vector{Vector{Vector{Float64}}}(undef, cfg.nStates)
    state_relEntropy_unreg     = Vector{Vector{Float64}}(undef, cfg.nStates)
    runtime_tikhonov_all       = Vector{Vector{Vector{Float64}}}(undef, cfg.nStates)
    niter_tikhonov_all         = Vector{Vector{Vector{Int}}}(undef, cfg.nStates)
    pair_infidelities_tikhonov = Vector{Vector{Matrix{Float64}}}(undef, cfg.nStates)
    pair_infidelities_unreg    = Vector{Matrix{Float64}}(undef, cfg.nStates)
    pair_infidelities_cross    = Vector{Vector{Matrix{Float64}}}(undef, cfg.nStates)

    for state_idx in 1:cfg.nStates
        r = run_state!(cfg, state_idx, alphas, alpha_probs, mIdx, opts)

        purities[state_idx]             = r.purity
        qstat_tikhonov[state_idx]       = r.stats_tikhonov
        qstat_unregularized[state_idx]  = r.stats_unregularized
        state_relEntropy_tikhonov[state_idx] = r.relEntropy_tikhonov
        state_relEntropy_unreg[state_idx]    = r.relEntropy_unreg
        runtime_tikhonov_all[state_idx] = r.runtime_tikhonov
        niter_tikhonov_all[state_idx]   = r.niter_tikhonov
        pair_infidelities_tikhonov[state_idx] = r.pair_tikhonov
        pair_infidelities_unreg[state_idx]    = r.pair_unregularized
        pair_infidelities_cross[state_idx]    = r.pair_cross

        if cfg.save_states
            target_states[state_idx]  = Matrix{ComplexF64}(r.ρ)
            prior_states[state_idx]   = Matrix{ComplexF64}(r.σ0)
            initial_states[state_idx] = [Matrix{ComplexF64}(s) for s in r.initial_states]
            recon_tikhonov[state_idx] = r.recon_tikhonov
            recon_unreg[state_idx]    = r.recon_unregularized
        end
    end

    benchmark_config = config_namedtuple(cfg)

    jldsave(outfile;
        qstat = qstat_tikhonov,
        qstat_tikhonov = qstat_tikhonov,
        qstat_unregularized = qstat_unregularized,
        purities = purities,
        target_states = target_states,
        prior_states = prior_states,
        initial_states = initial_states,
        reconstructed_states_tikhonov = recon_tikhonov,
        reconstructed_states_unregularized = recon_unreg,
        pair_infidelities_tikhonov = pair_infidelities_tikhonov,
        pair_infidelities_unregularized = pair_infidelities_unreg,
        pair_infidelities_cross = pair_infidelities_cross,
        state_relEntropy_tikhonov = state_relEntropy_tikhonov,
        runtime_tikhonov = runtime_tikhonov_all,
        niter_tikhonov_all = niter_tikhonov_all,
        state_relEntropy_unregularized = state_relEntropy_unreg,
        benchmark_config = benchmark_config)

    println("\nSaved benchmark results to:\n  $outfile")
    return outfile
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
