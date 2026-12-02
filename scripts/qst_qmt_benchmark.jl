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
    f_abs::Float64    = 1e-12
end

with_f_abs(o::SolverOptions, f_abs::Real) = SolverOptions(
    kmax     = o.kmax,
    mmax     = o.mmax,
    g_tol    = o.g_tol,
    f_reltol = o.f_reltol,
    f_abstol = o.f_abstol,
    f_abs    = f_abs,
)

with_kmax(o::SolverOptions, kmax::Integer) = SolverOptions(
    kmax     = kmax,
    mmax     = o.mmax,
    g_tol    = o.g_tol,
    f_reltol = o.f_reltol,
    f_abstol = o.f_abstol,
    f_abs    = o.f_abs,
)

const METHOD_REGISTRY = Dict{String,Function}(
    "RLB" => (f, u0, σ0, spec, o, trace) -> qst_qmt_rlbfgs(
        f, u0;
        kmax = o.kmax, mmax = o.mmax, g_tol = o.g_tol,
        f_reltol = o.f_reltol, f_abstol = o.f_abstol, f_abs = o.f_abs,
        spec = spec, trace = trace,
    ),

    "LB" => (f, u0, σ0, spec, o, trace) -> qst_qmt_lbfgs(
        f, u0;
        kmax = o.kmax, g_tol = o.g_tol,
        f_reltol = o.f_reltol, f_abstol = o.f_abstol, f_abs = o.f_abs,
        spec = spec, trace = trace,
    ),

    "TRSLB" => (f, u0, σ0, spec, o, trace) -> qst_qmt_tr_lbfgs(
        f, u0;
        kmax = o.kmax, mmax = o.mmax, g_tol = o.g_tol,
        f_reltol = o.f_reltol, f_abstol = o.f_abstol, f_abs = o.f_abs,
        spec = spec, trace = trace,
    ),

    "EHYB" => (f, u0, σ0, spec, o, trace) -> qst_qmt_tr_hybrid(
        f, σ0;
        kmax = o.kmax, g_tol = o.g_tol,
        f_reltol = o.f_reltol, f_abstol = o.f_abstol, f_abs = o.f_abs,
        spec = spec, trace = trace,
    ),

    "LHYB" => (f, u0, σ0, spec, o, trace) -> qst_qmt_tr_lhybrid(
        f, σ0;
        kmax = o.kmax, g_tol = o.g_tol,
        f_reltol = o.f_reltol, f_abstol = o.f_abstol, f_abs = o.f_abs,
        spec = spec, trace = trace,
    ),

    "SHYBO" => (f, u0, σ0, spec, o, trace) -> qst_qmt_tr_hybrid_sphere_opt(
        f, σ0;
        kmax = o.kmax, g_tol = o.g_tol,
        f_reltol = o.f_reltol, f_abstol = o.f_abstol, f_abs = o.f_abs,
        spec = spec, trace = trace,
    ),

    "CHYBO" => (f, u0, σ0, spec, o, trace) -> qst_qmt_tr_hybrid_cholesky_opt(
        f, σ0;
        kmax = o.kmax, g_tol = o.g_tol,
        f_reltol = o.f_reltol, f_abstol = o.f_abstol, f_abs = o.f_abs,
        spec = spec, trace = trace,
    ),

    "TRSO" => (f, u0, σ0, spec, o, trace) -> qst_qmt_tr_sphere_opt(
        f, u0;
        kmax = o.kmax, g_tol = o.g_tol,
        f_reltol = o.f_reltol, f_abstol = o.f_abstol, f_abs = o.f_abs,
        spec = spec, trace = trace,
    ),

    "CHOLO" => (f, u0, σ0, spec, o, trace) -> qst_qmt_tr_cholesky_opt(
        f, u0;
        kmax = o.kmax, g_tol = o.g_tol,
        f_reltol = o.f_reltol, f_abstol = o.f_abstol, f_abs = o.f_abs,
        spec = spec, trace = trace,
    ),

    "PGD" => (f, u0, σ0, spec, o, trace) -> qst_qmt_pgd(
        f, σ0;
        kmax = o.kmax, g_tol = o.g_tol,
        f_reltol = o.f_reltol, f_abstol = o.f_abstol, f_abs = o.f_abs,
        spec = spec, trace = trace,
    ),

    "SDP" => (f, u0, σ0, spec, o, trace) -> qst_qmt_sdp(
        f, round(Int, log2(size(σ0, 1)));
        spec = spec,
    ),

    "LI" => (f, u0, σ0, spec, o, trace) -> qst_qmt_linear_inversion(
        f, round(Int, log2(size(σ0, 1)));
        spec = spec,
    ),
)

const TRACE_METHODS = Set(["RLB", "LB", "TRSO", "CHOLO", "TRSLB", "EHYB", "LHYB", "SHYBO", "CHYBO", "PGD"])

const POVM_ONLY_METHODS = Dict(
    "SQST" => "shadow tomography needs the POVM's dual frame",
    "TRF"  => "the flat trust region needs explicit POVM objects",
)

const DEFAULT_METHODS = ["RLB", "LB", "TRSO", "CHOLO", "TRSLB", "EHYB", "LHYB", "SHYBO", "CHYBO", "PGD", "SDP", "LI"]

allowed_methods() = sort!(collect(keys(METHOD_REGISTRY)))
trace_methods() = sort!(collect(TRACE_METHODS))

function run_method(name::AbstractString, f, u0, σ0, spec, opts::SolverOptions,
        trace = nothing)
    solver = get(METHOD_REGISTRY, name) do
        error("Unknown method: $name. Allowed: $(join(allowed_methods(), ", "))")
    end
    return solver(f, u0, σ0, spec, opts, trace)
end

const MEASUREMENT_NAMES = ("binary_pauli", "binary_gellmann",
    "local_pauli", "tetrahedral")

const QMT_MEASUREMENTS = (1, 3, 4)

function qmt_spec_for_measurement(measurement::Integer)
    measurement == 1 && return BinaryPauliPOVM()
    measurement == 3 && return local_pauli_qmt_povm()
    measurement == 4 && return tetrahedral_qmt_povm()
    error("Measurement $measurement has no QMT fast path " *
        "(allowed: $(join(QMT_MEASUREMENTS, ", ")))")
end

qmt_probs(spec, ρ) = qmt_probabilities(spec, ρ)

qmt_kl(spec, ρ, f) = qmt_kl_divergence(spec, ρ, f)

Base.@kwdef struct BenchmarkConfig
    nq::Int
    nSample::Int
    sample_frequencies::Bool
    methods::Vector{String}     = copy(DEFAULT_METHODS)
    output_root::String         = "data"
    random_prior::Bool          = false
    N::Int                      = 10_000
    f_threshold::Float64        = 0.0
    ϵ_true::Float64             = 0.0
    ϵ_init::Float64             = 0.0
    seed::Int                   = 42537
    kmax::Int                   = 10_000
    mmax::Int                   = 10
    g_tol::Float64              = 1e-14
    warmup_kmax::Int            = 30
    checkpoint_every::Int       = 0
    states_dir::Union{Nothing,String} = nothing
    trace::Bool                 = false
    trace_buffer::Int           = 8
    trace_reduce_every::Int     = 3
    trace_stride::Int           = 1
    keep_raw_traces::Bool       = false
    save_reference::Bool        = true
end

dimension(cfg::BenchmarkConfig) = 2^cfg.nq
frequency_tag(cfg::BenchmarkConfig) = cfg.sample_frequencies ? "sampled" : "exact"
prior_tag(cfg::BenchmarkConfig) = cfg.random_prior ? "randomprior" : "maxmixedprior"

"""
traced_methods(cfg)
"""
traced_methods(cfg::BenchmarkConfig) =
    cfg.trace ? filter(m -> m in TRACE_METHODS, cfg.methods) : String[]

"""
total_shots(cfg::BenchmarkConfig)
"""
total_shots(cfg::BenchmarkConfig) = (dimension(cfg)^2 - 1) * cfg.N

"""
shots_per_setting(Ntot, num_settings)
"""
function shots_per_setting(Ntot::Integer, num_settings::Integer)
    n = round(Int, Ntot / num_settings)
    n >= 1 || error("Ntot = $Ntot is too small for $num_settings settings: " *
        "rounds to 0 shots per setting.")
    return n
end

seed_true_state(cfg, i)  = cfg.seed + 10_000 + i
seed_init_state(cfg, i)  = cfg.seed + 20_000 + i
seed_measurement(cfg, i) = cfg.seed + 30_000 + i
seed_frequency(cfg, i)   = cfg.seed + 40_000 + i

solver_options(cfg::BenchmarkConfig) =
    SolverOptions(kmax = cfg.kmax, mmax = cfg.mmax, g_tol = cfg.g_tol)

"""
config_namedtuple(cfg)
"""
function config_namedtuple(cfg::BenchmarkConfig)
    fields = fieldnames(BenchmarkConfig)
    base = NamedTuple{fields}(map(f -> getfield(cfg, f), fields))
    return merge(base, (
            d                 = dimension(cfg),
            Ntot              = cfg.sample_frequencies ? total_shots(cfg) : missing,
            frequency_tag     = frequency_tag(cfg),
            prior_tag         = prior_tag(cfg),
            measurement_names = MEASUREMENT_NAMES,
            qmt_measurements  = QMT_MEASUREMENTS,
            trace_methods     = traced_methods(cfg),
            seed_offsets      = (true_state = 10_000, init_state = 20_000,
                measurement = 30_000, frequency = 40_000),
            julia_version     = string(VERSION),
            started_at        = string(now()),
        ))
end

const USAGE = """
    Usage:
    julia qst_qmt_benchmark.jl <nq> <nSample> <sample_frequencies> [options]

    Arguments:
    nq                  Number of qubits (Int)
    nSample             Number of samples (Int)
    sample_frequencies  true/false, 1/0, sampled/exact

    Options:
    -o, --outdir DIR       Output folder                    (default: data)
    -m, --methods LIST     Comma- or space-separated methods
    (default: $(join(DEFAULT_METHODS, ",")))
    --random-prior [B] Random initial prior             (default: false)
    --maxmixed-prior   Maximally mixed initial prior    (default)
    --shots N          Total shots Ntot = (d^2-1) * N, split evenly across
    the settings of the measurement actually drawn for each
    sample (binary Pauli: d^2-1 settings; local Pauli: 3^nq;
    tetrahedral: 1), so every measurement family spends the
    same total shot budget Ntot regardless of how many
    settings it has.                  (default: 10000)
    --seed S           Master seed                      (default: 42537)
    --f-threshold X    Early-stopping slack             (default: 1e-9)
    --eps-true X       Depolarizing noise, true state   (default: 0.0)
    --eps-init X       Depolarizing noise, initial state(default: 0.0)
    --kmax K           Iteration budget                 (default: 10000)
    --mmax M           L-BFGS memory                    (default: 10)
    --trace [B]        Record the full optimization trajectory of every
                       trace-capable method to disk, one file per (method,
                       sample) under <outfile-without-ext>_traces/, and store
                       each file's summary in
                       qstat.methods[method].trace[sample], which is replaced
                       by the reduced per-iteration history every
                       --trace-reduce-every samples.
                       Trace-capable on the QMT path: $(join(trace_methods(), ", ")).
                       Other requested methods run untraced.
                                                        (default: false)
    --trace-buffer B   IterationTrace pooled-buffer count (default: 8)
    --trace-reduce-every N
                       Reduce the traces accumulated over the last N samples in
                       one batch, between samples, and delete the raw files.
                       The batch is what keeps the raw traces on disk bounded
                       (about N samples' worth) without the evaluation ever
                       running between the timed solver calls of a sample.
                       0 leaves every raw file in place for
                       scripts/reduce_traces.jl.            (default: 3)
    --trace-stride S   Evaluate only every S-th trace record (the first and
                       last are always evaluated). The two fidelities cost two
                       d x d eigendecompositions per record, which can outweigh
                       the traced run itself at nq = 10.     (default: 1)
    --keep-raw-traces  Keep the raw iterate files after they have been reduced,
                       so they can be re-reduced later (e.g. at a finer
                       stride). Off by default: the raw trajectory is d^2
                       complex numbers per iteration and dwarfs everything else
                       the driver writes.                    (default: false)
    --no-save-reference
                       Do not store the reference ML estimator rho_f for each
                       sample. rho_f costs d^2 * 16 bytes per sample, which is
                       negligible up to about 8 qubits and around 16 MB per
                       sample at 10; disable it there if the estimators are not
                       going to be re-analysed.
    --checkpoint K     Save partial results every K samples (0 = off)
    -s, --states-dir DIR   Directory containing presampled true states, one
    per sample, named:
    states_nq<nq>_<k>.jld2
    (nq and k zero-padded to 2 digits, e.g.
    states_nq06_03.jld2). When given, sample k of
    the true state is loaded from this directory
    instead of drawn from the Dirichlet prior.
    Default: not set (random states are sampled).
    -h, --help             Show this message

    Allowed methods:
    $(join(allowed_methods(), ", "))

    Measurements drawn (codes shared with qst_benchmark.jl):
    $(join(("$(m): $(MEASUREMENT_NAMES[m])" for m in QMT_MEASUREMENTS), ", "))

    Examples:
    julia qst_qmt_benchmark.jl 6 100 sampled
    julia qst_qmt_benchmark.jl 6 100 exact -o results
    julia qst_qmt_benchmark.jl 6 100 sampled --random-prior --methods RLB,LB,EHYB
    julia qst_qmt_benchmark.jl 10 50 sampled --shots 1e5 --checkpoint 10
    julia qst_qmt_benchmark.jl 6 20 exact --methods RLB --trace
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

function parse_methods_arg(raw_methods)
    methods = String[]
    for item in raw_methods, m in split(item, ",")
        m = String(strip(m))
        isempty(m) && continue
        m in methods || push!(methods, m)
    end
    isempty(methods) && die("no methods specified after --methods")

    povm_only = filter(m -> haskey(POVM_ONLY_METHODS, m), methods)
    isempty(povm_only) || die(
        "method(s) not available on the QMT fast path:\n" *
        join(("  $m: $(POVM_ONLY_METHODS[m])" for m in povm_only), "\n") *
        "\nrun them with benchmark/qst_benchmark.jl, which builds explicit POVMs")

    unknown = filter(m -> !haskey(METHOD_REGISTRY, m), methods)
    isempty(unknown) || die("unknown method(s): $(join(unknown, ", "))\n" *
        "allowed: $(join(allowed_methods(), ", "))")
    return methods
end

function parse_args(args)::BenchmarkConfig
    ("--help" in args || "-h" in args) && (println(USAGE); exit(0))
    length(args) < 3 && die("missing positional arguments")

    nq      = parse_int_arg(args[1], "nq")
    nSample = parse_int_arg(args[2], "nSample")
    nq      > 0 || die("nq must be positive")
    nSample > 0 || die("nSample must be positive")
    sample_frequencies = parse_bool_arg(args[3])

    kw = Dict{Symbol,Any}()
    methods = copy(DEFAULT_METHODS)

    nq > 10 && (kw[:trace_reduce_every] = 1)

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

        elseif arg == "--trace"
            if i < length(args) && !startswith(args[i + 1], "-")
                kw[:trace] = parse_bool_arg(args[i + 1]); i += 2
            else
                kw[:trace] = true; i += 1
            end

        elseif arg == "--no-save-reference"
            kw[:save_reference] = false; i += 1

        elseif arg == "--keep-raw-traces"
            kw[:keep_raw_traces] = true; i += 1

        elseif arg in ("--states-dir", "-s")
            need(i + 1, arg); kw[:states_dir] = args[i + 1]; i += 2

        elseif arg in ("--methods", "-m")
            need(i + 1, arg)
            raw = String[]
            i += 1
            while i <= length(args) && !startswith(args[i], "-")
                push!(raw, args[i]); i += 1
            end
            methods = parse_methods_arg(raw)

        elseif arg == "--shots"
            need(i + 1, arg); kw[:N] = parse_int_arg(args[i + 1], arg); i += 2
        elseif arg == "--seed"
            need(i + 1, arg); kw[:seed] = parse_int_arg(args[i + 1], arg); i += 2
        elseif arg == "--kmax"
            need(i + 1, arg); kw[:kmax] = parse_int_arg(args[i + 1], arg); i += 2
        elseif arg == "--mmax"
            need(i + 1, arg); kw[:mmax] = parse_int_arg(args[i + 1], arg); i += 2
        elseif arg == "--trace-buffer"
            need(i + 1, arg); kw[:trace_buffer] = parse_int_arg(args[i + 1], arg); i += 2
        elseif arg == "--trace-reduce-every"
            need(i + 1, arg); kw[:trace_reduce_every] = parse_int_arg(args[i + 1], arg); i += 2
        elseif arg == "--trace-stride"
            need(i + 1, arg); kw[:trace_stride] = parse_int_arg(args[i + 1], arg); i += 2
        elseif arg == "--checkpoint"
            need(i + 1, arg); kw[:checkpoint_every] = parse_int_arg(args[i + 1], arg); i += 2
        elseif arg == "--f-threshold"
            need(i + 1, arg); kw[:f_threshold] = parse_float_arg(args[i + 1], arg); i += 2
        elseif arg == "--eps-true"
            need(i + 1, arg); kw[:ϵ_true] = parse_float_arg(args[i + 1], arg); i += 2
        elseif arg == "--eps-init"
            need(i + 1, arg); kw[:ϵ_init] = parse_float_arg(args[i + 1], arg); i += 2
        else
            die("unknown argument: $arg")
        end
    end

    cfg = BenchmarkConfig(; nq, nSample, sample_frequencies, methods, kw...)
    cfg.trace_buffer > 0 || die("--trace-buffer must be positive")
    cfg.trace_stride > 0 || die("--trace-stride must be positive")
    cfg.trace_reduce_every >= 0 || die("--trace-reduce-every must not be negative")
    if cfg.trace && isempty(traced_methods(cfg))
        die("--trace was given but none of the requested methods can be " *
            "traced on the QMT path.\ntrace-capable: $(join(trace_methods(), ", "))")
    end
    return cfg
end

sci_tag(x) = replace(@sprintf("%.0e", x), "+" => "")

function benchmark_filename(cfg::BenchmarkConfig)
    parts = ["qst_qmt_benchmark"]
    cfg.trace && push!(parts, "trace")
    append!(parts, [frequency_tag(cfg), prior_tag(cfg),
        "nq$(cfg.nq)", "nsample$(cfg.nSample)"])

    cfg.sample_frequencies && push!(parts, "N$(cfg.N)")
    push!(parts, "fthr$(sci_tag(cfg.f_threshold))")
    cfg.ϵ_true != 0 && push!(parts, "epsrho$(sci_tag(cfg.ϵ_true))")
    cfg.ϵ_init != 0 && push!(parts, "epsinit$(sci_tag(cfg.ϵ_init))")
    push!(parts, "methods$(lowercase(join(cfg.methods, "-")))")
    cfg.states_dir !== nothing && push!(parts, "loadedstates")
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

"""
trace_dir(outfile)
"""
trace_dir(outfile::AbstractString) = splitext(outfile)[1] * "_traces"

"""
trace_filename(root, method, sample_idx)
"""
function trace_filename(root::AbstractString, method::AbstractString, sample_idx::Int)
    return joinpath(root, @sprintf("%s_sample%04d.qsttrace", method, sample_idx))
end

maximally_mixed(d) = Matrix{ComplexF64}(I, d, d) ./ d

"""
Unit-Frobenius factor of the maximally mixed state: `U U' = I/d`, `‖U‖_F = 1`.
"""
maximally_mixed_factor(d) = Matrix{ComplexF64}(I, d, d) ./ sqrt(d)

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

xlogx(x) = x > 0 ? x * log(x) : zero(x)
von_neumann_entropy(λ) = -sum(xlogx, λ)

"""
state_filepath(states_dir, nq, k) -> String
"""
function state_filepath(states_dir::AbstractString, nq::Int, k::Int)
    filename = "states_nq$(@sprintf("%02d", nq))_$(@sprintf("%02d", k)).jld2"
    return joinpath(states_dir, filename)
end

const STATE_KEY = "rho"

"""
load_presampled_state(states_dir, nq, k) -> (ρ, purity, entropy)
"""
function load_presampled_state(states_dir::AbstractString, nq::Int, k::Int)
    path = state_filepath(states_dir, nq, k)
    isfile(path) || error("Presampled state file not found: $path")

    data = JLD2.load(path)
    haskey(data, STATE_KEY) || error("""
        Could not find key "$STATE_KEY" in $path.
        Keys present in file: $(join(keys(data), ", "))
        """)

    ρ = Matrix{ComplexF64}(data[STATE_KEY])
    eigenvalues = eigvals(Hermitian(ρ))
    purity = real(dot(eigenvalues, eigenvalues))
    entropy = von_neumann_entropy(eigenvalues)

    return ρ, purity, entropy
end

"""
unit_frobenius_factor(σ)
"""
function unit_frobenius_factor(σ::AbstractMatrix)
    F = eigen(Hermitian(Matrix(σ)))
    U = F.vectors * Diagonal(sqrt.(max.(F.values, 0))) * F.vectors'
    U = Matrix{ComplexF64}(U)
    n = norm(U)
    n > 0 || error("cannot build a unit-norm factor from a zero matrix")
    U ./= n
    return U
end

"""
generate_sample(cfg, i, alphas, alpha_probs)
"""
function generate_sample(cfg::BenchmarkConfig, i::Int, alphas, alpha_probs)
    d = dimension(cfg)

    if cfg.states_dir === nothing
        ρ, info = random_dirichlet_state(MersenneTwister(seed_true_state(cfg, i)), d;
            alphas = alphas, alpha_probs = alpha_probs)
        purity, entropy = info.purity, von_neumann_entropy(info.eigenvalues)
    else
        ρ, purity, entropy = load_presampled_state(cfg.states_dir, cfg.nq, i)
    end
    depolarize!(ρ, cfg.ϵ_true)

    measurement = QMT_MEASUREMENTS[mod(i - 1, 3) + 1]
    spec = qmt_spec_for_measurement(measurement)
    p = qmt_probs(spec, ρ)

    f = cfg.sample_frequencies ?
        qmt_multinomial_noise(MersenneTwister(seed_frequency(cfg, i)), spec, p,
            shots_per_setting(total_shots(cfg), qmt_num_settings(spec, cfg.nq)),
            cfg.nq) :
        copy(p)

    if cfg.sample_frequencies
        ρf, _ = qst_qmt_tr_sphere_opt(f, maximally_mixed_factor(d);
            g_tol = 1e-14, f_reltol = 0.0, f_abstol = 0.0, f_abs = 0.0,
            spec = spec)
        pf = qmt_probs(spec, ρf)
    else
        ρf, pf = copy(ρ), copy(p)
    end
    relEntropyBase = qmt_kl(spec, ρf, f)
    f_stop = (cfg.sample_frequencies ? relEntropyBase : 0.0) + cfg.f_threshold

    if cfg.random_prior
        σ0, init_info = random_dirichlet_state(MersenneTwister(seed_init_state(cfg, i)), d;
            alphas = alphas, alpha_probs = alpha_probs)
        depolarize!(σ0, cfg.ϵ_init)
        purity_initial = init_info.purity
        u0 = unit_frobenius_factor(σ0)
    else
        σ0 = maximally_mixed(d)
        depolarize!(σ0, cfg.ϵ_init)
        purity_initial = 1 / d
        u0 = maximally_mixed_factor(d)
    end

    return (; ρ, spec, measurement, p, f, ρf, pf,
        relEntropyBase, f_stop, σ0, u0,
        purity, entropy, purity_initial)
end

function print_header(cfg::BenchmarkConfig, outfile, trace_root)
    println("\nQST QMT benchmark\n=================")
    for f in fieldnames(BenchmarkConfig)
        v = getfield(cfg, f)
        @printf("%-20s = %s\n", String(f), v isa Vector ? join(v, ", ") : v)
    end
    @printf("%-20s = %s\n", "d", dimension(cfg))
    cfg.sample_frequencies && @printf("%-20s = %s\n", "Ntot", total_shots(cfg))
    @printf("%-20s = %s\n", "measurements",
        join(("$(m): $(MEASUREMENT_NAMES[m])" for m in QMT_MEASUREMENTS), ", "))
    if cfg.trace
        @printf("%-20s = %s\n", "traced methods", join(traced_methods(cfg), ", "))
        @printf("%-20s = %s\n", "trace_dir", trace_root)
    end
    @printf("%-20s = %s\n", "outfile", outfile)
    println()
    flush(stdout)
end

function print_result(; name, sample_idx, measurement, niter, purity,
        runtime, gctime, ΔD, infid, trace_summary = nothing)
    gc_note = gctime > 0.05 * runtime ? @sprintf(", gc = %4.1f%%", 100 * gctime / runtime) : ""
    trace_note = trace_summary === nothing ? "" :
        @sprintf(" -> %s (%d records)", basename(trace_summary.path), trace_summary.n)
    @printf("%-9s [%3d; %2d]: %5d iterations [purity = %9.3e, rt = %9.3e s%s]: ΔD = %9.3e, infidelity = %9.3e%s\n",
        name, sample_idx, measurement, niter, purity, runtime, gc_note, ΔD, infid, trace_note)
    flush(stdout)
end

function warmup!(cfg::BenchmarkConfig, sample, opts::SolverOptions)
    println("Warm-up run (kmax = $(cfg.warmup_kmax))...")
    wopts = with_kmax(with_f_abs(opts, sample.f_stop), min(cfg.warmup_kmax, cfg.kmax))
    for method in cfg.methods
        try
            run_method(method, copy(sample.f), copy(sample.u0), copy(sample.σ0),
                sample.spec, wopts, nothing)
        catch err
            @warn "warm-up failed" method exception = (err, catch_backtrace())
        end
    end
    GC.gc()
    println("Warm-up done.\n")
    flush(stdout)
end

"""
open_trace(cfg, trace_root, method, sample_idx, d)
"""
function open_trace(cfg::BenchmarkConfig, trace_root, method, sample_idx::Int, d::Int)
    (cfg.trace && method in TRACE_METHODS) || return nothing
    return IterationTrace(trace_filename(trace_root, method, sample_idx), d, d;
        buffer = cfg.trace_buffer)
end

"""
TraceBatch
"""
struct TraceBatch
    files::Vector{Tuple{String,Int,String}}
    states::Dict{Int,Tuple{Matrix{ComplexF64},Matrix{ComplexF64},QMTData,QMTPOVM}}
end

TraceBatch() = TraceBatch(Tuple{String,Int,String}[],
    Dict{Int,Tuple{Matrix{ComplexF64},Matrix{ComplexF64},QMTData,QMTPOVM}}())

"""
stage_trace!(batch, cfg, method, sample_idx, path, s)
"""
function stage_trace!(batch::TraceBatch, cfg::BenchmarkConfig, method, sample_idx::Int,
        path::AbstractString, s)
    push!(batch.files, (String(method), sample_idx, String(path)))
    get!(batch.states, sample_idx) do
        (s.ρ, cfg.sample_frequencies ? s.ρf : s.ρ, s.f, s.spec)
    end
    return nothing
end

"""
flush_traces!(batch, cfg, qstat)
"""
function flush_traces!(batch::TraceBatch, cfg::BenchmarkConfig, qstat)
    isempty(batch.files) && return (0, 0, 0, 0.0)

    t0 = time()
    records = kept = 0

    for (method, sample_idx, path) in batch.files
        isfile(path) || continue
        ρ, ρf, f, spec = batch.states[sample_idx]
        reduced = evaluate_trace(path, ρf, ρ, f, spec; stride = cfg.trace_stride)
        qstat.methods[method].trace[sample_idx] =
            merge(reduced, (raw_kept = cfg.keep_raw_traces,))

        records += reduced.n
        kept += length(reduced.iteration)
        cfg.keep_raw_traces || rm(path; force = true)
    end

    n = length(batch.files)
    empty!(batch.files)
    empty!(batch.states)

    return (n, records, kept, time() - t0)
end

"""
reduce_due(cfg, sample_idx)
"""
reduce_due(cfg::BenchmarkConfig, sample_idx::Int) =
    cfg.trace && cfg.trace_reduce_every > 0 &&
        (sample_idx % cfg.trace_reduce_every == 0 || sample_idx == cfg.nSample)

function run_benchmark(cfg::BenchmarkConfig, outfile, trace_root)
    d = dimension(cfg)
    alphas, alpha_probs = dirichlet_alpha_distribution(d)
    qstat = StatsQST(cfg.nSample, cfg.seed, cfg.nq, !cfg.sample_frequencies, cfg.methods)
    failures = Dict{Tuple{String,Int},String}()
    opts = solver_options(cfg)

    reference_states = Matrix{ComplexF64}[]
    cfg.save_reference && resize!(reference_states, cfg.nSample)

    batch = TraceBatch()

    first_sample = generate_sample(cfg, 1, alphas, alpha_probs)
    warmup!(cfg, first_sample, opts)

    for sample_idx in 1:cfg.nSample
        s = sample_idx == 1 ? first_sample :
            generate_sample(cfg, sample_idx, alphas, alpha_probs)

        qstat.purity[sample_idx]         = s.purity
        qstat.entropy[sample_idx]        = s.entropy
        qstat.measurement[sample_idx]    = s.measurement
        qstat.relEntropyBase[sample_idx] = s.relEntropyBase
        qstat.purity_initial[sample_idx] = s.purity_initial
        qstat.physicalState[sample_idx]  = true

        cfg.save_reference && (reference_states[sample_idx] = s.ρf)

        sopts = with_f_abs(opts, s.f_stop)

        for method in cfg.methods
            u, σ0 = copy(s.u0), copy(s.σ0)
            trace = open_trace(cfg, trace_root, method, sample_idx, d)

            local timed
            try
                timed = @timed run_method(method, s.f, u, σ0, s.spec, sopts, trace)
            catch err
                failures[(method, sample_idx)] = sprint(showerror, err)
                @warn "method failed, continuing" method sample_idx exception = err
                if trace !== nothing
                    partial = trace_result(trace)
                    cfg.keep_raw_traces || rm(partial.path; force = true)
                end
                continue
            end

            σ, niter = timed.value
            ΔD = add_experiment!(qstat, method, sample_idx, s.ρ, s.f, s.ρf, s.pf,
                σ, niter, timed.time; spec = s.spec)

            trace_summary = trace === nothing ? nothing : trace_result(trace)
            if trace_summary !== nothing
                qstat.methods[method].trace[sample_idx] = trace_summary
                stage_trace!(batch, cfg, method, sample_idx, trace_summary.path, s)
            end

            print_result(name = method, sample_idx = sample_idx,
                measurement = s.measurement, niter = niter,
                purity = s.purity, runtime = timed.time,
                gctime = timed.gctime, ΔD = ΔD,
                infid = qstat.methods[method].infidelity[sample_idx],
                trace_summary = trace_summary)
        end

        if reduce_due(cfg, sample_idx)
            nfiles, records, kept, secs = flush_traces!(batch, cfg, qstat)
            nfiles == 0 || @printf(
                "  [reduced %d trace(s) after sample %d: %d records -> %d kept in %.2f s%s]\n",
                nfiles, sample_idx, records, kept, secs,
                cfg.keep_raw_traces ? "" : ", raw files deleted")
            flush(stdout)
        end

        if cfg.checkpoint_every > 0 && sample_idx % cfg.checkpoint_every == 0 &&
            sample_idx < cfg.nSample
            save_results(outfile * ".partial", cfg, qstat, failures, sample_idx,
                trace_root, reference_states)
            println("  [checkpoint written after sample $sample_idx]")
            flush(stdout)
        end
    end

    return qstat, failures, reference_states
end

function save_results(path, cfg::BenchmarkConfig, qstat, failures, completed,
        trace_root, reference_states)
    benchmark_config = merge(config_namedtuple(cfg),
        (completed_samples = completed,
            finished_at = string(now()),
            trace_dir = trace_root))

    rho_f = reference_states[1:min(completed, length(reference_states))]

    jldsave(path; qstat, benchmark_config, failures, rho_f)
    return path
end

function main(args = ARGS)
    cfg = parse_args(args)
    mkpath(cfg.output_root)

    if cfg.states_dir !== nothing && !isdir(cfg.states_dir)
        error("--states-dir does not exist: $(cfg.states_dir)")
    end

    outfile = unique_filename(benchmark_filename(cfg))
    trace_root = cfg.trace ? trace_dir(outfile) : nothing
    trace_root === nothing || mkpath(trace_root)

    print_header(cfg, outfile, trace_root)
    qstat, failures, reference_states = run_benchmark(cfg, outfile, trace_root)
    save_results(outfile, cfg, qstat, failures, cfg.nSample, trace_root,
        reference_states)

    if !isempty(failures)
        println("\n$(length(failures)) method run(s) failed:")
        for ((m, i), msg) in sort(collect(failures); by = first)
            println("  $m sample $i: $(first(split(msg, '\n')))")
        end
    end

    rm(outfile * ".partial"; force = true)
    println("\nSaved benchmark results to:\n  $outfile")
    if trace_root !== nothing
        if cfg.trace_reduce_every > 0
            println("Reduced trace histories are in qstat.methods[...].trace.")
            cfg.keep_raw_traces && println("Raw traces kept under:\n  $trace_root")
        else
            println("Saved raw traces under:\n  $trace_root")
            println("Reduce them to per-iteration histories with:")
            println("  julia --project=. scripts/reduce_traces.jl $outfile --delete-raw")
        end
    end
    return outfile
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
