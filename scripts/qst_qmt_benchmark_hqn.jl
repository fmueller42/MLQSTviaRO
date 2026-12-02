#!/usr/bin/env julia
# =============================================================================
# qst_qmt_benchmark.jl
#
# Benchmark driver for quantum-state-tomography reconstruction methods on the
# QMT fast path: the same structure, CLI, seeding scheme and output layout as
# benchmark/qst_benchmark.jl, but with every measurement handled by PauliQMT's
# transform-based routines instead of explicit POVM matrices.
#
# For each of `nSample` random true states it
#   1. draws a true state from a Dirichlet-spectrum ensemble,
#   2. picks one of the QMT measurement families at random,
#   3. produces exact or multinomially sampled frequencies,
#   4. computes a reference ML estimator rho_f (sampled case only),
#   5. runs every requested reconstruction method from the same initial point,
#   6. records iterations, wall time, Delta-D and infidelity in a StatsQST,
#   7. writes everything to a JLD2 file.
#
# Differences from the POVM driver that are deliberate, not accidental:
#
#   * Measurements. Only the families PauliQMT has a transform for are drawn:
#     binary Pauli (code 1), local Pauli (3) and tetrahedral (4). Binary
#     Gell-Mann (2) has no Pauli-product structure and cannot be reconstructed
#     on the QMT path at all, so QMT data simply has no Gell-Mann points. The
#     codes match the POVM driver's `MEASUREMENT_NAMES` so saved data and the
#     plotting scripts stay comparable between the two drivers.
#
#   * Methods. Mostly the `qst_qmt_*` solvers, plus `qst_qmt_sdp` and
#     `qst_qmt_linear_inversion`, thin wrappers that build this family's
#     explicit effect operators and hand them to the same `qst_sdp` /
#     `qst_linear_inversion` the POVM driver uses. Shadow tomography still
#     needs the POVM's dual frame and belongs to qst_benchmark.jl
#     (`--methods SQST` says so).
#
#   * Tracing. `--trace` works exactly as in the POVM driver. Every QMT solver
#     in `METHOD_REGISTRY` but SDP and LI (direct, non-iterative, like on the
#     POVM path) accepts a `trace` keyword; `TRACE_METHODS` covers that subset.
#
# Tracing (--trace, off by default). With `--trace` every trace-capable method
# additionally records its full optimization trajectory through the disk-backed
# `IterationTrace` (src/common/trace.jl). Iterates never accumulate in memory:
# each (method, sample) run streams straight to its own file under
# `<outfile-without-ext>_traces/`, and the file's summary (path, d, r, record
# count) is stored in `qstat.methods[name].trace[sample_idx]`, so every run is
# traceable back to the exact file holding its iterations.
#
# Those raw files are large -- one record is a whole d x d complex factor -- and
# are not the final product. Every `--trace-reduce-every` samples (5 by
# default) the driver reduces the traces accumulated since the last time to the
# per-iteration histories the analysis actually uses -- iteration, elapsed time,
# cost-function value, fidelity with the reference ML estimator rho_f and
# fidelity with the true state -- collects them in
# `qstat.methods[name].trace[sample_idx]`, replacing the file summaries there,
# and deletes the raw files (`--keep-raw-traces` keeps them). Peak disk usage is
# therefore about one batch of traces rather than all of them.
#
# The reduction runs between samples, never between the timed solver calls of a
# sample: it costs two eigendecompositions per record and would otherwise
# distort the very runtimes being measured. Batching keeps those pauses rare.
# `--trace-reduce-every 0` turns it off entirely and leaves every raw file to
# `scripts/reduce_traces.jl`, which does the same job outside the benchmark.
#
# Reproducibility: all randomness is derived from `--seed` through four fixed
# offsets, one RNG per sample and per role, so a single sample can be rerun in
# isolation and the streams do not depend on the method list or on nSample.
# Changing the offsets below invalidates comparability with earlier data files.
#
# Usage: julia qst_qmt_benchmark.jl --help
# =============================================================================

using QST
using LinearAlgebra
using Printf
using Random
using JLD2
using Dates

# BLAS.set_num_threads(16)

# =============================================================================
# Solver options
# =============================================================================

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

# =============================================================================
# Method registry
#
# Single source of truth: the set of allowed methods, the argument each solver
# expects (u0 on the unit Frobenius sphere or sigma0 as a density matrix) and
# the option mapping all live here. Adding a method means adding one entry,
# nothing else.
#
# Every entry has the signature (f, u0, sigma0, spec, opts, trace) -> (sigma,
# niter) and may freely mutate u0/sigma0: the caller passes fresh copies.
# `spec` is the QMT measurement (`BinaryPauliPOVM()` on the binary-Pauli fast path, a
# `ProductPOVM` otherwise) and is threaded through unchanged. `trace` is
# `nothing` unless tracing is on and the method's name is in `TRACE_METHODS`.
#
# Unlike the POVM driver, RLB runs at the same L-BFGS memory as the other
# methods here: that is what the QMT benchmark has always done, and the
# previously saved QMT data was produced with it.
# =============================================================================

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

    "TRSRLB" => (f, u0, σ0, spec, o, trace) -> qst_qmt_tr_rlbfgs(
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

    "RHYB" => (f, u0, σ0, spec, o, trace) -> qst_qmt_tr_rhybrid(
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

    "SHYB" => (f, u0, σ0, spec, o, trace) -> qst_qmt_tr_hybrid_sphere(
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

    "CHYB" => (f, u0, σ0, spec, o, trace) -> qst_qmt_tr_hybrid_cholesky(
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

    "TRS" => (f, u0, σ0, spec, o, trace) -> qst_qmt_tr_sphere(
        f, u0;
        kmax = o.kmax, g_tol = o.g_tol,
        f_reltol = o.f_reltol, f_abstol = o.f_abstol, f_abs = o.f_abs,
        spec = spec, trace = trace,
    ),

    # TRS with warm-started truncated CG (see `qst_qmt_tr_sphere_opt`).
    "TRSO" => (f, u0, σ0, spec, o, trace) -> qst_qmt_tr_sphere_opt(
        f, u0;
        kmax = o.kmax, g_tol = o.g_tol,
        f_reltol = o.f_reltol, f_abstol = o.f_abstol, f_abs = o.f_abs,
        spec = spec, trace = trace,
    ),

    "CHOL" => (f, u0, σ0, spec, o, trace) -> qst_qmt_tr_cholesky(
        f, u0;
        kmax = o.kmax, g_tol = o.g_tol,
        f_reltol = o.f_reltol, f_abstol = o.f_abstol, f_abs = o.f_abs,
        spec = spec, trace = trace,
    ),

    # CHOL with warm-started truncated CG (see `qst_qmt_tr_cholesky_opt`).
    "CHOLO" => (f, u0, σ0, spec, o, trace) -> qst_qmt_tr_cholesky_opt(
        f, u0;
        kmax = o.kmax, g_tol = o.g_tol,
        f_reltol = o.f_reltol, f_abstol = o.f_abstol, f_abs = o.f_abs,
        spec = spec, trace = trace,
    ),

    "RGD" => (f, u0, σ0, spec, o, trace) -> qst_qmt_rgd(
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

    "MD" => (f, u0, σ0, spec, o, trace) -> qst_qmt_mirror_descent(
        f, σ0;
        kmax = o.kmax, g_tol = o.g_tol,
        f_reltol = o.f_reltol, f_abstol = o.f_abstol, f_abs = o.f_abs,
        spec = spec, trace = trace,
    ),

    # Direct / non-iterative estimators: iteration budget, tolerances and
    # tracing do not apply, which is why they are visibly absent here. `nq`
    # is recovered from `σ0`'s dimension rather than threaded through
    # `run_method`'s signature, which has no `nq` argument.
    "SDP" => (f, u0, σ0, spec, o, trace) -> qst_qmt_sdp(
        f, round(Int, log2(size(σ0, 1)));
        spec = spec,
    ),

    "LI" => (f, u0, σ0, spec, o, trace) -> qst_qmt_linear_inversion(
        f, round(Int, log2(size(σ0, 1)));
        spec = spec,
    ),
)

# Methods whose QMT solver accepts a `trace::Union{Nothing,IterationTrace}`
# keyword. Only these get an IterationTrace constructed under `--trace`; every
# other requested method runs exactly as it does without the flag. Every QMT
# solver in `METHOD_REGISTRY` but SDP and LI (direct, non-iterative) takes
# `trace`, so keep this in sync if a new method without `trace` support is
# added.
const TRACE_METHODS = Set(["RLB", "LB", "TRS", "TRSO", "CHOL", "CHOLO", "TRSLB", "TRSRLB", "EHYB",
    "RHYB", "LHYB", "SHYB", "SHYBO", "CHYB", "CHYBO", "RGD", "PGD", "MD"])

# Methods the POVM driver has that the QMT path cannot offer, with the reason.
# Requesting one is a usage error caught during argument parsing, so it fails
# immediately with an explanation instead of `nSample` identical failures.
const POVM_ONLY_METHODS = Dict(
    "SQST" => "shadow tomography needs the POVM's dual frame",
    "TRF"  => "the flat trust region needs explicit POVM objects",
)

# Order matters for console output and for the filename tag, so it is explicit
# rather than derived from the (unordered) registry keys.
const DEFAULT_METHODS = ["RLB", "LB", "TRS", "TRSO", "CHOL", "CHOLO", "TRSLB", "TRSRLB", "EHYB",
    "RHYB", "LHYB", "SHYB", "SHYBO", "CHYB", "CHYBO", "RGD", "PGD", "MD", "SDP", "LI"]

allowed_methods() = sort!(collect(keys(METHOD_REGISTRY)))
trace_methods() = sort!(collect(TRACE_METHODS))

function run_method(name::AbstractString, f, u0, σ0, spec, opts::SolverOptions,
        trace = nothing)
    solver = get(METHOD_REGISTRY, name) do
        error("Unknown method: $name. Allowed: $(join(allowed_methods(), ", "))")
    end
    return solver(f, u0, σ0, spec, opts, trace)
end

# =============================================================================
# Measurements
#
# Codes match qst_benchmark.jl's MEASUREMENT_NAMES so that saved data and the
# plotting scripts (which index measurement 1..4 with fixed names and colours)
# stay comparable between the two drivers. Code 2, binary Gell-Mann, is absent:
# it has no Pauli-product structure, so PauliQMT has no transform for it.
# =============================================================================

const MEASUREMENT_NAMES = ("binary_pauli", "binary_gellmann",
    "local_pauli", "tetrahedral")

# Drawn uniformly, from the subset the QMT path supports.
const QMT_MEASUREMENTS = (1, )

function qmt_spec_for_measurement(measurement::Integer)
    measurement == 1 && return BinaryPauliPOVM()         # binary Pauli
    measurement == 3 && return local_pauli_qmt_povm()
    measurement == 4 && return tetrahedral_qmt_povm()
    error("Measurement $measurement has no QMT fast path " *
        "(allowed: $(join(QMT_MEASUREMENTS, ", ")))")
end

# `qmt_probabilities` and `qmt_kl_divergence` both dispatch on the spec being
# present, so these two just pick the right arity. Note the argument order of
# `qmt_kl`: it takes the state first and the frequencies second, unlike the
# POVM driver's `kl_divergence(f, p)`.
qmt_probs(spec, ρ) = qmt_probabilities(spec, ρ)

qmt_kl(spec, ρ, f) = qmt_kl_divergence(spec, ρ, f)

# =============================================================================
# Configuration
# =============================================================================

Base.@kwdef struct BenchmarkConfig
    nq::Int
    nSample::Int
    sample_frequencies::Bool
    methods::Vector{String}     = copy(DEFAULT_METHODS)
    output_root::String         = "data"
    random_prior::Bool          = false
    N::Int                      = 10_000   # shots argument; Ntot = (d^2 - 1) * N
    f_threshold::Float64        = 0.0    # early-stopping slack above the reference objective
    ϵ_true::Float64             = 0.0      # depolarizing noise on the true state
    ϵ_init::Float64             = 0.0      # depolarizing noise on the initial state
    seed::Int                   = 42537
    kmax::Int                   = 10_000
    mmax::Int                   = 10
    g_tol::Float64              = 1e-14
    warmup_kmax::Int            = 30
    checkpoint_every::Int       = 0        # 0 disables intermediate saves
    states_dir::Union{Nothing,String} = nothing
    trace::Bool                 = false    # record per-iteration traces to disk
    trace_buffer::Int           = 8        # IterationTrace pooled-buffer count
    trace_reduce_every::Int     = 3        # reduce accumulated traces every N samples (0 = never)
    trace_stride::Int           = 1        # evaluate every stride-th trace record
    keep_raw_traces::Bool       = false    # keep the raw iterate files after reduction
    save_reference::Bool        = true     # store the reference ML estimator
end

dimension(cfg::BenchmarkConfig) = 2^cfg.nq
frequency_tag(cfg::BenchmarkConfig) = cfg.sample_frequencies ? "sampled" : "exact"
prior_tag(cfg::BenchmarkConfig) = cfg.random_prior ? "randomprior" : "maxmixedprior"

"""
    traced_methods(cfg)

    The requested methods that actually get a trace file, in the order they
    run. Empty unless `--trace` is given.
    """
traced_methods(cfg::BenchmarkConfig) =
    cfg.trace ? filter(m -> m in TRACE_METHODS, cfg.methods) : String[]

"""
    total_shots(cfg::BenchmarkConfig)

    Fixed total shot budget for the whole run, `Ntot = (d^2 - 1) * N`, where
    `N` is the `--shots` argument. Independent of which measurement ends up
    being drawn for a given sample.
    """
total_shots(cfg::BenchmarkConfig) = (dimension(cfg)^2 - 1) * cfg.N

"""
    shots_per_setting(Ntot, num_settings)

    Split the fixed total shot budget `Ntot` evenly across the `num_settings`
    settings of whichever measurement was actually drawn for a sample (binary
    Pauli has `d^2 - 1`; local Pauli has `3^nq`; tetrahedral has `1`), so every
    family spends the same total number of shots regardless of how many
    settings it has. Without this the comparison across families would be
    dominated by the shot budget rather than by the measurement.
    """
function shots_per_setting(Ntot::Integer, num_settings::Integer)
    n = round(Int, Ntot / num_settings)
    n >= 1 || error("Ntot = $Ntot is too small for $num_settings settings: " *
        "rounds to 0 shots per setting.")
    return n
end

# Fixed per-role offsets. Do not change without regenerating existing data.
seed_true_state(cfg, i)  = cfg.seed + 10_000 + i
seed_init_state(cfg, i)  = cfg.seed + 20_000 + i
seed_measurement(cfg, i) = cfg.seed + 30_000 + i
seed_frequency(cfg, i)   = cfg.seed + 40_000 + i

solver_options(cfg::BenchmarkConfig) =
    SolverOptions(kmax = cfg.kmax, mmax = cfg.mmax, g_tol = cfg.g_tol)

"""
    config_namedtuple(cfg)

    Serialisable snapshot of the run. Derived from `fieldnames` so a new config
    field cannot silently go missing from the saved metadata.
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

# =============================================================================
# Command-line interface
# =============================================================================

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
    v = tryparse(Float64, s)                 # accepts 1e4 as well as 10000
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
        m in methods || push!(methods, m)     # de-duplicate, preserve order
    end
    isempty(methods) && die("no methods specified after --methods")

    # POVM-only names get their own message: they are valid methods, just not
    # on this path, and the fix is to run the other driver rather than to pick
    # a different method.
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
    # --help must work before positional parsing.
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

# =============================================================================
# Filenames
# =============================================================================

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

    Return `path` if free, otherwise append a timestamp and, if necessary, a
    counter. Unlike a bare timestamp this cannot collide when two runs start
    within the same second.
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

    Directory holding every IterationTrace file produced while writing
    `outfile`, derived from its name so traces from different runs (which
    each get a `unique_filename`d `outfile`) never collide.

    These files are large -- one record per iteration, each a full `d × d`
    complex factor -- and are meant to be turned into per-iteration scalars by
    `scripts/reduce_traces.jl` once the benchmark has finished, not kept.
    """
trace_dir(outfile::AbstractString) = splitext(outfile)[1] * "_traces"

"""
    trace_filename(root, method, sample_idx)

    Path of the trace file for one (method, sample) run. One file per call,
    never shared -- that one-to-one mapping is what lets
    `qstat.methods[method].trace[sample_idx]` point back to the exact file
    holding that call's iterations, and what lets
    `scripts/reduce_traces.jl` find the trace belonging to a given run.
    """
function trace_filename(root::AbstractString, method::AbstractString, sample_idx::Int)
    return joinpath(root, @sprintf("%s_sample%04d.qsttrace", method, sample_idx))
end

# =============================================================================
# Small numerical helpers
# =============================================================================

maximally_mixed(d) = Matrix{ComplexF64}(I, d, d) ./ d

"""Unit-Frobenius factor of the maximally mixed state: `U U' = I/d`, `‖U‖_F = 1`."""
maximally_mixed_factor(d) = Matrix{ComplexF64}(I, d, d) ./ sqrt(d)

"""
    depolarize!(ρ, ϵ)

    In-place `(1-ϵ)ρ + ϵ I/d`. No-op and allocation-free when `ϵ == 0`; the
    original expression allocated two dense `d × d` matrices even in that case.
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

    Path of the presampled-state file for sample `k` at `nq` qubits, following
    the `states_nq<nq>_<k>.jld2` naming convention (both zero-padded to 2
    digits).
    """
function state_filepath(states_dir::AbstractString, nq::Int, k::Int)
    filename = "states_nq$(@sprintf("%02d", nq))_$(@sprintf("%02d", k)).jld2"
    return joinpath(states_dir, filename)
end

# Key holding the density matrix inside a presampled-state file.
const STATE_KEY = "rho"

"""
    load_presampled_state(states_dir, nq, k) -> (ρ, purity, entropy)

    Load the presampled true state for sample `k` from `states_dir`. Matches
    the format written by the sampling script (key `"rho"`); purity/entropy
    are derived from `ρ` since the sampling script does not store them.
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

    Purification factor `U` with `σ = U U'` and `‖U‖_F = 1`, i.e. the starting
    point on the unit Frobenius sphere. Uses an eigendecomposition with negative
    eigenvalues clamped to zero, so it is safe for numerically indefinite inputs
    where `sqrt(Hermitian(σ))` can fail.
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

# =============================================================================
# Sample generation
# =============================================================================

"""
    generate_sample(cfg, i, alphas, alpha_probs)

    Everything for sample `i` that does not depend on the reconstruction method:
    true state, measurement spec, frequencies, reference estimator and the
    shared starting point. Kept separate from the timing loop so warm-up can
    reuse it and so the measured region contains nothing but the solver call.
    """
function generate_sample(cfg::BenchmarkConfig, i::Int, alphas, alpha_probs)
    d = dimension(cfg)

    # --- true state -------------------------------------------------------
    if cfg.states_dir === nothing
        ρ, info = random_dirichlet_state(MersenneTwister(seed_true_state(cfg, i)), d;
            alphas = alphas, alpha_probs = alpha_probs)
        purity, entropy = info.purity, von_neumann_entropy(info.eigenvalues)
    else
        ρ, purity, entropy = load_presampled_state(cfg.states_dir, cfg.nq, i)
    end
    depolarize!(ρ, cfg.ϵ_true)

    # --- measurement ------------------------------------------------------
    # measurement = rand(MersenneTwister(seed_measurement(cfg, i)), QMT_MEASUREMENTS)
    measurement = 1
    spec = qmt_spec_for_measurement(measurement)
    p = qmt_probs(spec, ρ)

    # --- frequencies ------------------------------------------------------
    f = cfg.sample_frequencies ?
        qmt_multinomial_noise(MersenneTwister(seed_frequency(cfg, i)), spec, p,
            shots_per_setting(total_shots(cfg), qmt_num_settings(spec, cfg.nq)),
            cfg.nq) :
        copy(p)

    # --- reference ML estimator ------------------------------------------
    # In the sampled case the attainable objective is bounded below by the ML
    # value at rho_f, so the early-stopping threshold has to be measured
    # relative to it rather than to zero.
    if cfg.sample_frequencies
        # ρf, _ = qst_qmt_rlbfgs(f, maximally_mixed_factor(d);
        #     g_tol = 1e-14, f_reltol = 0.0, f_abstol = 0.0, f_abs = 0.0,
        #     spec = spec)
        ρf, _ = qst_qmt_tr_sphere_opt(f, maximally_mixed_factor(d);
            g_tol = 1e-14, f_reltol = 0.0, f_abstol = 0.0, f_abs = 0.0,
            spec = spec)
        pf = qmt_probs(spec, ρf)
    else
        ρf, pf = copy(ρ), copy(p)
    end
    relEntropyBase = qmt_kl(spec, ρf, f)
    f_stop = (cfg.sample_frequencies ? relEntropyBase : 0.0) + cfg.f_threshold

    # --- shared initial point --------------------------------------------
    if cfg.random_prior
        σ0, init_info = random_dirichlet_state(MersenneTwister(seed_init_state(cfg, i)), d;
            alphas = alphas, alpha_probs = alpha_probs)
        depolarize!(σ0, cfg.ϵ_init)
        purity_initial = init_info.purity
        u0 = unit_frobenius_factor(σ0)
    else
        σ0 = maximally_mixed(d)
        depolarize!(σ0, cfg.ϵ_init)              # no-op, kept for symmetry
        purity_initial = 1 / d
        u0 = maximally_mixed_factor(d)                # exact, no eigendecomposition
    end

    return (; ρ, spec, measurement, p, f, ρf, pf,
        relEntropyBase, f_stop, σ0, u0,
        purity, entropy, purity_initial)
end

# =============================================================================
# Reporting
# =============================================================================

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
    # Flag runs whose wall time is dominated by GC: those timings are noise.
    gc_note = gctime > 0.05 * runtime ? @sprintf(", gc = %4.1f%%", 100 * gctime / runtime) : ""
    trace_note = trace_summary === nothing ? "" :
        @sprintf(" -> %s (%d records)", basename(trace_summary.path), trace_summary.n)
    @printf("%-9s [%3d; %2d]: %5d iterations [purity = %9.3e, rt = %9.3e s%s]: ΔD = %9.3e, infidelity = %9.3e%s\n",
        name, sample_idx, measurement, niter, purity, runtime, gc_note, ΔD, infid, trace_note)
    flush(stdout)
end

# =============================================================================
# Benchmark
# =============================================================================

function warmup!(cfg::BenchmarkConfig, sample, opts::SolverOptions)
    println("Warm-up run (kmax = $(cfg.warmup_kmax))...")
    wopts = with_kmax(with_f_abs(opts, sample.f_stop), min(cfg.warmup_kmax, cfg.kmax))
    for method in cfg.methods
        try
            # No trace during warm-up: it is discarded and would only add a
            # spurious file that no `trace` entry ever points to.
            run_method(method, copy(sample.f), copy(sample.u0), copy(sample.σ0),
                sample.spec, wopts, nothing)
        catch err
            @warn "warm-up failed" method exception = (err, catch_backtrace())
        end
    end
    GC.gc()              # start the measured region from a clean heap
    println("Warm-up done.\n")
    flush(stdout)
end

"""
    open_trace(cfg, trace_root, method, sample_idx, d)

    One IterationTrace per (method, sample) call, never shared, so
    `qstat.methods[method].trace[sample_idx]` can point back to exactly the
    file this call produced. `nothing` when tracing is off or the method has
    no `trace` keyword.
    """
function open_trace(cfg::BenchmarkConfig, trace_root, method, sample_idx::Int, d::Int)
    (cfg.trace && method in TRACE_METHODS) || return nothing
    return IterationTrace(trace_filename(trace_root, method, sample_idx), d, d;
        buffer = cfg.trace_buffer)
end

"""
    TraceBatch

    The traces written since the last reduction, with the reference states they
    have to be evaluated against.

    Reducing a trace costs two `d × d` eigendecompositions per record, so it
    must not happen between the timed solver calls of a sample. It happens
    between samples instead, once every `--trace-reduce-every` samples, which
    keeps those pauses rare and bounds the raw traces on disk to roughly one
    batch. The price is holding the true state and the reference ML estimator
    of every sample in the batch (`2 * d^2` complex numbers each, aliased to
    one for exact frequencies, where rho_f = rho) until it is flushed.
    """
struct TraceBatch
    files::Vector{Tuple{String,Int,String}}                                   # (method, sample, path)
    states::Dict{Int,Tuple{Matrix{ComplexF64},Matrix{ComplexF64},QMTData,QMTPOVM}}            # sample -> (rho, rho_f, frequencies)
end

TraceBatch() = TraceBatch(Tuple{String,Int,String}[],
    Dict{Int,Tuple{Matrix{ComplexF64},Matrix{ComplexF64},QMTData,QMTPOVM}}())

"""
    stage_trace!(batch, cfg, method, sample_idx, path, s)

    Remember one finished trace file for the next reduction. The sample's
    reference states are kept once per sample, not once per method, and rho_f
    is aliased to rho for exact frequencies so `evaluate_trace` computes one
    fidelity per record instead of two.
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

    Reduce every staged trace to its per-iteration history -- iteration,
    elapsed time, cost-function value, fidelity with the reference ML estimator
    and fidelity with the true state -- add it to the collection in
    `qstat.methods[method].trace[sample]`, and delete the raw file unless
    `--keep-raw-traces` was given. Returns `(files, records, kept, seconds)`.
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

    Whether the traces accumulated so far are reduced after `sample_idx`: every
    `trace_reduce_every` samples, and always after the last one so no batch is
    left unreduced.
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

    # Reference ML estimators, one per sample. `infidelity` in `qstat` is
    # measured against these, so without them a later re-analysis (e.g. of an
    # iteration trace at a different stopping threshold) has no way to
    # reproduce that column -- rho_f is not recoverable from anything else
    # that gets saved. Left empty when --no-save-reference is given.
    reference_states = Matrix{ComplexF64}[]
    cfg.save_reference && resize!(reference_states, cfg.nSample)

    # Traces written but not yet reduced. See `TraceBatch`.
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
            # Copy outside the timed region: for large d the copy is not free
            # and it is not part of the algorithm being measured.
            u, σ0 = copy(s.u0), copy(s.σ0)
            trace = open_trace(cfg, trace_root, method, sample_idx, d)

            local timed
            try
                timed = @timed run_method(method, s.f, u, σ0, s.spec, sopts, trace)
            catch err
                failures[(method, sample_idx)] = sprint(showerror, err)
                @warn "method failed, continuing" method sample_idx exception = err
                # The solver finalizes the trace in its own `finally`, but only
                # once its body has started: an error raised at dispatch (a
                # solver without a `trace` keyword, say) would otherwise leave
                # the writer task waiting on an open channel forever. The
                # partial file is dropped rather than staged for reduction: no
                # other column of this run is recorded either.
                if trace !== nothing
                    partial = trace_result(trace)
                    cfg.keep_raw_traces || rm(partial.path; force = true)
                end
                continue
            end

            σ, niter = timed.value
            ΔD = add_experiment!(qstat, method, sample_idx, s.ρ, s.f, s.ρf, s.pf,
                σ, niter, timed.time; spec = s.spec)

            # `trace_result` is idempotent: the solver already drained and
            # closed the trace, so this only hands back the summary. The file
            # summary is stored right away -- if the run dies before the next
            # reduction, the entry still names the file holding the iterates --
            # and `flush_traces!` replaces it with the reduced history. The
            # evaluation itself never happens here: it would run between the
            # timed solver calls of this sample.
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

    # A checkpoint has only the first `completed` entries filled in; slicing
    # keeps jldsave away from the undefined tail of the vector.
    rho_f = reference_states[1:min(completed, length(reference_states))]

    jldsave(path; qstat, benchmark_config, failures, rho_f)
    return path
end

# =============================================================================
# Entry point
# =============================================================================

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

# Only run when executed as a script, so the file can be `include`d and tested.
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
