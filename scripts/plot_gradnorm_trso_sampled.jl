#!/usr/bin/env julia
# =============================================================================
# plot_gradnorm_trso_sampled.jl
#
# Paper figure: qmt_scaling_gradnorm_trso_sampled_at_mle_levels.pdf
#
# Norm of the Riemannian gradient of METHOD at the moment it first reaches
# each of several infidelity levels with the reference ML estimator, against
# the number of qubits. Finite-sampling data only; one panel per measurement
# family; one curve per infidelity level (mean over the samples).
#
# The gradient norm is the `fg` field the QMT trace reduction stores for every
# recorded iteration. A run that never reaches a level counts as Inf, so a
# cell where any run missed has no (finite) mean and is left out. A cell with
# fewer than MIN_RUNS samples is left out as well.
#
# Input: the reduced-trace QMT benchmark results
#        (qst_qmt_benchmark_trace_*.jld2, from benchmark/qst_qmt_benchmark.jl
#        --trace).
#
# Usage:
#     julia --project=. scripts_paper/plot_gradnorm_trso_sampled.jl INPUT_DIR OUTPUT_DIR
# =============================================================================

using QST            # defines the StatsQST / MethodStats types stored in the files
using JLD2
using CairoMakie
using LaTeXStrings
using Statistics

# =============================================================================
# Settings
# =============================================================================

const INPUT_PREFIX = "qst_qmt_benchmark_trace_"
const OUTPUT_FILE = "qmt_scaling_gradnorm_trso_sampled_at_mle_levels.pdf"

const METHOD = "TRSO"
const EXACT_DATA = false         # false: finite-sampling data, true: exact

# Infidelity levels 1 - F(rho_f, sigma) and their curve colours.
const LEVELS = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
const LEVEL_COLORS = [:red, :blue, :orange, :purple, :black]

const MIN_RUNS = 5

# Maximum number of qubits for the fitting
const MAX_NQ = 11

const YLABEL = "gradient norm"

# Page layout.
const inch = 96
const pt = 4 / 3
const PANEL_SIZE = 1.85inch

set_theme!(theme_latexfonts())
update_theme!(
    fontsize = 8pt,
    figure_padding = 4,
    Axis = (
        titlesize = 9pt, xlabelsize = 9pt, ylabelsize = 9pt,
        xticklabelsize = 8pt, yticklabelsize = 8pt,
        xticksize = 4, yticksize = 4,
    ),
    Legend = (labelsize = 8pt, rowgap = 2, padding = (4, 0, 0, 0),
        patchsize = (20, 11)),
)

panel_letter(i) = string(Char('a' + i - 1))

# =============================================================================
# Data
# =============================================================================

function nqubits_from_name(f)
    m = match(r"_nq(\d+)_", f)
    return m === nothing ? nothing : parse(Int, m.captures[1])
end

"""
`(setting, nq, level) => gradient norms`, one entry per traced run of METHOD:
`fg` at the first record with infidelity <= level, Inf if never reached.
"""
function collect_gradnorms(input_dir)
    files = sort(filter(readdir(input_dir)) do f
        nq = nqubits_from_name(f)
        startswith(f, INPUT_PREFIX) && endswith(f, ".jld2") &&
            nq !== nothing && nq <= MAX_NQ
    end)    
    # files = sort(filter(f -> startswith(f, INPUT_PREFIX) && endswith(f, ".jld2"),
    #     readdir(input_dir)))
    isempty(files) && error("no $(INPUT_PREFIX)*.jld2 files in $input_dir")

    data = Dict{Tuple{Int,Int,Float64},Vector{Float64}}()
    nqubits = Set{Int}()

    for file in files
        path = joinpath(input_dir, file)
        qstat = jldopen(io -> io["qstat"], path)
        push!(nqubits, qstat.nQubit)

        (qstat.exact_data == EXACT_DATA && haskey(qstat.methods, METHOD)) || continue
        println("loaded $path")

        traces = qstat.methods[METHOD].trace

        for i in eachindex(traces)
            isassigned(traces, i) || continue           # failed run
            trace = traces[i]
            hasproperty(trace, :fg) ||
                error("$path: trace has no gradient norm `fg`; " *
                      "reduce it with scripts/reduce_traces.jl --driver qmt")

            infid = 1 .- trace.fidelity

            for level in LEVELS
                k = findfirst(x -> isfinite(x) && x <= level, infid)
                push!(get!(() -> Float64[], data,
                        (qstat.measurement[i], qstat.nQubit, level)),
                    k === nothing ? Inf : Float64(trace.fg[k]))
            end
        end
    end

    isempty(data) && error("no $METHOD traces with exact_data = $EXACT_DATA")
    return data, sort(collect(nqubits))
end

# =============================================================================
# Figure
# =============================================================================

function main(input_dir, output_dir)
    data, nqubits = collect_gradnorms(input_dir)
    settings = sort(unique(key[1] for key in keys(data)))

    figure = Figure()

    for (column, setting) in enumerate(settings)
        axis = Axis(figure[2, column];
            width = PANEL_SIZE, height = PANEL_SIZE,
            xlabel = "# qubits", ylabel = column == 1 ? YLABEL : "",
            yscale = log10, xticks = nqubits,
            xgridvisible = false, ygridvisible = false)

        panel_values = Float64[]

        for (level, color) in zip(LEVELS, LEVEL_COLORS)
            xs = Int[]
            ys = Float64[]

            for nq in nqubits
                values = get(data, (setting, nq, level), Float64[])
                length(values) >= MIN_RUNS || continue

                y = mean(values)                    # Inf if any run missed
                isfinite(y) || continue
                push!(xs, nq)
                push!(ys, y)
            end

            isempty(xs) && continue
            append!(panel_values, ys)

            lines!(axis, xs, ys; color = color, linewidth = 1.5)
            scatter!(axis, xs, ys; color = color, strokecolor = color,
                strokewidth = 1.2, markersize = 7)
        end

        # Whole decades only, at most six ticks.
        if !isempty(panel_values)
            lo = floor(Int, log10(minimum(panel_values)))
            hi = ceil(Int, log10(maximum(panel_values)))
            exponents = hi:-max(1, cld(hi - lo, 5)):lo
            axis.yticks = (10.0 .^ exponents,
                [latexstring("10^{", e, "}") for e in exponents])
        end

        text!(axis, 0.02, 0.02; text = "($(panel_letter(column)))",
            space = :relative, align = (:left, :bottom), fontsize = 10pt, font = :bold)
    end

    Legend(figure[1, 1:length(settings)],   
        [[LineElement(color = c, linewidth = 1.5),
          MarkerElement(marker = :circle, color = c, strokecolor = c, markersize = 7)]
            for c in LEVEL_COLORS],
        [latexstring("10^{", round(Int, log10(level)), "}") for level in LEVELS],
        "infidelity:";
        titleposition = :left, titlevalign = :center, titlegap = 10, orientation = :horizontal, 
        framevisible = false, tellheight = true, tellwidth = false)

    resize_to_layout!(figure)

    mkpath(output_dir)
    outfile = joinpath(output_dir, OUTPUT_FILE)
    save(outfile, figure)
    println("saved $outfile")
end

if length(ARGS) != 2
    println(stderr, "usage: julia --project=. $(basename(@__FILE__)) INPUT_DIR OUTPUT_DIR")
    exit(1)
end

main(ARGS[1], ARGS[2])
