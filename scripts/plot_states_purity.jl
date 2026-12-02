#!/usr/bin/env julia
# =============================================================================
# plot_states_purity.jl
#
# Paper figure: qmt_states_purity_by_setting_linear.pdf
#
# Purity of every true state of the QMT benchmark, one point per state. The x
# axis has one slot per measurement family the states were assigned to, plus
# a last slot ("all POVMs") pooling all of them. Within a slot the states are
# split into one column per qubit number, coloured by it, with a small
# deterministic jitter so that states of equal purity stay apart.
#
# The exact and the sampled runs at one qubit number use the same states, so
# each (seed, nq, sample) is drawn once.
#
# Input: the QMT benchmark results (qst_qmt_benchmark_trace_*.jld2, from
#        benchmark/qst_qmt_benchmark.jl).
#
# Usage:
#     julia --project=. scripts_paper/plot_states_purity.jl INPUT_DIR OUTPUT_DIR
# =============================================================================

using QST            # defines the StatsQST / MethodStats types stored in the files
using JLD2
using LaTeXStrings
using CairoMakie

# =============================================================================
# Settings
# =============================================================================

const INPUT_PREFIX = "qst_qmt_benchmark_trace_"
const OUTPUT_FILE = "qmt_states_purity_by_setting_linear.pdf"

# Linear purity axis from 0 to YMAX.
const YMAX = 1.05

# const MEASUREMENT_NAMES = Dict(
#     1 => "binary Pauli", 2 => "binary Gell-Mann",
#     3 => "local Pauli", 4 => "tetrahedral",
# )
const MEASUREMENT_NAMES = Dict(
    1 => "P2", 2 => "binary Gell-Mann",
    3 => "PL", 4 => L"$\text{SIC}^{\otimes}$",
)

# Width of one family slot on the x axis (slots are 1 apart).
const SLOT_WIDTH = 0.8
# Jitter amplitude as a fraction of one qubit-number column.
const JITTER = 0.7
const MARKERSIZE = 3

# Page layout: fixed panel size so fonts print at true size.
const inch = 96
const pt = 4 / 3
const PANEL_WIDTH = 2.1inch
const PANEL_HEIGHT = 1.6inch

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

measurement_label(setting) = get(MEASUREMENT_NAMES, setting, "setting $setting")

# =============================================================================
# Data
# =============================================================================

"""
`setting => (nq => purities)`, each state counted once.
"""
function collect_purities(input_dir)
    files = sort(filter(f -> startswith(f, INPUT_PREFIX) && endswith(f, ".jld2"),
        readdir(input_dir)))
    isempty(files) && error("no $(INPUT_PREFIX)*.jld2 files in $input_dir")

    purities = Dict{Int,Dict{Int,Vector{Float64}}}()
    seen = Set{Tuple{Int,Int,Int}}()

    for file in files
        path = joinpath(input_dir, file)
        println("loading $path")
        qstat = jldopen(io -> io["qstat"], path)
        nq = qstat.nQubit

        for (i, purity) in enumerate(qstat.purity)
            isfinite(purity) || continue

            state = (qstat.seed, nq, i)
            state in seen && continue
            push!(seen, state)

            by_nq = get!(() -> Dict{Int,Vector{Float64}}(), purities, qstat.measurement[i])
            push!(get!(() -> Float64[], by_nq, nq), purity)
        end
    end

    return purities
end

# =============================================================================
# Figure
# =============================================================================

function main(input_dir, output_dir)
    purities = collect_purities(input_dir)

    settings = sort(collect(keys(purities)))
    nqubits = sort(unique(nq for by_nq in values(purities) for nq in keys(by_nq)))

    # viridis without its lightest end, so the largest nq is visible on white.
    colors = Makie.resample_cmap(:viridis, length(nqubits) + 1)[1:length(nqubits)]
    color_of = Dict(zip(nqubits, colors))

    # One slot per family (name broken after the first word), then all pooled.
    pooled = Dict(nq => reduce(vcat, [get(purities[s], nq, Float64[]) for s in settings])
        for nq in nqubits)
    # slots = vcat(
    #     [(replace(measurement_label(s), " " => "\n"; count = 1), purities[s])
    #         for s in settings],
    #     [("all\nPOVMs", pooled)],
    # )
    slots = vcat(
    [(measurement_label(s), purities[s])
            for s in settings],
        [("all\nPOVMs", pooled)],
    ) 

    figure = Figure()
    axis = Axis(figure[1, 1];
        width = PANEL_WIDTH, height = PANEL_HEIGHT,
        ylabel = "purity",
        xgridvisible = false, ygridvisible = false)

    hlines!(axis, [1.0]; color = (:black, 0.25), linewidth = 1, linestyle = :dot)
    vlines!(axis, [length(settings) + 0.5]; color = (:black, 0.3),
        linewidth = 0.8, linestyle = :dash)

    column_width = SLOT_WIDTH / length(nqubits)

    for (position, (_, by_nq)) in enumerate(slots), (column, nq) in enumerate(nqubits)
        values = get(by_nq, nq, Float64[])
        isempty(values) && continue

        centre = position - SLOT_WIDTH / 2 + (column - 0.5) * column_width

        # Deterministic pseudo-random jitter (a hash of state index and nq),
        # so the figure is identical on every run.
        jitter = [(mod(sin(12.9898k + 78.233nq) * 43758.5453, 1.0) - 0.5) *
            JITTER * column_width for k in eachindex(values)]

        scatter!(axis, centre .+ jitter, values;
            color = color_of[nq], markersize = MARKERSIZE, strokewidth = 0)
    end

    axis.xticks = (collect(eachindex(slots)), first.(slots))
    xlims!(axis, 0.5, length(slots) + 0.5)
    ylims!(axis, 0.0, YMAX)

    Legend(figure[1, 2],
        [MarkerElement(color = color_of[nq], marker = :circle, markersize = 6)
            for nq in nqubits],
        string.(nqubits),
        "# qubits";
        framevisible = false, titlesize = 8pt, valign = :top,  
        patchsize = (6, 6), titlegap = 2, padding = (-2, 2, 2, -4))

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
