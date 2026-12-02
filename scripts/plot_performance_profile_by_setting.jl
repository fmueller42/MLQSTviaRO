#!/usr/bin/env julia
# =============================================================================
# plot_performance_profile_by_setting.jl
#
# Paper figure: qmt_convergence_performance_profile_at_mle_1e-05_by_setting_nq9.pdf
#
# Dolan-Moré performance profiles at one qubit number (NQ), one row per
# measurement family, exact probabilities left and sampled data right.
#
# For every sample p and method m, t(p, m) is the runtime until the run first
# gets within INFIDELITY_THRESHOLD of the reference ML estimator (Inf if it
# never does, or if the run failed). The performance ratio is
#     r(p, m) = t(p, m) / min_m' t(p, m'),
# and the profile rho_m(tau) is the fraction of samples with r(p, m) <= tau.
# Runs that never converge stay at infinite ratio: each curve levels off at
# its converged fraction, drawn as a marker in a separate tau = ∞ column.
#
# Input: the reduced-trace QMT benchmark results
#        (qst_qmt_benchmark_trace_*.jld2, from benchmark/qst_qmt_benchmark.jl
#        --trace).
#
# Usage:
#     julia --project=. scripts_paper/plot_performance_profile_by_setting.jl INPUT_DIR OUTPUT_DIR
# =============================================================================

using QST            # defines the StatsQST / MethodStats types stored in the files
using JLD2
using CairoMakie
using LaTeXStrings
using Printf

# =============================================================================
# Settings
# =============================================================================

const INPUT_PREFIX = "qst_qmt_benchmark_trace_"
const OUTPUT_FILE = "qmt_convergence_performance_profile_at_mle_1e-05_by_setting_nq9.pdf"

# Qubit number of the profile.
const NQ = 9

# Converged = first iteration with 1 - F(rho_f, sigma) <= this.
const INFIDELITY_THRESHOLD = 1e-5

# A panel with fewer samples than this is left empty.
const MIN_RUNS = 5

const MEASUREMENT_NAMES = Dict(
    1 => "binary Pauli", 2 => "binary Gell-Mann",
    3 => "local Pauli", 4 => "tetrahedral",
)

# Method order (legend order, and drawing order: the first is drawn on top).
const METHODS_ORDER = [
    "TRSO", "SHYBO", "CHOLO", "CHYBO", "RLB", "LHYB",
    "TRSLB", "EHYB", "LB", "PGD", "SDP", "LI",
]

# Methods are styled by group: one colour per group, members told apart by
# linestyle (in group order), and a linewidth factor per group.
const METHOD_GROUPS = [
    (methods = ["TRSO", "SHYBO"],     color = :red,    width = 0.6),
    (methods = ["CHOLO", "CHYBO"],    color = :blue,   width = 0.6),
    (methods = ["RLB", "LHYB"],       color = :orange, width = 0.6),
    (methods = ["TRSLB", "EHYB"],     color = :purple, width = 0.6),
    (methods = ["LB"],                color = :black,  width = 1.0),
    (methods = ["PGD", "SDP", "LI"],  color = :grey,   width = 0.6),
]
const GROUP_LINESTYLES = [:solid, (:dash, :dense), (:dashdot, :dense)]

const METHOD_LABELS = Dict(
    "TRSO"  => L"\mathrm{TR}^{\parallel}_\mathrm{E}",
    "SHYBO" => L"\mathrm{TR}_\mathrm{E}^\mathrm{P} \oplus \mathrm{TR}^{\parallel}_\mathrm{E}",
    "CHOLO" => L"\mathrm{TR}^{\parallel}_\mathrm{M}",
    "CHYBO" => L"\mathrm{TR}_\mathrm{E}^\mathrm{P} \oplus \mathrm{TR}^{\parallel}_\mathrm{M}",
    "RLB"   => L"\mathrm{LS}^{\approx\parallel}_\mathrm{L}",
    "LHYB"  => L"\mathrm{TR}_\mathrm{E}^\mathrm{P} \oplus \mathrm{LS}^{\approx\parallel}_\mathrm{L}",
    "TRSLB" => L"\mathrm{TR}^{\approx\parallel}_\mathrm{L}",
    "EHYB"  => L"\mathrm{TR}_\mathrm{E}^\mathrm{P} \oplus \mathrm{TR}^{\approx\parallel}_\mathrm{L}",
    "LB"    => L"\mathrm{LS}_\mathrm{L}",
)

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

# =============================================================================
# Small helpers
# =============================================================================

function method_style(method)
    for group in METHOD_GROUPS
        k = findfirst(==(method), group.methods)
        k === nothing && continue
        return (color = group.color, linestyle = GROUP_LINESTYLES[k],
            width = group.width)
    end
    return (color = :grey, linestyle = :solid, width = 1.0)
end

method_label(method) = get(METHOD_LABELS, method, method)

measurement_label(setting) = get(MEASUREMENT_NAMES, setting, "setting $setting")

exact_data_label(exact) = exact ? "Exact Probabilities" : "Finite-Sampling Noise"

# Exact data in the left column, sampled data in the right one.
ordered_groups(groups) = [g for g in (true, false) if g in groups]

panel_letter(i) = string(Char('a' + i - 1))

"""
Ticks at 1, 2, 5 × 10^k over [lo, hi] (only 10^k past two decades), with plain
labels instead of fractional exponents.
"""
function log_ticks(lo, hi)
    (isfinite(lo) && isfinite(hi) && 0 < lo < hi) || return Makie.automatic

    mantissas = log10(hi / lo) <= 2 ? (1, 2, 5) : (1,)
    ticks = [m * 10.0^e for e in floor(Int, log10(lo)):ceil(Int, log10(hi))
        for m in mantissas if lo <= m * 10.0^e <= hi]

    length(ticks) >= 2 || return Makie.automatic
    return (ticks, [@sprintf("%g", t) for t in ticks])
end

# =============================================================================
# Data: time to reach the threshold, per sample
# =============================================================================

# Untraced method: recorded runtime if the final iterate is within the
# threshold, else Inf.
function final_time_if_reached(md, i, threshold)
    infid = md.infidelity[i]
    return isfinite(infid) && infid <= threshold ? md.runtime[i] : Inf
end

# Traced method: time of the first record within the threshold, ignoring the
# iteration-0 record; Inf if never reached, `nothing` if the trace has no
# record past the setup.
function crossing_time(trace, threshold)
    first_index = findfirst(!=(0), trace.iteration)
    first_index === nothing && return nothing

    infid = 1 .- trace.fidelity[first_index:end]
    k = findfirst(x -> isfinite(x) && x <= threshold, infid)
    return k === nothing ? Inf : Float64(trace.t[first_index - 1 + k])
end

"""
`(exact_data, setting, method) => (sample => time)` at qubit number `nq`.

Traced methods: first crossing on the reduced trace, after dropping the
iteration-0 record (it times the setup only); Inf if never reached.
Untraced methods (SDP, LI): their recorded runtime if the final infidelity is
below the threshold (an upper bound on the crossing), Inf otherwise.
Failed runs: Inf, so the denominator is the number of attempted samples.
"""
function collect_times(input_dir, nq, threshold)
    files = sort(filter(f -> startswith(f, INPUT_PREFIX) && endswith(f, ".jld2"),
        readdir(input_dir)))
    isempty(files) && error("no $(INPUT_PREFIX)*.jld2 files in $input_dir")

    times = Dict{Tuple{Bool,Int,String},Dict{Int,Float64}}()
    methods_present = Set{String}()

    for file in files
        path = joinpath(input_dir, file)

        # The small config tells the qubit number without loading the traces.
        qstat, failures = jldopen(path) do io
            haskey(io, "benchmark_config") && io["benchmark_config"].nq != nq &&
                return nothing, nothing
            io["qstat"], (haskey(io, "failures") ? io["failures"] :
                Dict{Tuple{String,Int},String}())
        end
        (qstat === nothing || qstat.nQubit != nq) && continue
        println("loaded $path")

        for (method, md) in qstat.methods
            push!(methods_present, method)
            traced = any(i -> isassigned(md.trace, i), eachindex(md.trace))

            for i in eachindex(md.runtime)
                time = if haskey(failures, (method, i)) ||
                        (traced && !isassigned(md.trace, i))
                    Inf
                elseif !traced
                    final_time_if_reached(md, i, threshold)
                else
                    crossing_time(md.trace[i], threshold)
                end

                time === nothing && continue
                bin = get!(() -> Dict{Int,Float64}(), times,
                    (qstat.exact_data, qstat.measurement[i], method))
                bin[i] = time
            end
        end
    end

    isempty(times) && error("no results at nq = $nq in $input_dir")
    return times, methods_present
end

"""
`method => (sample => time)` for one panel, over the union of samples any
method has; a sample a method has no entry for is Inf.
"""
function panel_times(times, exact, setting, methods)
    pooled = Dict{String,Dict{Int,Float64}}()
    for ((group, family, method), bin) in times
        (group == exact && family == setting && method in methods) || continue
        merge!(get!(() -> Dict{Int,Float64}(), pooled, method), bin)
    end

    samples = union(Set{Int}(), (keys(bin) for bin in values(pooled))...)
    return Dict(m => Dict(p => get(bin, p, Inf) for p in samples)
        for (m, bin) in pooled), length(samples)
end

"""
Sorted finite performance ratios of `method`, and the number of samples.
"""
function performance_ratios(times, method)
    own = times[method]
    ratios = Float64[]
    for (p, t) in own
        isfinite(t) || continue
        best = minimum(bin[p] for bin in values(times))
        push!(ratios, t <= best ? 1.0 : t / best)
    end
    return sort(filter(isfinite, ratios)), length(own)
end

# =============================================================================
# Figure
# =============================================================================

function main(input_dir, output_dir)
    times, present = collect_times(input_dir, NQ, INFIDELITY_THRESHOLD)

    methods = vcat([m for m in METHODS_ORDER if m in present],
        sort([m for m in present if !(m in METHODS_ORDER)]))
    groups = ordered_groups(unique(key[1] for key in keys(times)))
    settings = sort(unique(key[2] for key in keys(times)))

    figure = Figure()
    plotted = Set{String}()
    panel = 0

    # Figure grid: column 1 holds the family labels, panels sit in the odd
    # rows (one row per family) and the legend in the last column.
    for (row, setting) in enumerate(settings), (column, exact) in enumerate(groups)
        panel += 1

        column == 1 && Label(figure[2row - 1, 1], measurement_label(setting);
            rotation = pi / 2, fontsize = 9pt, tellheight = false,
            padding = (6, 2, 0, 0))

        axis = Axis(figure[2row - 1, column + 1];
            width = PANEL_WIDTH, height = PANEL_HEIGHT,
            xlabel = row == length(settings) ? L"\tau" : "",
            ylabel = column == 1 ? L"r(\tau)" : "",
            title = row == 1 ? exact_data_label(exact) : "",
            xscale = log10,
            xgridvisible = false, ygridvisible = false)
        ylims!(axis, -0.04, 1.08)

        # text!(axis, 0.02, 0.98; text = "($(panel_letter(panel)))",
        #     space = :relative, align = (:left, :top), fontsize = 10pt, font = :bold)
        pos = lift(axis.scene.viewport) do vp
            Point2f(vp.origin[1], vp.origin[2] + vp.widths[2])   # top-left corner of the plot area
        end 
        text!(figure.scene, pos; text = "($(panel_letter(panel)))",
            space = :pixel, align = (:right, :bottom), offset = (-8, 4),
            fontsize = 10pt, font = :bold)

        times_panel, nsamples = panel_times(times, exact, setting, methods)
        panel_methods = [m for m in methods if haskey(times_panel, m)]

        if isempty(panel_methods) || nsamples < MIN_RUNS
            text!(axis, 0.5, 0.5; text = "n = $nsamples < $MIN_RUNS",
                space = :relative, align = (:center, :center),
                fontsize = 7pt, color = (:black, 0.4))
            continue
        end

        curves = Dict(m => performance_ratios(times_panel, m) for m in panel_methods)

        # Finite tau axis up to 1.3 × the largest ratio, then a dashed
        # separator and the tau = ∞ column.
        largest = maximum((maximum(curves[m][1]; init = 1.0) for m in panel_methods))
        right_edge = largest > 1.0 ? 1.3largest : 10.0
        infinity = 3right_edge
        separator = sqrt(right_edge * infinity)

        xlims!(axis, 0.95, 1.6infinity)
        ticks = log_ticks(1.0, right_edge)
        tick_values, tick_labels = ticks === Makie.automatic ? ([1.0], ["1"]) : ticks
        axis.xticks = (vcat(tick_values, infinity), vcat(tick_labels, "∞"))

        vlines!(axis, [separator]; color = (:black, 0.3), linewidth = 0.8,
            linestyle = :dash)

        for method in reverse(panel_methods)             # first method on top
            ratios, n = curves[method]
            reached = length(ratios)
            style = method_style(method)
            push!(plotted, method)

            stairs!(axis, vcat(1.0, ratios, infinity),
                vcat(0.0, (1:reached) ./ n, reached / n);
                step = :post, color = style.color,
                linewidth = 2.0 * style.width, linestyle = style.linestyle)

            scatter!(axis, [infinity], [reached / n]; color = style.color,
                markersize = 8)
        end
    end

    legend_methods = [m for m in methods if m in plotted]
    Legend(figure[1:2length(settings), length(groups) + 2],
        [LineElement(color = method_style(m).color,
            linewidth = 2.5 * method_style(m).width,
            linestyle = method_style(m).linestyle) for m in legend_methods],
        [method_label(m) for m in legend_methods];
        framevisible = false)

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
