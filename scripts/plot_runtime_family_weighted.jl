#!/usr/bin/env julia
# =============================================================================
# plot_runtime_family_weighted.jl
#
# Paper figure: qmt_scaling_runtime_family_weighted_at_mle_1e-05.pdf
#
# Row 1  Median runtime (inset: median iteration count) until a run first gets
#        within INFIDELITY_THRESHOLD of the reference ML estimator, against
#        the number of qubits. Left: exact probabilities, right: sampled.
# Row 2  Median infidelity with the ML estimator against runtime, at the
#        largest qubit number of each column.
#
# "Family weighted": every sample was measured with one of several measurement
# families (binary Pauli, local Pauli, tetrahedral). All medians are weighted
# quantiles in which each family carries the same total weight, i.e. a run of
# family f gets weight 1 / (K * n_f) for K families and n_f runs of family f.
#
# Runs that never reach the threshold are right-censored: they enter the
# median as Inf. A point where some runs missed is drawn hollow. If most runs
# missed (median undefined), the point falls back to a lower bound: the
# median with each miss counted at the time / iteration at which it stopped.
#
# Input: the reduced-trace QMT benchmark results
#        (qst_qmt_benchmark_trace_*.jld2, from benchmark/qst_qmt_benchmark.jl
#        --trace).
#
# Usage:
#     julia --project=. scripts_paper/plot_runtime_family_weighted.jl INPUT_DIR OUTPUT_DIR
# =============================================================================

using QST            # defines the StatsQST / MethodStats types stored in the files
using JLD2
using CairoMakie
using LaTeXStrings
using Statistics
using Printf

# =============================================================================
# Settings
# =============================================================================

const INPUT_PREFIX = "qst_qmt_benchmark_trace_"
const OUTPUT_FILE = "qmt_scaling_runtime_family_weighted_at_mle_1e-05.pdf"

# Maximum number of qubits for the fitting
const MAX_NQ = 11

# Stop each run at the first iteration with 1 - F(rho_f, sigma) <= this.
const INFIDELITY_THRESHOLD = 1e-5

# A cell (or a trace curve) is left out when any measurement family has fewer
# runs than this behind it.
const MIN_RUNS = 5

# Side panel: family-1 runtime from this qubit number up to the largest
# (including the high-qubit-number files with nq > MAX_NQ).
const SIDE_MIN_NQ = 10
const SIDE_FAMILY = 1
const SIDE_MIN_RUNS = 3

# Number of log-spaced time points the median trajectories are sampled at.
const GRID_POINTS = 240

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

# Small panel above the legend.
const SIDE_WIDTH = 1.2inch
const SIDE_HEIGHT = 0.8inch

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

# Linestyle of a trace curve after the first run stopped short of the
# threshold (dash 5, gap 2, dot 1.5, gap 2, in units of the linewidth).
const UNCONVERGED_DASHDOT = :dot #Makie.Linestyle([0.0, 5.0, 7.0, 8.5, 10.5])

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

# Solid becomes dashed, dashed/dotted becomes dash-dot.
function unconverged_linestyle(linestyle)
    base = linestyle isa Tuple ? first(linestyle) : linestyle
    return base in (:dash, :dot) ? UNCONVERGED_DASHDOT : :dot
end

exact_data_label(exact) = exact ? "Exact Probabilities" : "Finite-Sampling Noise"

# Exact data in the left column, sampled data in the right one.
ordered_groups(groups) = [g for g in (true, false) if g in groups]

panel_letter(i) = string(Char('a' + i - 1))

"""
Quantile of `values` with run weights `weights`: each value sits at the middle
of its share of the cumulative weight, linear interpolation in between. `Inf`
(a censored run) sorts last; a quantile that touches it is `Inf`.
"""
function weighted_quantile(values, weights, p)
    keep = findall(!isnan, values)
    isempty(keep) && return NaN

    order = sortperm(values[keep])
    x = Float64.(values[keep][order])
    w = Float64.(weights[keep][order])
    centres = (cumsum(w) .- w ./ 2) ./ sum(w)

    p <= first(centres) && return first(x)
    p >= last(centres) && return last(x)

    k = searchsortedlast(centres, p)
    θ = (p - centres[k]) / (centres[k + 1] - centres[k])
    θ == 0 && return x[k]
    isinf(x[k + 1]) && return Inf
    return x[k] + θ * (x[k + 1] - x[k])
end

# NaN for "undefined" (empty or censored), otherwise clamped away from 0 so it
# is plottable on a log axis.
function safe_weighted_median(values, weights)
    isempty(values) && return NaN
    value = weighted_quantile(values, weights, 0.5)
    return isfinite(value) ? clamp(abs(value), 1e-16, Inf) : NaN
end

"""
Weights giving every family the same total weight, or `nothing` if a family
has fewer than `min_runs` runs or one of `families` is missing entirely.
"""
function family_weights(settings, families; min_runs = MIN_RUNS)
    isempty(settings) && return nothing

    counts = Dict{Int,Int}()
    for s in settings
        counts[s] = get(counts, s, 0) + 1
    end

    minimum(values(counts)) >= min_runs || return nothing
    Set(keys(counts)) == Set(families) || return nothing

    K = length(counts)
    return [1 / (K * counts[s]) for s in settings]
end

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
# Loading
# =============================================================================

function nqubits_from_name(f)
    m = match(r"_nq(\d+)_", f)
    return m === nothing ? nothing : parse(Int, m.captures[1])
end

function load_inputs(input_dir)
    files = sort(filter(readdir(input_dir)) do f
        nq = nqubits_from_name(f)
        startswith(f, INPUT_PREFIX) && endswith(f, ".jld2") &&
            nq !== nothing && nq <= MAX_NQ
    end)
    # files = sort(filter(f -> startswith(f, INPUT_PREFIX) && endswith(f, ".jld2"),
    #     readdir(input_dir)))
    isempty(files) && error("no $(INPUT_PREFIX)*.jld2 files in $input_dir")

    inputs = NamedTuple[]
    for file in files
        path = joinpath(input_dir, file)
        println("loading $path")
        data = JLD2.load(path)
        push!(inputs, (qstat = data["qstat"],
            failures = get(data, "failures", Dict{Tuple{String,Int},String}())))
    end
    return inputs
end

function load_hqn_inputs(input_dir)
    files = sort(filter(readdir(input_dir)) do f
        nq = nqubits_from_name(f)
        startswith(f, INPUT_PREFIX) && endswith(f, ".jld2") &&
            nq !== nothing && nq > MAX_NQ
    end)
    isempty(files) && error("no $(INPUT_PREFIX)*.jld2 files in $input_dir")

    inputs = NamedTuple[]
    for file in files
        path = joinpath(input_dir, file)
        println("loading $path")
        data = JLD2.load(path)
        push!(inputs, (qstat = data["qstat"],
            failures = get(data, "failures", Dict{Tuple{String,Int},String}())))
    end
    return inputs
end

is_traced(method_data) =
    any(i -> isassigned(method_data.trace, i), eachindex(method_data.trace))

# =============================================================================
# Row 1: time / iterations to reach the threshold
# =============================================================================

"""
One record per run, keyed by (exact_data, nq, method):

    setting      measurement family of the sample
    time, iters  first crossing of the threshold, Inf if never reached
    time_floor,  the same, but a run that never reached the threshold is
    iters_floor  counted at the time / iteration it stopped (a lower bound)

Traced methods read the crossing off their reduced trace. A hit on the
initial iterate (iteration 0) is dropped: that record times the setup only.
Untraced methods (SDP, LI) only have their final iterate; since the solvers are
monotone, a final infidelity below the threshold means they crossed it at or
before their recorded runtime, which is used as the (upper-bound) time.
"""
function collect_crossings(inputs, threshold)
    runs = Dict{Tuple{Bool,Int,String},Vector{NamedTuple}}()

    for (; qstat) in inputs, (method, md) in qstat.methods
        key = (qstat.exact_data, qstat.nQubit, method)
        bin = get!(() -> NamedTuple[], runs, key)

        if !is_traced(md)
            for i in eachindex(md.runtime)
                reached = isfinite(md.infidelity[i]) && md.infidelity[i] <= threshold
                push!(bin, (
                    setting = qstat.measurement[i],
                    time = reached ? md.runtime[i] : Inf,
                    iters = reached ? Float64(md.nIter[i]) : Inf,
                    time_floor = md.runtime[i],
                    iters_floor = Float64(md.nIter[i]),
                ))
            end
            continue
        end

        for i in eachindex(md.trace)
            isassigned(md.trace, i) || continue          # failed run
            trace = md.trace[i]
            hasproperty(trace, :fidelity) ||
                error("raw (unreduced) trace found; run scripts/reduce_traces.jl first")

            infid = 1 .- trace.fidelity
            k = findfirst(x -> isfinite(x) && x <= threshold, infid)

            if k === nothing
                push!(bin, (
                    setting = qstat.measurement[i],
                    time = Inf, iters = Inf,
                    time_floor = trace.t[end],
                    iters_floor = Float64(trace.iteration[end]),
                ))
            elseif trace.iteration[k] > 0
                push!(bin, (
                    setting = qstat.measurement[i],
                    time = trace.t[k], iters = Float64(trace.iteration[k]),
                    time_floor = trace.t[k], iters_floor = Float64(trace.iteration[k]),
                ))
            end
        end
    end

    return runs
end

"""
Plain median of `field` over the runs of one measurement family, as an
nq × method matrix, with the lower bound (misses counted at their stop) and
a flag for cells where some run never reached the threshold.
"""
function single_family_medians(runs, exact, nqubits, methods;
        family = SIDE_FAMILY, field = :time, floor_field = :time_floor,
        min_runs = SIDE_MIN_RUNS)
    median = fill(NaN, length(nqubits), length(methods))
    floor = fill(NaN, length(nqubits), length(methods))
    incomplete = falses(length(nqubits), length(methods))

    for (i, nq) in enumerate(nqubits), (j, method) in enumerate(methods)
        bin = [run for run in get(runs, (exact, nq, method), NamedTuple[])
            if run.setting == family]
        length(bin) >= min_runs || continue

        w = ones(length(bin))
        median[i, j] = safe_weighted_median([getproperty(run, field) for run in bin], w)
        floor[i, j] = safe_weighted_median([getproperty(run, floor_field) for run in bin], w)
        incomplete[i, j] = any(run -> isinf(getproperty(run, field)), bin)
    end
    return (median = median, floor = floor, incomplete = incomplete)
end

"""
Family-weighted medians of `field` as an nq × method matrix per exact-data
group. A cell is NaN when its median is undefined, a family has fewer than
MIN_RUNS runs, or it lacks a family other methods have at that nq.
"""
function family_weighted_medians(runs, groups, nqubits, methods, field)
    families_at = Dict{Tuple{Bool,Int},Set{Int}}()
    for ((exact, nq, _), bin) in runs, run in bin
        push!(get!(Set{Int}, families_at, (exact, nq)), run.setting)
    end

    return Dict(exact => [begin
            bin = get(runs, (exact, nq, method), NamedTuple[])
            settings = [run.setting for run in bin]
            weights = family_weights(settings, get(families_at, (exact, nq), Set{Int}()))
            weights === nothing ? NaN :
                safe_weighted_median([getproperty(run, field) for run in bin], weights)
        end for nq in nqubits, method in methods] for exact in groups)
end

"""
Print the iteration count of every run behind the row-1 medians, per
(exact-data group, qubit number, method) cell, with its family weight.
Runs that never reached the threshold show the iteration they stopped at.
"""
# function print_iterations(runs, groups, nqubits, methods; io = stdout)
#     families_at = Dict{Tuple{Bool,Int},Set{Int}}()
#     for ((exact, nq, _), bin) in runs, run in bin
#         push!(get!(Set{Int}, families_at, (exact, nq)), run.setting)
#     end
# 
#     for exact in groups, nq in nqubits, method in methods
#         bin = get(runs, (exact, nq, method), NamedTuple[])
#         isempty(bin) && continue
# 
#         header = @sprintf("%s | nq = %d | %s | %d runs",
#             exact_data_label(exact), nq, method, length(bin))
#         weights = family_weights([run.setting for run in bin],
#             get(families_at, (exact, nq), Set{Int}()))
# 
#         if weights === nothing
#             println(io, header, "  [not plotted: a family is missing or has < $MIN_RUNS runs]")
#             continue
#         end
# 
#         median = safe_weighted_median([run.iters for run in bin], weights)
#         println(io, header, "  | weighted median iters = ",
#             isnan(median) ? "undefined" : @sprintf("%g", median))
#         println(io, "     run  family    weight  iterations")
# 
#         for (k, i) in enumerate(sortperm([run.setting for run in bin]))
#             run = bin[i]
#             iters = isfinite(run.iters) ? string(round(Int, run.iters)) :
#                 "not reached (stopped at $(round(Int, run.iters_floor)))"
#             @printf(io, "  %6d  %6d  %8.4f  %s\n", k, run.setting, weights[i], iters)
#         end
#         println(io)
#     end
# end

function print_iterations(runs, nqubits; io = stdout, family = 1, exact = true)
    families_at = Dict{Tuple{Bool,Int},Set{Int}}()
    for ((e, nq, _), bin) in runs, run in bin
        push!(get!(Set{Int}, families_at, (e, nq)), run.setting)
    end

    for nq in nqubits, method in ["SHYBO", "CHYBO", "LHYB", "EHYB"]
        bin = get(runs, (exact, nq, method), NamedTuple[])
        shown = findall(run -> run.setting == family, bin)
        isempty(shown) && continue

        header = @sprintf("%s | nq = %d | %s | family %d: %d of %d runs",
            exact_data_label(exact), nq, method, family, length(shown), length(bin))
        weights = family_weights([run.setting for run in bin],
            get(families_at, (exact, nq), Set{Int}()))

        if weights === nothing
            println(io, header, "  [not plotted: a family is missing or has < $MIN_RUNS runs]")
            continue
        end

        println(io, header)
        println(io, "     run    weight   to threshold")
        for (k, i) in enumerate(shown)
            run = bin[i]
            crossing = isfinite(run.iters) ? string(round(Int, run.iters)) : "not reached"
            @printf(io, "  %6d  %8.4f  %13s\n",
                k, weights[i], crossing)
        end
        println(io)
    end
end 

"""
Median curve of every method against qubit number. Points where not every run
reached the threshold are hollow; where the median is undefined there, the
lower bound `floor` is drawn instead.
"""
function plot_scaling_curves!(axis, nqubits, methods, median, floor, incomplete,
        drawn; linewidth, markersize)

    for j in reverse(eachindex(methods))                 # first method on top
        method = methods[j]
        style = method_style(method)

        values = copy(median[:, j])
        shown = isfinite.(values) .& (values .> 0)

        for i in eachindex(values)
            if !shown[i] && incomplete[i, j] && isfinite(floor[i, j]) && floor[i, j] > 0
                values[i] = floor[i, j]
                shown[i] = true
            end
        end

        points = findall(shown)
        isempty(points) && continue
        push!(drawn, method)

        # The curve is drawn as separate polylines, cut wherever the segments
        # switch between "both ends complete" and "an end incomplete" (the
        # dash pattern restarts at each cut, as in the published figure).
        broken = [incomplete[points[k], j] || incomplete[points[k + 1], j]
            for k in 1:length(points) - 1]
        start = 1
        for k in eachindex(broken)
            (k == length(broken) || broken[k + 1] != broken[k]) || continue
            span = points[start:k + 1]
            lines!(axis, nqubits[span], values[span];
                color = style.color, linewidth = linewidth * style.width,
                linestyle = style.linestyle)
            start = k + 1
        end

        full = [i for i in points if !incomplete[i, j]]
        partial = [i for i in points if incomplete[i, j]]

        isempty(full) || scatter!(axis, nqubits[full], values[full];
            color = style.color, markersize = markersize)
        isempty(partial) || scatter!(axis, nqubits[partial], values[partial];
            color = :white, strokecolor = style.color,
            strokewidth = max(1, markersize / 6), markersize = markersize)
    end
end

# =============================================================================
# Row 2: infidelity against runtime
# =============================================================================

"""
Reduced histories (t, infidelity) of every traced run at qubit number `nq`
in exact-data group `exact`, per method, with the measurement family of each
run. The iteration-0 record (setup time only) is dropped.
"""
function collect_histories(inputs, exact, nq, methods)
    histories = Dict{String,Vector{NamedTuple}}()
    settings = Dict{String,Vector{Int}}()
    runs_per = Dict{Tuple{Int,String},Int}()

    for (; qstat, failures) in inputs
        (qstat.exact_data == exact && qstat.nQubit == nq) || continue

        for (method, md) in qstat.methods
            (method in methods && is_traced(md)) || continue

            for i in eachindex(md.trace)
                (haskey(failures, (method, i)) || !isassigned(md.trace, i)) && continue
                trace = md.trace[i]

                first_index = findfirst(!=(0), trace.iteration)
                first_index === nothing && continue
                keep = first_index:length(trace.t)

                setting = qstat.measurement[i]
                push!(get!(() -> NamedTuple[], histories, method),
                    (t = Float64.(trace.t[keep]),
                     infidelity = 1 .- Float64.(trace.fidelity[keep])))
                push!(get!(() -> Int[], settings, method), setting)
                runs_per[(setting, method)] = get(runs_per, (setting, method), 0) + 1
            end
        end
    end

    families = Set(setting for (setting, _) in keys(runs_per))
    return (histories = histories, settings = settings, families = families)
end

"""
Weighted median infidelity across runs at each time of `grid`. A run is read at
its last record at or before t (its iterate at that moment); before its first
record it counts as infidelity 1; after its last record it is held at its
final value. `solid_until` is when the first run stopped *without* reaching
the threshold: beyond it the curve mixes live and frozen runs.
"""
function median_trajectory(histories, weights, grid, threshold)
    median = fill(NaN, length(grid))

    for (g, t) in enumerate(grid)
        column = Float64[]
        column_weights = Float64[]

        for (h, history) in enumerate(histories)
            k = searchsortedlast(history.t, t)
            value = k == 0 ? 1.0 : history.infidelity[k]
            isfinite(value) || continue
            push!(column, value)
            push!(column_weights, weights[h])
        end

        median[g] = safe_weighted_median(column, column_weights)
    end

    unconverged = [h for h in histories
        if !(isfinite(h.infidelity[end]) && h.infidelity[end] <= threshold)]
    solid_until = isempty(unconverged) ? Inf : minimum(h.t[end] for h in unconverged)

    return (median = median, solid_until = solid_until)
end

function plot_trajectories!(axis, pooled, methods, threshold, drawn)
    all_histories = [h for m in methods for h in get(pooled.histories, m, NamedTuple[])]
    isempty(all_histories) && return

    # One shared, log-spaced time grid for all methods of the panel.
    lower = minimum((first(h.t) for h in all_histories if first(h.t) > 0); init = Inf)
    upper = maximum(last(h.t) for h in all_histories)
    (isfinite(lower) && upper > lower) || return

    grid = exp10.(range(log10(lower), log10(upper); length = GRID_POINTS))
    axis.xticks = log_ticks(lower, upper)

    ylims!(axis, min(1e-12, threshold / 10), 2.0)
    hlines!(axis, [threshold]; color = (:black, 0.3), linewidth = 1, linestyle = :dot)

    for method in reverse(methods)
        histories = get(pooled.histories, method, NamedTuple[])
        isempty(histories) && continue

        weights = family_weights(pooled.settings[method], pooled.families)
        weights === nothing && continue

        stats = median_trajectory(histories, weights, grid, threshold)
        valid = isfinite.(stats.median) .& (stats.median .> 0)
        any(valid) || continue
        push!(drawn, method)

        style = method_style(method)
        cut = something(findlast(<=(stats.solid_until), grid), 0)
        head = [i for i in 1:cut if valid[i]]
        tail = [i for i in max(cut, 1):length(grid) if valid[i]]

        isempty(head) || lines!(axis, grid[head], stats.median[head];
            color = style.color, linewidth = 2.2 * style.width,
            linestyle = style.linestyle)
        isempty(tail) || lines!(axis, grid[tail], stats.median[tail];
            color = (style.color, 0.75), linewidth = 1.6 * style.width,
            linestyle = unconverged_linestyle(style.linestyle))
    end
end

"""
Small panel above the legend: median runtime of family SIDE_FAMILY against
qubit number, from SIDE_MIN_NQ up to the largest qubit number available.
"""
function plot_side_panel!(axis, runs, exact, nqubits, methods, drawn)
    stats = single_family_medians(runs, exact, nqubits, methods)
    plot_scaling_curves!(axis, nqubits, methods, stats.median, stats.floor,
        stats.incomplete, drawn; linewidth = 1.2, markersize = 3)
end

# =============================================================================
# Figure
# =============================================================================

function main(input_dir, output_dir)
    inputs = load_inputs(input_dir)
    qstats = [input.qstat for input in inputs]

    nqubits = sort(unique(q.nQubit for q in qstats))
    groups = ordered_groups(unique(q.exact_data for q in qstats))
    present = union((keys(q.methods) for q in qstats)...)
    methods = vcat([m for m in METHODS_ORDER if m in present],
        sort([m for m in present if !(m in METHODS_ORDER)]))

    runs = collect_crossings(inputs, INFIDELITY_THRESHOLD)
    print_iterations(runs, nqubits)
    # print_iterations(runs, groups, nqubits, methods)

    runtime = family_weighted_medians(runs, groups, nqubits, methods, :time)
    iters = family_weighted_medians(runs, groups, nqubits, methods, :iters)
    runtime_floor = family_weighted_medians(runs, groups, nqubits, methods, :time_floor)
    iters_floor = family_weighted_medians(runs, groups, nqubits, methods, :iters_floor)

    # Cells where at least one run never reached the threshold.
    incomplete = Dict(exact => [
        any(run -> isinf(run.time), get(runs, (exact, nq, method), NamedTuple[]))
        for nq in nqubits, method in methods] for exact in groups)

    figure = Figure()
    drawn = Set{String}()

    for (column, exact) in enumerate(groups)
        axis = Axis(figure[1, column];
            width = PANEL_WIDTH, height = PANEL_HEIGHT,
            xlabel = "# qubits", ylabel = column == 1 ? "runtime [s]" : "",
            title = exact_data_label(exact),
            yscale = log10, xticks = nqubits,
            xgridvisible = false, ygridvisible = false)

        plot_scaling_curves!(axis, nqubits, methods, runtime[exact],
            runtime_floor[exact], incomplete[exact], drawn;
            linewidth = 2.5, markersize = 6)

        inset = Axis(figure[1, column];
            width = Relative(0.35), height = Relative(0.35),
            halign = :right, valign = 0.16,
            tellwidth = false, tellheight = false,
            ylabel = "# iter.", yscale = log10, xticks = nqubits,
            xlabelsize = 7pt, ylabelsize = 7pt,
            xticklabelsize = 6pt, yticklabelsize = 6pt,
            xticksize = 2, yticksize = 2,
            xlabelpadding = 0, ylabelpadding = 0,
            xgridvisible = false, ygridvisible = false)

        plot_scaling_curves!(inset, nqubits, methods, iters[exact],
            iters_floor[exact], incomplete[exact], drawn;
            linewidth = 1.6, markersize = 4)

        text!(axis, 0.02, 0.98; text = "($(panel_letter(column)))",
            space = :relative, align = (:left, :top), fontsize = 10pt, font = :bold)
    end

    for (column, exact) in enumerate(groups)
        # Largest qubit number of this exact-data group.
        nq = maximum(q.nQubit for q in qstats if q.exact_data == exact)
        pooled = collect_histories(inputs, exact, nq, methods)

        axis = Axis(figure[2, column];
            width = PANEL_WIDTH, height = PANEL_HEIGHT,
            xlabel = "runtime [s]", ylabel = column == 1 ? "infidelity with MLE" : "",
            xscale = log10, yscale = log10,
            xgridvisible = false, ygridvisible = false)

        plot_trajectories!(axis, pooled, methods, INFIDELITY_THRESHOLD, drawn)

        text!(axis, 0.98, 0.96; text = "($(panel_letter(length(groups) + column + 1)))",
            space = :relative, align = (:right, :top), fontsize = 10pt, font = :bold)
    end

    # Right-hand column: small plot on top, legend below it.
    hqn_inputs = load_hqn_inputs(input_dir)
    side_inputs = vcat(inputs, hqn_inputs)
    side_runs = collect_crossings(side_inputs, INFIDELITY_THRESHOLD)

    side_qstats = [input.qstat for input in side_inputs]
    side_group = first(ordered_groups(unique(q.exact_data for q in hqn_inputs .|> (x -> x.qstat))))
    side_nqubits = sort(unique(q.nQubit for q in side_qstats
        if q.exact_data == side_group && q.nQubit >= SIDE_MIN_NQ))

    side_present = union((keys(q.methods) for q in side_qstats)...)
    side_methods = vcat([m for m in METHODS_ORDER if m in side_present],
        sort([m for m in side_present if !(m in METHODS_ORDER)]))

    side = GridLayout(figure[:, length(groups) + 1])

    side_axis = Axis(side[1, 1];
        width = SIDE_WIDTH, height = SIDE_HEIGHT,
        xlabel = "# qubits", ylabel = "runtime [s]",
        yscale = log10, xticks = side_nqubits,
        titlesize = 7pt, xlabelsize = 7pt, ylabelsize = 7pt,
        xticklabelsize = 6pt, yticklabelsize = 6pt,
        xticksize = 2, yticksize = 2,
        xgridvisible = false, ygridvisible = false)

    plot_side_panel!(side_axis, side_runs, side_group, side_nqubits, side_methods, drawn)

    text!(side_axis, 0.04, 0.96; text = "($(panel_letter(3)))",
        space = :relative, align = (:left, :top), fontsize = 8pt, font = :bold)

    legend_methods = [m for m in methods if m in drawn]
    Legend(side[2, 1],
        [LineElement(color = method_style(m).color,
            linewidth = 2.5 * method_style(m).width,
            linestyle = method_style(m).linestyle) for m in legend_methods],
        [method_label(m) for m in legend_methods];
        framevisible = false, valign = :top)

    rowgap!(side, 50)

    # legend_methods = [m for m in methods if m in drawn]
    # Legend(figure[:, length(groups) + 1],
    #     [LineElement(color = method_style(m).color,
    #         linewidth = 2.5 * method_style(m).width,
    #         linestyle = method_style(m).linestyle) for m in legend_methods],
    #     [method_label(m) for m in legend_methods];
    #     framevisible = false)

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
