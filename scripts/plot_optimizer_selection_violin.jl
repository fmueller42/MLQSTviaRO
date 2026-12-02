#!/usr/bin/env julia
# =============================================================================
# plot_optimizer_selection_violin.jl
#
# Paper figure: optimizer_selection_combined_violin.pdf
#
# Evidence for using Tikhonov regularization to select one maximum-likelihood
# estimate among many. For every target state the benchmark solves the same
# problem from several initial states, once per regularization strength λ and
# once without regularization ("none").
#
# (a) Infidelity between every pair of reconstructions of the same state:
#     small means the solver returns the same estimate whatever the start.
# (b) Relative entropy D_KL(f || σ) of the reconstructions: how well they still
#     explain the data, i.e. what the regularization costs.
#
# Each violin is the distribution of log10 of the values (all states pooled),
# with the median as a black line.
#
# Input: the result file of benchmark/qst_qmt_tikhonov.jl
#        (qst_qmt_tikhonov_*.jld2; exactly one such file must be in INPUT_DIR).
#
# Usage:
#     julia --project=. scripts_paper/plot_optimizer_selection_violin.jl INPUT_DIR OUTPUT_DIR
# =============================================================================

using JLD2
using CairoMakie
using LaTeXStrings

# =============================================================================
# Settings
# =============================================================================

const INPUT_PREFIX = "qst_qmt_tikhonov_"
const OUTPUT_FILE = "optimizer_selection_combined_violin.pdf"

# Tick labels of the regularization strengths, in the order the benchmark
# stores them (benchmark_config.tikhonov_lambda = [1e-2, 5e-4, 1e-5]).
const LAMBDA_LABELS = [raw"10^{-2}", raw"5 \cdot 10^{-4}", raw"10^{-5}"]

const COLOR_TIKHONOV = (:blue, 0.85)
const COLOR_NONE = :red

const YLABEL_PAIR = "pair infidelity"
const YLABEL_KL = "relative entropy"

# Values are clamped to this before taking log10 (exact zeros, NaNs).
const LOG_EPS = 1e-16

# At most this many decade ticks per panel.
const MAX_TICKS = 6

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
# Helpers
# =============================================================================

log10_clamped(values) = [log10(isnan(v) ? LOG_EPS : max(LOG_EPS, v)) for v in values]

# Strict upper triangle of a symmetric pair matrix: every pair once.
upper_triangle(M) = [M[i, j] for i in 1:size(M, 1) for j in (i + 1):size(M, 1)]

function input_file(input_dir)
    files = filter(f -> startswith(f, INPUT_PREFIX) && endswith(f, ".jld2"),
        readdir(input_dir))
    length(files) == 1 || error("expected exactly one $(INPUT_PREFIX)*.jld2 " *
        "file in $input_dir, found $(length(files)): $(join(files, ", "))")
    return joinpath(input_dir, only(files))
end

"""
One violin per group in `groups` (vectors of raw values), the first ones in
COLOR_TIKHONOV and the last one in COLOR_NONE, on a log10 axis labelled with
powers of ten.
"""
function violin_panel!(axis, groups, labels)
    logs = [log10_clamped(g) for g in groups]

    for (x, values) in enumerate(logs)
        violin!(axis, fill(x, length(values)), values;
            color = x == length(logs) ? COLOR_NONE : COLOR_TIKHONOV,
            show_median = true, mediancolor = :black)
    end

    axis.xticks = (eachindex(groups), labels)

    all_logs = reduce(vcat, logs)
    exponents = floor(Int, minimum(all_logs)):ceil(Int, maximum(all_logs))
    exponents = exponents[1:cld(length(exponents), MAX_TICKS):end]
    axis.yticks = (collect(exponents), [L"10^{%$k}" for k in exponents])
end

function panel_label!(axis, i)
    text!(axis, 0.02, 0.92; text = "($(Char('a' + i - 1)))",
        space = :relative, align = (:left, :top), fontsize = 10pt, font = :bold)
end

# =============================================================================
# Figure
# =============================================================================

function main(input_dir, output_dir)
    path = input_file(input_dir)
    println("loading $path")
    data = JLD2.load(path)

    # pair_tikhonov[state][λ]  : matrix of pairwise infidelities
    # pair_none[state]         : the same without regularization
    # kl_tikhonov[state][λ]    : relative entropy of each reconstruction
    # kl_none[state]           : the same without regularization
    pair_tikhonov = data["pair_infidelities_tikhonov"]
    pair_none = data["pair_infidelities_unregularized"]
    kl_tikhonov = data["state_relEntropy_tikhonov"]
    kl_none = data["state_relEntropy_unregularized"]

    n_lambda = length(data["benchmark_config"].tikhonov_lambda)
    n_lambda == length(LAMBDA_LABELS) ||
        error("file has $n_lambda λ values, LAMBDA_LABELS has $(length(LAMBDA_LABELS))")

    states = eachindex(pair_tikhonov)

    pair_groups = vcat(
        [reduce(vcat, [upper_triangle(pair_tikhonov[s][λ]) for s in states])
            for λ in 1:n_lambda],
        [reduce(vcat, [upper_triangle(pair_none[s]) for s in states])],
    )
    kl_groups = vcat(
        [reduce(vcat, [kl_tikhonov[s][λ] for s in states]) for λ in 1:n_lambda],
        [reduce(vcat, [kl_none[s] for s in states])],
    )

    labels = vcat([L"$\lambda = %$(l)$" for l in LAMBDA_LABELS], ["none"])

    figure = Figure()

    for (column, (groups, ylabel)) in enumerate(
            [(pair_groups, YLABEL_PAIR), (kl_groups, YLABEL_KL)])
        axis = Axis(figure[1, column];
            width = PANEL_WIDTH, height = PANEL_HEIGHT,
            ylabel = ylabel, xticklabelrotation = π / 4,
            xgridvisible = false, ygridvisible = false)

        violin_panel!(axis, groups, labels)
        panel_label!(axis, column)
    end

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
