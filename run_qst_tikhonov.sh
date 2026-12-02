#!/usr/bin/env bash
set -euo pipefail

JULIA="${JULIA:-julia}"
JULIA_CHANNEL="${JULIA_CHANNEL:-1.13.3}"
JULIA_PROJECT_DIR="${JULIA_PROJECT_DIR:-.}"
JULIA_SCRIPT="${JULIA_SCRIPT:-./scripts/qst_qmt_tikhonov.jl}"

OUT_DIR="${OUT_DIR:-./data/tikhonov}"
PLOT_DIR="${PLOT_DIR:-./data/plots}"
LOG_DIR="${LOG_DIR:-${OUT_DIR}/logs}"

NQUBIT="${NQUBIT:-10}"
NINIT="${NINIT:-5}"
NTARG="${NTARG:-10}"

log()  { printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"; }
die()  { printf '[%s] ERROR: %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >&2; exit 1; }

preflight() {
    command -v "$JULIA" >/dev/null 2>&1 || die "julia not found on PATH (JULIA=$JULIA)"
    [[ -f "$JULIA_SCRIPT" ]]       || die "script not found: $JULIA_SCRIPT"
    [[ -d "$JULIA_PROJECT_DIR" ]]  || die "julia project dir not found: $JULIA_PROJECT_DIR"

    [[ "$NQUBIT" =~ ^[0-9]+$ && "$NQUBIT" -gt 0 ]] || die "NQUBIT must be a positive integer"
    [[ "$NINIT"  =~ ^[0-9]+$ && "$NINIT"  -gt 0 ]] || die "NINIT must be a positive integer"
    [[ "$NTARG"  =~ ^[0-9]+$ && "$NTARG"  -gt 0 ]] || die "NTARG must be a positive integer"

    mkdir -p "$OUT_DIR" "$PLOT_DIR" "$LOG_DIR"
}

run_case() {
    local nq="$1" ninit="$2" ntarget="$3"
    local -a args
    local log_file="${LOG_DIR}/tikhonov_nq${nq}_ninit${ninit}_ntarg${ntarget}.log"

    args=(
        +"$JULIA_CHANNEL" -t 16 --project="$JULIA_PROJECT_DIR" "$JULIA_SCRIPT"
        "$nq" "$ninit" "$ntarget"
        --outdir "$OUT_DIR"
    )

    log "START nq=${nq} ninit=${ninit} ntarg=${ntarget}"
    "$JULIA" "${args[@]}" 2>&1 | tee "$log_file"
    log "DONE  (log: ${log_file})"
}

main() {
    preflight

    run_case "$NQUBIT" "$NINIT" "$NTARG"

    "$JULIA" +"$JULIA_CHANNEL" --project="$JULIA_PROJECT_DIR" \
        ./scripts/plot_optimizer_selection_violin.jl "$OUT_DIR" "$PLOT_DIR"
}

main "$@"
