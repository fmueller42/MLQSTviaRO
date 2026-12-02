#!/usr/bin/env bash
set -euo pipefail

JULIA="${JULIA:-julia}"
JULIA_CHANNEL="${JULIA_CHANNEL:-1.13.3}"
JULIA_PROJECT_DIR="${JULIA_PROJECT_DIR:-.}"
JULIA_SCRIPT="${JULIA_SCRIPT:-./scripts/qst_qmt_benchmark.jl}"
JULIA_SCRIPT_SQN="${JULIA_SCRIPT_SQN:-./scripts/qst_qmt_benchmark_hqn.jl}"

OUT_DIR="${OUT_DIR:-./data/raw}"
PLOT_DIR="${PLOT_DIR:-./data/plots}"
PRESAMPLES="${PRESAMPLES:-./data/states}"
LOG_DIR="${LOG_DIR:-${OUT_DIR}/logs}"

RANDOM_PRIOR="${RANDOM_PRIOR:-false}"

NLSAMPLE="${NLSAMPLE:-60}"
NHSAMPLE="${NHSAMPLE:-15}"
NRSAMPLE="${NRSAMPLE:-3}"
NQ_MIN="${NQ_MIN:-1}"
NQ_MAX="${NQ_MAX:-13}"

LNQ_THRESHOLD="${LNQ_THRESHOLD:-6}"
HNQ_THRESHOLD="${HNQ_THRESHOLD:-9}"
SNQ_THRESHOLD="${SNQ_THRESHOLD:-11}"
RNQ_THRESHOLD="${RNQ_THRESHOLD:-12}"


LNQ_METHODS_S=(RLB LHYB TRSLB EHYB TRSO SHYBO CHOLO CHYBO LB PGD SDP)
LNQ_METHODS_E=(RLB LHYB TRSLB EHYB TRSO SHYBO CHOLO CHYBO LB LI PGD SDP)
NQ_METHODS=(RLB LHYB TRSLB EHYB TRSO SHYBO CHOLO CHYBO LB PGD)
HNQ_METHODS=(RLB LHYB TRSLB EHYB TRSO SHYBO CHOLO CHYBO LB)
SNQ_METHODS=(TRSO SHYBO CHOLO CHYBO)
RNQ_METHODS=(TRSO CHOLO)

KEEP_GOING="${KEEP_GOING:-false}"

log()  { printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"; }
die()  { printf '[%s] ERROR: %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >&2; exit 1; }

is_bool() { [[ "$1" == "true" || "$1" == "false" ]]; }

preflight() {
    "$JULIA" +"$JULIA_CHANNEL" --version >/dev/null 2>&1 || die "cannot run '$JULIA +$JULIA_CHANNEL' (juliaup installed? channel added?)"
	[[ -f "$JULIA_SCRIPT_SQN" ]] || die "benchmark script not found: $JULIA_SCRIPT_SQN"
	[[ "$NRSAMPLE" =~ ^[0-9]+$ && "$NRSAMPLE" -gt 0 ]] || die "NRSAMPLE must be a positive integer"
	(( LNQ_THRESHOLD < HNQ_THRESHOLD && HNQ_THRESHOLD < SNQ_THRESHOLD && SNQ_THRESHOLD < RNQ_THRESHOLD )) || die "thresholds must satisfy LNQ < HNQ < SNQ < RNQ"
	
	mkdir -p "$OUT_DIR" "$LOG_DIR" "$PRESAMPLES" "$PLOT_DIR"
}

run_case() {
    local nq="$1" sample_freq="$2"
    local -a args methods
    local label log_file method_tag start elapsed nsample jscript rc=0

	if (( nq > RNQ_THRESHOLD )); then
		nsample="$NRSAMPLE"
	elif (( nq > HNQ_THRESHOLD )); then
		nsample="$NHSAMPLE"
	else
		nsample="$NLSAMPLE"
	fi

	if (( nq > SNQ_THRESHOLD )); then
		jscript="${JULIA_SCRIPT_SQN}"
	else
		jscript="${JULIA_SCRIPT}"
	fi

    args=(
        +$JULIA_CHANNEL -t 16 --project="$JULIA_PROJECT_DIR" "$jscript"
        "$nq" "$nsample" "$sample_freq"
        --outdir "$OUT_DIR"
        --random-prior "$RANDOM_PRIOR"
        -s "$PRESAMPLES"
        --trace
    )

    if (( nq > RNQ_THRESHOLD )); then
        methods=("${RNQ_METHODS[@]}")
    elif (( nq > SNQ_THRESHOLD )); then
        methods=("${SNQ_METHODS[@]}")
    elif (( nq > HNQ_THRESHOLD )); then
        methods=("${HNQ_METHODS[@]}")
    elif (( nq > LNQ_THRESHOLD )); then
        methods=("${NQ_METHODS[@]}")
    elif [[ "$sample_freq" == "true" ]]; then
        methods=("${LNQ_METHODS_S[@]}")
    else
        methods=("${LNQ_METHODS_E[@]}")
    fi
    args+=(--methods "${methods[@]}")

    label="nq=${nq} nSample=${nsample} sample_frequencies=${sample_freq}"
    method_tag=$(IFS=-; printf %s "${methods[*]}")
    log_file="${LOG_DIR}/qst_nq${nq}_freq${sample_freq}_prior${RANDOM_PRIOR}_methods${method_tag,,}.log"

    log "START ${label} random_prior=${RANDOM_PRIOR} methods=${methods[*]}"
    start=$SECONDS

    "$JULIA" "${args[@]}" 2>&1 | tee "$log_file" || rc="${PIPESTATUS[0]}"

    elapsed=$(( SECONDS - start ))
    if (( rc == 0 )); then
        log "DONE  ${label} in ${elapsed}s"
    else
        log "FAIL  ${label} after ${elapsed}s (exit ${rc}, log: ${log_file})"
    fi
    return "$rc"
}

main() {
    preflight

    local -a failures=()
    local nq sample_freq

	"$JULIA" +"$JULIA_CHANNEL" --project="$JULIA_PROJECT_DIR" ./scripts/sample_states.jl

    log "Sweep: nq ${NQ_MIN}..${NQ_MAX}, nSample(low/high)=${NLSAMPLE}/${NHSAMPLE}, random_prior=${RANDOM_PRIOR}"
    log "Output: ${OUT_DIR}  Presamples: ${PRESAMPLES}  Logs: ${LOG_DIR}"
		
	for (( nq = NQ_MIN; nq <= NQ_MAX; nq++ )); do
	    for sample_freq in true false; do
            if (( nq > SNQ_THRESHOLD )) && [[ "$sample_freq" == "false" ]]; then
                log "SKIP  nq=${nq} sample_frequencies=false (nq > SNQ_THRESHOLD=${SNQ_THRESHOLD})"
                continue
            fi
            if ! run_case "$nq" "$sample_freq"; then
                failures+=("nq=${nq} sample_frequencies=${sample_freq}")
                [[ "$KEEP_GOING" == "true" ]] || die "aborting sweep (set KEEP_GOING=true to continue)"
            fi
        done
    done

    if (( ${#failures[@]} > 0 )); then
        log "Sweep finished with ${#failures[@]} failed run(s):"
        printf '  - %s\n' "${failures[@]}" >&2
        exit 1
    fi

    log "Sweep finished successfully."

	"$JULIA" +"$JULIA_CHANNEL" --project="$JULIA_PROJECT_DIR" ./scripts/plot_states_purity.jl "$OUT_DIR" "$PLOT_DIR"
	"$JULIA" +"$JULIA_CHANNEL" --project="$JULIA_PROJECT_DIR" ./scripts/plot_runtime_family_weighted.jl "$OUT_DIR" "$PLOT_DIR"
	"$JULIA" +"$JULIA_CHANNEL" --project="$JULIA_PROJECT_DIR" ./scripts/plot_performance_profile_by_setting.jl "$OUT_DIR" "$PLOT_DIR"
	"$JULIA" +"$JULIA_CHANNEL" --project="$JULIA_PROJECT_DIR" ./scripts/plot_gradnorm_trso_sampled.jl "$OUT_DIR" "$PLOT_DIR"
}

main "$@"
