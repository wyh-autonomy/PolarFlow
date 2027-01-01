#!/usr/bin/env bash
set -euo pipefail

if [[ $# == 1 && $1 == --check-cache ]]; then
    check_only=1
elif [[ ( $# == 1 || $# == 2 ) && ( $1 == sft || $1 == rl ) ]]; then
    check_only=0
    stage=$1
    checkpoint=${2:-weights/polarflow_${stage}.pt}
    [[ -f "$checkpoint" ]] || { echo "Missing PolarFlow $stage weights" >&2; exit 1; }
    output="${OUTPUT_ROOT:-runs/navtest}/$stage"
    [[ ! -e "$output" ]] || { echo "Choose a fresh OUTPUT_ROOT." >&2; exit 1; }
else
    echo "Usage: bash scripts/navtest.sh {sft|rl} [CHECKPOINT]  or  bash scripts/navtest.sh --check-cache" >&2
    exit 2
fi

: "${OPENSCENE_DATA_ROOT:?Set OPENSCENE_DATA_ROOT to the test dataset root}"
: "${NAVSIM_V1_ROOT:?Set NAVSIM_V1_ROOT to the NAVSIM v1.1 checkout}"
: "${NAVSIM_V2_ROOT:?Set NAVSIM_V2_ROOT to the NAVSIM v2.2 checkout}"
: "${NAVSIM_V1_METRIC_CACHE:?Set NAVSIM_V1_METRIC_CACHE to the NAVSIM v1.1 navtest cache}"
: "${NAVSIM_V2_METRIC_CACHE:?Set NAVSIM_V2_METRIC_CACHE to the NAVSIM v2.2 one-stage navtest cache}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$OPENSCENE_DATA_ROOT/maps}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

run_devkit() {
    local root=$1
    shift
    [[ -d "$root/navsim" ]] || { echo "Invalid NAVSIM checkout" >&2; exit 1; }
    PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" python -m "$@"
}

if (( check_only )); then
    run_devkit "$NAVSIM_V1_ROOT" polarflow.navtest --check-cache \
        --protocol v1 --metric-cache-path "$NAVSIM_V1_METRIC_CACHE"
    run_devkit "$NAVSIM_V2_ROOT" polarflow.navtest --check-cache \
        --protocol v2 --metric-cache-path "$NAVSIM_V2_METRIC_CACHE"
    exit 0
fi

predictions="$output/predictions.npz"
run_devkit "$NAVSIM_V2_ROOT" polarflow.navtest --check-cache \
    --protocol v2 --metric-cache-path "$NAVSIM_V2_METRIC_CACHE" >/dev/null
run_devkit "$NAVSIM_V1_ROOT" polarflow.predict_navtest \
    --checkpoint "$checkpoint" --stage "$stage" --data-root "$OPENSCENE_DATA_ROOT" \
    --metric-cache-path "$NAVSIM_V1_METRIC_CACHE" --output "$predictions" \
    --workers "${INPUT_WORKERS:-4}" --device "${DEVICE:-cuda}"
for protocol in v1 v2; do
    root=$NAVSIM_V1_ROOT
    cache=$NAVSIM_V1_METRIC_CACHE
    if [[ $protocol == v2 ]]; then
        root=$NAVSIM_V2_ROOT
        cache=$NAVSIM_V2_METRIC_CACHE
    fi
    run_devkit "$root" polarflow.navtest --protocol "$protocol" --metric-cache-path "$cache" \
        --predictions "$predictions" --output "$output" --workers "${SCORE_WORKERS:-8}"
done
