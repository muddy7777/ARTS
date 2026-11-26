#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="${PYTHONPATH:-src}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
STAGE="${1:-preflight}"
PREFLIGHT_LIMIT="${PREFLIGHT_LIMIT:-10}"
WORKERS_PER_VARIANT="${WORKERS_PER_VARIANT:-1}"

variants=(
  fixed_width
  no_process_evidence
  no_immediate_patch
)

mkdir -p tmp/cars_ablation_logs

run_generation() {
  local suffix="$1"
  local pids=()
  for variant in "${variants[@]}"; do
    if [[ "$STAGE" == "preflight" ]]; then
      "$PYTHON_BIN" -m cat_gap.cli run-development \
        --config "configs/ablation_cq513_deepseek_${variant}.yaml" \
        --method cars_incumbent_anchored \
        --workers "$WORKERS_PER_VARIANT" \
        --limit "$PREFLIGHT_LIMIT" \
        > "tmp/cars_ablation_logs/${variant}_${suffix}_generation.log" \
        2>&1 &
    elif [[ "$STAGE" == "key50" ]]; then
      "$PYTHON_BIN" -m cat_gap.cli run-development \
        --config "configs/ablation_cq513_deepseek_${variant}.yaml" \
        --method cars_incumbent_anchored \
        --workers "$WORKERS_PER_VARIANT" \
        --limit 50 \
        --resume \
        > "tmp/cars_ablation_logs/${variant}_${suffix}_generation.log" \
        2>&1 &
    else
      "$PYTHON_BIN" -m cat_gap.cli run-development \
        --config "configs/ablation_cq513_deepseek_${variant}.yaml" \
        --method cars_incumbent_anchored \
        --workers "$WORKERS_PER_VARIANT" \
        --resume \
        > "tmp/cars_ablation_logs/${variant}_${suffix}_generation.log" \
        2>&1 &
    fi
    pids+=("$!")
  done
  local status=0
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      status=1
    fi
  done
  return "$status"
}

run_scoring() {
  local suffix="$1"
  local pids=()
  for variant in "${variants[@]}"; do
    "$PYTHON_BIN" -m cat_gap.cli score-development \
      --config "configs/ablation_cq513_deepseek_${variant}.yaml" \
      --methods cars_incumbent_anchored \
      --workers "$WORKERS_PER_VARIANT" \
      --resume \
      > "tmp/cars_ablation_logs/${variant}_${suffix}_scoring.log" \
      2>&1 &
    pids+=("$!")
  done
  local status=0
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      status=1
    fi
  done
  return "$status"
}

case "$STAGE" in
  preflight)
    run_generation preflight
    run_scoring preflight
    ;;
  full)
    run_generation full
    ;;
  key50)
    run_generation key50
    run_scoring key50
    ;;
  score)
    run_scoring full
    ;;
  *)
    echo "usage: $0 {preflight|key50|full|score}" >&2
    exit 2
    ;;
esac
