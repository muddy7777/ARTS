#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="${PYTHONPATH:-src}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
STAGE="${1:-generate}"
WORKERS_PER_TRACK="${WORKERS_PER_TRACK:-1}"

configs=(
  formal_self_refine_cq513_qwen37flash
  formal_self_refine_cq513_deepseekv4flash
)

mkdir -p tmp/standard_self_refine_logs

run_parallel() {
  local action="$1"
  local pids=()
  for config_name in "${configs[@]}"; do
    local config="configs/${config_name}.yaml"
    if [[ "$action" == "generate" ]]; then
      "$PYTHON_BIN" -m cat_gap.cli run-development \
        --config "$config" \
        --method self_refine \
        --workers "$WORKERS_PER_TRACK" \
        --resume \
        > "tmp/standard_self_refine_logs/${config_name}_generation.log" \
        2>&1 &
    else
      "$PYTHON_BIN" -m cat_gap.cli score-development \
        --config "$config" \
        --methods self_refine \
        --workers "$WORKERS_PER_TRACK" \
        --resume \
        > "tmp/standard_self_refine_logs/${config_name}_scoring.log" \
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

case "$STAGE" in
  generate)
    run_parallel generate
    ;;
  score)
    run_parallel score
    ;;
  all)
    run_parallel generate
    run_parallel score
    ;;
  *)
    echo "usage: $0 {generate|score|all}" >&2
    exit 2
    ;;
esac
