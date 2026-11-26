#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="${PYTHONPATH:-src}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RECOVERY_PASSES="${RECOVERY_PASSES:-2}"
SCORING_PASSES="${SCORING_PASSES:-2}"
PAIRWISE_PASSES="${PAIRWISE_PASSES:-2}"

models=(qwen37flash deepseekv4flash)
methods=(
  direct
  plan_then_generate
  best_of_n
  structured_self_refine
  eqpr
  cars_incumbent_anchored
)
baselines=(
  direct
  plan_then_generate
  best_of_n
  structured_self_refine
  eqpr
)

mkdir -p \
  tmp/formal_completion_logs/recovery \
  tmp/formal_completion_logs/scoring \
  tmp/formal_completion_logs/pairwise

remaining_generation_failures() {
  find \
    outputs/formal_main_edumath_cq_qwen37flash_v1 \
    outputs/formal_main_edumath_cq_deepseekv4flash_v1 \
    -mindepth 3 -maxdepth 3 -name failure.json | wc -l | tr -d ' '
}

run_recovery_pass() {
  local pass="$1"
  local pids=()
  echo "recovery pass ${pass} starting"
  for model in "${models[@]}"; do
    local config="configs/formal_main_edumath_cq_${model}.yaml"
    for method in "${methods[@]}"; do
      "$PYTHON_BIN" -m cat_gap.cli run-development \
        --config "$config" \
        --method "$method" \
        --workers 1 \
        --resume \
        > "tmp/formal_completion_logs/recovery/${model}_${method}_pass${pass}.log" \
        2>&1 &
      pids+=("$!")
    done
  done
  for pid in "${pids[@]}"; do
    wait "$pid"
  done
  echo "recovery pass ${pass} finished; remaining failures=$(remaining_generation_failures)"
}

run_scoring_pass() {
  local pass="$1"
  local pids=()
  echo "scoring pass ${pass} starting"
  for model in "${models[@]}"; do
    "$PYTHON_BIN" -m cat_gap.cli score-development \
      --config "configs/formal_main_edumath_cq_${model}.yaml" \
      --methods "${methods[@]}" \
      --workers 2 \
      --resume \
      > "tmp/formal_completion_logs/scoring/${model}_pass${pass}.log" \
      2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid"
  done
  echo "scoring pass ${pass} finished"
}

run_pairwise_pass() {
  local pass="$1"
  echo "pairwise pass ${pass} starting"
  for baseline in "${baselines[@]}"; do
    local pids=()
    for model in "${models[@]}"; do
      "$PYTHON_BIN" scripts/run_cars_pairwise_winrate.py \
        --config "configs/formal_main_edumath_cq_${model}.yaml" \
        --candidate-method cars_incumbent_anchored \
        --baseline-method "$baseline" \
        --workers 2 \
        --resume \
        > "tmp/formal_completion_logs/pairwise/${model}_vs_${baseline}_pass${pass}.log" \
        2>&1 &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do
      wait "$pid"
    done
  done
  echo "pairwise pass ${pass} finished"
}

for pass in $(seq 1 "$RECOVERY_PASSES"); do
  if [[ "$(remaining_generation_failures)" == "0" ]]; then
    break
  fi
  run_recovery_pass "$pass"
done

for pass in $(seq 1 "$SCORING_PASSES"); do
  run_scoring_pass "$pass"
done

for pass in $(seq 1 "$PAIRWISE_PASSES"); do
  run_pairwise_pass "$pass"
done

for model in "${models[@]}"; do
  "$PYTHON_BIN" scripts/analyze_formal_results.py \
    --config "configs/formal_main_edumath_cq_${model}.yaml" \
    --scores "outputs/formal_main_edumath_cq_${model}_v1/eqpr_critic_scores/all_scores.jsonl" \
    --pairwise-summary "outputs/formal_main_edumath_cq_${model}_v1/pairwise_winrate/summary.json" \
    --output "reports/formal_main_statistics_${model}.json"
done

echo "formal experiment completion pipeline finished"
