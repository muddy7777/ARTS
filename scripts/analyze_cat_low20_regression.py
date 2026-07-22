#!/usr/bin/env python3
"""Paired statistics for the CAT v4 regression on CAT v3 low-score items."""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    index = round((len(ordered) - 1) * probability)
    return ordered[index]


def bootstrap_mean_ci(
    values: list[float], *, seed: int, repetitions: int
) -> list[float]:
    rng = random.Random(seed)
    means = [
        statistics.mean(rng.choices(values, k=len(values)))
        for _ in range(repetitions)
    ]
    return [percentile(means, 0.025), percentile(means, 0.975)]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [float(row["score"]) for row in rows]
    generation_tokens = sum(
        int(row["generation_cost"]["total_tokens"]) for row in rows
    )
    scoring_tokens = sum(
        int(row["scoring_cost"]["total_tokens"]) for row in rows
    )
    return {
        "n": len(rows),
        "mean_score": statistics.mean(scores),
        "median_score": statistics.median(scores),
        "standard_deviation": statistics.stdev(scores),
        "minimum": min(scores),
        "maximum": max(scores),
        "score_distribution": dict(sorted(Counter(scores).items())),
        "hard_gate_pass_rate": statistics.mean(
            float(row["hard_gate_passed"]) for row in rows
        ),
        "generation_tokens": generation_tokens,
        "scoring_tokens": scoring_tokens,
        "total_tokens": generation_tokens + scoring_tokens,
        "generation_calls": sum(
            int(row["generation_cost"]["calls"]) for row in rows
        ),
        "scoring_calls": sum(
            int(row["scoring_cost"]["calls"]) for row in rows
        ),
    }


def paired(
    left: dict[str, dict[str, Any]],
    right: dict[str, dict[str, Any]],
    *,
    seed: int,
    repetitions: int,
) -> dict[str, Any]:
    ids = sorted(set(left) & set(right))
    differences = [
        float(left[contract_id]["score"]) - float(right[contract_id]["score"])
        for contract_id in ids
    ]
    return {
        "n": len(ids),
        "mean_difference": statistics.mean(differences),
        "median_difference": statistics.median(differences),
        "bootstrap_95_ci": bootstrap_mean_ci(
            differences, seed=seed, repetitions=repetitions
        ),
        "wins": sum(value > 0 for value in differences),
        "ties": sum(value == 0 for value in differences),
        "losses": sum(value < 0 for value in differences),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--v3-scores",
        type=Path,
        default=Path(
            "outputs/edumath_cq50_cat_v3/eqpr_critic_scores/all_scores.jsonl"
        ),
    )
    parser.add_argument(
        "--v4-scores",
        type=Path,
        default=Path(
            "outputs/edumath_cq50_cat_v4_low20_max6000/"
            "eqpr_critic_scores/all_scores.jsonl"
        ),
    )
    parser.add_argument(
        "--eqpr-scores",
        type=Path,
        default=Path("outputs/edumath_cq50/eqpr_critic_scores/all_scores.jsonl"),
    )
    parser.add_argument(
        "--v4-results",
        type=Path,
        default=Path(
            "outputs/edumath_cq50_cat_v4_low20_max6000/"
            "cat_gap_repair_search"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/edumath_cq50_cat_v4_low20_statistics.json"),
    )
    parser.add_argument("--seed", type=int, default=20_260_719)
    parser.add_argument("--bootstrap-repetitions", type=int, default=20_000)
    args = parser.parse_args()

    v4_rows = read_jsonl(args.v4_scores)
    selected_ids = {str(row["contract_id"]) for row in v4_rows}
    v3_rows = [
        row
        for row in read_jsonl(args.v3_scores)
        if str(row["contract_id"]) in selected_ids
        and row["method"] == "cat_gap_repair_search"
    ]
    eqpr_rows = [
        row
        for row in read_jsonl(args.eqpr_scores)
        if str(row["contract_id"]) in selected_ids and row["method"] == "eqpr"
    ]
    if not (len(v3_rows) == len(v4_rows) == len(eqpr_rows) == 20):
        raise SystemExit(
            f"Expected 20 paired rows, got v3={len(v3_rows)}, "
            f"v4={len(v4_rows)}, eqpr={len(eqpr_rows)}"
        )

    by_id = lambda rows: {str(row["contract_id"]): row for row in rows}
    v3_by_id = by_id(v3_rows)
    v4_by_id = by_id(v4_rows)
    eqpr_by_id = by_id(eqpr_rows)

    terminations: Counter[str] = Counter()
    depths: Counter[str] = Counter()
    actions: Counter[str] = Counter()
    internal_scores: list[float] = []
    for result_path in args.v4_results.glob("*/result.json"):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        reason = str(result["termination_reason"])
        terminations[reason.split(":", 1)[0]] += 1
        depth_match = re.search(r"selected_depth_(\d+)", reason)
        depths[depth_match.group(1) if depth_match else "unknown"] += 1
        score_match = re.search(r"_score_([0-9.]+)$", reason)
        if score_match:
            internal_scores.append(float(score_match.group(1)))
        for node in result["trace"]:
            if node.get("action") != "initial_generation":
                actions[str(node.get("action"))] += 1

    external_scores = [float(row["score"]) for row in v4_rows]
    result = {
        "selection": {
            "rule": "CAT v3 external EQPR score <= 6",
            "n": len(selected_ids),
            "diagnostic_subset_warning": (
                "This is a post hoc failure-focused diagnostic subset, "
                "not an unbiased estimate for CQ50."
            ),
        },
        "methods": {
            "cat_v3": summarize(v3_rows),
            "cat_v4_fail_only": summarize(v4_rows),
            "eqpr": summarize(eqpr_rows),
        },
        "paired": {
            "cat_v4_minus_cat_v3": paired(
                v4_by_id,
                v3_by_id,
                seed=args.seed,
                repetitions=args.bootstrap_repetitions,
            ),
            "cat_v4_minus_eqpr": paired(
                v4_by_id,
                eqpr_by_id,
                seed=args.seed + 1,
                repetitions=args.bootstrap_repetitions,
            ),
        },
        "cat_v4_search": {
            "termination_reasons": dict(sorted(terminations.items())),
            "selected_depths": dict(sorted(depths.items())),
            "patch_actions": dict(sorted(actions.items())),
            "patch_nodes": sum(actions.values()),
            "mean_internal_selected_score": statistics.mean(internal_scores),
            "mean_external_score": statistics.mean(external_scores),
            "mean_internal_minus_external": statistics.mean(internal_scores)
            - statistics.mean(external_scores),
        },
        "per_item": [
            {
                "contract_id": contract_id,
                "cat_v3_score": float(v3_by_id[contract_id]["score"]),
                "cat_v4_score": float(v4_by_id[contract_id]["score"]),
                "eqpr_score": float(eqpr_by_id[contract_id]["score"]),
                "v4_minus_v3": float(v4_by_id[contract_id]["score"])
                - float(v3_by_id[contract_id]["score"]),
            }
            for contract_id in sorted(selected_ids)
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
