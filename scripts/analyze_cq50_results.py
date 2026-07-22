#!/usr/bin/env python3
"""Compute reproducible descriptive and paired statistics for the CQ50 run."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


METHODS = [
    "direct",
    "plan_then_generate",
    "structured_self_refine",
    "best_of_n",
    "eqpr",
    "cat_gap_repair_search",
]


def percentile(sorted_values: list[float], probability: float) -> float:
    index = round((len(sorted_values) - 1) * probability)
    return sorted_values[index]


def bootstrap_mean_ci(
    values: list[float],
    rng: random.Random,
    repetitions: int,
) -> list[float]:
    means = sorted(
        statistics.mean(rng.choices(values, k=len(values)))
        for _ in range(repetitions)
    )
    return [percentile(means, 0.025), percentile(means, 0.975)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scores",
        type=Path,
        default=Path("outputs/edumath_cq50/eqpr_critic_scores/all_scores.jsonl"),
    )
    parser.add_argument(
        "--cat-results",
        type=Path,
        default=Path("outputs/edumath_cq50/cat_gap_repair_search"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/edumath_cq50_statistics.json"),
    )
    parser.add_argument("--bootstrap-repetitions", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20_260_719)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.scores.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_method: dict[str, dict[str, dict[str, Any]]] = {
        method: {} for method in METHODS
    }
    for row in rows:
        method = row["method"]
        if method in by_method:
            by_method[method][row["contract_id"]] = row

    missing = {
        method: 50 - len(method_rows)
        for method, method_rows in by_method.items()
        if len(method_rows) != 50
    }
    if missing:
        raise SystemExit(f"Expected 50 scores per method; missing counts: {missing}")

    rng = random.Random(args.seed)
    summary: dict[str, Any] = {
        "bootstrap": {
            "confidence_level": 0.95,
            "repetitions": args.bootstrap_repetitions,
            "seed": args.seed,
        },
        "methods": {},
        "paired_against_eqpr": {},
    }

    for method in METHODS:
        method_rows = list(by_method[method].values())
        scores = [float(row["score"]) for row in method_rows]
        generation_tokens = sum(
            row["generation_cost"]["total_tokens"] for row in method_rows
        )
        scoring_tokens = sum(
            row["scoring_cost"]["total_tokens"] for row in method_rows
        )
        summary["methods"][method] = {
            "n": len(scores),
            "mean_score": statistics.mean(scores),
            "bootstrap_95_ci": bootstrap_mean_ci(
                scores, rng, args.bootstrap_repetitions
            ),
            "standard_deviation": statistics.stdev(scores),
            "median": statistics.median(scores),
            "minimum": min(scores),
            "maximum": max(scores),
            "generation_tokens": generation_tokens,
            "scoring_tokens": scoring_tokens,
            "total_tokens": generation_tokens + scoring_tokens,
            "total_calls": sum(
                row["generation_cost"]["calls"] + row["scoring_cost"]["calls"]
                for row in method_rows
            ),
        }

    eqpr = by_method["eqpr"]
    for method in METHODS:
        if method == "eqpr":
            continue
        differences = [
            float(by_method[method][contract_id]["score"])
            - float(eqpr_row["score"])
            for contract_id, eqpr_row in eqpr.items()
        ]
        summary["paired_against_eqpr"][method] = {
            "mean_difference_method_minus_eqpr": statistics.mean(differences),
            "bootstrap_95_ci": bootstrap_mean_ci(
                differences, rng, args.bootstrap_repetitions
            ),
            "wins": sum(value > 0 for value in differences),
            "ties": sum(value == 0 for value in differences),
            "losses": sum(value < 0 for value in differences),
        }

    termination_reasons: Counter[str] = Counter()
    selected_depths: Counter[str] = Counter()
    for result_path in args.cat_results.glob("*/result.json"):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        reason = str(result.get("termination_reason", "unknown"))
        termination_reasons[reason] += 1
        marker = "selected_depth_"
        if marker in reason:
            selected_depths[reason.split(marker, 1)[1].split("_", 1)[0]] += 1
        else:
            selected_depths["unknown"] += 1
    summary["cat_termination"] = {
        "reasons": dict(sorted(termination_reasons.items())),
        "selected_depth_counts": dict(sorted(selected_depths.items())),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
