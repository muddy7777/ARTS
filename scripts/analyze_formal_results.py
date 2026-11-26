#!/usr/bin/env python3
"""Analyze the frozen EduMath-CQ main experiment with paired statistics."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import yaml


def quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("quantile requires at least one value")
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def bootstrap_mean_ci(
    values: list[float],
    *,
    rng: random.Random,
    repetitions: int,
) -> list[float]:
    if not values:
        raise ValueError("bootstrap requires at least one value")
    means = [
        statistics.mean(rng.choices(values, k=len(values)))
        for _ in range(repetitions)
    ]
    return [quantile(means, 0.025), quantile(means, 0.975)]


def paired_permutation_pvalue(
    differences: list[float],
    *,
    rng: random.Random,
    repetitions: int,
) -> float:
    if not differences:
        raise ValueError("paired permutation requires differences")
    observed = abs(statistics.mean(differences))
    extreme = 0
    for _ in range(repetitions):
        permuted = statistics.mean(
            value if rng.random() < 0.5 else -value
            for value in differences
        )
        if abs(permuted) >= observed:
            extreme += 1
    return (extreme + 1) / (repetitions + 1)


def holm_adjust(pvalues: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvalues.items(), key=lambda row: row[1])
    adjusted: dict[str, float] = {}
    running_maximum = 0.0
    total = len(ordered)
    for rank, (name, pvalue) in enumerate(ordered):
        candidate = min(1.0, (total - rank) * pvalue)
        running_maximum = max(running_maximum, candidate)
        adjusted[name] = running_maximum
    return adjusted


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/formal_main_edumath_cq.yaml"),
    )
    parser.add_argument(
        "--scores",
        type=Path,
        default=Path(
            "outputs/formal_main_edumath_cq_v1/"
            "eqpr_critic_scores/all_scores.jsonl"
        ),
    )
    parser.add_argument(
        "--pairwise-summary",
        type=Path,
        default=Path(
            "outputs/formal_main_edumath_cq_v1/"
            "pairwise_winrate/summary.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/formal_main_statistics.json"),
    )
    parser.add_argument("--bootstrap-repetitions", type=int, default=20_000)
    parser.add_argument("--permutation-repetitions", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=20_260_724)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    methods = list(config["methods"])
    manifest_path = Path(config["experiment"]["sample_manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = int(manifest["expected_count"])
    score_rows = read_jsonl(args.scores)
    by_method: dict[str, dict[str, dict[str, Any]]] = {
        method: {} for method in methods
    }
    for row in score_rows:
        method = str(row["method"])
        if method in by_method:
            by_method[method][str(row["contract_id"])] = row

    incomplete = {
        method: {
            "observed": len(rows),
            "missing": expected - len(rows),
        }
        for method, rows in by_method.items()
        if len(rows) != expected
    }

    rng = random.Random(args.seed)
    summary: dict[str, Any] = {
        "experiment": config["experiment"]["name"],
        "expected_items": expected,
        "methods": {},
        "paired_against_eqpr": {},
        "statistics": {
            "bootstrap_repetitions": args.bootstrap_repetitions,
            "permutation_repetitions": args.permutation_repetitions,
            "seed": args.seed,
            "multiple_comparison_correction": "Holm",
        },
        "incomplete_methods": incomplete,
    }

    for method, rows_by_contract in by_method.items():
        rows = list(rows_by_contract.values())
        scores = [float(row["score"]) for row in rows]
        generation_tokens = sum(
            int(row["generation_cost"]["total_tokens"]) for row in rows
        )
        scoring_tokens = sum(
            int(row["scoring_cost"]["total_tokens"]) for row in rows
        )
        summary["methods"][method] = {
            "n": len(scores),
            "expected_n": expected,
            "completion_rate": len(scores) / expected,
            "mean_score": statistics.mean(scores),
            "bootstrap_mean_95_ci": bootstrap_mean_ci(
                scores,
                rng=rng,
                repetitions=args.bootstrap_repetitions,
            ),
            "standard_deviation": statistics.stdev(scores),
            "median": statistics.median(scores),
            "q1": quantile(scores, 0.25),
            "q3": quantile(scores, 0.75),
            "minimum": min(scores),
            "maximum": max(scores),
            "generation_tokens": generation_tokens,
            "scoring_tokens": scoring_tokens,
            "total_tokens": generation_tokens + scoring_tokens,
            "generation_calls": sum(
                int(row["generation_cost"]["calls"]) for row in rows
            ),
            "scoring_calls": sum(
                int(row["scoring_cost"]["calls"]) for row in rows
            ),
            "generation_tokens_per_item": generation_tokens / len(rows),
        }

    eqpr = by_method["eqpr"]
    raw_pvalues: dict[str, float] = {}
    for method in methods:
        if method == "eqpr":
            continue
        paired_contract_ids = sorted(
            set(by_method[method]).intersection(eqpr)
        )
        differences = [
            float(by_method[method][contract_id]["score"])
            - float(eqpr[contract_id]["score"])
            for contract_id in paired_contract_ids
        ]
        pvalue = paired_permutation_pvalue(
            differences,
            rng=rng,
            repetitions=args.permutation_repetitions,
        )
        raw_pvalues[method] = pvalue
        summary["paired_against_eqpr"][method] = {
            "n": len(differences),
            "expected_n": expected,
            "mean_difference_method_minus_eqpr": statistics.mean(differences),
            "bootstrap_mean_difference_95_ci": bootstrap_mean_ci(
                differences,
                rng=rng,
                repetitions=args.bootstrap_repetitions,
            ),
            "wins": sum(value > 0 for value in differences),
            "ties": sum(value == 0 for value in differences),
            "losses": sum(value < 0 for value in differences),
            "paired_permutation_pvalue": pvalue,
        }
    adjusted = holm_adjust(raw_pvalues)
    for method, pvalue in adjusted.items():
        summary["paired_against_eqpr"][method][
            "holm_adjusted_pvalue"
        ] = pvalue

    output_root = Path(config["outputs"]["directory"])
    cars_root = output_root / "cars_incumbent_anchored"
    termination_reasons: Counter[str] = Counter()
    selected_depths: Counter[str] = Counter()
    for result_path in cars_root.glob("*/result.json"):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        reason = str(result.get("termination_reason", "unknown"))
        termination_reasons[reason.split(":", 1)[0]] += 1
        marker = "selected_depth_"
        selected_depths[
            reason.split(marker, 1)[1].split("_", 1)[0]
            if marker in reason
            else "unknown"
        ] += 1
    summary["cars_search"] = {
        "termination_reasons": dict(sorted(termination_reasons.items())),
        "selected_depths": dict(sorted(selected_depths.items())),
    }

    if args.pairwise_summary.exists():
        summary["cars_vs_eqpr_pairwise"] = json.loads(
            args.pairwise_summary.read_text(encoding="utf-8")
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
