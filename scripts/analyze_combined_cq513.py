#!/usr/bin/env python3
"""Combine the 463 held-out and 50 development results descriptively."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from analyze_formal_results import (
    bootstrap_mean_ci,
    holm_adjust,
    paired_permutation_pvalue,
)


ROOT = Path(__file__).resolve().parents[1]
METHODS = (
    "direct",
    "plan_then_generate",
    "best_of_n",
    "self_refine",
    "eqpr",
    "cars_incumbent_anchored",
)
BASELINES = METHODS[:-1]
PAIRWISE_BASELINES = tuple(
    method for method in BASELINES if method != "self_refine"
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def pairwise_directory(baseline: str) -> str:
    return (
        "pairwise_winrate"
        if baseline == "eqpr"
        else f"pairwise_winrate_vs_{baseline}"
    )


def wilson_interval(successes: int, total: int) -> list[float]:
    if total == 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    half = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / total
            + z * z / (4 * total * total)
        )
        / denominator
    )
    return [centre - half, centre + half]


def ledger_summary(paths: list[Path]) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "failed_ledger_rows": 0,
        }
    )
    for path in paths:
        for row in read_jsonl(path):
            method = str(row.get("context", {}).get("method", ""))
            if method not in METHODS:
                continue
            usage = row.get("usage") or {}
            summary[method]["calls"] += int(usage.get("calls", 0))
            summary[method]["prompt_tokens"] += int(
                usage.get("prompt_tokens", 0)
            )
            summary[method]["completion_tokens"] += int(
                usage.get("completion_tokens", 0)
            )
            summary[method]["total_tokens"] += int(
                usage.get("total_tokens", 0)
            )
            if row.get("status") != "success":
                summary[method]["failed_ledger_rows"] += 1
    return dict(summary)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=("qwen37flash", "deepseekv4flash"),
        required=True,
    )
    parser.add_argument("--bootstrap-repetitions", type=int, default=20_000)
    parser.add_argument("--permutation-repetitions", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=20_260_724)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    heldout = (
        ROOT / f"outputs/formal_main_edumath_cq_{args.model}_v1"
    )
    development = (
        ROOT
        / f"outputs/formal_supplement_edumath_cq50_{args.model}_v1"
    )
    roots = (heldout, development)
    self_refine_root = (
        ROOT / f"outputs/formal_self_refine_cq513_{args.model}_v1"
    )
    score_paths = [
        root / "eqpr_critic_scores/all_scores.jsonl" for root in roots
    ]
    by_method: dict[str, dict[str, dict[str, Any]]] = {
        method: {} for method in METHODS
    }
    partition_by_id: dict[str, str] = {}
    for partition, path in zip(("held-out", "development"), score_paths):
        for row in read_jsonl(path):
            method = str(row["method"])
            contract_id = str(row["contract_id"])
            if method in by_method:
                if contract_id in by_method[method]:
                    raise ValueError(
                        f"duplicate {method}/{contract_id} across partitions"
                    )
                by_method[method][contract_id] = row
                partition_by_id[contract_id] = partition
    self_refine_scores = (
        self_refine_root / "eqpr_critic_scores/all_scores.jsonl"
    )
    if self_refine_scores.exists():
        for row in read_jsonl(self_refine_scores):
            if row.get("method") != "self_refine":
                continue
            contract_id = str(row["contract_id"])
            if contract_id in by_method["self_refine"]:
                raise ValueError(
                    f"duplicate self_refine/{contract_id}"
                )
            by_method["self_refine"][contract_id] = row

    incomplete = {
        method: len(rows)
        for method, rows in by_method.items()
        if len(rows) != 513
    }
    if incomplete:
        raise ValueError(f"incomplete combined scores: {incomplete}")

    rng = random.Random(args.seed)
    result: dict[str, Any] = {
        "analysis_role": "mixed-partition-descriptive",
        "model": args.model,
        "n": 513,
        "partitions": {"held-out": 463, "development": 50},
        "pooling_warning": (
            "The development partition informed method development. "
            "These pooled estimates are descriptive, not pure held-out "
            "confirmatory estimates."
        ),
        "methods": {},
        "paired_against_eqpr": {},
        "paired_against_cars": {},
        "cars_pairwise": {},
        "blind_pairwise": {},
        "score_based_pairwise": {},
        "statistics": {
            "bootstrap_repetitions": args.bootstrap_repetitions,
            "permutation_repetitions": args.permutation_repetitions,
            "seed": args.seed,
            "multiple_comparison_correction": "Holm",
        },
    }

    ledger = ledger_summary(
        [
            *(root / "generation_usage.jsonl" for root in roots),
            self_refine_root / "generation_usage.jsonl",
        ]
    )
    for method, rows_by_id in by_method.items():
        scores = [
            float(rows_by_id[contract_id]["score"])
            for contract_id in sorted(rows_by_id)
        ]
        usage = ledger[method]
        result["methods"][method] = {
            "n": len(scores),
            "mean_score": statistics.mean(scores),
            "bootstrap_mean_95_ci": bootstrap_mean_ci(
                scores,
                rng=rng,
                repetitions=args.bootstrap_repetitions,
            ),
            "standard_deviation": statistics.stdev(scores),
            "median": statistics.median(scores),
            "minimum": min(scores),
            "maximum": max(scores),
            "natural_run_generation": {
                **usage,
                "calls_per_item": usage["calls"] / 513,
                "tokens_per_item": usage["total_tokens"] / 513,
            },
        }

    eqpr = by_method["eqpr"]
    raw_pvalues: dict[str, float] = {}
    for method in METHODS:
        if method == "eqpr":
            continue
        differences = [
            float(by_method[method][contract_id]["score"])
            - float(eqpr[contract_id]["score"])
            for contract_id in sorted(eqpr)
        ]
        raw_pvalues[method] = paired_permutation_pvalue(
            differences,
            rng=rng,
            repetitions=args.permutation_repetitions,
        )
        result["paired_against_eqpr"][method] = {
            "n": len(differences),
            "mean_difference_method_minus_eqpr": statistics.mean(
                differences
            ),
            "bootstrap_mean_difference_95_ci": bootstrap_mean_ci(
                differences,
                rng=rng,
                repetitions=args.bootstrap_repetitions,
            ),
            "wins": sum(value > 0 for value in differences),
            "ties": sum(value == 0 for value in differences),
            "losses": sum(value < 0 for value in differences),
            "paired_permutation_pvalue": raw_pvalues[method],
        }
    adjusted = holm_adjust(raw_pvalues)
    for method, value in adjusted.items():
        result["paired_against_eqpr"][method][
            "holm_adjusted_pvalue"
        ] = value

    cars = by_method["cars_incumbent_anchored"]
    raw_cars_pvalues: dict[str, float] = {}
    for method in BASELINES:
        differences = [
            float(cars[contract_id]["score"])
            - float(by_method[method][contract_id]["score"])
            for contract_id in sorted(cars)
        ]
        raw_cars_pvalues[method] = paired_permutation_pvalue(
            differences,
            rng=rng,
            repetitions=args.permutation_repetitions,
        )
        result["paired_against_cars"][method] = {
            "n": len(differences),
            "mean_difference_cars_minus_method": statistics.mean(
                differences
            ),
            "bootstrap_mean_difference_95_ci": bootstrap_mean_ci(
                differences,
                rng=rng,
                repetitions=args.bootstrap_repetitions,
            ),
            "cars_wins": sum(value > 0 for value in differences),
            "ties": sum(value == 0 for value in differences),
            "method_wins": sum(value < 0 for value in differences),
            "paired_permutation_pvalue": raw_cars_pvalues[method],
        }
    adjusted_cars = holm_adjust(raw_cars_pvalues)
    for method, value in adjusted_cars.items():
        result["paired_against_cars"][method][
            "holm_adjusted_pvalue"
        ] = value

    for method_a in METHODS:
        result["score_based_pairwise"][method_a] = {}
        for method_b in METHODS:
            if method_a == method_b:
                wins = 0
                losses = 0
                ties = 513
            else:
                differences = [
                    float(by_method[method_a][contract_id]["score"])
                    - float(by_method[method_b][contract_id]["score"])
                    for contract_id in sorted(by_method[method_a])
                ]
                wins = sum(value > 0 for value in differences)
                losses = sum(value < 0 for value in differences)
                ties = sum(value == 0 for value in differences)
            result["score_based_pairwise"][method_a][method_b] = {
                "n": wins + losses + ties,
                "wins": wins,
                "losses": losses,
                "ties": ties,
                "tie_adjusted_win_rate": (
                    wins + 0.5 * ties
                ) / (wins + losses + ties),
            }

    for baseline in PAIRWISE_BASELINES:
        summaries = [
            json.loads(
                (
                    root
                    / pairwise_directory(baseline)
                    / "summary.json"
                ).read_text(encoding="utf-8")
            )
            for root in roots
        ]
        wins = sum(int(row["cars_wins"]) for row in summaries)
        losses = sum(int(row["baseline_wins"]) for row in summaries)
        ties = sum(int(row["ties"]) for row in summaries)
        decisive = wins + losses
        result["cars_pairwise"][baseline] = {
            "n": wins + losses + ties,
            "cars_wins": wins,
            "baseline_wins": losses,
            "ties": ties,
            "win_rate_all": wins / (wins + losses + ties),
            "win_rate_decisive": wins / decisive,
            "win_rate_decisive_wilson_95_ci": wilson_interval(
                wins, decisive
            ),
        }

    matrix_root = (
        ROOT / f"outputs/formal_pairwise_matrix_cq513_{args.model}_v1"
    )
    for method_a in METHODS:
        result["blind_pairwise"][method_a] = {}
        for method_b in METHODS:
            if method_a == method_b:
                result["blind_pairwise"][method_a][method_b] = {
                    "n": 513,
                    "wins": 0,
                    "losses": 0,
                    "ties": 513,
                    "win_rate_decisive": 0.5,
                    "win_rate_decisive_wilson_95_ci": [0.5, 0.5],
                    "diagonal_convention": True,
                }
                continue

            index_a = METHODS.index(method_a)
            index_b = METHODS.index(method_b)
            first, second = (
                (method_a, method_b)
                if index_a < index_b
                else (method_b, method_a)
            )
            if (
                second == "cars_incumbent_anchored"
                and first in PAIRWISE_BASELINES
            ):
                audit = result["cars_pairwise"][first]
                first_wins = int(audit["baseline_wins"])
                second_wins = int(audit["cars_wins"])
                ties = int(audit["ties"])
            else:
                summary_path = (
                    matrix_root
                    / f"{first}_vs_{second}"
                    / "summary.json"
                )
                summary = json.loads(
                    summary_path.read_text(encoding="utf-8")
                )
                if int(summary["n"]) != 513:
                    raise ValueError(
                        f"incomplete blind pairwise summary: {summary_path}"
                    )
                first_wins = int(summary["method_a_wins"])
                second_wins = int(summary["method_b_wins"])
                ties = int(summary["ties"])

            if method_a == first:
                wins, losses = first_wins, second_wins
            else:
                wins, losses = second_wins, first_wins
            decisive = wins + losses
            result["blind_pairwise"][method_a][method_b] = {
                "n": wins + losses + ties,
                "wins": wins,
                "losses": losses,
                "ties": ties,
                "win_rate_decisive": wins / decisive,
                "win_rate_decisive_wilson_95_ci": wilson_interval(
                    wins, decisive
                ),
                "diagonal_convention": False,
            }

    output = args.output or (
        ROOT / f"reports/formal_combined_cq513_statistics_{args.model}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
