#!/usr/bin/env python3
"""Analyze one-factor CARS ablations against the existing full-method run."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from analyze_formal_results import (
    bootstrap_mean_ci,
    holm_adjust,
    paired_permutation_pvalue,
)
from prepare_cars_ablation_configs import VARIANTS


ROOT = Path(__file__).resolve().parents[1]
METHOD = "cars_incumbent_anchored"
KEY_VARIANTS = (
    "fixed_width",
    "no_process_evidence",
    "no_immediate_patch",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def score_index(paths: list[Path]) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for path in paths:
        for row in read_jsonl(path):
            if row.get("method") != METHOD:
                continue
            contract_id = str(row["contract_id"])
            if contract_id in rows:
                raise ValueError(f"duplicate full CARS score: {contract_id}")
            rows[contract_id] = row
    return rows


def ledger_cost(path: Path) -> dict[str, int]:
    result = {
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "failed_rows": 0,
    }
    for row in read_jsonl(path):
        usage = row.get("usage") or {}
        result["calls"] += int(usage.get("calls", 0))
        result["prompt_tokens"] += int(usage.get("prompt_tokens", 0))
        result["completion_tokens"] += int(
            usage.get("completion_tokens", 0)
        )
        result["total_tokens"] += int(usage.get("total_tokens", 0))
        if row.get("status") != "success":
            result["failed_rows"] += 1
    return result


def paired_result_cost(
    result_root: Path,
    contract_ids: list[str],
) -> dict[str, int]:
    result = {
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
    for contract_id in contract_ids:
        path = result_root / contract_id / "result.json"
        row = json.loads(path.read_text(encoding="utf-8"))
        usage = row["cost"]
        result["calls"] += int(usage.get("calls", 0))
        result["prompt_tokens"] += int(
            usage.get("prompt_tokens", 0)
        )
        result["completion_tokens"] += int(
            usage.get("completion_tokens", 0)
        )
        result["total_tokens"] += int(
            usage.get("total_tokens", 0)
        )
    return result


def paired_result_cost_from_roots(
    result_roots: list[Path],
    contract_ids: list[str],
) -> dict[str, int]:
    result = {
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
    for contract_id in contract_ids:
        paths = [
            root / contract_id / "result.json"
            for root in result_roots
            if (root / contract_id / "result.json").exists()
        ]
        if len(paths) != 1:
            raise ValueError(
                f"expected one full CARS result for {contract_id}, "
                f"found {len(paths)}"
            )
        usage = json.loads(
            paths[0].read_text(encoding="utf-8")
        )["cost"]
        for key in result:
            result[key] += int(usage.get(key, 0))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected", type=int, default=513)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=tuple(VARIANTS),
        default=list(KEY_VARIANTS),
    )
    parser.add_argument("--bootstrap-repetitions", type=int, default=20_000)
    parser.add_argument("--permutation-repetitions", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=20_260_724)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/cars_key_ablation_cq50_deepseek.json",
    )
    args = parser.parse_args()

    full = score_index(
        [
            ROOT
            / "outputs/formal_main_edumath_cq_deepseekv4flash_v1/"
            "eqpr_critic_scores/all_scores.jsonl",
            ROOT
            / "outputs/formal_supplement_edumath_cq50_deepseekv4flash_v1/"
            "eqpr_critic_scores/all_scores.jsonl",
        ]
    )
    rng = random.Random(args.seed)
    output: dict[str, Any] = {
        "analysis_role": "one-factor-ablation",
        "generator": "deepseek-v4-flash",
        "evaluator": "qwen3.7-plus-2026-05-26",
        "expected_items": args.expected,
        "full_cars": {},
        "variants": {},
        "statistics": {
            "bootstrap_repetitions": args.bootstrap_repetitions,
            "permutation_repetitions": args.permutation_repetitions,
            "seed": args.seed,
            "multiple_comparison_correction": "Holm",
        },
    }

    manifest = json.loads(
        (
            ROOT / "data/manifests/edumath_cq513_mixed_v1.json"
        ).read_text(encoding="utf-8")
    )
    analysis_ids = [
        str(value)
        for value in manifest["contract_ids"][: args.expected]
    ]
    full_ids = [value for value in analysis_ids if value in full]
    if len(full_ids) != args.expected:
        raise ValueError(
            f"full CARS has {len(full_ids)} of {args.expected} analysis items"
        )
    full_scores = [float(full[value]["score"]) for value in full_ids]
    full_cost = paired_result_cost_from_roots(
        [
            ROOT
            / "outputs/formal_main_edumath_cq_deepseekv4flash_v1/"
            / METHOD,
            ROOT
            / "outputs/formal_supplement_edumath_cq50_deepseekv4flash_v1/"
            / METHOD,
        ],
        full_ids,
    )
    output["full_cars"] = {
        "n": len(full_scores),
        "mean_score": statistics.mean(full_scores),
        "bootstrap_mean_95_ci": bootstrap_mean_ci(
            full_scores,
            rng=rng,
            repetitions=args.bootstrap_repetitions,
        ),
        "natural_run_generation": {
            **full_cost,
            "calls_per_scored_item": (
                full_cost["calls"] / len(full_scores)
            ),
            "tokens_per_scored_item": (
                full_cost["total_tokens"] / len(full_scores)
            ),
        },
    }

    pvalues: dict[str, float] = {}
    for variant in args.variants:
        overrides = VARIANTS[variant]
        root = ROOT / f"outputs/ablation_cq513_deepseek_{variant}_v1"
        rows = score_index(
            [root / "eqpr_critic_scores/all_scores.jsonl"]
        )
        paired_ids = [value for value in analysis_ids if value in rows]
        scores = [float(rows[value]["score"]) for value in paired_ids]
        differences = [
            float(rows[value]["score"]) - float(full[value]["score"])
            for value in paired_ids
        ]
        termination = Counter()
        selected_depth = Counter()
        for result_path in (
            root / METHOD
        ).glob("*/result.json"):
            result = json.loads(result_path.read_text(encoding="utf-8"))
            reason = str(result.get("termination_reason", "unknown"))
            termination[reason.split(":", 1)[0]] += 1
            marker = "selected_depth_"
            depth = (
                reason.split(marker, 1)[1].split("_", 1)[0]
                if marker in reason
                else "unknown"
            )
            selected_depth[depth] += 1
        failures = list((root / METHOD).glob("*/failure.json"))
        paired_cost = paired_result_cost(
            root / METHOD,
            paired_ids,
        )
        operational_ledger = ledger_cost(
            root / "generation_usage.jsonl"
        )
        row: dict[str, Any] = {
            "overrides": overrides,
            "n_generated": len(
                list((root / METHOD).glob("*/result.json"))
            ),
            "n_scored": len(scores),
            "n_failures": len(failures),
            "mean_score": statistics.mean(scores) if scores else None,
            "bootstrap_mean_95_ci": (
                bootstrap_mean_ci(
                    scores,
                    rng=rng,
                    repetitions=args.bootstrap_repetitions,
                )
                if scores
                else None
            ),
            "paired_n": len(differences),
            "mean_difference_variant_minus_full": (
                statistics.mean(differences) if differences else None
            ),
            "bootstrap_difference_95_ci": (
                bootstrap_mean_ci(
                    differences,
                    rng=rng,
                    repetitions=args.bootstrap_repetitions,
                )
                if differences
                else None
            ),
            "score_wins_ties_losses_vs_full": {
                "wins": sum(value > 0 for value in differences),
                "ties": sum(value == 0 for value in differences),
                "losses": sum(value < 0 for value in differences),
            },
            "natural_run_generation": {
                **paired_cost,
                "calls_per_scored_item": (
                    paired_cost["calls"] / len(scores)
                    if scores
                    else None
                ),
                "tokens_per_scored_item": (
                    paired_cost["total_tokens"] / len(scores)
                    if scores
                    else None
                ),
            },
            "operational_ledger_all_generated_items": (
                operational_ledger
            ),
            "termination_reasons": dict(sorted(termination.items())),
            "selected_depths": dict(sorted(selected_depth.items())),
        }
        if differences:
            pvalue = paired_permutation_pvalue(
                differences,
                rng=rng,
                repetitions=args.permutation_repetitions,
            )
            pvalues[variant] = pvalue
            row["paired_permutation_pvalue"] = pvalue
        output["variants"][variant] = row

    adjusted = holm_adjust(pvalues)
    for variant, value in adjusted.items():
        output["variants"][variant]["holm_adjusted_pvalue"] = value

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
