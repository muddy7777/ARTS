from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import Any

import yaml

from cat_gap.io import read_json, read_jsonl, write_json
from cat_gap.llm import OpenAICompatibleJSONClient
from cat_gap.models import CandidateItem, GapContract, UsageCost
from cat_gap.verification import verify_candidate

from scripts.run_cars_independent_single_audit import (
    audit_one,
)


ROOT = Path(__file__).resolve().parents[1]


def resolve(path: str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = (len(ordered) - 1) * probability
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return (
        ordered[lower] * (1 - fraction)
        + ordered[upper] * fraction
    )


def paired_bootstrap_ci(
    differences: list[float],
    *,
    seed: int = 20260720,
    repeats: int = 20_000,
) -> list[float]:
    if not differences:
        return [0.0, 0.0]
    rng = random.Random(seed)
    estimates = [
        mean(rng.choice(differences) for _ in differences)
        for _ in range(repeats)
    ]
    return [
        percentile(estimates, 0.025),
        percentile(estimates, 0.975),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/cars_parent_anchor_cq10.yaml"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--baseline-output-root",
        default="",
        help="Optional frozen output directory from which EQPR results are read.",
    )
    parser.add_argument(
        "--candidate-method",
        choices=("cars_parent_anchored", "cars_incumbent_anchored"),
        default="cars_parent_anchored",
    )
    args = parser.parse_args()

    config = yaml.safe_load(resolve(args.config).read_text())
    methods = ("eqpr", args.candidate_method)
    contracts = [
        GapContract.from_dict(row)
        for row in read_jsonl(
            resolve(config["experiment"]["contracts_path"])
        )
    ]
    gold_by_contract = {
        str(row["contract_id"]): str(row.get("gold_question", ""))
        for row in read_jsonl(resolve(config["experiment"]["gold_path"]))
    }
    output_root = resolve(config["outputs"]["directory"])
    baseline_output_root = (
        resolve(args.baseline_output_root)
        if args.baseline_output_root
        else output_root
    )
    audit_root = output_root / "independent_single_audit"
    client = OpenAICompatibleJSONClient(config["scoring"])
    rows: list[dict[str, Any]] = []
    audit_cost = UsageCost()
    audits: dict[tuple[str, str], dict[str, Any]] = {}

    def run_one(
        contract: GapContract, method: str
    ) -> tuple[tuple[str, str], dict[str, Any]]:
        audit_path = audit_root / method / f"{contract.id}.json"
        if args.resume and audit_path.exists():
            return (contract.id, method), read_json(audit_path)
        method_root = baseline_output_root if method == "eqpr" else output_root
        result = read_json(method_root / method / contract.id / "result.json")
        item = CandidateItem.from_dict(result["item"])
        independent = audit_one(
            client,
            contract,
            item,
            reference_questions=[gold_by_contract.get(contract.id, "")],
        )
        deterministic = verify_candidate(item, contract).to_dict()
        audit = {
            "contract_id": contract.id,
            "method": method,
            "score": independent["score"],
            "hard_error": independent["hard_error"],
            "decision": independent["decision"],
            "reason": independent["reason"],
            "contract_blockers": independent["contract_blockers"],
            "dimensions": independent["dimensions"],
            "deterministic": deterministic,
            "audit_usage": independent["usage"],
            "generation_cost": result["cost"],
            "termination_reason": result["termination_reason"],
        }
        write_json(audit_path, audit)
        return (contract.id, method), audit

    tasks = [
        (contract, method)
        for contract in contracts
        for method in methods
    ]
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.workers
    ) as executor:
        futures = {
            executor.submit(run_one, contract, method): (
                contract.id,
                method,
            )
            for contract, method in tasks
        }
        for completed, future in enumerate(
            concurrent.futures.as_completed(futures), start=1
        ):
            key, audit = future.result()
            audits[key] = audit
            print(
                f"[audit {completed}/{len(tasks)}] "
                f"{key[0]} {key[1]}={audit['score']}",
                flush=True,
            )

    for contract_index, contract in enumerate(contracts, start=1):
        contract_row: dict[str, Any] = {
            "contract_id": contract.id,
            "methods": {},
        }
        for method in methods:
            audit = audits[(contract.id, method)]
            usage = audit.get("audit_usage", {})
            audit_cost.add(
                UsageCost(
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    completion_tokens=int(
                        usage.get("completion_tokens", 0)
                    ),
                    calls=int(usage.get("calls", 0)),
                    latency_ms=int(usage.get("latency_ms", 0)),
                )
            )
            contract_row["methods"][method] = audit
        rows.append(contract_row)
        scores = {
            method: contract_row["methods"][method]["score"]
            for method in methods
        }
        print(
            f"[{contract_index}/{len(contracts)}] {contract.id}: "
            f"eqpr={scores['eqpr']} "
            f"cars={scores[args.candidate_method]}",
            flush=True,
        )

    method_summary: dict[str, Any] = {}
    for method in methods:
        audits = [row["methods"][method] for row in rows]
        scores = [float(row["score"]) for row in audits]
        generation_tokens = [
            int(row["generation_cost"]["total_tokens"])
            for row in audits
        ]
        generation_calls = [
            int(row["generation_cost"]["calls"])
            for row in audits
        ]
        method_summary[method] = {
            "mean_score": mean(scores),
            "median_score": median(scores),
            "score_values": scores,
            "hard_error_count": sum(
                bool(row["hard_error"]) for row in audits
            ),
            "audit_decisions": dict(
                Counter(row["decision"] for row in audits)
            ),
            "mean_dimension_scores": {
                dimension: mean(
                    float(row["dimensions"][dimension]["score"])
                    for row in audits
                )
                for dimension in (
                    "mathematical_correctness",
                    "answer_rationale_consistency",
                    "objective_alignment",
                    "cognitive_depth",
                    "distractor_quality",
                    "clarity_completeness",
                    "context_population_fit",
                )
            },
            "contract_blocker_count": sum(
                bool(row.get("contract_blockers")) for row in audits
            ),
            "deterministic_gate_pass_count": sum(
                bool(row["deterministic"]["gate_passed"])
                for row in audits
            ),
            "total_generation_tokens": sum(generation_tokens),
            "mean_generation_tokens": mean(generation_tokens),
            "total_generation_calls": sum(generation_calls),
            "mean_generation_calls": mean(generation_calls),
        }

    differences = [
        float(row["methods"][args.candidate_method]["score"])
        - float(row["methods"]["eqpr"]["score"])
        for row in rows
    ]
    paired = {
        "mean_score_difference_cars_minus_eqpr": mean(differences),
        "median_score_difference_cars_minus_eqpr": median(differences),
        "bootstrap_95_ci": paired_bootstrap_ci(differences),
        "cars_wins": sum(value > 0 for value in differences),
        "eqpr_wins": sum(value < 0 for value in differences),
        "ties": sum(value == 0 for value in differences),
        "per_contract_differences": differences,
        "token_difference_cars_minus_eqpr": (
            method_summary[args.candidate_method][
                "total_generation_tokens"
            ]
            - method_summary["eqpr"]["total_generation_tokens"]
        ),
        "token_relative_change": (
            method_summary[args.candidate_method][
                "total_generation_tokens"
            ]
            / method_summary["eqpr"]["total_generation_tokens"]
            - 1
        ),
        "call_difference_cars_minus_eqpr": (
            method_summary[args.candidate_method][
                "total_generation_calls"
            ]
            - method_summary["eqpr"]["total_generation_calls"]
        ),
    }
    summary = {
        "n": len(rows),
        "candidate_method": args.candidate_method,
        "methods": method_summary,
        "paired": paired,
        "independent_audit_cost": audit_cost.to_dict(),
    }
    write_json(audit_root / "rows.json", rows)
    write_json(audit_root / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
