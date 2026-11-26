#!/usr/bin/env python3
"""Complete the missing blind, order-swapped pairwise method comparisons."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from cat_gap.io import read_json, read_jsonl, write_json
from cat_gap.llm import OpenAICompatibleJSONClient
from cat_gap.models import CandidateItem, GapContract, UsageCost

from run_cars_pairwise_winrate import (
    PAIRWISE_CONTRACT_ONLY_PROTOCOL_VERSION,
    PAIRWISE_PROTOCOL_VERSION,
    compare_one,
    dictionary_hash,
    model_config,
    wilson_interval,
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
TRACKS = ("qwen37flash", "deepseekv4flash")
EXISTING_ARTS_BASELINES = {
    "direct",
    "plan_then_generate",
    "best_of_n",
    "eqpr",
}


def track_config(track: str) -> Path:
    return ROOT / f"configs/formal_self_refine_cq513_{track}.yaml"


def track_output_root(track: str, reference_policy: str) -> Path:
    if reference_policy == "contract-only":
        return ROOT / f"outputs/formal_pairwise_contract_only_{track}_v1"
    return ROOT / f"outputs/formal_pairwise_matrix_cq513_{track}_v1"


def method_roots(track: str, method: str) -> tuple[Path, ...]:
    if method == "self_refine":
        return (
            ROOT / f"outputs/formal_self_refine_cq513_{track}_v1",
        )
    return (
        ROOT / f"outputs/formal_main_edumath_cq_{track}_v1",
        ROOT / f"outputs/formal_supplement_edumath_cq50_{track}_v1",
    )


def result_index(track: str, method: str) -> dict[str, Path]:
    indexed: dict[str, Path] = {}
    for root in method_roots(track, method):
        for path in sorted((root / method).glob("*/result.json")):
            contract_id = path.parent.name
            if contract_id in indexed:
                raise ValueError(
                    f"duplicate result for {track}/{method}/{contract_id}"
                )
            indexed[contract_id] = path
    return indexed


def scoring_hash(
    scoring: dict[str, Any],
    method_a: str,
    method_b: str,
    reference_policy: str,
) -> str:
    protocol_version = (
        PAIRWISE_CONTRACT_ONLY_PROTOCOL_VERSION
        if reference_policy == "contract-only"
        else PAIRWISE_PROTOCOL_VERSION
    )
    fingerprint = {
        "pairwise_protocol_version": protocol_version,
        "model_config": {
            key: value
            for key, value in scoring.items()
            if key not in {"env_file", "usage_ledger_path"}
        },
        "method_a": method_a,
        "method_b": method_b,
        "order_protocol": "both_orders_unanimous_else_tie",
        "reference_policy": reference_policy,
    }
    return dictionary_hash(fingerprint)


def requested_pairs(include_existing_arts: bool) -> list[tuple[str, str]]:
    pairs = list(itertools.combinations(METHODS, 2))
    if include_existing_arts:
        return pairs
    return [
        (method_a, method_b)
        for method_a, method_b in pairs
        if not (
            method_b == "cars_incumbent_anchored"
            and method_a in EXISTING_ARTS_BASELINES
        )
    ]


def summarize_pair(
    output_root: Path,
    method_a: str,
    method_b: str,
    expected_ids: set[str],
    failures: list[dict[str, str]],
    reference_policy: str,
) -> dict[str, Any]:
    pair_root = output_root / f"{method_a}_vs_{method_b}"
    rows = [
        read_json(path)
        for path in sorted(pair_root.glob("*.json"))
        if path.name not in {"summary.json", "failures.json"}
    ]
    rows = [
        row for row in rows if str(row.get("contract_id", "")) in expected_ids
    ]
    counts = Counter(row["comparison"]["winner"] for row in rows)
    cost = UsageCost()
    for row in rows:
        usage = row["comparison"]["usage"]
        cost.add(
            UsageCost(
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                calls=int(usage.get("calls", 0)),
                latency_ms=int(usage.get("latency_ms", 0)),
            )
        )
    decisive = counts[method_a] + counts[method_b]
    summary = {
        "pairwise_protocol_version": (
            PAIRWISE_CONTRACT_ONLY_PROTOCOL_VERSION
            if reference_policy == "contract-only"
            else PAIRWISE_PROTOCOL_VERSION
        ),
        "reference_policy": reference_policy,
        "method_a": method_a,
        "method_b": method_b,
        "expected_n": len(expected_ids),
        "n": len(rows),
        "method_a_wins": counts[method_a],
        "method_b_wins": counts[method_b],
        "ties": counts["tie"],
        "method_a_win_rate_decisive": (
            counts[method_a] / decisive if decisive else 0.0
        ),
        "method_a_win_rate_decisive_wilson_95_ci": wilson_interval(
            counts[method_a], decisive
        ),
        "order_consistent": sum(
            row["comparison"]["votes"][0]["winner"]
            == row["comparison"]["votes"][1]["winner"]
            for row in rows
        ),
        "pairwise_cost": cost.to_dict(),
        "failed_items": len(failures),
        "failures": failures,
    }
    write_json(pair_root / "summary.json", summary)
    write_json(pair_root / "failures.json", failures)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tracks",
        nargs="+",
        choices=TRACKS,
        default=list(TRACKS),
    )
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--pair",
        action="append",
        default=[],
        help="Optional method_a,method_b pair; repeat to select several pairs.",
    )
    parser.add_argument(
        "--limit-per-pair",
        type=int,
        default=0,
        help="Optional deterministic prefix size for a smoke test.",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Validate inputs and print the planned workload without API calls.",
    )
    parser.add_argument(
        "--include-existing-arts",
        action="store_true",
        help="Also rerun ARTS comparisons already completed under this protocol.",
    )
    parser.add_argument(
        "--reference-policy",
        choices=("gold-visible", "contract-only"),
        default="gold-visible",
        help="Whether the blind judge receives the original reference question.",
    )
    args = parser.parse_args()

    pairs = requested_pairs(args.include_existing_arts)
    if args.pair:
        requested: list[tuple[str, str]] = []
        for raw_pair in args.pair:
            parts = tuple(part.strip() for part in raw_pair.split(","))
            if len(parts) != 2 or any(part not in METHODS for part in parts):
                raise ValueError(f"invalid pair: {raw_pair}")
            canonical = tuple(
                method for method in METHODS if method in set(parts)
            )
            if len(canonical) != 2 or canonical not in pairs:
                raise ValueError(f"pair is not scheduled: {raw_pair}")
            requested.append(canonical)
        pairs = requested
    track_data: dict[str, dict[str, Any]] = {}
    for track in args.tracks:
        config = yaml.safe_load(track_config(track).read_text(encoding="utf-8"))
        contracts = {
            str(row["id"]): GapContract.from_dict(row)
            for row in read_jsonl(ROOT / config["experiment"]["contracts_path"])
        }
        gold = {
            str(row["contract_id"]): str(row.get("gold_question", ""))
            for row in read_jsonl(ROOT / config["experiment"]["gold_path"])
        }
        indexes = {method: result_index(track, method) for method in METHODS}
        expected_ids = set(contracts)
        for method, indexed in indexes.items():
            missing = sorted(expected_ids - set(indexed))
            extra = sorted(set(indexed) - expected_ids)
            if missing or extra:
                raise ValueError(
                    f"{track}/{method}: missing={len(missing)}, extra={len(extra)}"
                )
        selected_ids = set(sorted(expected_ids))
        if args.limit_per_pair > 0:
            selected_ids = set(sorted(expected_ids)[: args.limit_per_pair])
        track_data[track] = {
            "config": config,
            "contracts": contracts,
            "gold": gold,
            "indexes": indexes,
            "expected_ids": selected_ids,
        }

    tasks = [
        (track, method_a, method_b, contract_id)
        for track in args.tracks
        for method_a, method_b in pairs
        for contract_id in sorted(track_data[track]["expected_ids"])
    ]
    if args.preflight:
        print(
            json.dumps(
                {
                    "tracks": args.tracks,
                    "methods": list(METHODS),
                    "pairs_to_run": [list(pair) for pair in pairs],
                    "pairs_per_track": len(pairs),
                    "contracts_per_pair": {
                        track: len(track_data[track]["expected_ids"])
                        for track in args.tracks
                    },
                    "pairwise_items": len(tasks),
                    "judge_calls": 2 * len(tasks),
                    "reference_policy": args.reference_policy,
                    "output_roots": {
                        track: str(
                            track_output_root(track, args.reference_policy)
                        )
                        for track in args.tracks
                    },
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    failures_by_pair: dict[
        tuple[str, str, str], list[dict[str, str]]
    ] = {
        (track, method_a, method_b): []
        for track in args.tracks
        for method_a, method_b in pairs
    }

    def run_one(task: tuple[str, str, str, str]) -> dict[str, Any]:
        track, method_a, method_b, contract_id = task
        data = track_data[track]
        config = data["config"]
        output_root = track_output_root(track, args.reference_policy)
        output_path = (
            output_root
            / f"{method_a}_vs_{method_b}"
            / f"{contract_id}.json"
        )
        result_a = read_json(data["indexes"][method_a][contract_id])
        result_b = read_json(data["indexes"][method_b][contract_id])
        hash_a = dictionary_hash(result_a["item"])
        hash_b = dictionary_hash(result_b["item"])
        config_hash = scoring_hash(
            config["scoring"],
            method_a,
            method_b,
            args.reference_policy,
        )
        if args.resume and output_path.exists():
            existing = read_json(output_path)
            if (
                existing.get("scoring_config_hash") == config_hash
                and existing.get("method_a_item_hash") == hash_a
                and existing.get("method_b_item_hash") == hash_b
            ):
                return existing

        item_a = CandidateItem.from_dict(result_a["item"])
        item_b = CandidateItem.from_dict(result_b["item"])
        scoring = dict(config["scoring"])
        scoring["usage_ledger_path"] = str(
            track_output_root(track, args.reference_policy)
            / "pairwise_usage.jsonl"
        )
        client = OpenAICompatibleJSONClient(
            model_config(
                scoring,
                usage_context={
                    "experiment": (
                        f"full_pairwise_{args.reference_policy}_{track}"
                    ),
                    "method": f"{method_a}_vs_{method_b}",
                    "contract_id": contract_id,
                    "item_id": item_a.id,
                    "client_role": "blind_pairwise",
                },
            )
        )
        row = {
            "track": track,
            "contract_id": contract_id,
            "method_a": method_a,
            "method_b": method_b,
            "scoring_config_hash": config_hash,
            "method_a_item_hash": hash_a,
            "method_b_item_hash": hash_b,
            "comparison": compare_one(
                client,
                data["contracts"][contract_id],
                item_b,
                item_a,
                (
                    None
                    if args.reference_policy == "contract-only"
                    else data["gold"].get(contract_id, "")
                ),
                baseline_name=method_b,
                candidate_name=method_a,
            ),
        }
        write_json(output_path, row)
        return row

    completed = 0
    total = len(tasks)
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.workers
    ) as executor:
        futures = {executor.submit(run_one, task): task for task in tasks}
        for future in concurrent.futures.as_completed(futures):
            task = futures[future]
            completed += 1
            try:
                future.result()
            except Exception as error:
                track, method_a, method_b, contract_id = task
                failures_by_pair[(track, method_a, method_b)].append(
                    {
                        "contract_id": contract_id,
                        "error_type": type(error).__name__,
                        "message": str(error),
                    }
                )
            if completed % 25 == 0 or completed == total:
                failed = sum(len(rows) for rows in failures_by_pair.values())
                print(
                    f"[{completed}/{total}] completed; failures={failed}",
                    flush=True,
                )

    incomplete: list[str] = []
    for track in args.tracks:
        for method_a, method_b in pairs:
            summary = summarize_pair(
                track_output_root(track, args.reference_policy),
                method_a,
                method_b,
                track_data[track]["expected_ids"],
                failures_by_pair[(track, method_a, method_b)],
                args.reference_policy,
            )
            print(
                f"{track} {method_a} vs {method_b}: "
                f"{summary['method_a_wins']}/"
                f"{summary['method_b_wins']}/{summary['ties']} "
                f"(n={summary['n']})",
                flush=True,
            )
            if summary["n"] != summary["expected_n"]:
                incomplete.append(
                    f"{track}/{method_a}_vs_{method_b}: "
                    f"{summary['n']}/{summary['expected_n']}"
                )
    if incomplete:
        raise SystemExit("Incomplete pairwise runs: " + ", ".join(incomplete))


if __name__ == "__main__":
    main()
