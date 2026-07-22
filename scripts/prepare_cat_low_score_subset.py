#!/usr/bin/env python3
"""Freeze the CAT v3 low-score contracts for a paired regression experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scores",
        type=Path,
        default=Path(
            "outputs/edumath_cq50_cat_v3/eqpr_critic_scores/all_scores.jsonl"
        ),
    )
    parser.add_argument(
        "--contracts",
        type=Path,
        default=Path("data/pilot/edumath_cq50_contracts.jsonl"),
    )
    parser.add_argument(
        "--gold",
        type=Path,
        default=Path("data/pilot/edumath_cq50_gold.jsonl"),
    )
    parser.add_argument("--threshold", type=float, default=6.0)
    parser.add_argument(
        "--output-contracts",
        type=Path,
        default=Path("data/pilot/edumath_cq50_cat_v3_low20_contracts.jsonl"),
    )
    parser.add_argument(
        "--output-gold",
        type=Path,
        default=Path("data/pilot/edumath_cq50_cat_v3_low20_gold.jsonl"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifests/edumath_cq50_cat_v3_low20_v1.json"),
    )
    args = parser.parse_args()

    selected_scores = sorted(
        (
            row
            for row in read_jsonl(args.scores)
            if row.get("method") == "cat_gap_repair_search"
            and float(row["score"]) <= args.threshold
        ),
        key=lambda row: (float(row["score"]), str(row["contract_id"])),
    )
    selected_ids = [str(row["contract_id"]) for row in selected_scores]
    selected_set = set(selected_ids)
    contracts = {str(row["id"]): row for row in read_jsonl(args.contracts)}
    gold = {str(row["contract_id"]): row for row in read_jsonl(args.gold)}
    missing = [
        contract_id
        for contract_id in selected_ids
        if contract_id not in contracts or contract_id not in gold
    ]
    if missing:
        raise SystemExit(f"Missing source rows for: {missing}")

    write_jsonl(args.output_contracts, [contracts[key] for key in selected_ids])
    write_jsonl(args.output_gold, [gold[key] for key in selected_ids])
    manifest = {
        "version": 1,
        "selection": {
            "source_method": "cat_gap_repair_search",
            "source_protocol": "evidence_complete_patch_v3",
            "score_field": "external_eqpr_critic",
            "rule": "score <= threshold",
            "threshold": args.threshold,
            "count": len(selected_ids),
        },
        "source_files": {
            "scores": str(args.scores),
            "scores_sha256": sha256(args.scores),
            "contracts": str(args.contracts),
            "contracts_sha256": sha256(args.contracts),
            "gold": str(args.gold),
            "gold_sha256": sha256(args.gold),
        },
        "selected": [
            {
                "contract_id": str(row["contract_id"]),
                "v3_score": float(row["score"]),
            }
            for row in selected_scores
        ],
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest["selection"], ensure_ascii=False))


if __name__ == "__main__":
    main()
