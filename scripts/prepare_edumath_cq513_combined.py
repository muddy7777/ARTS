#!/usr/bin/env python3
"""Build the 513-contract mixed-partition manifest used for descriptive analyses.

The output deliberately retains the original split label for every contract.
It combines the frozen 50-contract development partition with the disjoint
463-contract held-out partition without relabeling the result as held-out.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def row_id(row: dict[str, Any]) -> str:
    value = row.get("id") or row.get("contract_id")
    if not isinstance(value, str) or not value:
        raise ValueError("row is missing a non-empty id or contract_id")
    return value


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--development-contracts",
        type=Path,
        default=ROOT / "data/pilot/edumath_cq50_contracts.jsonl",
    )
    parser.add_argument(
        "--heldout-contracts",
        type=Path,
        default=ROOT / "data/processed/edumath_cq_formal_test_contracts.jsonl",
    )
    parser.add_argument(
        "--development-gold",
        type=Path,
        default=ROOT / "data/pilot/edumath_cq50_gold.jsonl",
    )
    parser.add_argument(
        "--heldout-gold",
        type=Path,
        default=ROOT / "data/processed/edumath_cq_formal_test_gold.jsonl",
    )
    parser.add_argument(
        "--output-contracts",
        type=Path,
        default=ROOT / "data/processed/edumath_cq513_mixed_contracts.jsonl",
    )
    parser.add_argument(
        "--output-gold",
        type=Path,
        default=ROOT / "data/processed/edumath_cq513_mixed_gold.jsonl",
    )
    parser.add_argument(
        "--output-manifest",
        type=Path,
        default=ROOT / "data/manifests/edumath_cq513_mixed_v1.json",
    )
    args = parser.parse_args()

    development_contracts = read_jsonl(args.development_contracts)
    heldout_contracts = read_jsonl(args.heldout_contracts)
    development_gold = read_jsonl(args.development_gold)
    heldout_gold = read_jsonl(args.heldout_gold)

    development_ids = {row_id(row) for row in development_contracts}
    heldout_ids = {row_id(row) for row in heldout_contracts}
    overlap = development_ids.intersection(heldout_ids)
    if overlap:
        raise ValueError(f"partitions overlap on {len(overlap)} contract ids")
    if len(development_ids) != 50 or len(heldout_ids) != 463:
        raise ValueError(
            "expected 50 development and 463 held-out contracts, got "
            f"{len(development_ids)} and {len(heldout_ids)}"
        )
    if {row_id(row) for row in development_gold} != development_ids:
        raise ValueError("development gold ids do not match contracts")
    if {row_id(row) for row in heldout_gold} != heldout_ids:
        raise ValueError("held-out gold ids do not match contracts")

    contracts = development_contracts + heldout_contracts
    gold = development_gold + heldout_gold
    write_jsonl(args.output_contracts, contracts)
    write_jsonl(args.output_gold, gold)

    manifest = {
        "name": "edumath_cq513_mixed_v1",
        "analysis_role": "mixed-partition-descriptive",
        "total_contracts": 513,
        "partitions": {
            "development": {
                "count": 50,
                "source": str(args.development_contracts.relative_to(ROOT)),
                "contract_ids": [
                    row_id(row) for row in development_contracts
                ],
            },
            "held_out": {
                "count": 463,
                "source": str(args.heldout_contracts.relative_to(ROOT)),
                "contract_ids": [
                    row_id(row) for row in heldout_contracts
                ],
            },
        },
        "pooling_warning": (
            "The 50 development contracts informed method development. "
            "Combined estimates are descriptive and are not a pure held-out "
            "confirmatory analysis."
        ),
        "contract_ids": [row_id(row) for row in contracts],
    }
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
