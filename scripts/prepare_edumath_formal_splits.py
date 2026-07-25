from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from prepare_edumath_cq10 import convert_contract, convert_gold, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze the held-out EduMath-CQ test split after excluding every item "
            "and objective used by the CQ50 development set."
        )
    )
    parser.add_argument(
        "--source",
        default="/Users/fq/Documents/research/dataset/test_questions_q1_new.json",
    )
    parser.add_argument(
        "--development-manifest",
        default="data/manifests/edumath_cq50_v1.json",
    )
    parser.add_argument(
        "--manifest-output",
        default="data/manifests/edumath_cq_formal_test_v1.json",
    )
    parser.add_argument(
        "--contracts-output",
        default="data/processed/edumath_cq_formal_test_contracts.jsonl",
    )
    parser.add_argument(
        "--gold-output",
        default="data/processed/edumath_cq_formal_test_gold.jsonl",
    )
    args = parser.parse_args()

    source_path = Path(args.source).resolve()
    source_bytes = source_path.read_bytes()
    rows = json.loads(source_bytes)
    if not isinstance(rows, list):
        raise ValueError("EduMath-CQ source must be a JSON array")

    development_manifest = read_json(args.development_manifest)
    development_indices = {
        int(index) for index in development_manifest["source_indices"]
    }
    validate_indices(development_indices, len(rows))
    development_fingerprints = {
        objective_fingerprint(rows[index]) for index in development_indices
    }

    selected_indices = [
        index
        for index, row in enumerate(rows)
        if index not in development_indices
        and objective_fingerprint(row) not in development_fingerprints
    ]
    excluded_for_objective_overlap = sorted(
        index
        for index, row in enumerate(rows)
        if index not in development_indices
        and objective_fingerprint(row) in development_fingerprints
    )

    selected_fingerprints = [
        objective_fingerprint(rows[index]) for index in selected_indices
    ]
    if len(selected_fingerprints) != len(set(selected_fingerprints)):
        raise ValueError(
            "Held-out split contains duplicate objective fingerprints; "
            "group-aware resolution is required"
        )

    manifest = {
        "name": "edumath_cq_formal_test_v1",
        "dataset": "EduMath-CQ",
        "source_path": str(source_path),
        "source_split": "test",
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "selection_date": "2026-07-24",
        "purpose": "frozen held-out main comparison; no method development",
        "selection_method": (
            "Use every source-test item not present in the frozen CQ50 development "
            "set and exclude any remaining item whose normalized educational objective "
            "matches a development objective."
        ),
        "development_manifest": str(Path(args.development_manifest)),
        "development_source_indices": sorted(development_indices),
        "development_objective_fingerprints": sorted(development_fingerprints),
        "source_count": len(rows),
        "source_indices": selected_indices,
        "expected_count": len(selected_indices),
        "excluded_counts": {
            "development_items": len(development_indices),
            "objective_overlap_outside_development": len(
                excluded_for_objective_overlap
            ),
        },
        "excluded_objective_overlap_indices": excluded_for_objective_overlap,
        "leakage_policy": {
            "generation_input": "contract only",
            "hidden_from_generation": [
                "gold_question",
                "gold_answer",
                "gold_analysis",
            ],
            "gold_use": "evaluation and audit only",
            "development_prohibition": (
                "No prompt, hyperparameter, stopping-rule, or ablation selection "
                "may use formal-test outputs."
            ),
        },
    }
    write_json(args.manifest_output, manifest)

    contracts = [
        convert_contract(rows[index], index) for index in selected_indices
    ]
    gold_rows = [
        convert_gold(rows[index], index, contract["id"])
        for index, contract in zip(selected_indices, contracts)
    ]
    write_jsonl(args.contracts_output, contracts)
    write_jsonl(args.gold_output, gold_rows)

    print(
        f"Frozen {len(selected_indices)} held-out items; "
        f"excluded {len(development_indices)} development items and "
        f"{len(excluded_for_objective_overlap)} objective-overlap items."
    )
    print(f"Wrote manifest to {args.manifest_output}")
    print(f"Wrote contracts to {args.contracts_output}")
    print(f"Wrote hidden gold rows to {args.gold_output}")


def objective_fingerprint(row: dict[str, Any]) -> str:
    normalized = normalize(row.get("needs") or {})
    payload = json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): normalize(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [normalize(item) for item in value]
    if isinstance(value, str):
        return " ".join(value.split()).strip().lower()
    return value


def validate_indices(indices: set[int], source_count: int) -> None:
    invalid = sorted(index for index in indices if index < 0 or index >= source_count)
    if invalid:
        raise ValueError(f"Development indices outside source range: {invalid}")


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
