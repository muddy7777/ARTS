from __future__ import annotations

import argparse
import concurrent.futures
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import yaml

from cat_gap.contracts import load_contract
from cat_gap.io import read_json, read_jsonl, write_json
from cat_gap.llm import OpenAICompatibleJSONClient
from cat_gap.models import CandidateItem, UsageCost
from scripts.run_cars_independent_single_audit import audit_one


ROOT = Path(__file__).resolve().parents[1]


def resolve(path: str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    invalid = [row for row in rows if not row["gold_valid"]]
    valid = [row for row in rows if row["gold_valid"]]
    scores = [float(row["audit"]["score"]) for row in rows]
    invalid_accepts = [
        row for row in invalid if row["audit"]["decision"] == "accept"
    ]
    valid_rejects = [
        row for row in valid if row["audit"]["decision"] == "reject"
    ]
    by_type: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n": 0, "accept": 0, "review": 0, "reject": 0}
    )
    for row in invalid:
        bucket = by_type[row["error_type"]]
        bucket["n"] += 1
        bucket[row["audit"]["decision"]] += 1
    cost = UsageCost()
    for row in rows:
        usage = row["audit"]["usage"]
        cost.add(
            UsageCost(
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                calls=int(usage.get("calls", 0)),
                latency_ms=int(usage.get("latency_ms", 0)),
            )
        )
    return {
        "n": len(rows),
        "n_valid": len(valid),
        "n_invalid": len(invalid),
        "decision_counts": dict(
            Counter(row["audit"]["decision"] for row in rows)
        ),
        "strict_error_detection_rate": (
            sum(row["audit"]["decision"] == "reject" for row in invalid)
            / max(1, len(invalid))
        ),
        "risk_aware_nonaccept_rate": (
            sum(row["audit"]["decision"] != "accept" for row in invalid)
            / max(1, len(invalid))
        ),
        "unsafe_accept_rate": len(invalid_accepts) / max(1, len(invalid)),
        "unsafe_accept_case_ids": [
            row["case_id"] for row in invalid_accepts
        ],
        "gold_false_reject_rate": len(valid_rejects) / max(1, len(valid)),
        "gold_false_reject_case_ids": [
            row["case_id"] for row in valid_rejects
        ],
        "mean_score": mean(scores) if scores else 0.0,
        "score_10_rate": (
            sum(score == 10.0 for score in scores) / max(1, len(scores))
        ),
        "score_values": scores,
        "per_error_type": dict(sorted(by_type.items())),
        "audit_cost": cost.to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/final_auditor_validation_qwen37plus.yaml",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    config = yaml.safe_load(resolve(args.config).read_text())
    experiment = config["experiment"]
    contract = load_contract(
        resolve(experiment["contract_path"]),
        resolve(experiment["contract_schema_path"]),
    )
    cases = read_jsonl(resolve(experiment["cases_path"]))
    output_root = resolve(experiment["output_directory"])
    client = OpenAICompatibleJSONClient(config["scoring"])
    workers = args.workers or int(experiment.get("parallel_workers", 1))

    def run_one(case: dict[str, Any]) -> dict[str, Any]:
        output_path = output_root / "items" / f"{case['case_id']}.json"
        if args.resume and output_path.exists():
            return read_json(output_path)
        audit = audit_one(
            client,
            contract,
            CandidateItem.from_dict(case["item"]),
            reference_questions=[
                str(case["item"].get("metadata", {}).get("anchor_text", ""))
            ],
        )
        row = {
            "case_id": str(case["case_id"]),
            "gold_valid": bool(case["gold_valid"]),
            "error_type": str(case["error_type"]),
            "visibility": str(case["visibility"]),
            "audit": audit,
        }
        write_json(output_path, row)
        return row

    rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(run_one, case): str(case["case_id"])
            for case in cases
        }
        for index, future in enumerate(
            concurrent.futures.as_completed(future_map), start=1
        ):
            row = future.result()
            rows.append(row)
            print(
                f"[{index}/{len(cases)}] {row['case_id']}: "
                f"decision={row['audit']['decision']} "
                f"score={row['audit']['score']}",
                flush=True,
            )

    rows.sort(key=lambda row: row["case_id"])
    summary = summarize(rows)
    write_json(output_root / "rows.json", rows)
    write_json(output_root / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
