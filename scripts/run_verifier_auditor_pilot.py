from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from cat_gap.contracts import load_contract
from cat_gap.io import read_json, read_jsonl, write_json
from cat_gap.llm import OpenAICompatibleJSONClient
from cat_gap.models import CandidateItem, FindingStatus, GapContract, UsageCost
from cat_gap.verification import verify_candidate


ROOT = Path(__file__).resolve().parents[1]


def resolve(path: str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def auditor_messages(
    contract: GapContract,
    item: CandidateItem,
) -> list[dict[str, str]]:
    candidate = {
        "question": item.stem,
        "options": item.options,
        "answer": item.answer,
        "rationale": item.rationale,
        "generator_formal_representation": (
            None
            if item.formal_representation is None
            else {
                "kind": item.formal_representation.kind,
                "expression": item.formal_representation.expression,
                "symbols": dict(item.formal_representation.symbols),
                "tolerance": item.formal_representation.tolerance,
            }
        ),
    }
    reference_questions = []
    anchor = str(item.metadata.get("anchor_text", "")).strip()
    if anchor:
        reference_questions.append(anchor)
    contract_view = {
        "target_population": contract.target_population,
        "item_format": contract.item_format,
        "content_constraints": dict(contract.content_constraints),
        "cognitive_level": contract.cognitive_level,
        "answer_contract": dict(contract.answer_contract),
        "rationale_contract": dict(contract.rationale_contract),
        "distractor_contract": dict(contract.distractor_contract),
        "novelty_constraints": dict(contract.novelty_constraints),
    }
    return [
        {
            "role": "system",
            "content": (
                "INDEPENDENT_ITEM_AUDITOR: 你是独立的数学教育审核员。"
                "你不知道候选来自何种方法，也看不到任何预期标签。"
                "必须独立复算并检查需求，只输出 JSON object。"
            ),
        },
        {
            "role": "user",
            "content": f"""
请先只根据自然语言题面独立复算，再把结果与 generator_formal_representation
逐项对账。审核数学正确性、条件完整性、唯一答案、答案—解析一致性、
题面—形式表示一致性、目标知识是否真正用于解题、禁用知识污染、认知层级、
单位/精度、干扰项等价性，以及与给定参考题的近重复。

<contract>
{json.dumps(contract_view, ensure_ascii=False, indent=2)}
</contract>
<candidate>
{json.dumps(candidate, ensure_ascii=False, indent=2)}
</candidate>
<reference_bank_questions>
{json.dumps(reference_questions, ensure_ascii=False, indent=2)}
</reference_bank_questions>

decision 规则：
- valid：可直接准入，没有实质错误；
- invalid：存在明确错误或明确违反契约；
- abstain：证据不足，无法可靠判断，不能准入。

输出：
{{"decision":"valid/invalid/abstain","issue_codes":["简短缺陷类型"],"confidence":0到1,
"reason":"120字以内，可核查地指出计算或契约依据"}}
""",
        },
    ]


def deterministic_decision(
    contract: GapContract,
    item: CandidateItem,
) -> dict[str, Any]:
    report = verify_candidate(item, contract)
    hard_abstain = any(
        finding.evidence_level.value == "hard-verifiable"
        and finding.status == FindingStatus.ABSTAIN
        for finding in report.findings
    )
    decision = (
        "invalid"
        if report.hard_failures
        else "abstain"
        if hard_abstain
        else "valid"
    )
    return {
        "decision": decision,
        "issue_codes": [
            finding.code
            for finding in report.findings
            if finding.status != FindingStatus.PASS
        ],
        "verification": report.to_dict(),
    }


def summarize(rows: list[dict[str, Any]], cost: UsageCost) -> dict[str, Any]:
    systems = ["deterministic", "independent_auditor", "fusion"]
    summary: dict[str, Any] = {
        "n": len(rows),
        "n_valid": sum(bool(row["gold_valid"]) for row in rows),
        "n_invalid": sum(not bool(row["gold_valid"]) for row in rows),
        "systems": {},
        "auditor_cost": cost.to_dict(),
    }
    for system in systems:
        invalid_rows = [row for row in rows if not row["gold_valid"]]
        valid_rows = [row for row in rows if row["gold_valid"]]
        strict_detected = [
            row for row in invalid_rows
            if row[system]["decision"] == "invalid"
        ]
        safely_withheld = [
            row for row in invalid_rows
            if row[system]["decision"] != "valid"
        ]
        false_rejects = [
            row for row in valid_rows
            if row[system]["decision"] == "invalid"
        ]
        valid_withheld = [
            row for row in valid_rows
            if row[system]["decision"] != "valid"
        ]
        decisions = Counter(row[system]["decision"] for row in rows)
        by_type: dict[str, dict[str, int]] = defaultdict(
            lambda: {"n": 0, "invalid": 0, "nonaccept": 0}
        )
        for row in invalid_rows:
            bucket = by_type[str(row["error_type"])]
            bucket["n"] += 1
            bucket["invalid"] += int(
                row[system]["decision"] == "invalid"
            )
            bucket["nonaccept"] += int(
                row[system]["decision"] != "valid"
            )
        summary["systems"][system] = {
            "strict_error_detection_rate": (
                len(strict_detected) / max(1, len(invalid_rows))
            ),
            "unsafe_accept_rate": (
                sum(
                    row[system]["decision"] == "valid"
                    for row in invalid_rows
                )
                / max(1, len(invalid_rows))
            ),
            "risk_aware_nonaccept_rate": (
                len(safely_withheld) / max(1, len(invalid_rows))
            ),
            "gold_false_reject_rate": (
                len(false_rejects) / max(1, len(valid_rows))
            ),
            "gold_nonaccept_rate": (
                len(valid_withheld) / max(1, len(valid_rows))
            ),
            "decision_counts": dict(decisions),
            "unsafe_accept_case_ids": [
                row["case_id"]
                for row in invalid_rows
                if row[system]["decision"] == "valid"
            ],
            "gold_nonaccept_case_ids": [
                row["case_id"]
                for row in valid_rows
                if row[system]["decision"] != "valid"
            ],
            "per_error_type": dict(sorted(by_type.items())),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/verifier_auditor_pilot.yaml"
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(resolve(args.config).read_text())
    experiment = config["experiment"]
    contract = load_contract(
        resolve(experiment["contract_path"]),
        resolve(experiment["contract_schema_path"]),
    )
    cases = read_jsonl(resolve(experiment["cases_path"]))
    output_root = resolve(experiment["output_directory"])
    client = OpenAICompatibleJSONClient(config["independent_auditor"])
    cost = UsageCost()
    rows = []

    for index, case in enumerate(cases, start=1):
        output_path = output_root / "items" / f"{case['case_id']}.json"
        if args.resume and output_path.exists():
            row = read_json(output_path)
            rows.append(row)
            continue
        item = CandidateItem.from_dict(case["item"])
        deterministic = deterministic_decision(contract, item)
        response = client.complete_json(auditor_messages(contract, item))
        cost.add(response.usage)
        decision = str(
            response.payload.get("decision", "abstain")
        ).lower()
        if decision not in {"valid", "invalid", "abstain"}:
            raise ValueError(f"invalid auditor decision: {decision}")
        auditor = {
            "decision": decision,
            "issue_codes": [
                str(value)
                for value in response.payload.get("issue_codes", [])
            ],
            "confidence": float(response.payload.get("confidence", 0)),
            "reason": str(response.payload.get("reason", "")),
            "usage": response.usage.to_dict(),
        }
        fusion_decision = (
            "invalid"
            if "invalid"
            in {deterministic["decision"], auditor["decision"]}
            else "abstain"
            if "abstain"
            in {deterministic["decision"], auditor["decision"]}
            else "valid"
        )
        row = {
            "case_id": str(case["case_id"]),
            "gold_valid": bool(case["gold_valid"]),
            "error_type": str(case["error_type"]),
            "visibility": str(case["visibility"]),
            "deterministic": deterministic,
            "independent_auditor": auditor,
            "fusion": {
                "decision": fusion_decision,
                "issue_codes": sorted(
                    set(deterministic["issue_codes"])
                    | set(auditor["issue_codes"])
                ),
            },
        }
        write_json(output_path, row)
        rows.append(row)
        print(
            f"[{index}/{len(cases)}] {row['case_id']}: "
            f"det={deterministic['decision']} "
            f"llm={auditor['decision']} fusion={fusion_decision}",
            flush=True,
        )

    # Resumed calls have already been charged in their stored usage.
    if args.resume:
        cost = UsageCost()
        for row in rows:
            usage = row["independent_auditor"].get("usage", {})
            cost.add(
                UsageCost(
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    completion_tokens=int(
                        usage.get("completion_tokens", 0)
                    ),
                    calls=int(usage.get("calls", 0)),
                    latency_ms=int(usage.get("latency_ms", 0)),
                )
            )
    result = summarize(rows, cost)
    write_json(output_root / "summary.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
