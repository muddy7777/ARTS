from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare the frozen 10-item EduMath-CQ development set."
    )
    parser.add_argument(
        "--manifest", default="data/manifests/edumath_cq10_v1.json"
    )
    parser.add_argument(
        "--contracts-output", default="data/pilot/edumath_cq10_contracts.jsonl"
    )
    parser.add_argument(
        "--gold-output", default="data/pilot/edumath_cq10_gold.jsonl"
    )
    args = parser.parse_args()

    manifest = read_json(args.manifest)
    source_path = Path(manifest["source_path"])
    source_rows = read_json(source_path)
    if not isinstance(source_rows, list):
        raise ValueError("EduMath source must be a JSON array")

    contracts: list[dict[str, Any]] = []
    gold_rows: list[dict[str, Any]] = []
    for source_index in manifest["source_indices"]:
        source = source_rows[int(source_index)]
        contract = convert_contract(source, int(source_index))
        contracts.append(contract)
        gold_rows.append(convert_gold(source, int(source_index), contract["id"]))

    expected_count = int(manifest["expected_count"])
    if len(contracts) != expected_count:
        raise ValueError(f"Expected {expected_count} rows, obtained {len(contracts)}")
    if len({row["id"] for row in contracts}) != expected_count:
        raise ValueError("Selected contracts do not have unique ids")

    write_jsonl(args.contracts_output, contracts)
    write_jsonl(args.gold_output, gold_rows)
    print(f"Wrote {len(contracts)} contracts to {args.contracts_output}")
    print(f"Wrote {len(gold_rows)} hidden gold rows to {args.gold_output}")


def convert_contract(source: dict[str, Any], source_index: int) -> dict[str, Any]:
    needs = dict(source.get("needs") or {})
    question_id = str(source.get("question_ID", "")).strip()
    concepts = clean_list(needs.get("concepts", []))
    context = str(needs.get("context", "")).strip()
    bloom_level = str(needs.get("bloom_level", "")).strip() or "未标注"
    if not question_id or not concepts or not context:
        raise ValueError(f"Invalid EduMath-CQ row at source index {source_index}")
    contract_id = f"edumath-cq-{question_id}"
    return {
        "id": contract_id,
        "version": "1.0",
        "target_population": "中国高中学生",
        "domain": "K-12 mathematics",
        "item_format": "mcq-4",
        "content_constraints": {
            "target_knowledge": concepts,
            "allowed_knowledge": concepts,
            "forbidden_knowledge": [],
        },
        "cognitive_level": bloom_level,
        "answer_contract": {
            "type": "option-label",
            "unique": True,
            "precision": None,
        },
        "rationale_contract": {
            "required": True,
            "must_support_answer": True,
        },
        "distractor_contract": {
            "count": 3,
            "distinct": True,
        },
        "context_constraints": {
            "language": "zh-CN",
            "required_context": context,
            "avoid_sensitive_context": True,
        },
        "novelty_constraints": {
            "max_similarity": 0.85,
            "reference_text_hidden_from_generation": True,
        },
        "acceptance_policy": {
            "required_hard_requirement_ids": [
                "schema",
                "unique_answer",
                "answer_consistency",
            ]
        },
        "budget": {
            "max_total_tokens": 9000,
            "max_calls": 4,
            "max_latency_ms": 360000,
        },
        "requirements": [
            {
                "id": "schema",
                "description": "题目具有四个选项、声明答案和完整解析",
                "evidence_level": "hard-verifiable",
            },
            {
                "id": "unique_answer",
                "description": "只有一个正确选项",
                "evidence_level": "hard-verifiable",
            },
            {
                "id": "answer_consistency",
                "description": "声明答案与机器可校验形式表示一致",
                "evidence_level": "hard-verifiable",
            },
            {
                "id": "target_knowledge",
                "description": "解题过程确实需要目标知识点",
                "evidence_level": "soft-observable",
                "target": concepts,
            },
            {
                "id": "context_alignment",
                "description": "题目自然、忠实地使用目标情境",
                "evidence_level": "soft-observable",
                "target": context,
            },
            {
                "id": "cognitive_level",
                "description": "题目达到目标认知层级",
                "evidence_level": "soft-observable",
                "target": bloom_level,
            },
            {
                "id": "difficulty_proxy",
                "description": "文本预测难度与目标高中层级适配",
                "evidence_level": "predicted-psychometric",
                "target": "high-school",
            },
            {
                "id": "true_difficulty",
                "description": "真实学生作答难度满足题库缺口",
                "evidence_level": "requires-pretest",
            },
        ],
        "cat_extension": {
            "paradigm": "general-item-bank-maintenance",
            "requires_pretest": True,
        },
        "natural_language_notes": (
            f"EduMath-CQ development contract; source index {source_index}. "
            "Gold question, answer and analysis are hidden from generation."
        ),
    }


def convert_gold(
    source: dict[str, Any], source_index: int, contract_id: str
) -> dict[str, Any]:
    payload = {
        "contract_id": contract_id,
        "source_index": source_index,
        "question_id": str(source.get("question_ID", "")),
        "gold_question": str(source.get("question_content", "")),
        "gold_answer": str(source.get("answer", "")),
        "gold_analysis": str(source.get("analysis", "")),
    }
    payload["source_sha256"] = hashlib.sha256(
        json.dumps(source, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return payload


def clean_list(values: Any) -> list[str]:
    return [str(value).strip() for value in values if str(value).strip()]


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


if __name__ == "__main__":
    main()

