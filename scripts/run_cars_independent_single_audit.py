from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from cat_gap.eqpr_scoring import objective_payload
from cat_gap.io import read_json, read_jsonl, write_json
from cat_gap.llm import OpenAICompatibleJSONClient
from cat_gap.models import CandidateItem, GapContract, UsageCost

from scripts.run_cars_reward_pilot import (
    load_candidates,
    opaque_candidates,
    resolve,
    stable_int,
)


def single_audit_messages(
    contract: GapContract,
    item: CandidateItem,
    inferred: dict[str, Any] | None = None,
    reference_questions: list[str] | None = None,
) -> list[dict[str, str]]:
    candidate = {
        "question": item.stem,
        "options": item.options,
        "answer": item.answer,
        "rationale": item.rationale,
        "formal_representation": (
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
    return [
        {
            "role": "system",
            "content": (
                "CARS_INDEPENDENT_SINGLE_AUDIT: 你是独立数学教育审核员。"
                "你不知道候选来自何种方法或模型。只输出 JSON object。"
            ),
        },
        {
            "role": "user",
            "content": f"""
独立审核本题，不与其他候选比较。盲推结果已经在不知道目标值、声明答案、解析
和形式表示的条件下产生。现在进行
第二阶段对账：检查盲推答案与声明答案、解析、形式表示是否一致，再将盲推属性
与教育目标比较。形式表示不能替代题面本身的正确性。

<objective_json>
{json.dumps(objective_payload(contract), ensure_ascii=False, indent=2)}
</objective_json>
<candidate_json>
{json.dumps(candidate, ensure_ascii=False, indent=2)}
</candidate_json>
<blind_inference_json>
{json.dumps(inferred or {}, ensure_ascii=False, indent=2)}
</blind_inference_json>
<reference_questions_json>
{json.dumps(reference_questions or [], ensure_ascii=False, indent=2)}
</reference_questions_json>

每个维度必须按 0-4 独立评分：
- 4：完全满足且给出具体证据；
- 3：基本满足，存在一个轻微且明确的不足；
- 2：部分满足或证据不足；
- 1：明显不足；
- 0：错误、缺失或严重偏离。

维度：mathematical_correctness、answer_rationale_consistency、
objective_alignment、cognitive_depth、distractor_quality、
clarity_completeness、context_population_fit。
解析截断、没有完成所有必要论证，clarity_completeness 不得高于1。
若存在明确数学、唯一答案或答案一致性错误，hard_error=true。
若题目与参考题完全或近乎重复，或实际解题需要禁用知识/未真正需要目标知识，
必须在 contract_blockers 中列出，且不得建议 accept。
输出：
{{
  "dimensions": {{
    "mathematical_correctness": {{"score": 0到4, "evidence": "具体依据"}},
    "answer_rationale_consistency": {{"score": 0到4, "evidence": "具体依据"}},
    "objective_alignment": {{"score": 0到4, "evidence": "具体依据"}},
    "cognitive_depth": {{"score": 0到4, "evidence": "具体依据"}},
    "distractor_quality": {{"score": 0到4, "evidence": "具体依据"}},
    "clarity_completeness": {{"score": 0到4, "evidence": "具体依据"}},
    "context_population_fit": {{"score": 0到4, "evidence": "具体依据"}}
  }},
  "hard_error": true或false,
  "contract_blockers": ["近重复、禁用知识或目标知识不对齐等不可准入原因；没有则空数组"],
  "deductions": ["所有扣分点；满分则为空"],
  "reason": "150字以内综合依据"
}}
""",
        },
    ]


def blind_audit_messages(item: CandidateItem) -> list[dict[str, str]]:
    visible = {
        "question": item.stem,
        "options": item.options,
    }
    return [
        {
            "role": "system",
            "content": (
                "CARS_BLIND_FINAL_INFERENCE: 你是独立数学教育标注员。"
                "你不知道教育目标、方法名、声明答案、解析和形式表示。只输出 JSON object。"
            ),
        },
        {
            "role": "user",
            "content": f"""
只根据题面和选项独立求解并推断题目属性。不能可靠判断时必须 abstain。

<visible_item_json>
{json.dumps(visible, ensure_ascii=False, indent=2)}
</visible_item_json>

输出：
{{
  "solve_status": "pass或abstain",
  "derived_answer": "A-D之一或空字符串",
  "knowledge": ["实际解题所需知识点"],
  "cognitive_level": "实际认知层级",
  "context": "实际情境",
  "difficulty_proxy": "实际难度代理",
  "reasoning_summary": "关键求解与推断依据",
  "confidence": 0到1
}}
""",
        },
    ]


def audit_one(
    client: OpenAICompatibleJSONClient,
    contract: GapContract,
    item: CandidateItem,
    *,
    reference_questions: list[str] | None = None,
) -> dict[str, Any]:
    blind = client.complete_json(blind_audit_messages(item))
    response = client.complete_json(
        single_audit_messages(
            contract,
            item,
            blind.payload,
            reference_questions,
        )
    )
    dimension_names = (
        "mathematical_correctness",
        "answer_rationale_consistency",
        "objective_alignment",
        "cognitive_depth",
        "distractor_quality",
        "clarity_completeness",
        "context_population_fit",
    )
    weights = {
        "mathematical_correctness": 0.30,
        "answer_rationale_consistency": 0.15,
        "objective_alignment": 0.20,
        "cognitive_depth": 0.10,
        "distractor_quality": 0.10,
        "clarity_completeness": 0.10,
        "context_population_fit": 0.05,
    }
    raw_dimensions = response.payload.get("dimensions")
    if not isinstance(raw_dimensions, dict):
        raise ValueError("independent audit must return dimension scores")
    dimensions: dict[str, dict[str, Any]] = {}
    for name in dimension_names:
        row = raw_dimensions.get(name)
        if not isinstance(row, dict):
            raise ValueError(f"independent audit missing dimension: {name}")
        value = float(row.get("score", -1))
        if not 0 <= value <= 4:
            raise ValueError(f"dimension outside 0-4: {name}={value}")
        dimensions[name] = {
            "score": value,
            "evidence": str(row.get("evidence", "")),
        }
    score = 2.5 * sum(
        weights[name] * dimensions[name]["score"]
        for name in dimension_names
    )
    hard_error = bool(response.payload.get("hard_error", False))
    model_blockers = [
        str(value).strip()
        for value in response.payload.get("contract_blockers", [])
        if str(value).strip()
    ]
    exact_duplicate = any(
        _normalized_question(item.stem) == _normalized_question(reference)
        for reference in (reference_questions or [])
        if str(reference).strip()
    )
    contract_blockers = list(model_blockers)
    if exact_duplicate and "exact_reference_duplicate" not in contract_blockers:
        contract_blockers.append("exact_reference_duplicate")
    # A score cannot compensate for a failure to use the requested knowledge.
    # Score 2 means the evaluator has found a material alignment failure.
    if dimensions["objective_alignment"]["score"] <= 2:
        contract_blockers.append("objective_alignment_failure")
    if hard_error:
        score = min(score, 4.0)
    score = round(score, 3)
    decision = (
        "reject"
        if hard_error or contract_blockers
        else "accept"
        if score >= 8.5
        and min(
            dimensions["mathematical_correctness"]["score"],
            dimensions["answer_rationale_consistency"]["score"],
            dimensions["clarity_completeness"]["score"],
        )
        >= 3
        else "review"
    )
    usage = UsageCost()
    usage.add(blind.usage)
    usage.add(response.usage)
    return {
        "score": score,
        "hard_error": hard_error,
        "contract_blockers": contract_blockers,
        "decision": decision,
        "reason": str(response.payload.get("reason", "")),
        "deductions": list(response.payload.get("deductions", [])),
        "dimensions": dimensions,
        "blind_inference": dict(blind.payload),
        "usage": usage.to_dict(),
    }


def _normalized_question(value: str) -> str:
    return "".join(
        character
        for character in str(value).lower()
        if not character.isspace() and character not in "，。！？、；：,.!?;:（）()[]【】"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/cars_reward_pilot.yaml"
    )
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(resolve(args.config).read_text())
    contracts = [
        GapContract.from_dict(row)
        for row in read_jsonl(resolve(config["experiment"]["contracts_path"]))
    ][: args.limit]
    output_root = resolve(config["experiment"]["output_directory"])
    client = OpenAICompatibleJSONClient(config["independent_audit"])
    rows = []

    for index, contract in enumerate(contracts, start=1):
        output_path = output_root / "items" / f"{contract.id}.json"
        row = read_json(output_path)
        if (
            args.resume
            and isinstance(row.get("independent_single_audit"), dict)
        ):
            rows.append(row)
            continue
        seed = int(config["experiment"]["seed"]) ^ stable_int(contract.id)
        candidate_rows = load_candidates(config, contract)
        candidates, _ = opaque_candidates(candidate_rows, seed=seed)
        item_by_id = dict(candidates)
        absolute_id = row["absolute_raw_winner_id"]
        relative_id = row["setwise_raw_winner_id"]
        if absolute_id == relative_id:
            audit = {
                "selection_changed": False,
                "absolute": None,
                "relative": None,
                "score_difference_relative_minus_absolute": 0.0,
                "verdict": "TIE",
            }
        else:
            absolute = audit_one(
                client, contract, item_by_id[absolute_id]
            )
            relative = audit_one(
                client, contract, item_by_id[relative_id]
            )
            difference = relative["score"] - absolute["score"]
            verdict = (
                "REL" if difference > 0 else "ABS" if difference < 0 else "TIE"
            )
            audit = {
                "selection_changed": True,
                "absolute": absolute,
                "relative": relative,
                "score_difference_relative_minus_absolute": difference,
                "verdict": verdict,
            }
        row["independent_single_audit"] = audit
        write_json(output_path, row)
        rows.append(row)
        print(
            f"[{index}/{len(contracts)}] {contract.id}: "
            f"verdict={audit['verdict']} "
            f"delta={audit['score_difference_relative_minus_absolute']}",
            flush=True,
        )

    changed = [
        row["independent_single_audit"]
        for row in rows
        if row["independent_single_audit"]["selection_changed"]
    ]
    verdicts = Counter(row["verdict"] for row in changed)
    cost = UsageCost()
    for row in changed:
        cost.add(
            UsageCost(
                **{
                    key: int(value)
                    for key, value in row["absolute"]["usage"].items()
                    if key != "total_tokens"
                }
            )
        )
        cost.add(
            UsageCost(
                **{
                    key: int(value)
                    for key, value in row["relative"]["usage"].items()
                    if key != "total_tokens"
                }
            )
        )
    summary_path = output_root / "single_audit_summary.json"
    summary = {
        "n": len(rows),
        "selection_changed": len(changed),
        "relative_wins": verdicts["REL"],
        "absolute_wins": verdicts["ABS"],
        "ties": verdicts["TIE"],
        "mean_score_difference_relative_minus_absolute": (
            sum(
                row["score_difference_relative_minus_absolute"]
                for row in changed
            )
            / len(changed)
            if changed
            else 0.0
        ),
        "audit_cost": cost.to_dict(),
    }
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
