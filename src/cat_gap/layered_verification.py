from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .llm import JSONClient
from .models import (
    CandidateItem,
    FindingStatus,
    GapContract,
    UsageCost,
    VerificationReport,
)


@dataclass(frozen=True)
class LayeredVerification:
    """Independent soft evidence used when deterministic verification abstains."""

    status: FindingStatus
    confidence: float
    defects: tuple[str, ...]
    direction: str
    second_parse: dict[str, Any] | None
    usage: UsageCost
    model: str
    path: str

    @property
    def reward(self) -> float:
        if self.status == FindingStatus.PASS:
            return self.confidence
        if self.status == FindingStatus.FAIL:
            return -4.0 * self.confidence
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "confidence": self.confidence,
            "defects": list(self.defects),
            "direction": self.direction,
            "second_parse": self.second_parse,
            "usage": self.usage.to_dict(),
            "model": self.model,
            "path": self.path,
            "reward": self.reward,
        }


def verify_with_independent_fallback(
    client: JSONClient | None,
    contract: GapContract,
    item: CandidateItem,
    deterministic: VerificationReport,
) -> LayeredVerification:
    """Use a blind second parse and an independent cross-check when needed.

    Deterministic failures remain authoritative. The LLM path is only soft
    evidence and is invoked only when a hard-verifiable requirement abstains.
    """

    hard_abstentions = [
        finding
        for finding in deterministic.findings
        if finding.status == FindingStatus.ABSTAIN
        and finding.requirement_id in {"unique_answer", "answer_consistency"}
    ]
    if deterministic.hard_failures:
        return LayeredVerification(
            status=FindingStatus.FAIL,
            confidence=1.0,
            defects=tuple(finding.code for finding in deterministic.hard_failures),
            direction="优先修复确定性验证已定位的硬错误。",
            second_parse=None,
            usage=UsageCost(),
            model="deterministic",
            path="deterministic-fail",
        )
    if not hard_abstentions:
        return LayeredVerification(
            status=FindingStatus.PASS,
            confidence=1.0,
            defects=(),
            direction="确定性验证未发现数学或答案一致性错误。",
            second_parse=None,
            usage=UsageCost(),
            model="deterministic",
            path="deterministic-pass",
        )
    if client is None:
        return LayeredVerification(
            status=FindingStatus.ABSTAIN,
            confidence=0.0,
            defects=(),
            direction="确定性验证不适用，且未配置独立 LLM 回退。",
            second_parse=None,
            usage=UsageCost(),
            model="none",
            path="deterministic-abstain",
        )

    usage = UsageCost()
    parsed = client.complete_json(blind_second_parse_messages(item))
    usage.add(parsed.usage)
    checked = client.complete_json(
        independent_crosscheck_messages(contract, item, parsed.payload)
    )
    usage.add(checked.usage)
    status_text = str(checked.payload.get("status", "abstain")).lower()
    status = (
        FindingStatus(status_text)
        if status_text in {value.value for value in FindingStatus}
        else FindingStatus.ABSTAIN
    )
    confidence = _confidence(checked.payload.get("confidence", 0.0))
    defects_value = checked.payload.get("defects", [])
    defects = (
        tuple(str(value).strip() for value in defects_value if str(value).strip())
        if isinstance(defects_value, list)
        else ()
    )
    return LayeredVerification(
        status=status,
        confidence=confidence,
        defects=defects,
        direction=str(checked.payload.get("direction", "")).strip(),
        second_parse=dict(parsed.payload),
        usage=usage,
        model=checked.model,
        path="independent-second-parse+llm-fallback",
    )


def blind_second_parse_messages(
    item: CandidateItem,
) -> list[dict[str, str]]:
    visible = {
        "question": item.stem,
        "options": item.options,
    }
    return [
        {
            "role": "system",
            "content": (
                "CARS_BLIND_SECOND_PARSE: 你是独立数学解析器。"
                "你看不到生成器答案、解析、形式表示和教育目标。只输出 JSON object。"
            ),
        },
        {
            "role": "user",
            "content": f"""
只根据题面和选项独立求解。不要猜测生成器意图；条件不足或无法可靠求解时 abstain。

<visible_item_json>
{json.dumps(visible, ensure_ascii=False, indent=2)}
</visible_item_json>

输出：
{{
  "status": "pass或abstain",
  "derived_answer": "A-D之一或空字符串",
  "formalization": {{
    "kind": "描述形式关系的类型",
    "expression": "从自然语言独立解析出的关系或约束",
    "symbols": {{}}
  }},
  "reasoning_summary": "复算所依据的关键步骤，不超过200字",
  "confidence": 0到1
}}
""",
        },
    ]


def independent_crosscheck_messages(
    contract: GapContract,
    item: CandidateItem,
    second_parse: dict[str, Any],
) -> list[dict[str, str]]:
    candidate = {
        "question": item.stem,
        "options": item.options,
        "declared_answer": item.answer,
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
    hard_contract = {
        "item_format": contract.item_format,
        "answer_contract": dict(contract.answer_contract),
        "rationale_contract": dict(contract.rationale_contract),
        "distractor_contract": dict(contract.distractor_contract),
    }
    return [
        {
            "role": "system",
            "content": (
                "CARS_INDEPENDENT_CROSSCHECK: 你是与生成模型隔离的数学验证器。"
                "二次解析先于本次对账产生。只输出 JSON object。"
            ),
        },
        {
            "role": "user",
            "content": f"""
将盲解析结果与候选题的声明答案、解析和形式表示逐项对账。检查题面条件完整、
答案唯一、解析是否完整结束、答案—选项—解析是否一致，以及生成器形式表示是否
忠实表达自然语言题面。明确错误输出 fail；证据不足输出 abstain，不得默认为 pass。

<hard_contract_json>
{json.dumps(hard_contract, ensure_ascii=False, indent=2)}
</hard_contract_json>
<blind_second_parse_json>
{json.dumps(second_parse, ensure_ascii=False, indent=2)}
</blind_second_parse_json>
<candidate_json>
{json.dumps(candidate, ensure_ascii=False, indent=2)}
</candidate_json>

输出：
{{
  "status": "pass/fail/abstain",
  "confidence": 0到1,
  "defects": ["具体且可定位的缺陷；没有则空数组"],
  "direction": "下一轮如何修复；没有缺陷则说明已核对项目"
}}
""",
        },
    ]


def _confidence(value: Any) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 0.0
    return min(1.0, max(0.0, confidence))
