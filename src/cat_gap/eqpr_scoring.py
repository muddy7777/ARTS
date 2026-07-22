from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .llm import JSONClient
from .models import CandidateItem, GapContract, UsageCost


@dataclass(frozen=True)
class CriticScore:
    score: float
    direction: str
    usage: UsageCost
    model: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "direction": self.direction,
            "model": self.model,
            "cost": self.usage.to_dict(),
        }


def score_with_eqpr_critic(
    client: JSONClient,
    contract: GapContract,
    item: CandidateItem,
) -> CriticScore:
    response = client.complete_json(eqpr_critic_messages(contract, item))
    return CriticScore(
        score=clamp_score(response.payload.get("score", 5.0)),
        direction=str(
            response.payload.get("direction") or response.payload.get("reason") or ""
        ).strip(),
        usage=response.usage,
        model=response.model,
    )


def eqpr_critic_messages(
    contract: GapContract, item: CandidateItem
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": "EQPR_CRITIC: 你是严格的高中数学教育评价专家，只输出 JSON object。",
        },
        {
            "role": "user",
            "content": f"""
请评价当前题目是否满足教育目标，并给出改进方向。

<objective_json>
{json.dumps(objective_payload(contract), ensure_ascii=False, indent=2)}
</objective_json>

<state_json>
{json.dumps(candidate_payload(item), ensure_ascii=False, indent=2)}
</state_json>

评分 0-10，标准要严格：
- 10：完整覆盖概念、能力、核心素养、认知层级和情境，题目可解且唯一答案。
- 8-9：基本满足目标，只有轻微细节偏差。
- 6-7：覆盖知识点，但能力、情境或认知层级不足。
- 4-5：只满足部分目标，题目与思路关联弱。
- 0-3：严重偏离目标、不可解或无明确答案。

输出 JSON：
{{"direction": "100个汉字以内的弱点和下一步修改建议", "score": 0到10的数字}}
""",
        },
    ]


def objective_payload(contract: GapContract) -> dict[str, Any]:
    context = contract.context_constraints.get("required_context", "")
    return {
        "id": contract.id,
        "objective": [
            requirement.description
            for requirement in contract.requirements
            if requirement.id
            in {"target_knowledge", "context_alignment", "cognitive_level"}
        ],
        "knowledge_point": list(
            contract.content_constraints.get("target_knowledge", [])
        ),
        "difficulty": next(
            (
                requirement.target
                for requirement in contract.requirements
                if requirement.id == "difficulty_proxy"
            ),
            "",
        ),
        "cognitive_level": contract.cognitive_level,
        "context": context,
    }


def candidate_payload(item: CandidateItem) -> dict[str, Any]:
    return {
        "thought": item.metadata.get("thought", ""),
        "question": item.stem,
        "options": item.options,
        "answer": item.answer,
        "rationale": item.rationale,
    }


def clamp_score(value: Any) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        score = 5.0
    return min(10.0, max(0.0, score))
