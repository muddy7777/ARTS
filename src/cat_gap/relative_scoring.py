from __future__ import annotations

import json
import random
import string
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .eqpr_scoring import objective_payload
from .llm import JSONClient
from .models import CandidateItem, GapContract, UsageCost
from .verification import verify_candidate


@dataclass(frozen=True)
class CandidateFeedback:
    defects: tuple[str, ...]
    direction: str
    confidence: float
    risk_flags: tuple[str, ...] = ()
    recommended_action: str = "holistic"
    unmet_targets: tuple[str, ...] = ()
    unit_consistent: bool | None = None
    unit_evidence: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "defects": list(self.defects),
            "direction": self.direction,
            "confidence": self.confidence,
            "risk_flags": list(self.risk_flags),
            "recommended_action": self.recommended_action,
            "unmet_targets": list(self.unmet_targets),
            "unit_consistent": self.unit_consistent,
            "unit_evidence": self.unit_evidence,
        }


@dataclass(frozen=True)
class SetwiseRanking:
    ranking: tuple[str, ...]
    reason: str
    usage: UsageCost
    feedback: Mapping[str, CandidateFeedback] | None = None

    @property
    def winner_id(self) -> str:
        return self.ranking[0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ranking": list(self.ranking),
            "winner_id": self.winner_id,
            "reason": self.reason,
            "feedback": {
                candidate_id: value.to_dict()
                for candidate_id, value in (self.feedback or {}).items()
            },
            "usage": self.usage.to_dict(),
        }


def setwise_critic_messages(
    contract: GapContract,
    candidates: Iterable[tuple[str, CandidateItem]],
    *,
    evidence_by_id: Mapping[str, Mapping[str, Any]] | None = None,
    challenge_coverage: bool = False,
) -> list[dict[str, str]]:
    rows = [
        {
            "candidate_id": candidate_id,
            "design_thought": item.metadata.get("thought", ""),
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
            "verification_evidence": dict(
                (evidence_by_id or {}).get(candidate_id, {})
            ),
        }
        for candidate_id, item in candidates
    ]
    if len(rows) < 2:
        raise ValueError("setwise ranking requires at least two candidates")
    if len({row["candidate_id"] for row in rows}) != len(rows):
        raise ValueError("candidate ids must be unique")
    challenge_instruction = (
        "\n本轮是反证式覆盖复评：不要沿用候选自述。逐项尝试证明所谓知识覆盖只是"
        "术语出现、可被更基础方法绕过、超出课程范围或认知难度偏离。只有目标知识"
        "对正确解法不可或缺且难度匹配时才算覆盖；否则必须列入 unmet_targets，"
        "并标记 objective_alignment、out_of_scope 或 difficulty_mismatch 风险。"
        "对带单位题从题干原始单位开始独立做一次量纲换算，不得照抄解析中的比例因子。"
        if challenge_coverage
        else ""
    )
    return [
        {
            "role": "system",
            "content": (
                "CARS_SETWISE_CRITIC: 你是严格的高中数学教育评价专家。"
                "候选编号是随机且无意义的，不得根据位置或编号偏好。只输出 JSON object。"
            ),
        },
        {
            "role": "user",
            "content": f"""
请在同一教育目标下对全部候选题作相对比较，并从最好到最差完整排序。
先检查每题自然语言、形式表示和验证证据是否一致，再比较教学质量。

<objective_json>
{json.dumps(objective_payload(contract), ensure_ascii=False, indent=2)}
</objective_json>

<candidate_set_json>
{json.dumps(rows, ensure_ascii=False, indent=2)}
</candidate_set_json>

比较时综合考虑：
1. 数学正确、答案唯一、答案与解析一致；
2. 知识点、能力、认知层级与情境符合教育目标；
3. 题目完整、清晰、可解，干扰项有效；
4. 不因文字更长、候选位置或编号而偏好。
{challenge_instruction}

必须恰好使用输入中的全部 candidate_id，每个一次，不得增加或遗漏。
为每个候选分别输出缺陷、下一步改进方向、实质风险和置信度。对 objective_json
中的每个 knowledge_point，必须指出它在题干或解法中实际发挥作用的具体证据；
仅出现术语但解题不需要该知识点不算覆盖。没有实际使用证据的知识点必须列入
unmet_targets。允许缺陷为空，但不得把一个
候选的缺陷复制给另一个候选。即使候选接近也必须排序，同时用较低 confidence
表达不确定性。
风险只能从以下固定集合选择：
mathematical_correctness、answer_consistency、objective_alignment、
cognitive_depth、distractor_quality、clarity、context_units、near_duplicate、
out_of_scope、difficulty_mismatch。
只有会实质影响题目正确性、目标契合或教学质量的未解决问题才标记风险；
一般润色建议不得标记。recommended_action 只能从 holistic、
objective_alignment、context_units、cognitive_depth、distractor_quality、
clarity、novelty 中选择。
若题目含金额、数量、长度、面积、速度、比例等单位，必须脱离候选自述独立重算
量纲和数量级，并输出 unit_consistent=true/false 及 unit_evidence；单位不兼容、
遗漏千/万/平方等尺度因子时，必须同时标记 context_units 和
mathematical_correctness。无单位题可输出 null。
输出：
{{
  "ranking": ["从最好到最差的candidate_id"],
  "evaluations": {{
    "candidate_id": {{
      "defects": ["该候选自身的具体缺陷"],
      "direction": "该候选自身的下一步改进方向",
      "confidence": 0到1,
      "risk_flags": ["固定风险类型"],
      "recommended_action": "固定改进动作",
      "target_coverage": {{"目标知识点": "实际使用证据"}},
      "unmet_targets": ["没有实际使用证据的目标知识点"],
      "unit_consistent": true或false或null,
      "unit_evidence": "独立量纲与数量级复算"
    }}
  }},
  "reason": "100字以内的主要比较依据"
}}
""",
        },
    ]


def score_setwise(
    client: JSONClient,
    contract: GapContract,
    candidates: list[tuple[str, CandidateItem]],
    *,
    evidence_by_id: Mapping[str, Mapping[str, Any]] | None = None,
    challenge_coverage: bool = False,
    semantic_retries: int = 0,
) -> SetwiseRanking:
    expected_ids = [candidate_id for candidate_id, _ in candidates]
    messages = setwise_critic_messages(
        contract,
        candidates,
        evidence_by_id=evidence_by_id,
        challenge_coverage=challenge_coverage,
    )
    usage = UsageCost()
    last_error: ValueError | None = None
    for semantic_attempt in range(semantic_retries + 1):
        response = client.complete_json(messages)
        usage.add(response.usage)
        try:
            ranking_value = response.payload.get("ranking")
            if not isinstance(ranking_value, list):
                raise ValueError(
                    "setwise critic must return a ranking list"
                )
            ranking = tuple(str(value) for value in ranking_value)
            if len(ranking) != len(expected_ids):
                raise ValueError(
                    "setwise ranking has the wrong length"
                )
            if len(set(ranking)) != len(ranking):
                raise ValueError(
                    "setwise ranking contains duplicate candidate ids"
                )
            if set(ranking) != set(expected_ids):
                raise ValueError(
                    "setwise ranking must contain exactly the input "
                    "candidate ids"
                )
        except ValueError as error:
            last_error = error
            if semantic_attempt >= semantic_retries:
                raise
            messages = [
                *messages,
                {
                    "role": "user",
                    "content": (
                        "SETWISE_SCHEMA_RECOVERY：上一个 ranking 的候选集合"
                        "不合法。重新独立评审并只输出 JSON；ranking 和 "
                        "evaluations 必须恰好各包含以下 ID 一次："
                        + json.dumps(expected_ids, ensure_ascii=False)
                    ),
                },
            ]
            continue
        evaluations = response.payload.get("evaluations", {})
        required_targets = tuple(
            str(value)
            for value in contract.content_constraints.get(
                "target_knowledge", []
            )
        )
        feedback = {
            candidate_id: _candidate_feedback(
                evaluations.get(candidate_id, {})
                if isinstance(evaluations, dict)
                else {},
                required_targets=required_targets,
            )
            for candidate_id in expected_ids
        }
        return SetwiseRanking(
            ranking=ranking,
            reason=str(response.payload.get("reason", "")),
            usage=usage,
            feedback=feedback,
        )
    raise last_error or ValueError("setwise semantic validation failed")


@dataclass(frozen=True)
class SetwiseConsensus:
    ranking: tuple[str, ...]
    values: Mapping[str, float]
    feedback: Mapping[str, CandidateFeedback]
    winner_agreement: float
    repeats: int
    usage: UsageCost
    rankings: tuple[SetwiseRanking, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ranking": list(self.ranking),
            "values": dict(self.values),
            "feedback": {
                candidate_id: value.to_dict()
                for candidate_id, value in self.feedback.items()
            },
            "winner_agreement": self.winner_agreement,
            "repeats": self.repeats,
            "usage": self.usage.to_dict(),
            "rankings": [ranking.to_dict() for ranking in self.rankings],
        }


def score_setwise_consensus(
    client: JSONClient,
    contract: GapContract,
    candidates: list[tuple[str, CandidateItem]],
    *,
    evidence_by_id: Mapping[str, Mapping[str, Any]] | None = None,
    repeats: int = 2,
    tie_break_repeat: bool = True,
    adaptive_repeat: bool = False,
    min_winner_confidence: float = 0.8,
    repeat_on_material_risk: bool = False,
    seed: int = 0,
) -> SetwiseConsensus:
    """Randomized setwise scoring mapped back to canonical IDs.

    In adaptive mode the first ranking is accepted only when its winner has
    high confidence and, when enabled, no material risk flag. A third tie-break
    is requested only when repeated winners disagree.
    """

    if repeats < 1:
        raise ValueError("setwise repeats must be at least 1")
    if not 0.0 <= min_winner_confidence <= 1.0:
        raise ValueError("winner confidence threshold must be between 0 and 1")
    canonical_ids = [candidate_id for candidate_id, _ in candidates]
    item_by_id = dict(candidates)
    usage = UsageCost()
    canonical_rankings: list[SetwiseRanking] = []

    def run_once(repeat_index: int) -> None:
        rng = random.Random(seed ^ (repeat_index * 0x9E3779B1))
        opaque_ids = _opaque_ids(len(candidates), rng)
        shuffled_canonical = list(canonical_ids)
        rng.shuffle(shuffled_canonical)
        opaque_by_canonical = dict(zip(shuffled_canonical, opaque_ids))
        canonical_by_opaque = {
            opaque: canonical
            for canonical, opaque in opaque_by_canonical.items()
        }
        opaque_candidates = [
            (opaque_by_canonical[canonical_id], item_by_id[canonical_id])
            for canonical_id in shuffled_canonical
        ]
        opaque_evidence = {
            opaque_by_canonical[canonical_id]: dict(
                (evidence_by_id or {}).get(canonical_id, {})
            )
            for canonical_id in canonical_ids
        }
        scored = score_setwise(
            client,
            contract,
            opaque_candidates,
            evidence_by_id=opaque_evidence,
            challenge_coverage=repeat_index > 0,
            semantic_retries=1,
        )
        usage.add(scored.usage)
        feedback = {
            canonical_by_opaque[opaque_id]: value
            for opaque_id, value in (scored.feedback or {}).items()
        }
        canonical_rankings.append(
            SetwiseRanking(
                ranking=tuple(
                    canonical_by_opaque[opaque_id]
                    for opaque_id in scored.ranking
                ),
                reason=scored.reason,
                usage=scored.usage,
                feedback=feedback,
            )
        )

    run_once(0)
    if adaptive_repeat:
        first = canonical_rankings[0]
        first_feedback = (first.feedback or {}).get(first.winner_id)
        first_confidence = (
            first_feedback.confidence if first_feedback is not None else 0.0
        )
        winner_has_risk = bool(
            first_feedback is not None and first_feedback.risk_flags
        )
        if (
            first_confidence < min_winner_confidence
            or (repeat_on_material_risk and winner_has_risk)
        ):
            for repeat_index in range(1, repeats):
                run_once(repeat_index)
    else:
        for repeat_index in range(1, repeats):
            run_once(repeat_index)
    if (
        tie_break_repeat
        and len(canonical_rankings) > 1
        and len({ranking.winner_id for ranking in canonical_rankings}) > 1
    ):
        run_once(len(canonical_rankings))

    n = len(candidates)
    values = {candidate_id: 0.0 for candidate_id in canonical_ids}
    for ranking in canonical_rankings:
        for rank_index, candidate_id in enumerate(ranking.ranking):
            values[candidate_id] += float(n - rank_index - 1)
    ordered = tuple(
        sorted(
            canonical_ids,
            key=lambda candidate_id: (
                -values[candidate_id],
                sum(
                    ranking.ranking.index(candidate_id)
                    for ranking in canonical_rankings
                ),
                candidate_id,
            ),
        )
    )
    winner_count = max(
        sum(ranking.winner_id == candidate_id for ranking in canonical_rankings)
        for candidate_id in canonical_ids
    )
    feedback = {
        candidate_id: _merge_feedback(
            [
                ranking.feedback[candidate_id]
                for ranking in canonical_rankings
                if ranking.feedback and candidate_id in ranking.feedback
            ]
        )
        for candidate_id in canonical_ids
    }
    return SetwiseConsensus(
        ranking=ordered,
        values=values,
        feedback=feedback,
        winner_agreement=winner_count / len(canonical_rankings),
        repeats=len(canonical_rankings),
        usage=usage,
        rankings=tuple(canonical_rankings),
    )


def fused_setwise_values(
    contract: GapContract,
    candidates: list[tuple[str, CandidateItem]],
    ranking: SetwiseRanking,
    *,
    hard_failure_penalty: float = 4.0,
) -> dict[str, float]:
    """Convert a setwise order into values and fuse deterministic failures.

    The best relative rank receives n-1 points and the worst receives 0.
    Each explicit deterministic failure subtracts a fixed penalty. Abstentions
    remain neutral because they are not evidence that the candidate is wrong.
    """

    n = len(ranking.ranking)
    rank_points = {
        candidate_id: float(n - rank_index - 1)
        for rank_index, candidate_id in enumerate(ranking.ranking)
    }
    item_by_id = dict(candidates)
    return {
        candidate_id: (
            rank_points[candidate_id]
            - hard_failure_penalty
            * len(verify_candidate(item_by_id[candidate_id], contract).hard_failures)
        )
        for candidate_id in ranking.ranking
    }


def select_fused_setwise_winner(
    contract: GapContract,
    candidates: list[tuple[str, CandidateItem]],
    ranking: SetwiseRanking,
    *,
    hard_failure_penalty: float = 4.0,
) -> str:
    values = fused_setwise_values(
        contract,
        candidates,
        ranking,
        hard_failure_penalty=hard_failure_penalty,
    )
    rank_index = {
        candidate_id: index
        for index, candidate_id in enumerate(ranking.ranking)
    }
    return max(
        values,
        key=lambda candidate_id: (values[candidate_id], -rank_index[candidate_id]),
    )


def aggregate_setwise_rankings(
    contract: GapContract,
    candidates: list[tuple[str, CandidateItem]],
    rankings: list[SetwiseRanking],
    *,
    hard_failure_penalty: float = 4.0,
) -> tuple[str, dict[str, float]]:
    if not rankings:
        raise ValueError("at least one setwise ranking is required")
    candidate_ids = {candidate_id for candidate_id, _ in candidates}
    if any(set(ranking.ranking) != candidate_ids for ranking in rankings):
        raise ValueError("all rankings must cover the same candidate set")
    n = len(candidates)
    values = {candidate_id: 0.0 for candidate_id in candidate_ids}
    for ranking in rankings:
        for rank_index, candidate_id in enumerate(ranking.ranking):
            values[candidate_id] += float(n - rank_index - 1)
    item_by_id = dict(candidates)
    for candidate_id in values:
        hard_failures = len(
            verify_candidate(item_by_id[candidate_id], contract).hard_failures
        )
        values[candidate_id] -= (
            hard_failure_penalty * hard_failures * len(rankings)
        )
    mean_positions = {
        candidate_id: sum(
            ranking.ranking.index(candidate_id) for ranking in rankings
        )
        / len(rankings)
        for candidate_id in candidate_ids
    }
    winner_id = max(
        values,
        key=lambda candidate_id: (
            values[candidate_id],
            -mean_positions[candidate_id],
            candidate_id,
        ),
    )
    return winner_id, values


def _candidate_feedback(
    value: Any,
    *,
    required_targets: tuple[str, ...] = (),
) -> CandidateFeedback:
    row = value if isinstance(value, dict) else {}
    defects_value = row.get("defects", [])
    defects = (
        tuple(str(item).strip() for item in defects_value if str(item).strip())
        if isinstance(defects_value, list)
        else ()
    )
    try:
        confidence = float(row.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    allowed_risks = {
        "mathematical_correctness",
        "answer_consistency",
        "objective_alignment",
        "cognitive_depth",
        "distractor_quality",
        "clarity",
        "context_units",
        "near_duplicate",
        "out_of_scope",
        "difficulty_mismatch",
    }
    coverage_value = row.get("target_coverage", {})
    coverage = (
        {
            str(key).strip(): str(evidence).strip()
            for key, evidence in coverage_value.items()
            if str(key).strip() and str(evidence).strip()
        }
        if isinstance(coverage_value, dict)
        else {}
    )
    declared_unmet = row.get("unmet_targets", [])
    declared_unmet_targets = (
        tuple(
            str(item).strip()
            for item in declared_unmet
            if str(item).strip()
        )
        if isinstance(declared_unmet, list)
        else ()
    )
    unmet_targets = tuple(
        target
        for target in required_targets
        if target not in coverage or target in declared_unmet_targets
    )
    risk_value = row.get("risk_flags", [])
    risk_flags = (
        tuple(
            str(item).strip()
            for item in risk_value
            if str(item).strip() in allowed_risks
        )
        if isinstance(risk_value, list)
        else ()
    )
    allowed_actions = {
        "holistic",
        "objective_alignment",
        "context_units",
        "cognitive_depth",
        "distractor_quality",
        "clarity",
        "novelty",
    }
    recommended_action = str(
        row.get("recommended_action", "holistic")
    ).strip()
    if recommended_action not in allowed_actions:
        recommended_action = "holistic"
    if unmet_targets:
        risk_flags = tuple(dict.fromkeys((*risk_flags, "objective_alignment")))
        recommended_action = "objective_alignment"
    unit_value = row.get("unit_consistent")
    unit_consistent = (
        unit_value if isinstance(unit_value, bool) else None
    )
    unit_evidence = str(row.get("unit_evidence", "")).strip()
    if unit_consistent is False:
        risk_flags = tuple(
            dict.fromkeys(
                (
                    *risk_flags,
                    "context_units",
                    "mathematical_correctness",
                )
            )
        )
        recommended_action = "context_units"
    return CandidateFeedback(
        defects=defects,
        direction=str(row.get("direction", "")).strip(),
        confidence=min(1.0, max(0.0, confidence)),
        risk_flags=risk_flags,
        recommended_action=recommended_action,
        unmet_targets=unmet_targets,
        unit_consistent=unit_consistent,
        unit_evidence=unit_evidence,
    )


def _merge_feedback(values: list[CandidateFeedback]) -> CandidateFeedback:
    if not values:
        return CandidateFeedback((), "", 0.0)
    defects: list[str] = []
    directions: list[str] = []
    risk_flags: list[str] = []
    unmet_targets: list[str] = []
    action_votes: dict[str, int] = {}
    unit_values: list[bool | None] = []
    unit_evidence: list[str] = []
    for value in values:
        for defect in value.defects:
            if defect not in defects:
                defects.append(defect)
        if value.direction and value.direction not in directions:
            directions.append(value.direction)
        for risk_flag in value.risk_flags:
            if risk_flag not in risk_flags:
                risk_flags.append(risk_flag)
        for target in value.unmet_targets:
            if target not in unmet_targets:
                unmet_targets.append(target)
        action_votes[value.recommended_action] = (
            action_votes.get(value.recommended_action, 0) + 1
        )
        unit_values.append(value.unit_consistent)
        if (
            value.unit_evidence
            and value.unit_evidence not in unit_evidence
        ):
            unit_evidence.append(value.unit_evidence)
    recommended_action = max(
        action_votes,
        key=lambda action: (action_votes[action], action),
    )
    unit_consistent = (
        False
        if False in unit_values
        else True
        if unit_values and all(value is True for value in unit_values)
        else None
    )
    return CandidateFeedback(
        defects=tuple(defects),
        direction="；".join(directions),
        confidence=sum(value.confidence for value in values) / len(values),
        risk_flags=tuple(risk_flags),
        recommended_action=recommended_action,
        unmet_targets=tuple(unmet_targets),
        unit_consistent=unit_consistent,
        unit_evidence="；".join(unit_evidence),
    )


def _opaque_ids(count: int, rng: random.Random) -> list[str]:
    alphabet = string.ascii_uppercase + string.digits
    values: list[str] = []
    while len(values) < count:
        candidate_id = (
            "C-" + "".join(rng.choice(alphabet) for _ in range(8))
        )
        if candidate_id not in values:
            values.append(candidate_id)
    rng.shuffle(values)
    return values
