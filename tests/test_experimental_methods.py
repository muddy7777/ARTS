from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import cat_gap.experimental_methods as experimental_methods
from cat_gap.contracts import load_contract
from cat_gap.diagnosis import diagnose
from cat_gap.experimental_methods import (
    BestOfN,
    CARSIncumbentAnchored,
    CARSParentAnchored,
    CATGapRepairSearch,
    EQPR,
    PlanThenGenerate,
    SearchNode,
    _item_from_response,
    cat_patch_messages,
    eqpr_reflection_messages,
    structured_relative_reward,
)
from cat_gap.io import read_jsonl
from cat_gap.llm import LLMResponse, SequenceJSONClient
from cat_gap.models import AuditDecision, Budget, UsageCost
from cat_gap.eqpr_scoring import CriticScore
from cat_gap.verification import verify_candidate


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "configs/contract.schema.v1.json"
CONTRACT_PATH = ROOT / "data/contracts/pilot_arithmetic_001.json"
CASES = ROOT / "data/adversarial/verifier_cases_v1.jsonl"


def candidate() -> dict:
    return deepcopy(read_jsonl(CASES)[0]["item"])


def failing_candidate() -> dict:
    item = candidate()
    item["answer"] = "A"
    item["rationale"] = "错误地选择了A。"
    return item


def reflected_candidate() -> dict:
    item = candidate()
    item["rationale"] = "重新反思后仍由3x+2=14解得x=4，因此选择B。"
    return item


def candidate_with_thought(thought: str) -> dict:
    item = candidate()
    item["metadata"] = {"thought": thought}
    return item


class RecordingSequenceJSONClient(SequenceJSONClient):
    def __init__(self, payloads: list[dict]):
        super().__init__(payloads)
        self.messages: list[list[dict[str, str]]] = []

    def complete_json(self, messages: list[dict[str, str]]):
        self.messages.append(deepcopy(messages))
        return super().complete_json(messages)


class AdaptiveSetwiseClient(SequenceJSONClient):
    def __init__(self, payloads: list[dict], rank_key):
        super().__init__(payloads)
        self.rank_key = rank_key

    def complete_json(self, messages: list[dict[str, str]]):
        if messages[0]["content"].startswith("CARS_SETWISE_CRITIC"):
            content = messages[-1]["content"]
            raw = content.split("<candidate_set_json>", 1)[1].split(
                "</candidate_set_json>", 1
            )[0]
            rows = json.loads(raw)
            ordered = sorted(rows, key=self.rank_key)
            return LLMResponse(
                payload={
                    "ranking": [row["candidate_id"] for row in ordered],
                    "evaluations": {
                        row["candidate_id"]: {
                            "defects": [],
                            "direction": "候选级反馈",
                            "confidence": 1.0,
                        }
                        for row in rows
                    },
                    "reason": "自适应测试排序",
                },
                model=self.model,
                usage=UsageCost(calls=1),
            )
        return super().complete_json(messages)


def test_plan_then_generate_uses_two_calls() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    result = PlanThenGenerate(
        SequenceJSONClient([{"context_plan": "plan"}, candidate()])
    ).run(contract, "plan-item")
    assert result.cost.calls == 2
    assert result.method == "plan_then_generate"


def test_search_response_preserves_explicit_design_thought() -> None:
    payload = candidate()
    payload["question_design_thought"] = "先覆盖方程概念，再设置有效干扰项。"
    item = _item_from_response(payload)
    assert item.metadata["thought"] == "先覆盖方程概念，再设置有效干扰项。"


def test_reflection_response_inherits_invariant_identity_fields() -> None:
    parent = _item_from_response(candidate())
    payload = reflected_candidate()
    payload.pop("id")
    payload.pop("contract_id")
    child = _item_from_response(payload, parent=parent)
    assert child.id == parent.id
    assert child.contract_id == parent.contract_id


def test_reflection_response_inherits_omitted_unchanged_fields() -> None:
    parent = _item_from_response(candidate_with_thought("父节点思路"))
    child = _item_from_response(
        {
            "answer": parent.answer,
            "options": {"D": "更新后的干扰项"},
            "question_design_thought": "子节点思路",
        },
        parent=parent,
    )

    assert child.stem == parent.stem
    assert child.rationale == parent.rationale
    assert child.options["A"] == parent.options["A"]
    assert child.options["D"] == "更新后的干扰项"
    assert child.metadata["thought"] == "子节点思路"


def test_root_response_still_requires_complete_item() -> None:
    try:
        _item_from_response({"answer": "A"})
    except KeyError as error:
        assert str(error) in {"'id'", "'contract_id'", "'stem'", "'rationale'"}
    else:
        raise AssertionError("Incomplete root generation must remain invalid")


def test_reflection_response_accepts_lossless_question_nesting() -> None:
    parent = _item_from_response(candidate())
    nested = reflected_candidate()
    child = _item_from_response(
        {
            "question_design_thought": "优化后的联合思路",
            "question": nested,
        },
        parent=parent,
    )
    assert child.stem == nested["stem"]
    assert child.metadata["thought"] == "优化后的联合思路"


def test_eqpr_reflection_jointly_updates_thought_and_question_with_history() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    item = _item_from_response(candidate_with_thought("根节点出题思路"))
    messages = eqpr_reflection_messages(
        contract,
        item,
        "需要提高认知层级",
        0,
        trajectory=[
            {
                "node_id": 0,
                "design_thought": "根节点出题思路",
                "question": "根节点题目",
            },
            {
                "node_id": 1,
                "design_thought": "当前出题思路",
                "question": item.stem,
            },
        ],
    )
    prompt = "\n".join(message["content"] for message in messages)
    assert "固定教育目标" in prompt
    assert "根节点出题思路" in prompt
    assert "当前出题思路" in prompt
    assert '"metadata": {"thought":"优化后的出题思路"}' in prompt
    assert "出题思路和实际题目必须一起更新" in prompt


def test_best_of_three_counts_generation_and_critic_calls() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    payloads = []
    for score in [6, 8, 7]:
        payloads.extend([candidate(), {"score": score, "direction": "improve"}])
    result = BestOfN(SequenceJSONClient(payloads), n=3).run(contract, "bon-item")
    assert result.cost.calls == 6
    assert result.termination_reason.endswith("8.0")


def test_development_eqpr_has_bounded_call_count() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    payloads = [candidate(), {"score": 6, "direction": "root"}]
    for score in [7, 8, 8, 9]:
        payloads.extend([candidate(), {"score": score, "direction": "child"}])
    result = EQPR(
        SequenceJSONClient(payloads),
        iterations=2,
        depth_limit=2,
        expand_width=2,
    ).run(contract, "eqpr-item")
    assert result.cost.calls == 10
    assert len(result.trace) == 5


def test_parent_anchored_cars_uses_one_setwise_call_for_siblings() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    child_one = reflected_candidate()
    child_one["rationale"] += "候选一。"
    child_two = reflected_candidate()
    child_two["rationale"] += "候选二。"
    result = CARSParentAnchored(
        AdaptiveSetwiseClient(
            [
                candidate(),
                {"score": 6, "direction": "改进当前题目"},
                child_one,
                child_two,
            ],
            lambda row: (
                0
                if row["rationale"].endswith("候选一。")
                else 1
                if not row["rationale"].endswith(("候选一。", "候选二。"))
                else 2
            ),
        ),
        iterations=1,
        depth_limit=1,
        branch_width=2,
        # Even an intentionally huge search cost penalty must not make final
        # selection fall back to a lower-quality root after cost is sunk.
        cost_penalty=1.0,
        enforce_contract_call_budget=False,
        setwise_repeats=1,
    ).run(contract, "cars-parent-anchor")
    assert result.cost.calls == 5
    assert len(result.trace) == 3
    assert result.trace[1]["relative_edge_reward"] == 2.5
    assert result.trace[2]["relative_edge_reward"] == -2.5
    assert result.item.rationale.endswith("候选一。")
    assert result.termination_reason.endswith(
        "selected_depth_1_relative_2.500"
    )


def test_cars_can_use_a_separate_setwise_value_client() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    generation_client = SequenceJSONClient(
        [
            candidate(),
            {"score": 6, "direction": "improve"},
            reflected_candidate(),
        ]
    )
    value_client = AdaptiveSetwiseClient(
        [],
        lambda row: 0 if "重新反思" in row["rationale"] else 1,
    )
    result = CARSParentAnchored(
        generation_client,
        setwise_client=value_client,
        iterations=1,
        depth_limit=1,
        branch_width=1,
        setwise_repeats=1,
        max_risk_resolution_iterations=3,
        enforce_contract_call_budget=False,
    ).run(contract, "cars-dual-model")
    assert result.item.rationale.startswith("重新反思")
    assert result.cost.calls == 4
    assert result.termination_reason.startswith("critical_risk_resolved")


def test_cars_repairs_failed_child_before_tree_admission() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    broken = failing_candidate()
    repaired_rationale = "由3x+2=14解得x=4，因此选择B。"
    result = CARSParentAnchored(
        AdaptiveSetwiseClient(
            [
                candidate(),
                {"score": 6, "direction": "改进当前题目"},
                broken,
                {
                    "changes": {
                        "answer": "B",
                        "rationale": repaired_rationale,
                    }
                },
            ],
            lambda row: 0 if row["rationale"] == repaired_rationale else 1,
        ),
        iterations=1,
        depth_limit=1,
        branch_width=1,
        enforce_contract_call_budget=False,
        setwise_repeats=1,
    ).run(contract, "cars-immediate-repair")
    assert result.cost.calls == 5
    assert len(result.trace) == 2
    assert all(row["hard_failure_count"] == 0 for row in result.trace)
    assert result.trace[1]["action"] == "eqpr_reflection+repair_failures"
    assert result.trace[1]["repair_history"][0]["before_failures"]
    assert result.trace[1]["repair_history"][0]["after_failures"] == []


def test_cars_search_abstention_never_calls_independent_verifier() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    unsupported = candidate()
    unsupported["formal_representation"] = {
        "kind": "unsupported",
        "expression": "",
        "symbols": {},
        "tolerance": 1e-9,
    }
    result = CARSParentAnchored(
        SequenceJSONClient(
            [unsupported, {"score": 6, "direction": "继续探索"}]
        ),
        verification_client=SequenceJSONClient([]),
        iterations=0,
        enforce_contract_call_budget=False,
    ).run(contract, "cars-no-search-fallback")
    assert result.cost.calls == 2
    assert (
        result.trace[0]["layered_validation"]["path"]
        == "deterministic-abstain"
    )


def test_cars_retries_no_progress_patch_with_failure_feedback() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    broken = failing_candidate()
    result = CARSParentAnchored(
        SequenceJSONClient(
            [
                broken,
                {
                    "changes": {
                        "answer": broken["answer"],
                        "rationale": broken["rationale"],
                    }
                },
                {
                    "changes": {
                        "answer": "B",
                        "rationale": "由3x+2=14解得x=4，因此选择B。",
                    }
                },
                {"score": 6, "direction": "继续探索"},
            ]
        ),
        iterations=0,
        max_immediate_patch_rounds=2,
        enforce_contract_call_budget=False,
    ).run(contract, "cars-retry-stalled-patch")
    assert result.cost.calls == 4
    assert result.termination_reason != "unrepaired_root_failure"
    assert result.trace[0]["hard_failure_count"] == 0
    assert len(result.trace[0]["repair_history"]) == 2
    assert result.trace[0]["repair_history"][0]["changed"] is False
    assert result.trace[0]["repair_history"][1]["after_failures"] == []


def test_cars_rejects_invalid_patch_without_aborting_search() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    result = CARSParentAnchored(
        SequenceJSONClient(
            [
                failing_candidate(),
                {"changes": {"stem": "越权修改"}},
                {"changes": {"stem": "再次越权修改"}},
            ]
        ),
        iterations=0,
        enforce_contract_call_budget=False,
    ).run(contract, "cars-invalid-patch")
    assert result.termination_reason == "unrepaired_root_failure"
    assert result.trace[0]["repair_history"][0]["schema_error"]
    assert result.cost.calls == 3


def test_cars_can_regenerate_a_root_after_invalid_local_patch() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    result = CARSParentAnchored(
        SequenceJSONClient(
            [
                failing_candidate(),
                {"changes": {"stem": "越权修改"}},
                {"changes": {"stem": "再次越权修改"}},
                candidate(),
                {"score": 8, "direction": "root accepted"},
            ]
        ),
        iterations=0,
        max_root_generation_attempts=2,
        enforce_contract_call_budget=False,
    ).run(contract, "cars-regenerated-root")
    assert result.termination_reason != "unrepaired_root_failure"
    assert result.trace[0]["root_generation_attempts"] == 2
    assert len(result.trace[0]["rejected_root_attempts"]) == 1
    assert result.cost.calls == 5


def test_cars_demotes_unreconciled_auxiliary_formal_evidence() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    payload = candidate()
    payload["options"] = {
        "A": "15/28",
        "B": "15/56",
        "C": "3/8",
        "D": "5/14",
    }
    payload["answer"] = "A"
    payload["rationale"] = "分类计算得到15/28，因此选择A。"
    payload["formal_representation"] = {
        "kind": "numeric_expression",
        "expression": "30/28",
        "symbols": {},
        "tolerance": 1e-9,
    }
    unchanged_formal = {
        "changes": {
            "formal_representation": payload["formal_representation"]
        }
    }
    result = CARSParentAnchored(
        SequenceJSONClient(
            [
                payload,
                unchanged_formal,
                unchanged_formal,
                {"score": 8, "direction": "root accepted"},
            ]
        ),
        iterations=0,
        enforce_contract_call_budget=False,
    ).run(contract, "cars-formal-demotion")
    assert not result.report.hard_failures
    assert (
        result.item.formal_representation.kind == "unsupported"
    )
    assert (
        result.trace[0]["repair_history"][-1]["round"]
        == "formal_evidence_demotion"
    )


def test_incumbent_anchor_prevents_nontransitive_grandchild_gain() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    variants = []
    for index in range(4):
        value = reflected_candidate()
        value["rationale"] += f"变体{index}。"
        variants.append(value)
    result = CARSIncumbentAnchored(
        AdaptiveSetwiseClient(
            [
                candidate(),
                {"score": 6, "direction": "改进当前题目"},
                variants[0],
                variants[1],
                variants[2],
                variants[3],
            ],
            lambda row: (
                0 if "变体" not in row["rationale"] else 1
            ),
        ),
        iterations=2,
        depth_limit=2,
        branch_width=2,
        cost_penalty=0.0,
        no_gain_patience=2,
        enforce_contract_call_budget=False,
        setwise_repeats=1,
    ).run(contract, "cars-incumbent-anchor")
    assert result.cost.calls == 8
    assert result.item.rationale == candidate()["rationale"]
    depth_two = [row for row in result.trace if row["depth"] == 2]
    assert depth_two
    assert all(row["comparison_anchor_id"] == 0 for row in depth_two)
    assert max(row["path_relative_reward"] for row in depth_two) < 0


def test_cars_selector_skips_exhausted_depth_branch() -> None:
    item = _item_from_response(candidate())
    critic = CriticScore(
        score=0.0,
        direction="",
        usage=UsageCost(),
        model="test",
    )
    nodes = {
        0: SearchNode(
            node_id=0,
            item=item,
            critic=critic,
            generation_cost=UsageCost(),
            children=[1, 2],
        ),
        1: SearchNode(
            node_id=1,
            item=item,
            critic=critic,
            generation_cost=UsageCost(),
            parent_id=0,
            depth=1,
            children=[3],
        ),
        2: SearchNode(
            node_id=2,
            item=item,
            critic=critic,
            generation_cost=UsageCost(),
            parent_id=0,
            depth=1,
        ),
        3: SearchNode(
            node_id=3,
            item=item,
            critic=critic,
            generation_cost=UsageCost(),
            parent_id=1,
            depth=2,
        ),
    }
    runner = CARSParentAnchored(
        SequenceJSONClient([]),
        depth_limit=2,
    )
    assert runner._select_relative(nodes) == [0, 2]


def test_cars_critical_risk_outweighs_one_binary_setwise_win() -> None:
    item = _item_from_response(candidate())
    critic = CriticScore(
        score=0.0,
        direction="",
        usage=UsageCost(),
        model="test",
    )
    safe = SearchNode(
        node_id=1,
        item=item,
        critic=critic,
        generation_cost=UsageCost(),
        path_relative_reward=0.0,
    )
    risky = SearchNode(
        node_id=2,
        item=item,
        critic=critic,
        generation_cost=UsageCost(),
        path_relative_reward=5.0,
        risk_flags=("mathematical_correctness",),
    )
    runner = CARSParentAnchored(
        SequenceJSONClient([]),
        cost_penalty=0.0,
        critical_risk_penalty=6.0,
    )
    assert runner._relative_utility(safe) > runner._relative_utility(risky)


def test_cars_structured_evidence_penalties_enter_edge_reward() -> None:
    reward = structured_relative_reward(
        rank_delta=0.5,
        failure_delta=0,
        validation_delta=0.25,
        risk_delta=2,
        unmet_delta=1,
        deterministic_failure_penalty=4.0,
        material_risk_penalty=0.75,
        unmet_target_penalty=1.25,
    )

    assert reward == 0.0


def test_cat_uses_eqpr_reflection_when_there_are_no_explicit_failures() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    payloads = [
        candidate(),
        {"score": 6, "direction": "root"},
        reflected_candidate(),
        {"score": 7, "direction": "child"},
    ]
    result = CATGapRepairSearch(
        SequenceJSONClient(payloads),
        iterations=1,
        branch_width=1,
    ).run(contract, "cat-item")
    assert result.cost.calls == 4
    assert len(result.trace) == 2
    assert diagnose(result.report) == []
    assert result.trace[1]["action"] == "eqpr_reflection"
    assert result.trace[1]["patch_type"] is None


def test_cat_patch_prompt_keeps_complete_contract_semantics() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    item_payload = failing_candidate()
    from cat_gap.models import CandidateItem

    item = CandidateItem.from_dict(item_payload)
    report = verify_candidate(item, contract)
    patch = diagnose(report)[0]
    messages = cat_patch_messages(
        contract, item, report.to_dict(), patch, "修复目标", 0
    )
    prompt = "\n".join(message["content"] for message in messages)
    for required_key in [
        "target_population",
        "allowed_knowledge",
        "forbidden_knowledge",
        "answer_contract",
        "rationale_contract",
        "distractor_contract",
        "requirements",
        "natural_language_notes",
    ]:
        assert required_key in prompt
    assert "原子化地一起修改" in prompt


def test_cat_does_not_penalize_deterministic_abstention() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    unsupported = candidate()
    unsupported["formal_representation"] = {
        "kind": "unsupported",
        "expression": "",
        "symbols": {},
        "tolerance": 1e-9,
    }
    result = CATGapRepairSearch(
        SequenceJSONClient(
            [unsupported, {"score": 8, "direction": "无需修复"}]
        ),
        score_threshold=8,
    ).run(contract, "cat-soft-fallback")
    assert result.cost.calls == 2
    assert result.report.decision == AuditDecision.REVIEW
    assert not result.report.gate_passed
    assert result.trace[0]["quality_reward"] == 8
    assert result.termination_reason.startswith("quality_threshold")


def test_cat_waits_for_two_no_gain_rounds() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    contract = replace(
        contract,
        budget=Budget(
            max_total_tokens=20_000,
            max_calls=10,
            max_latency_ms=120_000,
        ),
    )
    payloads = [
        failing_candidate(),
        {"score": 6, "direction": "root"},
        {"changes": {"rationale": "第一轮局部调整。"}},
        {"score": 6, "direction": "child-1"},
        {"changes": {"rationale": "第二轮局部调整。"}},
        {"score": 6, "direction": "child-2"},
    ]
    result = CATGapRepairSearch(
        SequenceJSONClient(payloads),
        depth_limit=2,
        branch_width=1,
        no_gain_patience=2,
    ).run(contract, "cat-patience")
    assert result.cost.calls == 6
    assert len(result.trace) == 3
    assert result.trace[0]["visits"] == 2
    assert result.termination_reason.startswith("no_utility_gain_patience")


def test_cat_uses_only_fail_mapped_patch_actions() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    contract = replace(
        contract,
        budget=Budget(
            max_total_tokens=20_000,
            max_calls=10,
            max_latency_ms=120_000,
        ),
    )
    payloads = [
        failing_candidate(),
        {"score": 6, "direction": "重点修复数学一致性"},
        {"changes": {"rationale": "缺陷映射分支。"}},
        {"score": 7, "direction": "child"},
    ]
    result = CATGapRepairSearch(
        SequenceJSONClient(payloads),
        depth_limit=1,
        branch_width=2,
    ).run(contract, "cat-two-branches")
    assert [row["patch_type"] for row in result.trace[1:]] == ["align_answer"]
    assert [row["prior"] for row in result.trace[1:]] == [1.0]
    assert result.trace[0]["quality_reward"] == 2


def test_eqpr_and_cat_share_root_critic_and_normal_reflection_prompts() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    eqpr_client = RecordingSequenceJSONClient(
        [
            candidate(),
            {"score": 6, "direction": "root"},
            reflected_candidate(),
            {"score": 7, "direction": "child"},
        ]
    )
    cat_client = RecordingSequenceJSONClient(
        [
            candidate(),
            {"score": 6, "direction": "root"},
            reflected_candidate(),
            {"score": 7, "direction": "child"},
        ]
    )

    EQPR(eqpr_client, iterations=1, expand_width=1).run(contract, "shared-item")
    CATGapRepairSearch(
        cat_client, iterations=1, branch_width=1
    ).run(contract, "shared-item")

    assert eqpr_client.messages == cat_client.messages


def test_eqpr_and_cat_call_the_same_selection_and_backprop_helpers(
    monkeypatch,
) -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    calls = {"select": 0, "backprop": 0}
    original_select = experimental_methods.select_search_path
    original_backprop = experimental_methods.backpropagate_search_reward

    def select_spy(*args, **kwargs):
        calls["select"] += 1
        return original_select(*args, **kwargs)

    def backprop_spy(*args, **kwargs):
        calls["backprop"] += 1
        return original_backprop(*args, **kwargs)

    monkeypatch.setattr(experimental_methods, "select_search_path", select_spy)
    monkeypatch.setattr(
        experimental_methods, "backpropagate_search_reward", backprop_spy
    )

    EQPR(
        SequenceJSONClient(
            [
                candidate(),
                {"score": 6, "direction": "root"},
                candidate(),
                {"score": 7, "direction": "child"},
            ]
        ),
        iterations=1,
        expand_width=1,
    ).run(contract, "eqpr-shared-search")
    CATGapRepairSearch(
        SequenceJSONClient(
                [
                    failing_candidate(),
                    {"score": 6, "direction": "root"},
                    {"changes": {"rationale": "局部修复。"}},
                    {"score": 7, "direction": "child"},
                ]
        ),
        iterations=1,
        branch_width=1,
    ).run(contract, "cat-shared-search")

    assert calls == {"select": 2, "backprop": 2}
