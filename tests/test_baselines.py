from pathlib import Path

import pytest

from cat_gap.baselines import DirectGenerator, SelfRefine, StructuredSelfRefine
from cat_gap.contracts import load_contract
from cat_gap.io import read_jsonl
from cat_gap.llm import LLMError, SequenceJSONClient
from cat_gap.models import UsageCost


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "configs/contract.schema.v1.json"
CONTRACT_PATH = ROOT / "data/contracts/pilot_arithmetic_001.json"
CASES = ROOT / "data/adversarial/verifier_cases_v1.jsonl"


def test_direct_generator_records_cost_and_verification() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    payload = read_jsonl(CASES)[0]["item"]
    result = DirectGenerator(SequenceJSONClient([payload])).run(contract, "gold-001")
    assert result.cost.calls == 1
    assert result.report.gate_passed
    assert result.termination_reason == "single_pass_complete"


def test_structured_refine_repairs_only_declared_fields() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    cases = read_jsonl(CASES)
    wrong = cases[1]["item"]
    repaired = dict(wrong)
    repaired["answer"] = "B"
    repaired["rationale"] = "由3x+2=14解得x=4，所以选B。"
    result = StructuredSelfRefine(
        SequenceJSONClient([wrong, repaired]), max_rounds=1
    ).run(contract, "wrong-answer-001")
    assert result.cost.calls == 2
    assert result.report.gate_passed
    assert result.trace[-1]["patch_type"] == "align_answer"


def test_structured_refine_rejects_out_of_scope_mutation() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    cases = read_jsonl(CASES)
    wrong = cases[1]["item"]
    illegal = dict(wrong)
    illegal["stem"] = "偷偷重写了题干"
    illegal["answer"] = "B"
    with pytest.raises(ValueError, match="outside its declared scope"):
        StructuredSelfRefine(
            SequenceJSONClient([wrong, illegal]), max_rounds=1
        ).run(contract, "wrong-answer-001")


def test_standard_self_refine_uses_feedback_then_full_revision() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    cases = read_jsonl(CASES)
    wrong = cases[1]["item"]
    revised = dict(wrong)
    revised["answer"] = "B"
    revised["rationale"] = "由3x+2=14解得x=4，所以选B。"
    client = SequenceJSONClient(
        [
            wrong,
            {
                "should_refine": True,
                "feedback": "答案与计算结果不一致，请修正答案和解析。",
            },
            revised,
        ]
    )
    result = SelfRefine(client, max_rounds=1).run(
        contract, "wrong-answer-001"
    )
    assert result.cost.calls == 3
    assert result.report.gate_passed
    assert [entry["stage"] for entry in result.trace] == [
        "generate",
        "feedback",
        "refine",
    ]


def test_standard_self_refine_preserves_program_owned_identifiers() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    wrong = read_jsonl(CASES)[1]["item"]
    revised = dict(wrong)
    revised["id"] = "model-invented-item-id"
    revised["contract_id"] = "model-invented-contract-id"
    revised["answer"] = "B"
    revised["rationale"] = "由3x+2=14解得x=4，所以选B。"
    result = SelfRefine(
        SequenceJSONClient(
            [
                wrong,
                {
                    "should_refine": True,
                    "feedback": "答案与计算结果不一致，请修正答案和解析。",
                },
                revised,
            ]
        ),
        max_rounds=1,
    ).run(contract, "wrong-answer-001")
    assert result.item.id == wrong["id"]
    assert result.item.contract_id == contract.id
    assert result.report.gate_passed


def test_standard_self_refine_keeps_previous_item_when_revision_fails() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    valid = read_jsonl(CASES)[0]["item"]

    class FailingRevisionClient(SequenceJSONClient):
        def complete_json(self, messages):
            if self._index == 2:
                error = LLMError("revision output was truncated")
                error.usage = UsageCost(
                    prompt_tokens=100,
                    completion_tokens=200,
                    calls=3,
                )
                raise error
            return super().complete_json(messages)

    result = SelfRefine(
        FailingRevisionClient(
            [
                valid,
                {
                    "should_refine": True,
                    "feedback": "请进一步精炼解析。",
                },
            ]
        ),
        max_rounds=1,
    ).run(contract, "gold-001")
    assert result.item.stem == valid["stem"]
    assert result.item.options == valid["options"]
    assert result.item.answer == valid["answer"]
    assert result.item.rationale == valid["rationale"]
    assert result.termination_reason == "revision_failed_keep_previous"
    assert result.trace[-1]["stage"] == "refine_failed"
    assert result.cost.calls == 5
    assert result.cost.completion_tokens >= 200


def test_standard_self_refine_can_stop_after_feedback() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    valid = read_jsonl(CASES)[0]["item"]
    result = SelfRefine(
        SequenceJSONClient(
            [
                valid,
                {
                    "should_refine": False,
                    "feedback": "题目符合契约，无需修改。",
                },
            ]
        ),
        max_rounds=2,
    ).run(contract, "gold-001")
    assert result.cost.calls == 2
    assert result.termination_reason == "feedback_satisfied"
