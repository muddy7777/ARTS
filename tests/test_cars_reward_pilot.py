from pathlib import Path

from cat_gap.contracts import load_contract
from cat_gap.io import read_jsonl
from cat_gap.models import CandidateItem
from cat_gap.llm import SequenceJSONClient

from scripts.run_cars_independent_single_audit import (
    audit_one,
    single_audit_messages,
)


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "configs/contract.schema.v1.json"
CONTRACT_PATH = ROOT / "data/contracts/pilot_arithmetic_001.json"
CASES = ROOT / "data/adversarial/verifier_cases_v1.jsonl"


def test_single_audit_does_not_include_method_or_competing_candidate() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    item = CandidateItem.from_dict(read_jsonl(CASES)[0]["item"])
    messages = single_audit_messages(contract, item)
    prompt = "\n".join(message["content"] for message in messages)
    assert "某数的3倍加2等于14" in prompt
    assert "relative" not in prompt.lower()
    assert "absolute" not in prompt.lower()
    assert "不知道候选来自何种方法或模型" in prompt
    assert "不与其他候选比较" in prompt


def test_multidimensional_audit_computes_score_and_blocks_incomplete_accept() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    item = CandidateItem.from_dict(read_jsonl(CASES)[0]["item"])
    dimension_names = [
        "mathematical_correctness",
        "answer_rationale_consistency",
        "objective_alignment",
        "cognitive_depth",
        "distractor_quality",
        "clarity_completeness",
        "context_population_fit",
    ]
    dimensions = {
        name: {"score": 4, "evidence": "具体证据"}
        for name in dimension_names
    }
    dimensions["clarity_completeness"]["score"] = 1
    result = audit_one(
        SequenceJSONClient(
            [
                {
                    "solve_status": "pass",
                    "derived_answer": "B",
                    "knowledge": ["一元一次方程"],
                    "cognitive_level": "应用",
                    "confidence": 1.0,
                },
                {
                    "dimensions": dimensions,
                    "hard_error": False,
                    "deductions": ["解析截断"],
                    "reason": "解析不完整。",
                },
            ]
        ),
        contract,
        item,
    )
    assert result["score"] == 9.25
    assert result["decision"] == "review"
    assert result["usage"]["calls"] == 2
