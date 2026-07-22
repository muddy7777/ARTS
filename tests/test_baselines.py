from pathlib import Path

import pytest

from cat_gap.baselines import DirectGenerator, StructuredSelfRefine
from cat_gap.contracts import load_contract
from cat_gap.io import read_jsonl
from cat_gap.llm import SequenceJSONClient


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

