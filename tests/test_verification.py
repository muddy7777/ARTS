from copy import deepcopy
from pathlib import Path

import pytest

from cat_gap.audit import run_adversarial_audit
from cat_gap.contracts import load_contract
from cat_gap.io import read_jsonl
from cat_gap.models import AuditDecision, CandidateItem
from cat_gap.verification import UnsafeExpression, safe_numeric_eval, verify_candidate


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "configs/contract.schema.v1.json"
CONTRACT_PATH = ROOT / "data/contracts/pilot_arithmetic_001.json"
CASES = ROOT / "data/adversarial/verifier_cases_v1.jsonl"


def test_safe_numeric_eval_supports_arithmetic_and_symbols() -> None:
    assert safe_numeric_eval("(a - 2) / 3", {"a": 14}) == 4


def test_safe_numeric_eval_rejects_calls_and_attributes() -> None:
    with pytest.raises(UnsafeExpression):
        safe_numeric_eval("__import__('os').system('echo unsafe')", {})


def test_safe_numeric_eval_rejects_nonscalar_symbol_values() -> None:
    with pytest.raises(UnsafeExpression, match="numeric scalars"):
        safe_numeric_eval("x + 1", {"x": [2]})


def test_numeric_verifier_honors_displayed_rounding_precision() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    payload = read_jsonl(CASES)[0]["item"]
    payload["options"] = {
        "A": "0.0815",
        "B": "0.0816",
        "C": "0.0820",
        "D": "0.0800",
    }
    payload["answer"] = "A"
    payload["formal_representation"] = {
        "kind": "numeric_expression",
        "expression": "0.08146",
        "symbols": {},
        "tolerance": 1e-9,
    }
    report = verify_candidate(CandidateItem.from_dict(payload), contract)
    assert not report.hard_failures


def test_gold_item_passes_hard_gate_but_requires_soft_review() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    item = CandidateItem.from_dict(read_jsonl(CASES)[0]["item"])
    report = verify_candidate(item, contract)
    assert report.gate_passed
    assert report.decision == AuditDecision.REVIEW
    assert not report.hard_failures


def test_candidate_normalizes_list_tolerance_from_model_output() -> None:
    payload = deepcopy(read_jsonl(CASES)[0]["item"])
    payload["formal_representation"]["tolerance"] = [1e-6]

    item = CandidateItem.from_dict(payload)

    assert item.formal_representation is not None
    assert item.formal_representation.tolerance == 1e-6


def test_adversarial_cases_are_all_detected_without_gold_false_positive() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    _, summary = run_adversarial_audit(read_jsonl(CASES), contract)
    assert summary["error_case_detection_rate"] == 1.0
    assert summary["gold_false_positive_rate"] == 0.0
