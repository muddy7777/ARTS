from pathlib import Path

from cat_gap.contracts import load_contract
from cat_gap.io import read_jsonl
from cat_gap.models import CandidateItem, UsageCost

from scripts.run_verifier_auditor_pilot import auditor_messages, summarize


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "configs/contract.schema.v1.json"
CONTRACT = ROOT / "data/contracts/pilot_arithmetic_001.json"
CASES = ROOT / "data/adversarial/verifier_auditor_cases_v2_pilot.jsonl"


def test_pilot_cases_have_gold_and_multiple_error_types() -> None:
    cases = read_jsonl(CASES)
    assert sum(bool(case["gold_valid"]) for case in cases) >= 4
    assert len({case["error_type"] for case in cases}) >= 8


def test_auditor_prompt_does_not_leak_gold_labels() -> None:
    contract = load_contract(CONTRACT, SCHEMA)
    case = read_jsonl(CASES)[4]
    prompt = "\n".join(
        message["content"]
        for message in auditor_messages(
            contract, CandidateItem.from_dict(case["item"])
        )
    )
    assert case["case_id"] not in prompt
    assert case["error_type"] not in prompt
    assert "gold_valid" not in prompt
    assert "预期标签" in prompt


def test_summary_separates_strict_detection_and_safe_nonaccept() -> None:
    rows = [
        {
            "case_id": "bad",
            "gold_valid": False,
            "error_type": "x",
            "deterministic": {"decision": "abstain"},
            "independent_auditor": {"decision": "invalid"},
            "fusion": {"decision": "invalid"},
        },
        {
            "case_id": "good",
            "gold_valid": True,
            "error_type": "none",
            "deterministic": {"decision": "valid"},
            "independent_auditor": {"decision": "valid"},
            "fusion": {"decision": "valid"},
        },
    ]
    result = summarize(rows, UsageCost())
    assert (
        result["systems"]["deterministic"][
            "strict_error_detection_rate"
        ]
        == 0
    )
    assert (
        result["systems"]["deterministic"][
            "risk_aware_nonaccept_rate"
        ]
        == 1
    )
