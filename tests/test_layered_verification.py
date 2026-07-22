from copy import deepcopy
from pathlib import Path

from cat_gap.contracts import load_contract
from cat_gap.io import read_jsonl
from cat_gap.layered_verification import (
    blind_second_parse_messages,
    verify_with_independent_fallback,
)
from cat_gap.llm import SequenceJSONClient
from cat_gap.models import CandidateItem, FindingStatus
from cat_gap.verification import verify_candidate


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "configs/contract.schema.v1.json"
CONTRACT_PATH = ROOT / "data/contracts/pilot_arithmetic_001.json"
CASES = ROOT / "data/adversarial/verifier_cases_v1.jsonl"


def unsupported_candidate() -> CandidateItem:
    row = deepcopy(read_jsonl(CASES)[0]["item"])
    row["formal_representation"] = {
        "kind": "unsupported",
        "expression": "",
        "symbols": {},
        "tolerance": 1e-9,
    }
    return CandidateItem.from_dict(row)


def test_blind_second_parse_hides_generator_claims() -> None:
    item = unsupported_candidate()
    prompt = "\n".join(
        message["content"] for message in blind_second_parse_messages(item)
    )
    assert item.stem in prompt
    assert item.rationale not in prompt
    assert "declared_answer" not in prompt
    assert "generator_formal_representation" not in prompt


def test_independent_fallback_uses_two_calls_only_after_abstention() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    item = unsupported_candidate()
    deterministic = verify_candidate(item, contract)
    client = SequenceJSONClient(
        [
            {
                "status": "pass",
                "derived_answer": "B",
                "formalization": {
                    "kind": "equation",
                    "expression": "3*x+2=14",
                    "symbols": {"x": 4},
                },
                "confidence": 0.95,
            },
            {
                "status": "pass",
                "confidence": 0.9,
                "defects": [],
                "direction": "独立复算与声明答案一致。",
            },
        ]
    )
    result = verify_with_independent_fallback(
        client, contract, item, deterministic
    )
    assert result.status == FindingStatus.PASS
    assert result.path == "independent-second-parse+llm-fallback"
    assert result.usage.calls == 2
    assert result.reward == 0.9


def test_deterministic_result_does_not_spend_llm_calls() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    item = CandidateItem.from_dict(deepcopy(read_jsonl(CASES)[0]["item"]))
    result = verify_with_independent_fallback(
        SequenceJSONClient([]),
        contract,
        item,
        verify_candidate(item, contract),
    )
    assert result.path == "deterministic-pass"
    assert result.usage.calls == 0
