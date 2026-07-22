import json
from pathlib import Path

import pytest

from cat_gap.contracts import ContractError, contract_hash, load_contract, validate_contract


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "configs/contract.schema.v1.json"
CONTRACT = ROOT / "data/contracts/pilot_arithmetic_001.json"


def test_example_contract_is_valid_and_hash_is_stable() -> None:
    contract = load_contract(CONTRACT, SCHEMA)
    assert contract.id == "pilot-arithmetic-001"
    assert len(contract_hash(contract)) == 64
    assert contract_hash(contract) == contract_hash(contract)


def test_acceptance_policy_cannot_promote_soft_requirement_to_hard() -> None:
    data = json.loads(CONTRACT.read_text(encoding="utf-8"))
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    data["acceptance_policy"]["required_hard_requirement_ids"].append("difficulty")
    with pytest.raises(ContractError, match="not hard-verifiable"):
        validate_contract(data, schema)

