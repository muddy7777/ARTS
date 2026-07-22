from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import jsonschema

from .models import GapContract


class ContractError(ValueError):
    pass


def load_contract(path: str | Path, schema_path: str | Path) -> GapContract:
    data = _read_json(path)
    schema = _read_json(schema_path)
    return validate_contract(data, schema)


def validate_contract(data: Mapping[str, Any], schema: Mapping[str, Any]) -> GapContract:
    try:
        jsonschema.Draft202012Validator(schema).validate(data)
    except jsonschema.ValidationError as exc:
        location = ".".join(str(part) for part in exc.absolute_path) or "<root>"
        raise ContractError(f"Invalid contract at {location}: {exc.message}") from exc

    requirement_ids = [str(row["id"]) for row in data["requirements"]]
    if len(requirement_ids) != len(set(requirement_ids)):
        raise ContractError("Requirement ids must be unique")

    hard_ids = {
        str(row["id"])
        for row in data["requirements"]
        if row["evidence_level"] == "hard-verifiable"
    }
    admitted = set(data["acceptance_policy"].get("required_hard_requirement_ids", []))
    unknown = admitted - hard_ids
    if unknown:
        raise ContractError(
            "acceptance_policy references requirements that are not hard-verifiable: "
            + ", ".join(sorted(unknown))
        )
    return GapContract.from_dict(data)


def contract_hash(contract: GapContract) -> str:
    canonical = json.dumps(
        contract.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ContractError(f"Expected JSON object in {path}")
    return data

