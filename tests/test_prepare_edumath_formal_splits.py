from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "prepare_edumath_formal_splits.py"
)
SPEC = importlib.util.spec_from_file_location("prepare_edumath_formal_splits", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_objective_fingerprint_ignores_spacing_and_key_order() -> None:
    first = {
        "needs": {
            "context": "  测量   操场 ",
            "concepts": ["勾股定理"],
            "bloom_level": "应用",
        }
    }
    second = {
        "needs": {
            "bloom_level": "应用",
            "concepts": ["勾股定理"],
            "context": "测量 操场",
        }
    }

    assert MODULE.objective_fingerprint(first) == MODULE.objective_fingerprint(second)


def test_objective_fingerprint_changes_with_objective() -> None:
    first = {"needs": {"context": "操场", "concepts": ["勾股定理"]}}
    second = {"needs": {"context": "操场", "concepts": ["相似三角形"]}}

    assert MODULE.objective_fingerprint(first) != MODULE.objective_fingerprint(second)


def test_validate_indices_rejects_out_of_range_values() -> None:
    try:
        MODULE.validate_indices({0, 3}, source_count=3)
    except ValueError as error:
        assert "outside source range" in str(error)
    else:
        raise AssertionError("Expected an out-of-range development index to fail")
