from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "run_cars_pairwise_winrate.py"
)
SPEC = importlib.util.spec_from_file_location("run_cars_pairwise_winrate", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_wilson_interval_contains_observed_rate() -> None:
    lower, upper = MODULE.wilson_interval(5, 10)

    assert 0 < lower < 0.5 < upper < 1


def test_wilson_interval_handles_no_decisive_comparisons() -> None:
    assert MODULE.wilson_interval(0, 0) == [0.0, 1.0]


def test_dictionary_hash_is_key_order_invariant() -> None:
    assert MODULE.dictionary_hash({"a": 1, "b": 2}) == MODULE.dictionary_hash(
        {"b": 2, "a": 1}
    )
