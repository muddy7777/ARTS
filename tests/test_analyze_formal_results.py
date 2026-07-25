from __future__ import annotations

import importlib.util
import random
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "analyze_formal_results.py"
)
SPEC = importlib.util.spec_from_file_location("analyze_formal_results", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_quantile_interpolates() -> None:
    assert MODULE.quantile([0.0, 10.0], 0.25) == 2.5


def test_holm_adjust_is_monotone_in_sorted_order() -> None:
    adjusted = MODULE.holm_adjust({"a": 0.01, "b": 0.03, "c": 0.2})

    assert adjusted["a"] == 0.03
    assert adjusted["b"] == 0.06
    assert adjusted["c"] == 0.2


def test_paired_permutation_detects_large_consistent_difference() -> None:
    pvalue = MODULE.paired_permutation_pvalue(
        [1.0] * 20,
        rng=random.Random(7),
        repetitions=2_000,
    )

    assert pvalue < 0.01


def test_bootstrap_interval_contains_constant_mean() -> None:
    interval = MODULE.bootstrap_mean_ci(
        [3.0] * 10,
        rng=random.Random(9),
        repetitions=100,
    )

    assert interval == [3.0, 3.0]
