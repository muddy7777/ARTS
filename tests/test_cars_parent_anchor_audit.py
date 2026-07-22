from scripts.run_cars_parent_anchor_audit import paired_bootstrap_ci


def test_paired_bootstrap_ci_is_zero_for_all_ties() -> None:
    assert paired_bootstrap_ci([0.0, 0.0, 0.0], repeats=100) == [
        0.0,
        0.0,
    ]


def test_paired_bootstrap_ci_is_positive_for_uniform_gain() -> None:
    assert paired_bootstrap_ci([1.0] * 5, repeats=100) == [1.0, 1.0]
