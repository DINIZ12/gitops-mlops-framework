"""Drift statistics: hand-computed cases and properties (the Evidently check is separate)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mlops_framework.monitoring import stats


def test_wasserstein_hand_computed() -> None:
    # W1([0, 1], [1, 2]) = 1; std([0, 1]) = 0.5 -> 2.0
    assert stats.wasserstein_normed([0.0, 1.0], [1.0, 2.0]) == pytest.approx(2.0, rel=1e-15)
    # W1([0, 2], [0, 0]) = 1; std = 1 -> 1.0
    assert stats.wasserstein_normed([0, 2], [0, 0]) == pytest.approx(1.0, rel=1e-15)


def test_wasserstein_norm_has_lower_bound() -> None:
    # constant reference: std 0 -> norm 0.001, W1 = 1 -> 1000
    assert stats.wasserstein_normed([5.0] * 10, [6.0, 6.0]) == pytest.approx(1000.0)
    assert stats.NORM_FLOOR == 0.001


def test_wasserstein_drops_missing_and_infinite_values() -> None:
    clean = stats.wasserstein_normed([0.0, 1.0], [1.0, 2.0])
    dirty = stats.wasserstein_normed(
        [0.0, np.nan, 1.0, np.inf, None], np.array([1.0, -np.inf, 2.0, np.nan])
    )
    assert dirty == clean
    assert list(stats.clean_numerical(np.array([1, 2], dtype="int64"))) == [1.0, 2.0]


def test_jensen_shannon_hand_computed() -> None:
    # p = (1/2, 1/2), q = (1, 0): m = (3/4, 1/4)
    p, q, m = np.array([0.5, 0.5]), np.array([1.0, 0.0]), np.array([0.75, 0.25])
    kl_pm = float(np.sum(p * np.log(p / m)))
    kl_qm = float(q[0] * np.log(q[0] / m[0]))
    expected = math.sqrt((kl_pm + kl_qm) / 2)
    assert stats.jensen_shannon(["a", "b"], ["a", "a"]) == pytest.approx(expected, rel=1e-14)


def test_jensen_shannon_bounds_and_symmetry() -> None:
    disjoint = stats.jensen_shannon(["a", "a", "b"], ["c", "d"])
    assert disjoint == pytest.approx(math.sqrt(math.log(2)), rel=1e-12)
    rng = np.random.default_rng(3)
    ref = rng.choice(list("abcdef"), size=500).tolist()
    cur = rng.choice(list("abcdxy"), size=300).tolist()
    assert stats.jensen_shannon(ref, cur) == pytest.approx(stats.jensen_shannon(cur, ref), 1e-14)
    assert 0 < stats.jensen_shannon(ref, cur) < math.sqrt(math.log(2))


def test_identical_samples_score_zero() -> None:
    values = [1.0, 2.0, 2.0, 7.5]
    assert stats.wasserstein_normed(values, values) == 0.0
    labels = ["132", "236", "unknown", "132"]
    assert stats.jensen_shannon(labels, labels) == 0.0
    # same shares, different sizes
    assert stats.jensen_shannon(["a", "b"], ["a", "b", "a", "b"]) == 0.0


def test_categorical_missing_values_are_dropped_and_union_of_categories() -> None:
    keys, p, q = stats.category_frequencies(["a", None, "b", float("nan")], ["c", "a"])
    assert keys == ["a", "b", "c"]
    assert list(p) == [0.5, 0.5, 0.0]
    assert list(q) == [0.5, 0.0, 0.5]


def test_empty_side_raises() -> None:
    with pytest.raises(stats.EmptySampleError, match="reference"):
        stats.wasserstein_normed([np.nan], [1.0])
    with pytest.raises(stats.EmptySampleError, match="current"):
        stats.jensen_shannon(["a"], [None])


def test_drift_score_dispatch() -> None:
    assert stats.drift_score("numerical", [0, 1], [1, 2]) == pytest.approx(2.0)
    assert stats.drift_score("categorical", ["a"], ["a"]) == 0.0
    with pytest.raises(ValueError, match="unknown feature kind"):
        stats.drift_score("text", [1], [1])  # type: ignore[arg-type]
    assert set(stats.STATISTICS) == set(stats.EVIDENTLY_NAMES) == {"numerical", "categorical"}


def test_stats_module_imports_only_numpy_and_scipy() -> None:
    """The Evidently check loads the file without the framework (scripts/check_drift_reference)."""
    import ast
    from pathlib import Path

    tree = ast.parse(Path(stats.__file__).read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert roots <= {"__future__", "math", "collections", "typing", "numpy", "scipy"}
