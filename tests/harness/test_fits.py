"""Fit cache and window subsampling (tiny search budget, synthetic months)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from harness.env import HarnessContext, tree_hash
from harness.fits import FitRequest, fit, subsample_window
from mlops_framework.training.data import load_months, plan_batch


def test_fit_is_cached_and_reloads(make_context: Callable[..., HarnessContext]) -> None:
    ctx = make_context()
    request = FitRequest("2024-04", seed=3)
    first = fit(ctx, request)
    assert not first.from_cache
    assert first.n_trees >= 1
    assert first.info["window_rows"] > 0
    second = fit(ctx, request)
    assert second.from_cache
    assert second.info == first.info
    validation = ctx.features("2024-04")
    pred = second.predictor(num_threads=1).predict(validation)
    y = validation["duration_min"].to_numpy()
    assert float(np.mean(np.abs(y - pred))) == pytest.approx(first.mae, abs=1e-12)
    assert second.b0().predict(validation).shape == y.shape


def test_subsampled_fit_has_its_own_cache_entry(
    make_context: Callable[..., HarnessContext],
) -> None:
    ctx = make_context()
    full = fit(ctx, FitRequest("2024-04", seed=3))
    half = fit(ctx, FitRequest("2024-04", seed=3, fraction=0.5, sample_seed=1))
    assert half.directory != full.directory
    assert half.info["window_rows"] == pytest.approx(full.info["window_rows"] / 2, abs=2)
    assert half.info["metrics"]["n"] == full.info["metrics"]["n"]


def test_subsample_window_is_seeded_and_keeps_the_validation_month(
    make_context: Callable[..., HarnessContext],
) -> None:
    ctx = make_context()
    plan = plan_batch("2024-04", ctx.config)
    frames = load_months(ctx.store, plan.months_used)
    a = subsample_window(frames, plan, 0.25, seed=5)
    b = subsample_window(frames, plan, 0.25, seed=5)
    c = subsample_window(frames, plan, 0.25, seed=6)
    for month in plan.window:
        assert len(a[month]) == round(0.25 * len(frames[month]))
        assert a[month].equals(b[month])
        assert not a[month].equals(c[month])
    assert a[plan.validation_month] is frames[plan.validation_month]
    with pytest.raises(ValueError, match="fraction"):
        subsample_window(frames, plan, 0.0, seed=5)


def test_tree_hash_ignores_other_files(tmp_path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("x = 1\n")
    before = tree_hash(tmp_path)
    (tmp_path / "pkg" / "notes.txt").write_text("ignored")
    assert tree_hash(tmp_path) == before
    (tmp_path / "pkg" / "a.py").write_bytes(b"x = 1\r\n")
    assert tree_hash(tmp_path) == before
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "b.py").write_text("y = 2\n")
    assert tree_hash(tmp_path, ["pkg"]) == before != tree_hash(tmp_path)
