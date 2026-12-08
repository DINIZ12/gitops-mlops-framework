"""L0: scoring of a fitted model on stored months (synthetic months, tiny search budget)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from harness.checks.baseline import L0_MONTHS, score_months, stream_months
from harness.checks.common import target
from harness.env import HarnessContext
from harness.fits import BaseModel, FitRequest, fit
from harness.frames import mae


def test_stream_months_are_the_32_months_of_the_stream() -> None:
    assert len(L0_MONTHS) == 32
    assert L0_MONTHS[0] == "2024-01"
    assert L0_MONTHS[-1] == "2026-08"
    assert stream_months("2024-11", "2025-02") == ["2024-11", "2024-12", "2025-01", "2025-02"]


def test_score_months_one_row_per_month(make_context: Callable[..., HarnessContext]) -> None:
    ctx = make_context()
    record = fit(ctx, FitRequest("2024-04", seed=3))
    predictor = record.predictor(num_threads=1)
    model = BaseModel(record=record, predictor=predictor, b0=record.b0(), reload_mae=record.mae)
    rows = score_months(ctx, model, ["2024-04", "2024-03"])
    assert [r["month"] for r in rows] == ["2024-04", "2024-03"]
    for row in rows:
        table = ctx.features(row["month"])
        assert row["rows"] == len(table)
        y = target(table)
        assert row["m0_mae"] == mae(y, predictor.predict(table))
        assert row["b0_mae"] == mae(y, model.b0.predict(table))
        assert np.isfinite(row["relative_improvement"])
    assert rows[0]["m0_mae"] == pytest.approx(record.mae, abs=1e-12)
