"""Helpers shared by the checks: statistics, M0 predictions and the aligned base month."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from harness import REFERENCE_BATCH
from harness.env import HarnessContext
from harness.fits import BaseModel, base_model
from harness.frames import AlignedMonth, aligned_month, mae
from mlops_framework.features import TARGET
from mlops_framework.model.categories import RARE


def describe(values: Sequence[float]) -> dict[str, float | int]:
    """Mean, sample standard deviation (ddof = 1), minimum, maximum and count."""
    arr = np.asarray(values, dtype="float64")
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def relative_improvement(model_mae: float, b0_mae: float) -> float:
    """``1 - MAE_model / MAE_B0`` (positive: the model beats B0)."""
    return 1.0 - model_mae / b0_mae


def change(new: float, old: float) -> dict[str, float]:
    """Absolute and relative change of an error."""
    return {"delta": new - old, "delta_pct": 100.0 * (new - old) / old}


def known_pairs(model: BaseModel) -> set[str]:
    """Zone pairs that M0 keeps as their own category (seen >= 30 times in its window)."""
    pairs = model.predictor.state.categories[model.predictor.state.pair_column]
    return {p for p in pairs if p != RARE}


def rare_or_unseen(table: pd.DataFrame, model: BaseModel) -> np.ndarray:
    """Rows whose zone pair M0 maps to ``"rare"`` (rare or unseen in its window)."""
    return ~table["zone_pair"].astype("str").isin(known_pairs(model)).to_numpy()


def target(table: pd.DataFrame) -> np.ndarray:
    return table[TARGET].to_numpy(dtype="float64")


def range_shares(pred: np.ndarray, low: float, high: float) -> dict[str, Any]:
    """Non-finite share and the shares below/above the serving clip range."""
    p = np.asarray(pred, dtype="float64")
    finite = np.isfinite(p)
    n = max(p.size, 1)
    return {
        "n": int(p.size),
        "non_finite": int((~finite).sum()),
        "non_finite_share": float((~finite).sum() / n),
        "below_min_share": float((finite & (p < low)).sum() / n),
        "above_max_share": float((finite & (p > high)).sum() / n),
        "outside_share": float((finite & ((p < low) | (p > high))).sum() / n),
        "min": float(p[finite].min()) if finite.any() else None,
        "max": float(p[finite].max()) if finite.any() else None,
    }


def base_month(ctx: HarnessContext) -> AlignedMonth:
    """The aligned 2023-12 month (request fields + feature table), checked once.

    Raises:
        RuntimeError: the table rebuilt from the raw file differs from the stored one.
    """

    def build() -> AlignedMonth:
        aligned = aligned_month(ctx.store, REFERENCE_BATCH, ctx.contract)
        if aligned.matches_stored is not True:
            raise RuntimeError("2023-12 rebuilt from the raw file differs from the stored table")
        return aligned

    return ctx.memo("base_month", build)


def m0_and_clean(ctx: HarnessContext) -> tuple[BaseModel, AlignedMonth, np.ndarray, float]:
    """M0, the aligned base month, M0's predictions on it and its MAE."""
    model = base_model(ctx)
    aligned = base_month(ctx)
    pred = ctx.memo("m0_pred_base", lambda: model.predictor.predict(aligned.table))
    return model, aligned, pred, mae(target(aligned.table), pred)
