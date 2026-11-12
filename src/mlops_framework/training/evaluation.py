"""Offline metrics on one month: MAE, RMSE and MAE per slice (report SR1.6, Eq. 1)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SliceMetric:
    """Error of one slice (e.g. ``pickup_borough=Manhattan``)."""

    column: str
    value: str
    n: int
    mae: float
    eligible: bool

    @property
    def key(self) -> str:
        """``column=value``."""
        return f"{self.column}={self.value}"


@dataclass(frozen=True)
class Metrics:
    """Overall and per-slice error of one predictor on one month."""

    n: int
    mae: float
    rmse: float
    mean_prediction: float
    mean_target: float
    slices: list[SliceMetric] = field(default_factory=list)
    min_slice_size: int = 0

    def slice_map(self) -> dict[str, SliceMetric]:
        """Slices by ``column=value`` key."""
        return {s.key: s for s in self.slices}

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        return {
            "n": self.n,
            "mae": self.mae,
            "rmse": self.rmse,
            "mean_prediction": self.mean_prediction,
            "mean_target": self.mean_target,
            "min_slice_size": self.min_slice_size,
            "slices": [
                {
                    "slice": s.key,
                    "column": s.column,
                    "value": s.value,
                    "n": s.n,
                    "mae": s.mae,
                    "eligible": s.eligible,
                }
                for s in self.slices
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Metrics:
        """Inverse of :meth:`to_dict`."""
        return cls(
            n=int(data["n"]),
            mae=float(data["mae"]),
            rmse=float(data["rmse"]),
            mean_prediction=float(data["mean_prediction"]),
            mean_target=float(data["mean_target"]),
            min_slice_size=int(data["min_slice_size"]),
            slices=[
                SliceMetric(
                    column=s["column"],
                    value=s["value"],
                    n=int(s["n"]),
                    mae=float(s["mae"]),
                    eligible=bool(s["eligible"]),
                )
                for s in data["slices"]
            ],
        )

    def flat(self, prefix: str) -> dict[str, float]:
        """Flat metric dict for MLflow (``<prefix>mae``, ``<prefix>mae__<col>__<value>``)."""
        out = {f"{prefix}mae": self.mae, f"{prefix}rmse": self.rmse}
        for s in self.slices:
            value = s.value.replace("/", "_").replace(" ", "_")
            out[f"{prefix}mae__{s.column}__{value}"] = s.mae
        return out


def evaluate(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    slice_frame: pd.DataFrame,
    slice_columns: Sequence[str],
    min_slice_size: int,
) -> Metrics:
    """MAE, RMSE and per-slice MAE; a slice is eligible when it has ``>= min_slice_size`` rows.

    Raises:
        ValueError: lengths differ, the month is empty, or a prediction is not finite.
    """
    y = np.asarray(y_true, dtype="float64")
    p = np.asarray(y_pred, dtype="float64")
    if y.shape != p.shape or len(slice_frame) != len(y):
        raise ValueError("targets, predictions and slice frame must have the same length")
    if y.size == 0:
        raise ValueError("cannot evaluate on an empty month")
    if not np.all(np.isfinite(p)):
        raise ValueError("predictions contain NaN or infinite values")
    abs_err = np.abs(y - p)
    slices = []
    for column in slice_columns:
        labels = slice_frame[column].astype("str").to_numpy()
        errors = pd.Series(abs_err).groupby(labels, sort=True)
        for value, (n, mae) in errors.agg(["size", "mean"]).iterrows():
            slices.append(
                SliceMetric(
                    column=column,
                    value=str(value),
                    n=int(n),
                    mae=float(mae),
                    eligible=int(n) >= min_slice_size,
                )
            )
    return Metrics(
        n=int(y.size),
        mae=float(abs_err.mean()),
        rmse=float(np.sqrt(np.mean((y - p) ** 2))),
        mean_prediction=float(p.mean()),
        mean_target=float(y.mean()),
        slices=slices,
        min_slice_size=min_slice_size,
    )
