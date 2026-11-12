"""Baseline B0: median duration per zone pair in the window, global median otherwise (Eq. 2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mlops_framework.features.columns import TARGET
from mlops_framework.model.categories import as_category_strings

PAIR_COLUMN = "zone_pair"
GLOBAL_KEY = "__global__"


@dataclass(frozen=True)
class ZonePairMedian:
    """Zone-pair median baseline fitted on a training window."""

    medians: pd.Series
    """Median minutes indexed by zone pair (``str``), sorted by pair."""
    counts: pd.Series
    """Trips per zone pair in the window, same index as :attr:`medians`."""
    global_median: float
    n_rows: int

    @classmethod
    def fit(cls, frame: pd.DataFrame, *, target: str = TARGET) -> ZonePairMedian:
        """Fit on the window rows (every pair that occurs, however rare)."""
        if frame.empty:
            raise ValueError("cannot fit B0 on an empty window")
        pairs = as_category_strings(frame[PAIR_COLUMN])
        y = frame[target].astype("float64")
        grouped = y.groupby(pairs.to_numpy(), sort=True)
        medians = grouped.median().astype("float64")
        counts = grouped.size().astype("int64")
        medians.index = medians.index.astype("str")
        counts.index = counts.index.astype("str")
        return cls(
            medians=medians,
            counts=counts,
            global_median=float(np.median(y.to_numpy())),
            n_rows=len(frame),
        )

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Predicted minutes: the pair median, or the global median for an unseen pair."""
        pairs = as_category_strings(frame[PAIR_COLUMN])
        values = pairs.map(self.medians)
        return values.fillna(self.global_median).to_numpy(dtype="float64")

    def coverage(self, frame: pd.DataFrame) -> float:
        """Share of rows of ``frame`` whose pair occurs in the window."""
        if frame.empty:
            return 0.0
        return float(as_category_strings(frame[PAIR_COLUMN]).isin(self.medians.index).mean())

    def to_frame(self) -> pd.DataFrame:
        """Artefact table: one row per pair plus a ``__global__`` row (global median)."""
        table = pd.DataFrame(
            {
                PAIR_COLUMN: pd.Series(self.medians.index, dtype="str"),
                "median_min": self.medians.to_numpy(dtype="float64"),
                "n_trips": self.counts.to_numpy(dtype="int64"),
            }
        )
        global_row = pd.DataFrame(
            {
                PAIR_COLUMN: pd.Series([GLOBAL_KEY], dtype="str"),
                "median_min": [self.global_median],
                "n_trips": [self.n_rows],
            }
        )
        return pd.concat([table, global_row], ignore_index=True)

    @classmethod
    def from_frame(cls, table: pd.DataFrame) -> ZonePairMedian:
        """Inverse of :meth:`to_frame`."""
        pairs = table[PAIR_COLUMN].astype("str")
        is_global = pairs == GLOBAL_KEY
        if int(is_global.sum()) != 1:
            raise ValueError("B0 table needs exactly one global row")
        body = table.loc[~is_global]
        index = pd.Index(body[PAIR_COLUMN].astype("str").to_numpy(), dtype="str")
        global_row = table.loc[is_global].iloc[0]
        return cls(
            medians=pd.Series(body["median_min"].to_numpy(dtype="float64"), index=index),
            counts=pd.Series(body["n_trips"].to_numpy(dtype="int64"), index=index),
            global_median=float(global_row["median_min"]),
            n_rows=int(global_row["n_trips"]),
        )
