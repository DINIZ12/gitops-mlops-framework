"""Batch plan and data loading for one training batch (report Sections 3.1, 5.6).

Batch ``t``: training window W = months ``t-L .. t-1`` (L = ``window.length_months``),
validation month ``t``, test month ``t+1``. Inside W the search fits on the first
``L - early_stopping_months`` months and early-stops on the last ``early_stopping_months``.
Feature tables are read through the :class:`~mlops_framework.common.storage.DataStore`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd

from mlops_framework.common.config import TrainingConfig
from mlops_framework.common.months import Month, training_window
from mlops_framework.common.storage import DataStore
from mlops_framework.features.pipeline import features_key, meta_key


@dataclass(frozen=True)
class BatchPlan:
    """Months used by one training batch."""

    batch: Month
    window: tuple[Month, ...]
    fit_months: tuple[Month, ...]
    stop_months: tuple[Month, ...]

    @property
    def validation_month(self) -> Month:
        """Month ``t``: the gate's evaluation month (never used for fitting or tuning)."""
        return self.batch

    @property
    def test_month(self) -> Month:
        """Month ``t+1``: out-of-time test month (not used by the training run)."""
        return self.batch.shift(1)

    @property
    def months_used(self) -> tuple[Month, ...]:
        """Every month whose data the run reads: the window and the validation month."""
        return (*self.window, self.batch)

    @property
    def train_window(self) -> str:
        """``"YYYY-MM..YYYY-MM"`` label of the window."""
        return f"{self.window[0]}..{self.window[-1]}"

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable description."""
        return {
            "batch": str(self.batch),
            "train_window": [str(m) for m in self.window],
            "inner_fit_months": [str(m) for m in self.fit_months],
            "inner_early_stopping_months": [str(m) for m in self.stop_months],
            "validation_month": str(self.validation_month),
            "test_month": str(self.test_month),
        }


def plan_batch(batch: str | Month, config: TrainingConfig) -> BatchPlan:
    """The batch plan of ``batch`` under ``config``."""
    t = Month.parse(batch)
    window = tuple(training_window(t, config.window.length_months))
    n_stop = config.inner_split.early_stopping_months
    return BatchPlan(
        batch=t, window=window, fit_months=window[:-n_stop], stop_months=window[-n_stop:]
    )


def load_features(store: DataStore, month: str | Month) -> pd.DataFrame:
    """Feature table of one month.

    Raises:
        FileNotFoundError: the month has no feature table.
    """
    key = features_key(month)
    if not store.exists("features", key):
        raise FileNotFoundError(f"no feature table for {Month.parse(month)} ({key})")
    return store.read_parquet("features", key)


def load_months(store: DataStore, months: Iterable[Month]) -> dict[Month, pd.DataFrame]:
    """Feature tables of several months, keyed by month."""
    return {m: load_features(store, m) for m in months}


def concat_months(frames: Mapping[Month, pd.DataFrame], months: Iterable[Month]) -> pd.DataFrame:
    """Rows of ``months`` in month order, with a fresh index."""
    return pd.concat([frames[m] for m in months], ignore_index=True)


def features_metadata(store: DataStore, month: str | Month) -> dict[str, Any] | None:
    """``features_meta.json`` of a month, or ``None``."""
    key = meta_key(month)
    return store.read_json("features", key) if store.exists("features", key) else None


def raw_data_hashes(store: DataStore, months: Iterable[Month]) -> dict[str, dict[str, Any]]:
    """SHA-256, DVC md5, version and row count of the raw file of each month.

    Read from the raw ``ingest_meta.json``; a month without metadata is recorded with
    ``null`` hashes, so the gap stays visible in the lineage tag.
    """
    from mlops_framework.ingestion.ingest import read_meta

    hashes: dict[str, dict[str, Any]] = {}
    for m in months:
        meta = read_meta(store, m)
        if meta is None:
            hashes[str(m)] = {"sha256": None, "dvc_md5": None, "version": None, "rows": None}
        else:
            hashes[str(m)] = {
                "sha256": meta.current.sha256,
                "dvc_md5": meta.current.dvc_md5,
                "version": meta.current.version,
                "rows": meta.current.row_count,
            }
    return hashes
