"""Fixtures for the validation tests."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from mlops_framework.common.config import DataContract
from mlops_framework.common.storage import DataStore, raw_key
from synth import Era, write_raw_parquet


@pytest.fixture(scope="session")
def small_contract(contract: DataContract) -> DataContract:
    """The real contract with ``min_rows`` lowered so 5,000-10,000-row batches qualify."""
    return contract.model_copy(update={"min_rows": 1000})


@pytest.fixture
def put_raw(tmp_path: Path) -> Callable[..., str]:
    """Write a synthetic batch with the exact physical schema of ``era`` into the raw stage."""

    def _put(store: DataStore, month: str, frame: pd.DataFrame, era: Era = "2023") -> str:
        local = write_raw_parquet(frame, tmp_path / f"src-{month}.parquet", era)
        key = raw_key(month)
        store.put_file(local, "raw", key)
        return key

    return _put
