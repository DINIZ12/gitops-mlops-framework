"""Fixtures of the harness tests: small synthetic months and a harness context."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from harness.env import HarnessContext
from harness.frames import AlignedMonth, aligned_from_raw
from mlops_framework.common.config import DataContract, ServingConfig, TrainingConfig
from mlops_framework.common.storage import DataStore, raw_key
from mlops_framework.features import build_training_table
from mlops_framework.features.pipeline import features_key
from synth import make_raw_batch

MONTHS = ("2024-01", "2024-02", "2024-03", "2024-04")


@pytest.fixture
def tiny_training(training_config: TrainingConfig) -> TrainingConfig:
    """Production configuration with a tiny search budget and two threads."""
    search = training_config.search.model_copy(
        update={"n_configs": 2, "max_trees": 30, "early_stopping_rounds": 5}
    )
    return training_config.model_copy(update={"num_threads": 2, "search": search})


@pytest.fixture
def synthetic_raw() -> pd.DataFrame:
    """A 2023-era synthetic raw batch for 2024-04 (3,000 rows)."""
    return make_raw_batch("2024-04", n=3000, seed=11)


@pytest.fixture
def aligned(synthetic_raw: pd.DataFrame, contract: DataContract) -> AlignedMonth:
    """Aligned request/feature view of the synthetic month."""
    return aligned_from_raw(synthetic_raw, "2024-04", contract)


@pytest.fixture
def make_context(
    tmp_path: Path,
    tiny_training: TrainingConfig,
    contract: DataContract,
    serving_config: ServingConfig,
) -> Callable[..., HarnessContext]:
    """Factory of a harness context on a local store with four synthetic months."""

    def build(*, with_data: bool = True, force: bool = False) -> HarnessContext:
        store = DataStore.local(tmp_path / "data")
        if with_data:
            for i, month in enumerate(MONTHS):
                raw = make_raw_batch(month, n=2500, seed=100 + i)
                store.write_parquet(raw, "raw", raw_key(month))
                table = build_training_table(raw, month, contract=contract).frame
                store.write_parquet(table, "features", features_key(month))
        return HarnessContext(
            store=store,
            config=tiny_training,
            contract=contract,
            serving=serving_config,
            reports_dir=tmp_path / "reports",
            cache_dir=tmp_path / "cache",
            scenarios_dir=tmp_path / "scenarios",
            force=force,
        )

    return build
