"""Monthly feature-table job: validated batch -> ``features/green/YYYY-MM/features.parquet``."""

from __future__ import annotations

from importlib import metadata

import pandas as pd

from mlops_framework import __version__
from mlops_framework.common.config import DataContract, load_data_contract
from mlops_framework.common.logging import get_logger
from mlops_framework.common.months import Month
from mlops_framework.common.rules import duration_distance_mask
from mlops_framework.common.schema import enforce_schema
from mlops_framework.common.storage import DataStore, month_key, raw_key
from mlops_framework.features.columns import FEATURE_SET_VERSION
from mlops_framework.features.transform import TrainingTable, build_training_table

log = get_logger(__name__)

FEATURES_FILENAME = "features.parquet"
META_FILENAME = "features_meta.json"


def features_key(month: str | Month) -> str:
    """Key of a month's feature table inside the ``features`` stage."""
    return month_key(month, FEATURES_FILENAME)


def meta_key(month: str | Month) -> str:
    """Key of a month's feature-table metadata inside the ``features`` stage."""
    return month_key(month, META_FILENAME)


def find_input_batch(store: DataStore, month: str | Month) -> tuple[str, str]:
    """``(stage, key)`` of the batch to featurise.

    Prefers the validated batch: ``validated/<raw key>``, or else the only Parquet file under
    ``validated/green/YYYY-MM/``. Falls back to the raw file (with a warning).

    Raises:
        FileNotFoundError: neither a validated nor a raw batch exists for ``month``.
    """
    m = Month.parse(month)
    key = raw_key(m)
    if store.exists("validated", key):
        return "validated", key
    candidates = [
        k for k in store.list_keys("validated", month_key(m, "")) if k.endswith(".parquet")
    ]
    if len(candidates) == 1:
        return "validated", candidates[0]
    if len(candidates) > 1:
        raise FileNotFoundError(f"ambiguous validated batch for {m}: {candidates}")
    if store.exists("raw", key):
        log.warning("no validated batch for %s; building features from the raw file", m)
        return "raw", key
    raise FileNotFoundError(f"no validated or raw batch for {m}")


def features_month(
    month: str | Month,
    store: DataStore,
    *,
    contract: DataContract | None = None,
) -> dict[str, object]:
    """Build and write the feature table and metadata of ``month``; return the metadata."""
    m = Month.parse(month)
    contract = contract or load_data_contract()
    stage, key = find_input_batch(store, m)
    batch = store.read_parquet(stage, key)
    table = build_training_table(batch, m, contract=contract)
    retained_dd = _retained_after_duration_distance(batch, contract)

    path = store.write_parquet(table.frame, "features", features_key(m))
    meta = _meta(table, contract, source=f"{stage}/{key}", retained_dd=retained_dd)
    meta["path"] = path
    store.write_json(meta, "features", meta_key(m))
    log.info(
        "features %s: %d rows in, %d rows out (%.2f%%)",
        m,
        table.rows_in,
        table.rows_out,
        100 * table.retained_share,
    )
    return meta


def _retained_after_duration_distance(batch: pd.DataFrame, contract: DataContract) -> int:
    """Rows passing the duration and distance rules only (report Table 16 definition)."""
    canonical = enforce_schema(batch).frame
    return int(duration_distance_mask(canonical, contract.record_rules).sum())


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


def _meta(
    table: TrainingTable, contract: DataContract, *, source: str, retained_dd: int
) -> dict[str, object]:
    return {
        **table.summary(),
        "retained_after_duration_distance": retained_dd,
        "source": source,
        "columns": {c: str(t) for c, t in table.frame.dtypes.items()},
        "contract_version": contract.contract_version,
        "feature_set_version": FEATURE_SET_VERSION,
        "library_version": __version__,
        "holidays_version": _package_version("holidays"),
        "schema_notes": [n.to_dict() for n in table.schema_notes],
    }
