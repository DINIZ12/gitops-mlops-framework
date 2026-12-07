"""Monthly feature-table job: validated batch -> ``features/green/YYYY-MM/features.parquet``.

Only a validated batch is featurised: a month in quarantine or without a validated batch
raises :class:`FeatureInputError`.
"""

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


class FeatureInputError(RuntimeError):
    """The month has no usable validated batch: not validated, rejected, or stale."""


def find_input_batch(store: DataStore, month: str | Month) -> tuple[str, str]:
    """``(stage, key)`` of the validated batch to featurise.

    The batch is ``validated/<raw key>``, or else the only Parquet file under
    ``validated/green/YYYY-MM/``. There is no fallback to the raw file: features are only
    built from a batch that passed the data contract.

    Raises:
        FeatureInputError: the month is in quarantine (rejected by the data contract) or has
            no validated batch (validation has not run).
        FileNotFoundError: several validated Parquet files exist for ``month``.
    """
    from mlops_framework.validation.pipeline import report_key

    m = Month.parse(month)
    key = raw_key(m)
    if store.exists("quarantine", key) or store.exists("quarantine", report_key(m)):
        raise FeatureInputError(
            f"batch {m} was rejected by the data contract (it is in quarantine); "
            "no feature table is built for it"
        )
    if store.exists("validated", key):
        return "validated", key
    candidates = [
        k for k in store.list_keys("validated", month_key(m, "")) if k.endswith(".parquet")
    ]
    if len(candidates) == 1:
        return "validated", candidates[0]
    if len(candidates) > 1:
        raise FileNotFoundError(f"ambiguous validated batch for {m}: {candidates}")
    raise FeatureInputError(
        f"no validated batch for {m}: validation must run first (mlops validation run --month {m})"
    )


def features_month(
    month: str | Month,
    store: DataStore,
    *,
    contract: DataContract | None = None,
) -> dict[str, object]:
    """Build and write the feature table and metadata of ``month``; return the metadata.

    Raises:
        FeatureInputError: see :func:`find_input_batch`.
    """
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


def delete_features(store: DataStore, month: str | Month) -> list[str]:
    """Remove the feature table and metadata of ``month``; return the deleted keys."""
    deleted = []
    for key in (features_key(month), meta_key(month)):
        if store.exists("features", key):
            store.delete("features", key)
            deleted.append(key)
    return deleted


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
