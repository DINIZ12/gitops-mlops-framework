"""Reference data of a model version (M3 brief 3.3, decision D20).

The reference sample of version ``N`` is every row of the feature tables of its training
window, reduced to the monitored features, in model-input representation (the feature table
already holds that representation, the one :func:`~mlops_framework.features.build_serving_frame`
produces for a request). It is written to the stage ``reference`` as
``<model>/v<N>/reference.parquet`` with ``reference_meta.json`` next to it.

Idempotence: the rows are concatenated in month order with the table order kept, the columns
in the configured order, and the Parquet bytes are produced in memory with fixed writer
settings (pyarrow, no index, snappy compression); pyarrow writes no timestamp into the file.
The SHA-256 of those bytes is the ``content_sha256`` of the meta. When the stored file
already has this hash, nothing is rewritten and the existing meta (with its ``created`` time)
stays, so a repeated publication of the same input changes no object.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from mlops_framework.common.config import MonitoredFeature
from mlops_framework.common.months import Month, month_range
from mlops_framework.common.storage import DataStore
from mlops_framework.features.columns import FEATURE_SET_VERSION
from mlops_framework.features.pipeline import features_key, meta_key

REFERENCE_FILENAME = "reference.parquet"
META_FILENAME = "reference_meta.json"
PARQUET_COMPRESSION = "snappy"


def reference_key(model: str, version: str | int) -> str:
    """Key of the reference sample of ``version`` inside the stage ``reference``."""
    return f"{model}/v{version}/{REFERENCE_FILENAME}"


def reference_meta_key(model: str, version: str | int) -> str:
    """Key of the reference meta of ``version`` inside the stage ``reference``."""
    return f"{model}/v{version}/{META_FILENAME}"


def window_months(train_window: str) -> list[Month]:
    """Months of a ``train_window`` lineage tag ``"YYYY-MM..YYYY-MM"``."""
    start, sep, end = train_window.partition("..")
    if not sep or not start or not end:
        raise ValueError(f"train_window {train_window!r} is not of the form YYYY-MM..YYYY-MM")
    months = month_range(start, end)
    if not months:
        raise ValueError(f"train_window {train_window!r} is empty")
    return months


def build_reference_frame(
    store: DataStore, months: Sequence[Month], features: Sequence[MonitoredFeature]
) -> pd.DataFrame:
    """The monitored columns of the feature tables of ``months``, month after month.

    Raises:
        FileNotFoundError: a month has no feature table.
    """
    columns = [f.name for f in features]
    frames = []
    for m in months:
        key = features_key(m)
        if not store.exists("features", key):
            raise FileNotFoundError(f"no feature table for {m} ({key})")
        frames.append(store.read_parquet("features", key, columns=columns)[columns])
    return pd.concat(frames, ignore_index=True)


def parquet_bytes(frame: pd.DataFrame) -> bytes:
    """``frame`` as Parquet bytes with fixed writer settings (no index)."""
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False, engine="pyarrow", compression=PARQUET_COMPRESSION)
    return buffer.getvalue()


def _feature_set_versions(store: DataStore, months: Sequence[Month]) -> list[str]:
    versions = set()
    for m in months:
        key = meta_key(m)
        if store.exists("features", key):
            value = store.read_json("features", key).get("feature_set_version")
            if value:
                versions.add(str(value))
    return sorted(versions)


def publish_reference(
    store: DataStore,
    *,
    model: str,
    version: str | int,
    run_id: str | None,
    train_window: str,
    features: Sequence[MonitoredFeature],
    now: datetime | None = None,
) -> dict[str, Any]:
    """Write (or confirm) the reference sample and meta of ``model`` version ``version``.

    Returns the command result: ``model, version, months, rows, columns, key, meta_key,
    content_sha256, written`` (``written`` is false when the stored sample already had the
    same content hash).
    """
    months = window_months(train_window)
    frame = build_reference_frame(store, months, features)
    data = parquet_bytes(frame)
    sha = hashlib.sha256(data).hexdigest()
    key = reference_key(model, version)
    mkey = reference_meta_key(model, version)
    kinds = {f.name: f.kind for f in features}
    columns = [{"name": c, "kind": kinds[c], "dtype": str(frame[c].dtype)} for c in frame.columns]

    unchanged = (
        store.exists("reference", key)
        and store.exists("reference", mkey)
        and store.read_json("reference", mkey).get("content_sha256") == sha
        and store.sha256("reference", key) == sha
    )
    if not unchanged:
        versions = _feature_set_versions(store, months) or [FEATURE_SET_VERSION]
        meta = {
            "model": model,
            "version": str(version),
            "run_id": run_id,
            "train_window": train_window,
            "months": [str(m) for m in months],
            "rows": len(frame),
            "columns": columns,
            "feature_set_version": versions[0] if len(versions) == 1 else versions,
            "content_sha256": sha,
            "source_tables": {str(m): store.sha256("features", features_key(m)) for m in months},
            "created": (now or datetime.now(UTC)).isoformat(timespec="seconds"),
        }
        store.write_bytes("reference", key, data)
        store.write_json(meta, "reference", mkey)
    return {
        "model": model,
        "version": str(version),
        "months": [str(m) for m in months],
        "rows": len(frame),
        "columns": columns,
        "key": key,
        "meta_key": mkey,
        "content_sha256": sha,
        "written": not unchanged,
    }


def read_reference(
    store: DataStore, model: str, version: str | int
) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    """Reference sample and meta of a version, or ``None`` when either is missing."""
    key, mkey = reference_key(model, version), reference_meta_key(model, version)
    if not (store.exists("reference", key) and store.exists("reference", mkey)):
        return None
    return store.read_parquet("reference", key), store.read_json("reference", mkey)


def publish_reference_for_version(
    version: str | int,
    *,
    store: DataStore,
    model: str,
    features: Sequence[MonitoredFeature],
) -> dict[str, Any]:
    """Look the version up in the MLflow registry and publish its reference data.

    The run id and the ``train_window`` lineage tag come from the registered version (the
    tracking URI must be set). Raises ``ValueError`` when the version has no ``train_window``.
    """
    from mlflow import MlflowClient

    mv = MlflowClient().get_model_version(model, str(version))
    train_window = mv.tags.get("train_window")
    if not train_window:
        raise ValueError(f"{model} version {mv.version} has no train_window tag")
    return publish_reference(
        store,
        model=model,
        version=str(mv.version),
        run_id=mv.run_id,
        train_window=train_window,
        features=features,
    )
