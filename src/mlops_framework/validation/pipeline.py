"""Validate one monthly batch from the raw stage and route it.

pass / warn: the canonical-typed batch (all rows) and the report go to the ``validated``
stage. fail: the untouched raw file and the report go to the ``quarantine`` stage and
nothing is written to ``validated``. Each run first writes its own outputs, then removes
any output of an earlier run in the other stage, so re-running is idempotent and a month is
never both validated and quarantined. A month routed to quarantine also loses any feature
table built from an earlier version of it, so a rejected batch never reaches training.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pyarrow as pa

from mlops_framework.common.config import DataContract, load_data_contract
from mlops_framework.common.logging import get_logger
from mlops_framework.common.months import Month
from mlops_framework.common.storage import DataStore, month_key, raw_key
from mlops_framework.features.pipeline import delete_features
from mlops_framework.validation.evaluate import evaluate_batch
from mlops_framework.validation.report import CheckResult, Stage, ValidationReport

log = get_logger(__name__)

REPORT_FILENAME = "validation_report.json"


def batch_key(month: str | Month) -> str:
    """Key of the batch file in the ``validated`` and ``quarantine`` stages."""
    return raw_key(month)


def report_key(month: str | Month) -> str:
    """Key of the validation report in the ``validated`` and ``quarantine`` stages."""
    return month_key(month, REPORT_FILENAME)


def validate_month(
    month: str | Month,
    store: DataStore,
    contract: DataContract | None = None,
    *,
    now: datetime | None = None,
) -> ValidationReport:
    """Validate the raw batch of ``month`` in ``store``, write the report and route the batch.

    Raises:
        FileNotFoundError: the raw file of ``month`` is not in the raw stage.
    """
    month = Month.parse(month)
    contract = contract or load_data_contract()
    source = raw_key(month)
    if not store.exists("raw", source):
        raise FileNotFoundError(f"raw batch {month} not found at {store.path('raw', source)}")

    sha = store.sha256("raw", source)
    try:
        raw = store.read_parquet("raw", source)
    except (OSError, pa.ArrowException) as exc:
        report, frame = _unreadable_report(month, contract, source, sha, exc, now), None
    else:
        report, frame = evaluate_batch(
            raw, month, contract, source_key=source, source_sha256=sha, now=now
        )

    if report.status == "fail":
        stage: Stage = "quarantine"
        store.copy("raw", source, stage, batch_key(month))
    else:
        stage = "validated"
        if frame is None:
            raise RuntimeError("a non-failing evaluation must carry the canonical frame")
        store.write_parquet(frame, stage, batch_key(month))
    report = report.model_copy(
        update={"routed_to": stage, "output_keys": [batch_key(month), report_key(month)]}
    )
    store.write_json(report.model_dump(mode="json"), stage, report_key(month))

    other: Stage = "validated" if stage == "quarantine" else "quarantine"
    for key in (batch_key(month), report_key(month)):
        store.delete(other, key)
    if stage == "quarantine":
        removed = delete_features(store, month)
        if removed:
            log.warning(
                "%s rejected by the data contract: removed its earlier feature table (%s)",
                month,
                ", ".join(f"features/{k}" for k in removed),
            )

    log.info(
        "validated %s: %s -> %s (warnings: %s; failures: %s)",
        month,
        report.status,
        stage,
        ", ".join(report.warnings) or "none",
        ", ".join(report.failures) or "none",
    )
    return report


def read_report(month: str | Month, store: DataStore) -> ValidationReport | None:
    """The stored report of ``month`` (validated or quarantined), or ``None``."""
    key = report_key(month)
    for stage in ("validated", "quarantine"):
        if store.exists(stage, key):
            return ValidationReport.model_validate(store.read_json(stage, key))
    return None


def _unreadable_report(
    month: Month,
    contract: DataContract,
    source: str,
    sha: str,
    exc: Exception,
    now: datetime | None,
) -> ValidationReport:
    """Failing report for a raw object that is not a readable Parquet file."""
    check = CheckResult(
        name="readable",
        kind="structure",
        count=1,
        limit_on="count",
        fail=0.0,
        status="fail",
        detail=f"raw file is not readable as Parquet: {type(exc).__name__}: {exc}",
    )
    return ValidationReport(
        contract_version=contract.contract_version,
        month=str(month),
        source_key=source,
        source_sha256=sha,
        row_count=None,
        status="fail",
        evaluated=False,
        checks=[check],
        validated_at=now or datetime.now(UTC),
    )
