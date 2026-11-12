"""Evaluate one raw batch against the data contract (no I/O).

Order: row count -> :func:`enforce_schema` (missing required columns, incompatible types,
new/unknown columns) -> lazy Pandera contract schema (dtypes, nullability, codes, ranges)
-> batch statistics with warn/fail tolerances. A structural failure stops the evaluation
after the structural checks: the row-level and share checks need the canonical frame.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import NamedTuple

import pandas as pd

from mlops_framework.common.config import DataContract, Tolerance
from mlops_framework.common.months import Month
from mlops_framework.common.schema import SchemaError, SchemaNote, SchemaProblem, enforce_schema
from mlops_framework.common.stats import BatchStats, compute_batch_stats
from mlops_framework.validation.contract import run_contract_schema
from mlops_framework.validation.report import (
    CheckResult,
    SchemaNoteModel,
    Status,
    ValidationReport,
    worst,
)

#: Domain rules (Pandera row-level checks) warn as soon as one row violates them.
DOMAIN_TOLERANCE = Tolerance(warn=0.0)


class Evaluation(NamedTuple):
    """Report plus the canonical frame (``None`` when the schema could not be enforced)."""

    report: ValidationReport
    frame: pd.DataFrame | None


def evaluate_batch(
    raw: pd.DataFrame,
    month: str | Month,
    contract: DataContract,
    *,
    source_key: str | None = None,
    source_sha256: str | None = None,
    now: datetime | None = None,
) -> Evaluation:
    """Validate a raw monthly batch against ``contract`` and build its report."""
    month = Month.parse(month)
    checks: list[CheckResult] = [_row_count_check(len(raw), contract.min_rows)]
    notes: list[SchemaNote]
    problems: list[SchemaProblem] = []
    frame: pd.DataFrame | None
    try:
        frame, notes = enforce_schema(
            raw, required=contract.columns.required, optional=contract.columns.optional
        )
    except SchemaError as exc:
        frame, notes, problems = None, exc.notes, exc.problems
    checks += _structure_checks(problems, notes, contract)

    stats: BatchStats | None = None
    if frame is not None:
        checks += _contract_schema_checks(frame, contract)
        stats = compute_batch_stats(frame, month, contract)
        checks += _share_checks(stats, contract)

    report = ValidationReport(
        contract_version=contract.contract_version,
        month=str(month),
        source_key=source_key,
        source_sha256=source_sha256,
        row_count=len(raw),
        status=worst([c.status for c in checks]),
        evaluated=frame is not None,
        checks=checks,
        schema_notes=[SchemaNoteModel(**n.to_dict()) for n in notes],
        schema_problems=[_problem_model(p) for p in problems],
        null_counts=stats.null_counts if stats else {},
        retained_after_duration_distance=stats.retained_after_duration_distance if stats else None,
        retained_after_all_rules=stats.retained_after_all_rules if stats else None,
        validated_at=now or datetime.now(UTC),
    )
    return Evaluation(report=report, frame=frame if report.status != "fail" else None)


# --------------------------------------------------------------------------- structure
def _row_count_check(rows: int, min_rows: int) -> CheckResult:
    return CheckResult(
        name="row_count",
        kind="structure",
        count=rows,
        limit_on="count",
        fail=float(min_rows),
        status="fail" if rows < min_rows else "pass",
        detail=f"{rows} rows; fail if fewer than {min_rows}",
    )


def _count_check(
    name: str, columns: list[str], severity: Status, what: str, detail: str = ""
) -> CheckResult:
    """A structural check on a number of columns: any column -> ``severity``."""
    return CheckResult(
        name=name,
        kind="structure",
        count=len(columns),
        limit_on="count",
        warn=0.0 if severity == "warn" else None,
        fail=0.0 if severity == "fail" else None,
        status=severity if columns else "pass",
        detail=detail or (f"{what}: {', '.join(columns)}" if columns else f"no {what}"),
        columns=columns,
    )


def _structure_checks(
    problems: list[SchemaProblem], notes: list[SchemaNote], contract: DataContract
) -> list[CheckResult]:
    severity = contract.schema_checks
    missing = [p.column for p in problems if p.kind == "missing_required"]
    incompatible = [p for p in problems if p.kind == "incompatible_type"]
    new_optional = [
        n.column
        for n in notes
        if n.kind == "optional_column" and n.column in contract.columns.new_optional
    ]
    unknown = [n.column for n in notes if n.kind == "unknown_column"]
    return [
        _count_check(
            "required_columns", missing, severity.missing_required_column, "missing required"
        ),
        _count_check(
            "column_types",
            [p.column for p in incompatible],
            severity.incompatible_type,
            "incompatible type",
            "; ".join(f"{p.column} ({p.dtype}): {p.detail}" for p in incompatible),
        ),
        _count_check(
            "new_optional_columns",
            new_optional,
            severity.optional_or_unknown_column,
            "new optional column(s) present",
        ),
        _count_check(
            "unknown_columns",
            unknown,
            severity.optional_or_unknown_column,
            "unknown column(s) present",
        ),
    ]


def _problem_model(problem: SchemaProblem) -> SchemaNoteModel:
    return SchemaNoteModel(
        column=problem.column, kind=problem.kind, detail=problem.detail, from_dtype=problem.dtype
    )


# --------------------------------------------------------------------------- Pandera
def _contract_schema_checks(frame: pd.DataFrame, contract: DataContract) -> list[CheckResult]:
    result = run_contract_schema(frame, contract)
    failures = result.schema_failures
    checks = [
        CheckResult(
            name="contract_schema",
            kind="structure",
            count=len(failures),
            limit_on="count",
            fail=0.0,
            status="fail" if failures else "pass",
            detail="; ".join(f"{f.column}: {f.check} ({f.detail})" for f in failures)
            or "canonical frame matches the contract schema (presence, dtypes)",
            columns=sorted({f.column for f in failures if f.column}),
        )
    ]
    n = len(frame)
    for rule in result.rules:
        share = rule.count / n if n else 0.0
        checks.append(
            CheckResult(
                name=rule.name,
                kind="domain",
                count=rule.count,
                share=share,
                warn=DOMAIN_TOLERANCE.warn,
                fail=DOMAIN_TOLERANCE.fail,
                status=DOMAIN_TOLERANCE.status(share),
                detail=rule.description,
                columns=[rule.column],
            )
        )
    return checks


# --------------------------------------------------------------------------- shares
def _share_checks(stats: BatchStats, contract: DataContract) -> list[CheckResult]:
    checks = []
    for name, observed in stats.checks().items():
        tolerance = contract.checks[name]
        detail = ""
        if name == "joint_missing":
            detail = "null share per column: " + ", ".join(
                f"{c} {stats.null_counts[c].share:.2%}"
                for c in contract.columns.joint_missing_block
            )
        checks.append(
            CheckResult(
                name=name,
                kind="share",
                count=observed.count,
                share=observed.share,
                warn=tolerance.warn,
                fail=tolerance.fail,
                status=tolerance.status(observed.share),
                detail=detail,
            )
        )
    return checks
