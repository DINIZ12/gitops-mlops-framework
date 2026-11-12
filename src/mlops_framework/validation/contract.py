"""The data contract as code: a Pandera schema for the canonical batch frame.

The schema is built from ``configs/data_contract.yaml`` (column groups) and the canonical
dtypes of :mod:`mlops_framework.common.schema`. It checks column presence, dtypes,
nullability, allowed codes and value ranges. Validation is lazy: every row-level failure is
collected and turned into a count and a share per rule instead of stopping at the first one.

Value domains (allowed codes, ranges, non-null columns) follow the TLC green-trip data
dictionary and were checked against all 44 real months 2023-01 .. 2026-08, where no value
violates them. They cannot live in the YAML file because the contract model forbids extra
keys, so they are versioned here together with ``contract_version``. A rule violation is a
warning (an unexpected code is a drift signal, not a reason to quarantine the batch).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors

from mlops_framework.common.config import DataContract
from mlops_framework.common.schema import COLUMN_KINDS, canonical_dtype


@dataclass(frozen=True)
class ColumnDomain:
    """Value domain of one column: nullability, allowed codes and/or an inclusive range."""

    nullable: bool = True
    allowed: tuple[int | str, ...] | None = None
    min_value: float | None = None
    max_value: float | None = None


#: Value domains of the canonical columns (columns not listed: any value, nullable).
COLUMN_DOMAINS: dict[str, ColumnDomain] = {
    "VendorID": ColumnDomain(nullable=False, allowed=(1, 2, 6)),
    "PULocationID": ColumnDomain(nullable=False, min_value=1, max_value=265),
    "DOLocationID": ColumnDomain(nullable=False, min_value=1, max_value=265),
    "RatecodeID": ColumnDomain(allowed=(1, 2, 3, 4, 5, 6, 99)),
    "payment_type": ColumnDomain(allowed=(0, 1, 2, 3, 4, 5, 6)),
    "trip_type": ColumnDomain(allowed=(1, 2)),
    "store_and_fwd_flag": ColumnDomain(allowed=("Y", "N")),
    "passenger_count": ColumnDomain(min_value=0, max_value=9),
    "trip_distance": ColumnDomain(nullable=False),
    "fare_amount": ColumnDomain(nullable=False),
    "total_amount": ColumnDomain(nullable=False),
}

#: Rule names reported for a domain finding.
RULE_NOT_NULL = "not_null"
RULE_CODES = "allowed_codes"
RULE_RANGE = "range"


@dataclass(frozen=True)
class RuleFinding:
    """Row-level outcome of one domain rule: rows that violate it."""

    column: str
    rule: str
    description: str
    count: int

    @property
    def name(self) -> str:
        return f"domain.{self.column}.{self.rule}"


@dataclass(frozen=True)
class SchemaFinding:
    """Schema-level (non row-level) Pandera failure: missing column, wrong dtype, ..."""

    column: str | None
    check: str
    detail: str


@dataclass(frozen=True)
class ContractCheckResult:
    """Everything lazy Pandera validation found on one frame."""

    rules: list[RuleFinding]
    schema_failures: list[SchemaFinding]


def _rule_checks(domain: ColumnDomain) -> list[tuple[str, str, pa.Check]]:
    """(rule name, description, Pandera check) for a domain, in check-number order."""
    checks: list[tuple[str, str, pa.Check]] = []
    if domain.allowed is not None:
        checks.append(
            (RULE_CODES, f"value in {list(domain.allowed)}", pa.Check.isin(list(domain.allowed)))
        )
    if domain.min_value is not None or domain.max_value is not None:
        checks.append(
            (
                RULE_RANGE,
                f"{domain.min_value} <= value <= {domain.max_value}",
                pa.Check.in_range(domain.min_value, domain.max_value),
            )
        )
    return checks


def _column_rules(column: str) -> list[tuple[str, str]]:
    """(rule, description) of every domain rule on ``column``, not-null first."""
    domain = COLUMN_DOMAINS.get(column, ColumnDomain())
    rules = [(RULE_NOT_NULL, "value present")] if not domain.nullable else []
    return rules + [(rule, desc) for rule, desc, _ in _rule_checks(domain)]


def build_contract_schema(contract: DataContract) -> pa.DataFrameSchema:
    """Pandera schema of the canonical batch frame described by ``contract``.

    Required columns must be present; optional columns are checked when present; other
    columns are allowed (the validator reports them as unknown columns).
    """
    columns: dict[str, pa.Column] = {}
    groups = ((contract.columns.required, True), (contract.columns.optional, False))
    for names, required in groups:
        for name in names:
            domain = COLUMN_DOMAINS.get(name, ColumnDomain())
            columns[name] = pa.Column(
                canonical_dtype(COLUMN_KINDS[name]),
                checks=[check for _, _, check in _rule_checks(domain)],
                nullable=domain.nullable,
                required=required,
                name=name,
            )
    return pa.DataFrameSchema(
        columns,
        strict=False,
        name=f"green_batch_contract_{contract.contract_version}",
    )


def run_contract_schema(
    df: pd.DataFrame, contract: DataContract, schema: pa.DataFrameSchema | None = None
) -> ContractCheckResult:
    """Validate ``df`` lazily; count the violating rows of every domain rule.

    Every domain rule of every contract column present in ``df`` is reported, with count 0
    when it holds. Failures that are not row-level (missing column, wrong dtype) are
    returned as schema failures.
    """
    schema = schema or build_contract_schema(contract)
    counts: dict[tuple[str, str], int] = {}
    schema_failures: list[SchemaFinding] = []
    try:
        schema.validate(df, lazy=True)
    except SchemaErrors as exc:
        counts, schema_failures = _summarise(exc.failure_cases)

    present = [c for c in contract.columns.known if c in df.columns]
    rules = [
        RuleFinding(column, rule, desc, counts.get((column, rule), 0))
        for column in present
        for rule, desc in _column_rules(column)
    ]
    return ContractCheckResult(rules=rules, schema_failures=schema_failures)


def _summarise(
    failure_cases: pd.DataFrame,
) -> tuple[dict[tuple[str, str], int], list[SchemaFinding]]:
    """Distinct failing rows per (column, domain rule); every other failure listed apart.

    Pandera reports some schema-level failures with a row index (a wrong dtype of a string
    column yields one failure case per row), so a failure counts as a domain rule only when
    it maps to one; anything else (missing column, dtype, ...) is a schema failure.
    """
    counts: dict[tuple[str, str], int] = {}
    schema_failures: list[SchemaFinding] = []
    for (column, check, number), group in failure_cases.groupby(
        ["column", "check", "check_number"], dropna=False, sort=False
    ):
        col = None if pd.isna(column) else str(column)
        rule = _rule_name(col, str(check), number)
        rows = group["index"].dropna()
        if rule is not None and col is not None and len(rows):
            counts[(col, rule)] = counts.get((col, rule), 0) + int(rows.nunique())
            continue
        examples = ", ".join(map(str, group["failure_case"].head(3)))
        detail = f"{rows.nunique()} failing rows, e.g. {examples}" if len(rows) else examples
        schema_failures.append(SchemaFinding(column=col, check=str(check), detail=detail))
    return counts, schema_failures


def _rule_name(column: str | None, check: str, number: object) -> str | None:
    """The domain rule a Pandera failure belongs to, or ``None`` if it is not a domain rule."""
    if column is None:
        return None
    domain = COLUMN_DOMAINS.get(column, ColumnDomain())
    if check == "not_nullable":
        return RULE_NOT_NULL if not domain.nullable else None
    checks = _rule_checks(domain)
    if number is None or pd.isna(number) or not 0 <= int(number) < len(checks):
        return None
    return checks[int(number)][0]
