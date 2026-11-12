"""Validation report of one monthly batch (JSON-serialisable Pydantic models)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from mlops_framework.common.stats import CountShare

Status = Literal["pass", "warn", "fail"]
CheckKind = Literal["structure", "domain", "share"]
LimitOn = Literal["share", "count"]
Stage = Literal["validated", "quarantine"]

_SEVERITY: dict[Status, int] = {"pass": 0, "warn": 1, "fail": 2}


def worst(statuses: list[Status]) -> Status:
    """Most severe status (``pass`` for an empty list)."""
    return max(statuses, key=_SEVERITY.__getitem__, default="pass")


class CheckResult(BaseModel):
    """Outcome of one contract check.

    ``observed`` is a share (fraction of batch rows) when ``limit_on == "share"`` and a
    count otherwise. A status is ``warn``/``fail`` when the observed value is strictly above
    the ``warn``/``fail`` limit, except for ``row_count``, which fails when below ``fail``.
    A limit of ``None`` means no limit.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    kind: CheckKind
    count: int
    share: float | None = None
    limit_on: LimitOn = "share"
    warn: float | None = None
    fail: float | None = None
    status: Status
    detail: str = ""
    columns: list[str] = []


class SchemaNoteModel(BaseModel):
    """A schema note or problem from :func:`~mlops_framework.common.schema.enforce_schema`."""

    model_config = ConfigDict(frozen=True)

    column: str
    kind: str
    detail: str
    from_dtype: str | None = None
    to_dtype: str | None = None


class ValidationReport(BaseModel):
    """Contract validation result of one monthly batch."""

    model_config = ConfigDict(frozen=True)

    contract_version: str
    month: str
    source_key: str | None = None
    source_sha256: str | None = None
    row_count: int | None
    status: Status
    evaluated: bool
    """False when structural failures prevented the row-level and share checks."""
    checks: list[CheckResult]
    schema_notes: list[SchemaNoteModel] = []
    schema_problems: list[SchemaNoteModel] = []
    null_counts: dict[str, CountShare] = {}
    retained_after_duration_distance: CountShare | None = None
    retained_after_all_rules: CountShare | None = None
    routed_to: Stage | None = None
    output_keys: list[str] = []
    validated_at: datetime

    @property
    def warnings(self) -> list[str]:
        """Names of the checks in ``warn``."""
        return [c.name for c in self.checks if c.status == "warn"]

    @property
    def failures(self) -> list[str]:
        """Names of the checks in ``fail``."""
        return [c.name for c in self.checks if c.status == "fail"]

    def check(self, name: str) -> CheckResult:
        """A check by name."""
        for result in self.checks:
            if result.name == name:
                return result
        raise KeyError(f"no check {name!r} in the report")
