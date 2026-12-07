"""Data-quality profile over a set of months (report Table 16).

Each month's raw file is cast to the canonical schema and summarised with
:func:`~mlops_framework.common.stats.compute_batch_stats`; the per-month statistics are then
aggregated: total count and share of every contract check over all rows of the months, and
the lowest and highest monthly share. The profile is written as JSON (with the per-month
statistics) and as a Markdown table.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from mlops_framework.common.config import CHECK_NAMES, DataContract, Tolerance
from mlops_framework.common.months import Month
from mlops_framework.common.schema import enforce_schema
from mlops_framework.common.stats import BatchStats, compute_batch_stats
from mlops_framework.common.storage import DataStore, raw_key

RETAINED_NAMES: tuple[str, ...] = ("retained_after_duration_distance", "retained_after_all_rules")
"""Retained-record counts reported after the checks (no tolerance)."""

_LABELS: dict[str, str] = {
    "joint_missing": "Joint missing block (passenger_count, RatecodeID, payment_type, "
    "store_and_fwd_flag, congestion_surcharge)",
    "trip_type_missing": "Missing trip_type",
    "outside_month": "Pick-up outside the release month",
    "non_positive_duration": "Non-positive duration (drop-off <= pick-up)",
    "duration_under_1min": "Duration below 1 minute (incl. non-positive)",
    "duration_over_60min": "Duration above 60 minutes",
    "zero_distance": "Zero trip distance",
    "distance_over_100": "Trip distance above 100 miles",
    "negative_distance_or_null_timestamp": "Negative or missing distance, missing zone id "
    "or missing timestamp",
    "negative_fare": "Negative fare_amount",
    "passenger_count_zero": "passenger_count = 0",
    "passenger_count_7_9": "passenger_count 7-9",
    "unknown_zone": "Zone 264/265 at pick-up or drop-off",
    "duplicates": "Exact duplicate trips",
    "retained_after_duration_distance": "Retained after the duration and distance rules",
    "retained_after_all_rules": "Retained after de-duplication and all record rules",
}


class CheckSummary(BaseModel):
    """Aggregate of one check over several months."""

    model_config = ConfigDict(frozen=True)

    count: int
    share: float
    """``count`` divided by the total rows of all months."""
    min_monthly_share: float
    max_monthly_share: float


class Profile(BaseModel):
    """Data-quality profile of a set of months."""

    model_config = ConfigDict(frozen=True)

    contract_version: str
    months: list[str]
    row_count: int
    rows_min: int
    rows_max: int
    checks: dict[str, CheckSummary]
    """Every name of ``CHECK_NAMES`` then ``RETAINED_NAMES``."""
    partial_columns: dict[str, list[str]]
    """Columns present in only some of the months -> the months in which they appear."""
    per_month: list[BatchStats]


def month_stats(store: DataStore, month: str | Month, contract: DataContract) -> BatchStats:
    """Batch statistics of the raw file of ``month`` in the canonical schema.

    Raises :class:`~mlops_framework.common.schema.SchemaError` if the file does not fit the
    canonical schema.
    """
    raw = store.read_parquet("raw", raw_key(month))
    canonical = enforce_schema(
        raw, required=contract.columns.required, optional=contract.columns.optional
    ).frame
    return compute_batch_stats(canonical, month, contract)


def aggregate(stats: list[BatchStats]) -> Profile:
    """Aggregate per-month statistics into a :class:`Profile`."""
    if not stats:
        raise ValueError("cannot aggregate an empty list of months")
    versions = {s.contract_version for s in stats}
    if len(versions) != 1:
        raise ValueError(f"months were profiled with different contracts: {sorted(versions)}")
    ordered = sorted(stats, key=lambda s: Month.parse(s.month))
    total = sum(s.row_count for s in ordered)
    checks = {}
    for name in (*CHECK_NAMES, *RETAINED_NAMES):
        values = [getattr(s, name) for s in ordered]
        count = sum(v.count for v in values)
        shares = [v.share for v in values]
        checks[name] = CheckSummary(
            count=count,
            share=count / total if total else 0.0,
            min_monthly_share=min(shares),
            max_monthly_share=max(shares),
        )
    in_every_month = set.intersection(*(set(s.columns) for s in ordered))
    partial: dict[str, list[str]] = {}
    for s in ordered:
        for col in s.columns:
            if col not in in_every_month:
                partial.setdefault(col, []).append(s.month)
    return Profile(
        contract_version=versions.pop(),
        months=[s.month for s in ordered],
        row_count=total,
        rows_min=min(s.row_count for s in ordered),
        rows_max=max(s.row_count for s in ordered),
        checks=checks,
        partial_columns=partial,
        per_month=ordered,
    )


def build_profile(store: DataStore, months: list[Month], contract: DataContract) -> Profile:
    """Profile the raw files of ``months``."""
    return aggregate([month_stats(store, m, contract) for m in months])


def _pct(share: float) -> str:
    return f"{share * 100:.2f}%"


def _tolerance(tol: Tolerance | None) -> str:
    if tol is None:
        return "-"
    parts = []
    if tol.warn is not None:
        parts.append(f"warn > {_pct(tol.warn)}")
    if tol.fail is not None:
        parts.append(f"fail > {_pct(tol.fail)}")
    return "; ".join(parts) or "-"


def to_markdown(profile: Profile, contract: DataContract | None = None) -> str:
    """Markdown table in the layout of report Table 16."""
    first, last = profile.months[0], profile.months[-1]
    lines = [
        f"# Data-quality profile {first} .. {last}",
        "",
        f"Months: {len(profile.months)}; rows: {profile.row_count:,} "
        f"({profile.rows_min:,}-{profile.rows_max:,} per month); "
        f"contract version {profile.contract_version}.",
        "",
        "| Check | Records | Share | Monthly share (min-max) | Tolerance per batch |",
        "|---|---:|---:|---:|---|",
    ]
    for name, summary in profile.checks.items():
        tol = contract.checks.get(name) if contract is not None else None
        lines.append(
            f"| {_LABELS.get(name, name)} | {summary.count:,} | {_pct(summary.share)} | "
            f"{_pct(summary.min_monthly_share)}-{_pct(summary.max_monthly_share)} | "
            f"{_tolerance(tol) if name in CHECK_NAMES else '-'} |"
        )
    if profile.partial_columns:
        lines += ["", "Columns not present in every month:", ""]
        for col, months in profile.partial_columns.items():
            span = f"{months[0]} .. {months[-1]}" if len(months) > 1 else months[0]
            lines.append(f"- `{col}`: {len(months)} month(s), {span}")
    return "\n".join(lines) + "\n"


def write_profile(
    profile: Profile, out_dir: str | Path, contract: DataContract | None = None
) -> tuple[Path, Path]:
    """Write ``profile_<first>_<last>.json`` and ``.md`` into ``out_dir``."""
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"profile_{profile.months[0]}_{profile.months[-1]}"
    json_path = directory / f"{stem}.json"
    md_path = directory / f"{stem}.md"
    json_path.write_text(
        json.dumps(profile.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"
    )
    md_path.write_text(to_markdown(profile, contract), encoding="utf-8")
    return json_path, md_path
