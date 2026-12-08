"""Result files of the checks: one JSON (and an optional CSV) per check, resumable.

A result file records the numbers, the git commit, the framework source hash, the seed and
the wall time. Its ``fingerprint`` hashes the check id, its parameters and the content
hashes of the code and configuration; a run skips a check whose file already has the same
fingerprint, unless ``force`` is set.
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from harness.env import HarnessContext, json_hash

#: Fields every result file has (the summary and the tests rely on them).
REQUIRED_FIELDS: tuple[str, ...] = (
    "check",
    "title",
    "fingerprint",
    "created_at",
    "git_commit",
    "git_dirty",
    "framework_source_sha256",
    "harness_source_sha256",
    "training_config_sha256",
    "seed",
    "wall_time_s",
    "timing_note",
    "parameters",
    "results",
    "table",
    "notes",
)
MAX_REPORT_BYTES = 1_000_000
TIMING_NOTE = (
    "wall times were taken on a shared 8-core laptop while other jobs (Docker services, "
    "other engineers' builds and tests) were running; treat them as indicative only"
)


@dataclass
class CheckOutput:
    """What a check computes: detailed results, a summary table and an optional CSV series."""

    results: dict[str, Any]
    table: list[dict[str, Any]]
    csv_rows: list[dict[str, Any]] | None = None
    notes: list[str] = field(default_factory=list)
    extra_csv: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    """More CSV tables, written as ``<id>_<name>.csv`` next to the result file."""


@dataclass(frozen=True)
class Check:
    """A check: fixed id, title, seed, parameters and the function that runs it."""

    id: str
    title: str
    seed: int
    parameters: Mapping[str, Any]
    run: Callable[[HarnessContext], CheckOutput]


def to_jsonable(obj: Any) -> Any:
    """Plain JSON types (numpy scalars and arrays converted; NaN/inf become ``None``)."""
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, float | np.floating):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


def result_path(reports_dir: Path, check_id: str) -> Path:
    """``<reports_dir>/<id>.json``."""
    return reports_dir / f"{check_id}.json"


def fingerprint(check: Check, ctx: HarnessContext) -> str:
    """Hash of the check id, its parameters and the code/configuration identity."""
    return json_hash(
        {
            "check": check.id,
            "seed": check.seed,
            "parameters": to_jsonable(dict(check.parameters)),
            "identity": ctx.identity(),
        }
    )


def load_current(path: Path, fp: str) -> dict[str, Any] | None:
    """The stored result when it exists and has fingerprint ``fp``, else ``None``."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if data.get("fingerprint") == fp else None


def write_json(obj: Any, path: Path) -> Path:
    """Write indented JSON (LF line ends); refuse files above 1 MB."""
    text = json.dumps(to_jsonable(obj), indent=2, ensure_ascii=False) + "\n"
    data = text.encode("utf-8")
    if len(data) > MAX_REPORT_BYTES:
        raise ValueError(f"{path.name} would be {len(data)} bytes (limit {MAX_REPORT_BYTES})")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def write_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    """Write ``rows`` as CSV (union of keys, in first-seen order)."""
    columns: list[str] = []
    for row in rows:
        columns += [k for k in row if k not in columns]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: to_jsonable(row.get(k)) for k in columns})
    return path


def run_check(check: Check, ctx: HarnessContext) -> tuple[dict[str, Any], bool]:
    """Run ``check`` (or reuse its current result); return the envelope and ``ran``."""
    path = result_path(ctx.reports_dir, check.id)
    fp = fingerprint(check, ctx)
    if not ctx.force:
        current = load_current(path, fp)
        if current is not None:
            return current, False
    started = time.perf_counter()
    output = check.run(ctx)
    wall = time.perf_counter() - started
    lineage = ctx.lineage()
    envelope = {
        "check": check.id,
        "title": check.title,
        "fingerprint": fp,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        **lineage,
        "seed": check.seed,
        "wall_time_s": wall,
        "timing_note": TIMING_NOTE,
        "parameters": dict(check.parameters),
        "results": output.results,
        "table": output.table,
        "notes": list(output.notes),
    }
    if output.csv_rows is not None:
        csv_path = path.with_suffix(".csv")
        write_csv(output.csv_rows, csv_path)
        envelope["csv"] = csv_path.name
    if output.extra_csv:
        envelope["csv_files"] = [
            write_csv(rows, path.with_name(f"{check.id}_{name}.csv")).name
            for name, rows in output.extra_csv.items()
        ]
    write_json(envelope, path)
    return json.loads(path.read_text(encoding="utf-8")), True
