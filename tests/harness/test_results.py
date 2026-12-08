"""Result files: required fields, resumability, ``--force`` and the summary."""

from __future__ import annotations

import json
import math
from collections.abc import Callable

import numpy as np
import pytest

from harness.checks import CHECKS, by_id
from harness.checks.common import describe, relative_improvement
from harness.checks.inputs import R6_DISTANCES, R6_ZONE_CASES, request_grid
from harness.env import HarnessContext
from harness.results import (
    REQUIRED_FIELDS,
    Check,
    CheckOutput,
    fingerprint,
    run_check,
    to_jsonable,
    write_json,
)
from harness.summary import format_cell, markdown_table, write_summary
from mlops_framework.features import build_serving_frame


def counting_check(calls: list[int], parameters: dict | None = None) -> Check:
    def run(ctx: HarnessContext) -> CheckOutput:
        calls.append(1)
        rows = [{"x": 1, "y": np.float64(2.5)}]
        return CheckOutput(results={"value": np.int64(3)}, table=rows, csv_rows=rows)

    return Check("T1", "test check", 7, parameters or {"a": 1}, run)


def test_result_file_has_required_fields(make_context: Callable[..., HarnessContext]) -> None:
    ctx = make_context(with_data=False)
    envelope, ran = run_check(counting_check([]), ctx)
    assert ran
    for name in REQUIRED_FIELDS:
        assert name in envelope
    assert envelope["seed"] == 7
    assert len(envelope["framework_source_sha256"]) == 64
    assert envelope["results"] == {"value": 3}
    assert (ctx.reports_dir / "T1.csv").read_text(encoding="utf-8") == "x,y\n1,2.5\n"


def test_existing_result_is_reused_unless_forced(
    make_context: Callable[..., HarnessContext],
) -> None:
    calls: list[int] = []
    ctx = make_context(with_data=False)
    run_check(counting_check(calls), ctx)
    _, ran = run_check(counting_check(calls), ctx)
    assert not ran
    assert len(calls) == 1
    _, ran = run_check(counting_check(calls, {"a": 2}), ctx)  # new parameters -> recompute
    assert ran
    forced = make_context(with_data=False, force=True)
    _, ran = run_check(counting_check(calls, {"a": 2}), forced)
    assert ran
    assert len(calls) == 3


def test_fingerprint_depends_on_parameters(make_context: Callable[..., HarnessContext]) -> None:
    ctx = make_context(with_data=False)
    assert fingerprint(counting_check([]), ctx) == fingerprint(counting_check([]), ctx)
    assert fingerprint(counting_check([]), ctx) != fingerprint(counting_check([], {"a": 9}), ctx)


def test_to_jsonable_and_size_limit(tmp_path) -> None:
    assert to_jsonable({"a": np.float64(math.nan), "b": np.arange(2), "c": np.bool_(True)}) == {
        "a": None,
        "b": [0, 1],
        "c": True,
    }
    with pytest.raises(ValueError, match="limit"):
        write_json({"x": "y" * 1_100_000}, tmp_path / "big.json")


def test_registry_has_the_fixed_ids() -> None:
    ids = ["M0", "V1", "V2", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "PR7A", "PR7B", "L0"]
    assert [c.id for c in CHECKS] == ids
    assert by_id("r5").id == "R5"
    with pytest.raises(KeyError):
        by_id("X9")


def test_summary_has_one_table_per_check(make_context: Callable[..., HarnessContext]) -> None:
    ctx = make_context(with_data=False)
    check = counting_check([])
    run_check(check, ctx)
    json_path, md_path = write_summary(ctx.reports_dir, [check, CHECKS[0]])
    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert [e["status"] for e in summary["checks"]] == ["done", "not run"]
    text = md_path.read_text(encoding="utf-8")
    assert "## T1: test check" in text
    assert "| x | y |" in text


def test_markdown_helpers() -> None:
    assert format_cell(0.123456789) == "0.123457"
    assert format_cell(True) == "yes"
    assert format_cell(["a", 1]) == "a, 1"
    assert markdown_table([]) == "_no rows_\n"
    assert markdown_table([{"a": 1}, {"b": "x|y"}]).splitlines()[2] == "| 1 |  |"


def test_describe_and_relative_improvement() -> None:
    stats = describe([1.0, 2.0, 3.0])
    assert stats == {"n": 3, "mean": 2.0, "std": 1.0, "min": 1.0, "max": 3.0}
    assert relative_improvement(3.0, 4.0) == pytest.approx(0.25)


def test_request_grid_is_complete_and_valid() -> None:
    grid = request_grid()
    assert len(grid) == len(R6_DISTANCES) * len(R6_ZONE_CASES) * 24 * 3 * 2
    assert set(grid["trip_distance"]) == set(R6_DISTANCES)
    assert set(grid["pickup_datetime"].dt.hour) == set(range(24))
    inputs = build_serving_frame(grid)
    assert len(inputs) == len(grid)
    holiday = grid["day_type"] == "holiday"
    assert (inputs.loc[holiday, "is_holiday"] == 1).all()
    assert (inputs.loc[grid["day_type"] == "weekend", "is_weekend"] == 1).all()
