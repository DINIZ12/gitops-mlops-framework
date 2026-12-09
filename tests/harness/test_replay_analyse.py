"""``harness replay analyse``: offline tests on synthetic months and constructed records."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from harness.env import HarnessContext
from harness.frames import aligned_from_raw
from harness.replay import analyse as an
from harness.replay.trips import to_requests
from mlops_framework.common.config import DataContract, TrainingConfig
from mlops_framework.common.lineage import model_text_sha256
from mlops_framework.common.storage import raw_key
from mlops_framework.features import TARGET
from mlops_framework.features.pipeline import features_key, meta_key
from mlops_framework.training.data import load_months, plan_batch
from mlops_framework.training.pipeline import evaluate_predictions, fit_baseline, fit_variant
from synth import make_raw_batch

PREFIX = "green"
CLIP = (1.0, 60.0)


# --------------------------------------------------------------------------- helpers
class Const:
    """A predictor that answers one value for every row."""

    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.full(len(frame), self.value)


def fake_fit(version: str, b0: float, b: float) -> an.ServingFit:
    return an.ServingFit(version, "2024-04", 1, Const(0), Const(b), Const(b0), {"fake": True})


class FakeModels:
    def __init__(self, fits: dict[str, an.ServingFit | str]) -> None:
        self.fits = fits

    def serving_fit(self, info: an.VersionInfo) -> an.ServingFit:
        fit = self.fits[info.version]
        if isinstance(fit, str):
            raise an.ReproductionError(fit)
        return fit

    def l0(self) -> tuple[Any, dict[str, Any]]:
        return Const(0.5), {"version": "1"}


def write_log(
    folder: Path,
    month_frame: pd.DataFrame,
    requests: list[dict],
    versions: list[str],
    preds: list[float],
    seq: int = 1,
) -> None:
    """Gzip JSON-lines log objects in the collector's layout (one per day and version)."""
    by_object: dict[str, list[str]] = {}
    for i, (req, v, p) in enumerate(zip(requests, versions, preds, strict=True)):
        day = req["pickup_datetime"][:10]
        key = f"{PREFIX}/dt={day}/model_version={v}/w1-{day.replace('-', '')}-{seq:06d}.jsonl.gz"
        record = {
            "ts": f"{day}T00:00:00+00:00",
            "request_id": f"r{seq}-{i}",
            "trip_index": 0,
            "inputs": req,
            "prediction_raw": p,
            "prediction": p,
            "model_version": v,
            "traffic_class": "live",
            "writer_id": "w1",
        }
        by_object.setdefault(key, []).append(json.dumps(record))
    for key, lines in by_object.items():
        path = folder / "predictions" / "objects" / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(("\n".join(lines) + "\n").encode()))


def aligned(month: str, contract: DataContract, n: int = 400, seed: int = 5) -> Any:
    return aligned_from_raw(make_raw_batch(month, n=n, seed=seed), month, contract)


def collected_folder(root: Path, *, keep_models: bool = True, **files: Any) -> Path:
    folder = root / "collected-20261209T120000Z"
    (folder / "predictions" / "objects").mkdir(parents=True)
    manifest = {"options": {"keep_predictions": True, "keep_models": keep_models}}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    layout = {
        "runs": ("mlflow/runs.json", "runs"),
        "versions": ("mlflow/versions.json", "versions"),
        "dag_runs": ("airflow/dag_runs.json", "dag_runs"),
        "tasks": ("airflow/task_instances.json", "runs"),
        "prs": ("github/pull_requests.json", "pull_requests"),
    }
    for name, value in files.items():
        rel, key = layout[name]
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_text(json.dumps({key: value}), encoding="utf-8")
    return folder


def replay_folder(
    root: Path, months: list[str], done: list[str], runs: list[dict] | None = None, **extra: Any
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    state = {
        "plan": {"months": months, **extra.get("plan", {})},
        "started_utc": "2026-12-09T08:00:00+00:00",
        "done": done,
        "resumed": [],
    }
    records = {
        "runs": {r["run_id"]: r for r in runs or []},
        "timeline": extra.get("timeline", []),
        "days": {},
        "files": extra.get("files", {}),
    }
    (root / "state.json").write_text(json.dumps(state), encoding="utf-8")
    (root / "records.json").write_text(json.dumps(records), encoding="utf-8")
    return root


def task(
    task_id: str,
    state: str = "success",
    start: str | None = None,
    end: str | None = None,
    result: Any = None,
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "state": state,
        "start_date": start,
        "end_date": end,
        "return_value": result,
    }


# --------------------------------------------------------------------------- statistics
def test_holm_against_a_hand_computed_example() -> None:
    # m = 3 defined p-values: 0.01 -> 3 * 0.01 = 0.03; 0.03 -> max(0.03, 2 * 0.03) = 0.06;
    # 0.04 -> max(0.06, 1 * 0.04) = 0.06. A missing test stays missing and does not count.
    out = an.holm({"a": 0.04, "b": 0.01, "c": 0.03, "d": None})
    assert out == pytest.approx({"a": 0.06, "b": 0.03, "c": 0.06, "d": None})
    assert an.holm({"x": 0.6, "y": 0.5}) == {"x": 1.0, "y": 1.0}


def test_tests_and_effect_sizes_with_few_and_enough_pairs() -> None:
    few = [{"month": f"2024-0{i}", "E": 4.0, "E_b": 5.0, "E_B": 6.0, "E_0": 4.0} for i in (1, 2, 3)]
    out = an.run_tests(few)
    t = out["tests"]["loop_below_variant_b"]
    assert t["pairs"] == 3
    assert t["cannot_reach_significance"] is True
    assert t["method"] == "permutation"  # all differences tie at -1.0
    assert t["pvalue"] is not None
    # E == E_0 in every month: no non-zero difference, the test is not computable.
    zero = out["tests"]["loop_below_l0"]
    assert zero["zero_differences"] == 3
    assert zero["pvalue"] is None
    assert zero["pvalue_holm"] is None
    assert out["effect_sizes"]["rho_B"]["value"] == pytest.approx(1 - 12 / 18)
    assert out["effect_sizes"]["rho_B"]["met"] is True
    assert out["effect_sizes"]["rho_L"]["value"] == pytest.approx(0.0)
    assert out["effect_sizes"]["rho_L"]["met"] is False

    many = [
        {
            "month": f"m{i}",
            "E": 4.0 + 0.01 * i,
            "E_b": 5.0 + 0.02 * i,
            "E_B": 6.0 + 0.1 * i,
            "E_0": 4.5 + 0.03 * i,
        }
        for i in range(7)
    ]
    out = an.run_tests(many)
    for name in ("variant_b_below_b0", "loop_below_variant_b", "loop_below_l0"):
        t = out["tests"][name]
        assert t["method"] == "exact"
        assert t["pvalue"] == pytest.approx(1 / 128)  # all 7 differences negative
        assert t["pvalue_holm"] == pytest.approx(3 / 128)
        assert t["significant"] is True
        assert t["cannot_reach_significance"] is False


def test_zero_differences_do_not_count_towards_the_minimum_pairs() -> None:
    # Six months, two of them with E == E_0: the test (zero_method "wilcox") drops the two
    # zeros, so 4 differences remain and the smallest one-sided p is 1/16 > 0.05.
    months = [
        {"month": f"m{i}", "E": 4.0 + (0.0 if i < 2 else -0.1 * i), "E_b": 5.0, "E_B": 6.0}
        for i in range(6)
    ]
    for r in months:
        r["E_0"] = 4.0
    t = an.run_tests(months)["tests"]["loop_below_l0"]
    assert t["pairs"] == 6
    assert t["zero_differences"] == 2
    assert t["nonzero_pairs"] == 4
    assert t["pvalue"] == pytest.approx(1 / 16)
    assert t["cannot_reach_significance"] is True
    # Six non-zero differences can reach significance (p = 1/64).
    full = an.run_tests(months)["tests"]["loop_below_variant_b"]
    assert full["nonzero_pairs"] == 6
    assert full["cannot_reach_significance"] is False


# --------------------------------------------------------------------------- rows and errors
def test_evaluation_rows_and_four_errors_with_two_versions(contract: DataContract) -> None:
    month = aligned("2024-04", contract)
    requests = to_requests(month.requests)
    n = len(requests)
    versions = ["3" if i < n // 2 else "4" for i in range(n)]
    preds = [10.0 if v == "3" else 20.0 for v in versions]
    from mlops_framework.monitoring.predictions import parse_record

    log = pd.DataFrame(
        [
            parse_record(
                json.dumps(
                    {
                        "ts": "t",
                        "request_id": f"r{i}",
                        "trip_index": 0,
                        "inputs": r,
                        "prediction": p,
                        "model_version": v,
                        "traffic_class": "live",
                    }
                ),
                r["pickup_datetime"][:10],
            )
            for i, (r, v, p) in enumerate(zip(requests, versions, preds, strict=True))
        ]
    )
    rows, online = an.evaluation_rows(log, month.table)
    assert len(rows) == online["matched"] == n
    assert an.repeated_keys(log, month.table)["log_records_beyond_labels"] == 0
    # The same 5 trips sent once more (a resumed request): paired once, E unchanged.
    again = log.iloc[:5].assign(ts="u", request_id=[f"x{i}" for i in range(5)])
    doubled = pd.concat([log, again], ignore_index=True)
    _, online2 = an.evaluation_rows(doubled, month.table)
    assert online2["matched"] == n
    assert online2["mae"] == online["mae"]
    assert online2["unmatched_log"] == online["unmatched_log"] + 5
    repeats = an.repeated_keys(doubled, month.table)
    assert repeats["log_records_beyond_labels"] == 5
    assert repeats["log_records_repeated_key"] >= 10
    assert repeats["label_rows_repeated_key"] >= 5
    y = rows[TARGET].to_numpy()
    fits = {"3": fake_fit("3", b0=5.0, b=70.0), "4": fake_fit("4", b0=0.0, b=30.0)}
    values = an.month_errors(rows, fits, Const(0.5), CLIP)
    v3 = (rows["model_version"] == "3").to_numpy()
    assert values["rows_by_version"] == {"3": n // 2, "4": n - n // 2}
    assert values["E"] == pytest.approx(np.mean(np.abs(np.where(v3, 10.0, 20.0) - y)))
    assert values["E_B"] == pytest.approx(np.mean(np.abs(np.where(v3, 5.0, 1.0) - y)))
    assert values["E_b"] == pytest.approx(np.mean(np.abs(np.where(v3, 60.0, 30.0) - y)))
    assert values["E_0"] == pytest.approx(np.mean(np.abs(1.0 - y)))
    # A version that cannot be used leaves E_B and E_b of the month empty.
    fits["4"] = an.ReproductionError("version 4: mismatch")
    partial = an.month_errors(rows, fits, Const(0.5), CLIP)
    assert partial["E_B"] is None
    assert partial["E_b"] is None
    assert partial["unreproduced_versions"] == ["4"]
    assert partial["E_0"] == values["E_0"]


def test_cut_off_month_is_left_out(
    tmp_path: Path, contract: DataContract, training_config: TrainingConfig
) -> None:
    tables, versions = {}, []
    collected = collected_folder(
        tmp_path / "run",
        versions=[{"version": "3", "run_id": "m3", "tags": {}}],
        runs=[
            {
                "run_id": "m3",
                "tags": {"batch": "2024-03", "seed": "1"},
                "metrics": {"val_mae": 1.0},
            },
            # a training of the cut-off month April (started after the end of March)
            {
                "run_id": "m4",
                "tags": {"role": "challenger"},
                "metrics": {},
                "start_time": "2026-12-09T11:00:00+00:00",
            },
        ],
        dag_runs=[
            {"dag_id": "training", "run_id": "t-mar", "state": "failed"},
            {"dag_id": "training", "run_id": "t-apr", "state": "success"},
            {"dag_id": "promotion", "run_id": "p-apr", "state": "success"},
            # started by hand after the end of March, not in the driver's record
            {
                "dag_id": "promotion",
                "run_id": "p-late",
                "state": "success",
                "start_date": "2026-12-09T10:30:00Z",
            },
        ],
        tasks=[
            {
                "dag_id": "promotion",
                "run_id": run_id,
                "tasks": [
                    task(
                        "wait_merge", result={"merged": True, "merged_at": "2026-12-09T11:00:00Z"}
                    ),
                    task("wait_rollout", end="2026-12-09T11:05:00Z"),
                    task("finalize"),
                ],
            }
            for run_id in ("p-apr", "p-late")
        ],
    )
    for month, seed in (("2024-03", 1), ("2024-04", 2)):
        a = aligned(month, contract, n=200, seed=seed)
        tables[month] = a.table
        reqs = to_requests(a.requests)
        versions = ["3"] * len(reqs)
        write_log(collected, a.table, reqs, versions, [12.0] * len(reqs), seq=seed)
    run = replay_folder(
        tmp_path / "run",
        ["2024-03", "2024-04"],
        ["2024-03/day-01", "2024-03/ingest", "2024-04/day-01"],
        runs=[
            {"dag_id": "training", "run_id": "t-mar", "step": "2024-03/ingest"},
            {"dag_id": "training", "run_id": "t-apr", "step": "2024-04/day-01"},
            {"dag_id": "promotion", "run_id": "p-apr", "step": "2024-04/day-01"},
        ],
        timeline=[
            {
                "step": "2024-03/ingest",
                "status": "done",
                "finished_utc": "2026-12-09T10:00:00+00:00",
            }
        ],
    )
    analysis = an.Analysis(
        run=an.ReplayRun.load(run),
        collected=an.Collected.load(collected),
        labels=tables.__getitem__,
        label_info=dict,
        models=FakeModels({"3": fake_fit("3", 5.0, 9.0)}),
        clip=CLIP,
        prediction_prefix=PREFIX,
        config=training_config,
    )
    result = analysis.compute()
    assert result["months"] == ["2024-03"]
    assert result["months_cut_off"] == ["2024-04"]
    assert [r["month"] for r in result["monthly"]] == ["2024-03"]
    assert result["monthly"][0]["rows"] == len(tables["2024-03"])
    # The training run of the cut-off month is not in PR11; the failed one of March is.
    pr11 = result["requirements"]["PR11"]
    assert [r["run_id"] for r in pr11["runs"]] == ["t-mar"]
    assert pr11["share"] == 0.0
    # Left out and listed: the runs of April, and the run started after the end of March.
    assert pr11["time_window"] == {
        "since": "2026-12-09T08:00:00+00:00",
        "until": "2026-12-09T10:00:00+00:00",
    }
    assert [(e["run_id"], e["reason"]) for e in pr11["excluded_runs"]] == [
        ("t-apr", an.MONTH_CUT_OFF),
        ("p-apr", an.MONTH_CUT_OFF),
        ("p-late", an.OUTSIDE_WINDOW),
    ]
    assert pr11["excluded_counts"] == {an.MONTH_CUT_OFF: 2, an.OUTSIDE_WINDOW: 1}
    # PR5 and PR12 leave the cut-off month out too.
    assert result["requirements"]["PR5"]["values"] == []
    assert result["requirements"]["PR5"]["excluded_counts"] == {
        an.MONTH_CUT_OFF: 1,
        an.OUTSIDE_WINDOW: 1,
    }
    assert result["requirements"]["PR12"]["runs"] == 0
    assert result["requirements"]["PR12"]["runs_outside_replay"] == 1
    out = run / "analysis-x"
    analysis.write(out, result, {"files": {}})
    monthly = (out / "monthly.csv").read_text(encoding="utf-8").splitlines()
    assert len(monthly) == 2
    assert monthly[1].startswith("2024-03,")
    assert "Cut off by the end of the replay (left out): 2024-04" in (
        out / "analysis.md"
    ).read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        analysis.write(out, result, {})
    # Online slices of the loop and of L0 with the framework's definitions (training config).
    slices = pd.read_csv(out / "slices.csv", dtype={"slice_value": str}, keep_default_na=False)
    assert list(slices.columns) == list(an.SLICE_COLUMNS)
    assert set(slices["month"]) == {"2024-03"}
    assert set(slices["series"]) == {"loop", "l0"}
    assert set(slices["slice_kind"]) == set(training_config.evaluation.slices)
    table = tables["2024-03"]
    loop = slices[(slices["series"] == "loop") & (slices["slice_kind"] == "hour_band")]
    assert loop["rows"].sum() == len(table)
    for row in loop.itertuples():
        part = table[table["hour_band"].astype(str) == row.slice_value]
        assert row.mae == pytest.approx(np.mean(np.abs(12.0 - part[TARGET])))
        assert row.eligible == (row.rows >= training_config.evaluation.min_slice_size)
    l0 = slices[slices["series"] == "l0"]
    assert l0["mae"].tolist() == pytest.approx(
        [
            np.mean(np.abs(1.0 - table[table[r.slice_kind].astype(str) == r.slice_value][TARGET]))
            for r in l0.itertuples()
        ]
    )
    assert "Online slices computed by the analysis" in (out / "analysis.md").read_text(
        encoding="utf-8"
    )


# --------------------------------------------------------------------------- requirements
def test_pr11_classification(tmp_path: Path) -> None:
    assert an.classify_run("ingestion", "success", []) == "success"
    quarantined = [task("validate_contract"), task("quarantine_and_alert", "failed")]
    assert an.classify_run("ingestion", "failed", quarantined) == "failed_as_designed"
    rolled_back = [
        task("wait_rollout", result={"result": "aborted"}),
        task("revert"),
        task("release_failed", "failed"),
    ]
    assert an.classify_run("promotion", "failed", rolled_back) == "failed_as_designed"
    timed_out = [task("wait_rollout", "failed"), task("revert"), task("release_failed", "failed")]
    assert an.classify_run("promotion", "failed", timed_out) == "failed"
    checks_failed = [
        task("wait_merge", result={"merged": False, "reason": "checks_failed"}),
        task("not_merged", "failed"),
    ]
    assert an.classify_run("promotion", "failed", checks_failed) == "failed"
    fault = [task("train_lightgbm", "failed"), task("quality_gate", "upstream_failed")]
    assert an.classify_run("training", "failed", fault) == "failed"
    assert an.classify_run("monitoring", "running", []) == "not_final"

    runs = [
        {"dag_id": "ingestion", "run_id": "i1", "state": "success"},
        {"dag_id": "ingestion", "run_id": "i2", "state": "failed"},
        {"dag_id": "promotion", "run_id": "p1", "state": "failed"},
        {"dag_id": "training", "run_id": "t1", "state": "failed"},
        {"dag_id": "promotion", "run_id": "p2", "state": "failed"},
        {"dag_id": "platform_smoke", "run_id": "s1", "state": "failed"},
    ]
    tasks = [
        {"dag_id": "ingestion", "run_id": "i2", "tasks": quarantined},
        {"dag_id": "promotion", "run_id": "p1", "tasks": rolled_back},
        {"dag_id": "training", "run_id": "t1", "tasks": fault},
        {"dag_id": "promotion", "run_id": "p2", "tasks": checks_failed},
    ]
    collected = an.Collected.load(collected_folder(tmp_path, dag_runs=runs, tasks=tasks))
    run = an.ReplayRun.load(
        replay_folder(
            tmp_path / "replay",
            ["2024-01"],
            ["2024-01/ingest"],
            timeline=[{"step": "2024-01/day-03", "status": "stopped", "finished_utc": "x"}],
        )
    )
    out = an.pr11(collected, run, ["2024-01"])
    assert out["final_runs"] == 5
    assert out["without_manual_help"] == 3
    assert out["share"] == 0.6
    assert out["met"] is False
    assert [(r["run_id"], r["failed_tasks"], r["reason"]) for r in out["failed_runs"]] == [
        ("t1", ["train_lightgbm"], None),
        ("p2", ["not_merged"], "not_merged: checks_failed"),
    ]
    assert out["by_dag_and_state"]["ingestion"] == {"success": 1, "failed": 1}
    assert len(out["manual_interventions"]) == 1


def test_runs_outside_the_driver_record_are_listed_apart(tmp_path: Path) -> None:
    """A8: runs the driver did not record are counted only inside the time window."""
    promoted = [
        task("wait_merge", result={"merged": True, "merged_at": "2026-12-09T09:10:00Z"}),
        task("wait_rollout", end="2026-12-09T09:20:00Z"),
        task("finalize"),
    ]

    def dag_run(dag_id: str, run_id: str, start: str | None, **extra: Any) -> dict[str, Any]:
        return {
            "dag_id": dag_id,
            "run_id": run_id,
            "state": "success",
            "start_date": start,
            **extra,
        }

    runs = [
        dag_run("ingestion", "i-jan", "2026-12-09T09:00:00Z"),  # in the record (January)
        dag_run("promotion", "p-hand", "2026-12-09T09:05:00Z"),  # by hand, inside the window
        dag_run("monitoring", "m-old", "2026-12-09T07:00:00Z"),  # before the replay started
        dag_run("promotion", "p-after", "2026-12-09T13:00:00Z"),  # after the end of the replay
        # the driver's own run of February, started before it was stopped, never recorded
        dag_run("monitoring", "m-pending", "2026-12-09T11:50:00Z"),
        # queued, never started: placed by the time it was due
        dag_run("training", "t-queued", None, run_after="2026-12-09T12:30:00Z", state="queued"),
    ]
    tasks = [{"dag_id": "promotion", "run_id": r, "tasks": promoted} for r in ("p-hand", "p-after")]
    collected = an.Collected.load(collected_folder(tmp_path, dag_runs=runs, tasks=tasks))
    folder = replay_folder(
        tmp_path / "replay",
        ["2024-01", "2024-02"],
        ["2024-01/ingest"],
        runs=[{"dag_id": "ingestion", "run_id": "i-jan", "step": "2024-01/ingest"}],
    )
    state = json.loads((folder / "state.json").read_text(encoding="utf-8"))
    state["pending"] = {"step": "2024-02/03/monitor", "dag_id": "monitoring", "run_id": "m-pending"}
    (folder / "state.json").write_text(json.dumps(state), encoding="utf-8")
    run = an.ReplayRun.load(folder)
    since, until = an.parse_time("2026-12-09T08:00:00Z"), an.parse_time("2026-12-09T12:00:00Z")

    out = an.pr11(collected, run, ["2024-01"], since, until)
    assert [(r["run_id"], r["month"], r["in_driver_record"]) for r in out["runs"]] == [
        ("i-jan", "2024-01", True),
        ("p-hand", "not recorded by the driver", False),
    ]
    assert out["final_runs"] == 2
    assert [(e["run_id"], e["reason"]) for e in out["excluded_runs"]] == [
        ("m-old", an.OUTSIDE_WINDOW),
        ("p-after", an.OUTSIDE_WINDOW),
        ("m-pending", an.MONTH_CUT_OFF),
        ("t-queued", an.OUTSIDE_WINDOW),
    ]
    assert out["excluded_runs"][2]["month"] == "2024-02"
    assert out["excluded_counts"] == {an.OUTSIDE_WINDOW: 3, an.MONTH_CUT_OFF: 1}
    assert out["not_in_driver_record"] == {
        "runs": ["p-hand"],
        "final_runs": 1,
        "without_manual_help": 1,
    }
    assert out["driver_record_only"] == {
        "final_runs": 1,
        "without_manual_help": 1,
        "share": 1.0,
        "met": True,
    }
    assert out["time_window"] == {
        "since": "2026-12-09T08:00:00+00:00",
        "until": "2026-12-09T12:00:00+00:00",
    }
    p5, p6 = an.pr5_pr6(collected, run, ["2024-01"], since, until)
    assert [(v["run_id"], v["minutes"], v["in_driver_record"]) for v in p5["values"]] == [
        ("p-hand", 10.0, False)
    ]
    assert [(e["run_id"], e["reason"]) for e in p5["excluded_runs"]] == [
        ("p-after", an.OUTSIDE_WINDOW)
    ]
    assert p6["excluded_counts"] == {an.OUTSIDE_WINDOW: 1}
    # Without a time window (the call of earlier versions) nothing is left out by time.
    assert [r["run_id"] for r in an.pr11(collected, run, ["2024-01"])["runs"]] == [
        "i-jan",
        "p-hand",
        "m-old",
        "p-after",
        "t-queued",
    ]


def test_pr4_records_a_deferred_training(tmp_path: Path) -> None:
    """A6: the training of the ingestion skipped; a monitoring run trained the batch later."""

    def ingestion(run_id: str, month: str, start: str, end: str) -> dict[str, Any]:
        return {
            "dag_id": "ingestion",
            "run_id": run_id,
            "state": "success",
            "start_date": start,
            "end_date": end,
            "conf": {"month": month},
        }

    def training(run_id: str, start: str, end: str, **extra: Any) -> dict[str, Any]:
        return {
            "dag_id": "training",
            "run_id": run_id,
            "state": "success",
            "start_date": start,
            "end_date": end,
            **extra,
        }

    def decided(batch: str, decision: str, trigger: str, reasons: list[str]) -> list[dict]:
        return [
            task("resolve_batch", result={"batch": batch, "trigger": trigger}),
            task("decide_retrain", result={"decision": decision, "reasons": reasons}),
        ]

    asset = {"run_type": "asset_triggered", "triggered_by": "asset"}
    runs = [
        ingestion("i-jan", "2024-01", "2026-12-09T10:00:00Z", "2026-12-09T10:00:30Z"),
        training("t-jan-skip", "2026-12-09T10:00:40Z", "2026-12-09T10:00:55Z", **asset),
        training(
            "t-jan-drift",
            "2026-12-09T11:00:00Z",
            "2026-12-09T11:07:00Z",
            run_type="operator_triggered",
            triggered_by="operator",
            conf={"batch": "2024-01", "reason": "drift"},
        ),
        ingestion("i-feb", "2024-02", "2026-12-09T12:00:00Z", "2026-12-09T12:00:20Z"),
        training("t-feb", "2026-12-09T12:00:30Z", "2026-12-09T12:06:00Z", **asset),
        ingestion("i-mar", "2024-03", "2026-12-09T13:00:00Z", "2026-12-09T13:00:25Z"),
        training("t-mar-skip", "2026-12-09T13:00:35Z", "2026-12-09T13:00:50Z", **asset),
    ]
    tasks = [
        {
            "dag_id": "training",
            "run_id": "t-jan-skip",
            "tasks": [
                *decided("2024-01", "skip", "asset:validated-batch", ["no_condition"]),
                task("skip_and_log"),
                task("quality_gate", "skipped"),
                task("register_challenger", "skipped"),
            ],
        },
        {
            "dag_id": "training",
            "run_id": "t-jan-drift",
            "tasks": [
                *decided("2024-01", "retrain", "drift", ["drift"]),
                task("quality_gate", end="2026-12-09T11:06:00Z", result={"verdict": "reject"}),
                task(
                    "register_challenger",
                    end="2026-12-09T11:06:30Z",
                    result={"registered_version": None},
                ),
            ],
        },
        {
            "dag_id": "training",
            "run_id": "t-feb",
            "tasks": [
                *decided("2024-02", "retrain", "asset:validated-batch", ["drift"]),
                task("quality_gate", end="2026-12-09T12:05:00Z", result={"verdict": "pass"}),
                task(
                    "register_challenger",
                    end="2026-12-09T12:05:30Z",
                    result={"registered_version": 2},
                ),
            ],
        },
        {
            "dag_id": "training",
            "run_id": "t-mar-skip",
            "tasks": [
                *decided("2024-03", "skip", "asset:validated-batch", ["cooldown"]),
                task("skip_and_log"),
            ],
        },
    ]
    collected = an.Collected.load(collected_folder(tmp_path, dag_runs=runs, tasks=tasks))
    out = an.pr4(collected, ["2024-01", "2024-02", "2024-03"])
    jan, feb, mar = out["values"]
    # The measured value keeps its meaning: none for January and March.
    assert [(v["month"], v["training_run_id"], v["minutes"]) for v in out["values"]] == [
        ("2024-01", "t-jan-skip", None),
        ("2024-02", "t-feb", 5.5),
        ("2024-03", "t-mar-skip", None),
    ]
    assert out["measured"] == 1
    assert out["paths"] == {"deferred": 1, "direct": 1, "skipped": 1}
    assert (jan["ingestion_end"], jan["ingestion_seconds"]) == ("2026-12-09T10:00:30Z", 30.0)
    direct = jan["direct_training"]
    assert (direct["decision"], direct["outcome"], direct["triggered_by"]) == (
        "skip",
        "skipped",
        "asset",
    )
    assert (direct["start"], direct["end"], direct["seconds"]) == (
        "2026-12-09T10:00:40Z",
        "2026-12-09T10:00:55Z",
        15.0,
    )
    assert direct["decision_reasons"] == ["no_condition"]
    later = jan["deferred_training"]
    assert later == {
        "run_id": "t-jan-drift",
        "run_type": "operator_triggered",
        "triggered_by": "operator",
        "trigger": "drift",
        "state": "success",
        "start": "2026-12-09T11:00:00Z",
        "end": "2026-12-09T11:07:00Z",
        "seconds": 420.0,
        "decision": "retrain",
        "decision_reasons": ["drift"],
        "outcome": "gate_verdict",
        "outcome_task": "quality_gate",
        "outcome_utc": "2026-12-09T11:06:00Z",
        "gate_verdict": "reject",
        "registered_version": None,
    }
    assert jan["path"] == "deferred"
    assert jan["deferred_sum_seconds"] == 450.0
    assert jan["deferred_sum_minutes"] == 7.5
    assert feb["path"] == "direct"
    assert feb["deferred_training"] is None
    assert feb["deferred_sum_seconds"] is None
    assert (feb["direct_training"]["outcome"], feb["direct_training"]["registered_version"]) == (
        "registered",
        2,
    )
    assert feb["direct_training"]["outcome_utc"] == "2026-12-09T12:05:30Z"
    assert mar["path"] == "skipped"
    assert mar["deferred_training"] is None


def test_pr4_pr5_pr6_from_run_records(tmp_path: Path) -> None:
    runs = [
        {
            "dag_id": "ingestion",
            "run_id": "i1",
            "state": "success",
            "start_date": "2026-12-09T10:00:00Z",
            "conf": {"month": "2024-01"},
        },
        {
            "dag_id": "ingestion",
            "run_id": "i2",
            "state": "success",
            "start_date": "2026-12-09T12:00:00Z",
            "conf": {"month": "2024-02"},
        },
        {
            "dag_id": "training",
            "run_id": "t1",
            "state": "success",
            "start_date": "2026-12-09T10:05:00Z",
        },
        {
            "dag_id": "training",
            "run_id": "t2",
            "state": "success",
            "start_date": "2026-12-09T12:03:00Z",
        },
        {"dag_id": "promotion", "run_id": "p1", "state": "success", "conf": {"version": "3"}},
        {"dag_id": "promotion", "run_id": "p2", "state": "failed", "conf": {"version": "4"}},
    ]
    tasks = [
        {
            "dag_id": "training",
            "run_id": "t1",
            "tasks": [
                task("resolve_batch", result={"batch": "2024-01"}),
                # A rejection as in the real DAG: both tasks succeed, no registered version.
                task("quality_gate", end="2026-12-09T10:20:00Z", result={"verdict": "reject"}),
                task(
                    "register_challenger",
                    end="2026-12-09T10:24:00Z",
                    result={"registered_version": None},
                ),
            ],
        },
        {
            "dag_id": "training",
            "run_id": "t2",
            "tasks": [
                task("resolve_batch", result={"batch": "2024-02"}),
                task("quality_gate", end="2026-12-09T12:30:00Z"),
                task(
                    "register_challenger",
                    end="2026-12-09T12:42:00Z",
                    result={"registered_version": 3},
                ),
            ],
        },
        {
            "dag_id": "promotion",
            "run_id": "p1",
            "tasks": [
                task("open_pull_request", result={"pr": 40, "status": "opened"}),
                task("wait_merge", result={"merged": True, "merged_at": "2026-12-09T13:00:00Z"}),
                task("wait_rollout", end="2026-12-09T13:12:30Z", result={"result": "healthy"}),
                task("finalize"),
            ],
        },
        {
            "dag_id": "promotion",
            "run_id": "p2",
            "tasks": [
                task("open_pull_request", result={"pr": 41}),
                task("wait_merge", result={"merged": True, "merged_at": None}),
                task(
                    "wait_rollout",
                    end="2026-12-09T15:10:00Z",
                    result={
                        "result": "aborted",
                        "timeline": [
                            {"t": "2026-12-09T15:08:00Z", "aborted": False},
                            {"t": "2026-12-09T15:09:30Z", "aborted": True},
                        ],
                    },
                ),
                task("revert", start="2026-12-09T15:10:05Z", end="2026-12-09T15:11:45Z"),
            ],
        },
    ]
    folder = collected_folder(tmp_path, dag_runs=runs, tasks=tasks)
    (folder / "cluster").mkdir()

    def event(t: str, kind: str, name: str, reason: str, message: str, count: int = 1) -> dict:
        return {
            "reason": reason,
            "message": message,
            "count": count,
            "firstTimestamp": t,
            "lastTimestamp": t,
            "eventTime": None,
            "object": {"kind": kind, "namespace": "serving", "name": name},
        }

    events = [
        event(
            "2026-12-09T15:00:00Z",
            "Rollout",
            "model-api",
            "RolloutAborted",
            "Rollout aborted update to revision 3: an older abort",
        ),
        event(
            "2026-12-09T15:09:20Z",
            "Rollout",
            "model-api",
            "RolloutAborted",
            'Rollout aborted update to revision 5: Metric "error-rate" assessed Failed',
        ),
        event(
            "2026-12-09T15:09:25Z",
            "ReplicaSet",
            "model-api-new",
            "SuccessfulDelete",
            "Deleted pod: model-api-new-a",
        ),
        event(
            "2026-12-09T15:09:31Z",
            "ReplicaSet",
            "model-api-new",
            "SuccessfulDelete",
            "Deleted pod: model-api-new-b",
        ),
        event(
            "2026-12-09T15:09:40Z",
            "ReplicaSet",
            "model-api-old",
            "SuccessfulDelete",
            "Deleted pod: model-api-old-c",
        ),
    ]

    def rs(name: str, version: str, replicas: int) -> dict:
        return {
            "metadata": {
                "name": name,
                "labels": {an.VERSION_LABEL: version},
                "creationTimestamp": "2026-12-09T15:05:00Z",
                "owners": [{"kind": "Rollout", "name": "model-api"}],
            },
            "status": {"replicas": replicas},
        }

    (folder / "cluster" / "events-serving.json").write_text(
        json.dumps({"kind": "event", "items": events}), encoding="utf-8"
    )
    (folder / "cluster" / "replicasets-serving.json").write_text(
        json.dumps({"items": [rs("model-api-new", "4", 0), rs("model-api-old", "3", 4)]}),
        encoding="utf-8",
    )
    collected = an.Collected.load(folder)
    p4 = an.pr4(collected, ["2024-01", "2024-02"])
    assert [(v["month"], v["end_task"], v["minutes"]) for v in p4["values"]] == [
        ("2024-01", "quality_gate", 20.0),
        ("2024-02", "register_challenger", 42.0),
    ]
    assert p4["met_all"] is False
    assert p4["max_minutes"] == 42.0
    run = an.ReplayRun.load(replay_folder(tmp_path / "replay", ["2024-01"], ["2024-01/ingest"]))
    p5, p6 = an.pr5_pr6(collected, run, ["2024-01"])
    assert [(v["run_id"], v["minutes"], v["met"]) for v in p5["values"]] == [("p1", 12.5, True)]
    rb = p6["values"][0]
    assert rb["abort_observed_utc"] == "2026-12-09T15:09:30Z"
    assert rb["git_revert_seconds"] == 100.0
    assert rb["abort_event_utc"] == "2026-12-09T15:09:20+00:00"
    assert rb["aborted_revision"] == "5"
    assert rb["canary_replicaset"] == "model-api-new"
    assert rb["canary_last_pod_deleted_utc"] == "2026-12-09T15:09:31+00:00"
    assert rb["abort_to_stable_seconds"] == 11.0
    assert p6["met_all"] is True


def test_abort_to_stable_reasons() -> None:
    t = an.parse_time
    assert (
        an.abort_to_stable([], [], "4", None, t("2026-12-09T15:00:00Z"))["abort_to_stable_reason"]
        == "no collected events of the namespace serving"
    )
    abort = {
        "reason": "RolloutAborted",
        "firstTimestamp": "2026-12-09T15:00:00Z",
        "message": "Rollout aborted update to revision 2",
        "object": {"kind": "Rollout"},
    }
    late = an.abort_to_stable([abort], [], "4", None, t("2026-12-09T14:00:00Z"))
    assert late["abort_to_stable_reason"].startswith("no RolloutAborted event")
    no_rs = an.abort_to_stable([abort], [], "4", None, t("2026-12-09T15:00:05Z"))
    assert no_rs["abort_to_stable_reason"] == (
        "no collected ReplicaSet of the Rollout labelled with version 4"
    )
    canary = {
        "metadata": {
            "name": "c",
            "labels": {an.VERSION_LABEL: "4"},
            "creationTimestamp": "2026-12-09T14:59:00Z",
            "owners": [{"kind": "Rollout"}],
        },
        "status": {"replicas": 0},
    }
    combined = {
        "reason": "SuccessfulDelete",
        "firstTimestamp": "2026-12-09T15:00:09Z",
        "count": 2,
        "object": {"kind": "ReplicaSet", "name": "c"},
    }
    out = an.abort_to_stable([abort, combined], [canary], "4", None, t("2026-12-09T15:00:05Z"))
    assert out["abort_to_stable_seconds"] is None
    assert "combined by Kubernetes" in out["abort_to_stable_reason"]


def test_pr12_cost_records(tmp_path: Path) -> None:
    cost = {"cost_cpu_time_s": 10.0, "cost_peak_rss_mb": 500.0, "cost_energy_kwh": 0.001}
    runs = [
        {
            "run_id": "a",
            "tags": {"role": "challenger"},
            "metrics": cost,
            "start_time": "2026-12-09T09:00:00+00:00",
        },
        {
            "run_id": "b",
            "tags": {"monitoring": "drift"},
            "metrics": cost,
            "start_time": "2026-12-09T09:10:00+00:00",
        },
        {
            "run_id": "c",
            "tags": {"monitoring": "performance"},
            "metrics": {"cost_cpu_time_s": 2.0},
            "start_time": "2026-12-09T09:20:00+00:00",
        },
        {
            "run_id": "d",
            "tags": {"role": "comparison"},
            "metrics": {},
            "start_time": "2026-12-09T09:00:00+00:00",
        },
        {
            "run_id": "e",
            "tags": {"role": "challenger"},
            "metrics": cost,
            "start_time": "2026-12-08T09:00:00+00:00",
        },
    ]
    collected = an.Collected.load(collected_folder(tmp_path, runs=runs))
    out = an.pr12(collected, an.parse_time("2026-12-09T08:00:00Z"), None)
    assert out["runs"] == 3
    assert out["with_cost"] == 2
    assert out["share"] == pytest.approx(2 / 3)
    assert out["met"] is False
    assert out["cpu_time_s_sum"] == 22.0
    assert out["energy_kwh_sum"] == pytest.approx(0.002)
    assert out["runs_outside_replay"] == 1
    assert out["by_kind"]["training"] == {
        "runs": 1,
        "with_cost": 1,
        "cpu_time_s": 10.0,
        "energy_kwh": 0.001,
    }


def test_collected_folder_needs_models_and_predictions(tmp_path: Path) -> None:
    with pytest.raises(an.AnalysisError, match="--keep-models"):
        an.Collected.load(collected_folder(tmp_path / "a", keep_models=False))
    with pytest.raises(an.AnalysisError, match="no collected"):
        an.Collected.newest(tmp_path / "b")
    with pytest.raises(an.AnalysisError, match="not a replay folder"):
        an.ReplayRun.load(tmp_path)


# --------------------------------------------------------------------------- collected models
@pytest.fixture
def trained(
    make_context: Callable[..., HarnessContext], tiny_training: TrainingConfig, tmp_path: Path
) -> SimpleNamespace:
    """Variant (a), variant (b) and B0 of batch 2024-04 (window 2024-01..03), seed 1."""
    ctx = make_context()
    plan = plan_batch("2024-04", tiny_training)
    frames = load_months(ctx.store, plan.months_used)
    validation = frames[plan.validation_month]
    out = SimpleNamespace(ctx=ctx, plan=plan, frames=frames, validation=validation)
    for v in ("a", "b"):
        fitted = fit_variant(plan, frames, tiny_training, 1, v)
        setattr(out, v, fitted.predictor)
        setattr(
            out,
            f"mae_{v}",
            evaluate_predictions(
                validation, fitted.predictor.predict(validation), tiny_training
            ).mae,
        )
    base = fit_baseline(plan, frames, tiny_training)
    out.b0, out.mae_b0 = base.b0, base.metrics.mae
    return out


def model_folder(
    collected: Path, version: str, trained: SimpleNamespace, *, b0_table: bool = True
) -> None:
    folder = collected / "mlflow" / "models" / f"v{version}"
    variants = {}
    for v in ("a", "b"):
        paths = getattr(trained, v).save(folder / v)
        variants[v] = {
            "model_uri": f"models:/m-{v}{version}",
            "booster_sha256": model_text_sha256(paths["booster"]),
        }
    (folder / "stage_fit.json").write_text(json.dumps({"variants": variants}), encoding="utf-8")
    if b0_table:
        (folder / "b0").mkdir()
        trained.b0.to_frame().to_parquet(folder / "b0" / "b0_table.parquet", index=False)


def version_records(version: str, trained: SimpleNamespace, **override: float) -> tuple:
    metrics = {
        "val_mae": trained.mae_a,
        "b0_val_mae": trained.mae_b0,
        "variant_b_val_mae": trained.mae_b,
        **override,
    }
    run = {
        "run_id": f"run{version}",
        "tags": {"batch": "2024-04", "seed": "1", "validation_month": "2024-04"},
        "metrics": metrics,
    }
    return {"version": version, "run_id": f"run{version}", "tags": {}}, run


def models_for(collected: Path, trained: SimpleNamespace, tiny: TrainingConfig) -> Any:
    loaded = an.Collected.load(collected)
    return an.CollectedModels(loaded, an.version_infos(loaded), trained.frames_by_name, tiny)


def test_collected_models_pass_the_checks(
    trained: SimpleNamespace, tiny_training: TrainingConfig, tmp_path: Path
) -> None:
    trained.frames_by_name = {str(m): f for m, f in trained.frames.items()}.__getitem__
    v, r = version_records("2", trained)
    collected = collected_folder(tmp_path / "run", versions=[v], runs=[r])
    model_folder(collected, "2", trained, b0_table=False)
    models = models_for(collected, trained, tiny_training)
    fit = models.serving_fit(an.version_infos(models.collected)["2"])
    assert fit.checks["val_mae_a"]["scored"] == trained.mae_a
    assert fit.checks["val_mae_b0"]["scored"] == trained.mae_b0
    assert fit.checks["b0_source"].startswith("fitted again")
    np.testing.assert_array_equal(
        fit.b.predict(trained.validation), trained.b.predict(trained.validation)
    )


def test_a_version_that_fails_a_check_is_not_used(
    trained: SimpleNamespace, tiny_training: TrainingConfig, tmp_path: Path
) -> None:
    trained.frames_by_name = {str(m): f for m, f in trained.frames.items()}.__getitem__
    v, r = version_records("2", trained, val_mae=trained.mae_a + 1e-9)
    collected = collected_folder(tmp_path / "run", versions=[v], runs=[r])
    model_folder(collected, "2", trained)
    models = models_for(collected, trained, tiny_training)
    with pytest.raises(an.ReproductionError, match="version 2: a scored on 2024-04 gives MAE"):
        models.serving_fit(an.version_infos(models.collected)["2"])
    # A booster that is not the logged one stops the version before any scoring.
    booster = collected / "mlflow" / "models" / "v2" / "b" / "booster.txt"
    booster.write_text(booster.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(an.ReproductionError, match=r"booster of variant \(b\)"):
        models.serving_fit(an.version_infos(models.collected)["2"])


def test_a_version_within_the_tolerance_is_used(
    trained: SimpleNamespace, tiny_training: TrainingConfig, tmp_path: Path
) -> None:
    """A7: a logged MAE one float step away (Linux-trained, scored on Windows) is used."""
    trained.frames_by_name = {str(m): f for m, f in trained.frames.items()}.__getitem__
    logged = math.nextafter(trained.mae_a, math.inf)
    v, r = version_records("2", trained, val_mae=logged)
    collected = collected_folder(tmp_path / "run", versions=[v], runs=[r])
    model_folder(collected, "2", trained)
    models = models_for(collected, trained, tiny_training)
    fit = models.serving_fit(an.version_infos(models.collected)["2"])
    assert fit.checks["reproduction"] == "within_tolerance"
    assert fit.checks["reproduction_rel_tol"] == 1e-12
    check = fit.checks["val_mae_a"]
    assert (check["scored"], check["logged"]) == (trained.mae_a, logged)
    assert check["difference"] == trained.mae_a - logged
    assert 0 < check["relative_difference"] <= 1e-12
    assert check["reproduction"] == "within_tolerance"
    assert fit.checks["val_mae_b"]["reproduction"] == "exact"
    assert fit.checks["val_mae_b"]["difference"] == 0.0
    text = an._reproduction_text({**fit.checks, "error": None})
    assert text.startswith("reproduced within a relative difference of 1e-12 (a: scored")
    counts = an.reproduction_counts(
        {"2": {"error": None, **fit.checks}, "3": {"error": None, "reproduction": "exact"}}
        | {"4": {"error": "version 4: mismatch", "reproduction": "not_used"}}
    )
    assert counts == {"exact": 1, "within_tolerance": 1, "not_used": 1}
    # A relative difference above 1e-12 still stops the version.
    v, r = version_records("2", trained, val_mae=trained.mae_a * (1 + 1e-11))
    other = collected_folder(tmp_path / "run2", versions=[v], runs=[r])
    model_folder(other, "2", trained)
    models = models_for(other, trained, tiny_training)
    with pytest.raises(an.ReproductionError, match="version 2: a scored on 2024-04 gives MAE"):
        models.serving_fit(an.version_infos(models.collected)["2"])


def test_reproduction_kind() -> None:
    assert an.reproduction_kind(2.5, 2.5) == "exact"
    assert an.reproduction_kind(2.5, math.nextafter(2.5, 0)) == "within_tolerance"
    assert an.reproduction_kind(2.5, 2.5 * (1 + 2e-12)) is None
    assert an.reproduction_kind(2.5, None) is None
    assert an.reproduction_kind(math.nan, 2.5) is None
    assert an.reproduction_kind(0.0, 0.0) == "exact"
    assert an.reproduction_kind(1e-300, 0.0) is None


def test_end_to_end_command(
    trained: SimpleNamespace,
    tiny_training: TrainingConfig,
    contract: DataContract,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``replay analyse`` on a stored month (hash checks) and a scenario month (shifted file)."""
    ctx = trained.ctx
    data = tmp_path / "data"
    store = ctx.store
    for month in ("2024-01", "2024-02", "2024-03", "2024-04"):
        raw_sha = hashlib.sha256(Path(store.path("raw", raw_key(month))).read_bytes()).hexdigest()
        store.write_json({"source_sha256": raw_sha}, "features", meta_key(month))
    v1, r1 = version_records("1", trained)
    v2, r2 = version_records("2", trained)
    runs = [
        {
            "dag_id": "training",
            "run_id": "t1",
            "state": "success",
            "start_date": "2026-12-09T09:00:00Z",
        },
    ]
    run_dir = tmp_path / "replay"
    collected = collected_folder(run_dir, versions=[v1, v2], runs=[r1, r2], dag_runs=runs)
    model_folder(collected, "1", trained)
    model_folder(collected, "2", trained)
    stores = collected / "stores"
    stores.mkdir()
    lines = ["key,size,last_modified,etag"]
    for month in ("2024-01", "2024-02", "2024-03", "2024-04"):
        raw = Path(store.path("raw", raw_key(month))).read_bytes()
        lines.append(f"{raw_key(month)},{len(raw)},x,{hashlib.md5(raw).hexdigest()}")
    (stores / "raw.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # 2024-04 is the scenario month: the driver kept a "shifted" copy (here: the same file).
    shifted = run_dir / "files" / "green_tripdata_2024-04.parquet"
    shifted.parent.mkdir(parents=True)
    shifted.write_bytes(Path(store.path("raw", raw_key("2024-04"))).read_bytes())
    files = {
        "2024-04": {
            "path": "files/green_tripdata_2024-04.parquet",
            "sha256": hashlib.sha256(shifted.read_bytes()).hexdigest(),
            "scenario": "S1",
        }
    }
    for month, seed in (("2024-03", 3), ("2024-04", 4)):
        a = aligned_from_raw(pd.read_parquet(store.path("raw", raw_key(month))), month, contract)
        reqs = to_requests(a.requests)[:300]
        versions = ["1" if i % 2 else "2" for i in range(len(reqs))]
        write_log(collected, a.table, reqs, versions, [11.0] * len(reqs), seq=seed)
    replay_folder(
        run_dir,
        ["2024-03", "2024-04"],
        ["2024-03/ingest", "2024-04/ingest"],
        runs=[{"dag_id": "training", "run_id": "t1", "step": "2024-03/ingest"}],
        plan={"scenario_month": "2024-04"},
        files=files,
    )
    monkeypatch.setattr(an, "REFERENCE_MAE", trained.mae_a)
    settings = an._settings()
    small = SimpleNamespace(
        contract=settings.contract.model_copy(update={"min_rows": 1000}),  # synthetic months
        training=settings.training,
        serving=settings.serving,
        monitoring=settings.monitoring,
    )
    monkeypatch.setattr(an, "_settings", lambda: small)
    args = SimpleNamespace(run=run_dir, collected=None, data_dir=data)
    assert an.main(args) == 0
    out = next(run_dir.glob("analysis-*"))
    assert sorted(p.name for p in out.iterdir()) == [
        "analysis.md",
        "events.csv",
        "manifest.json",
        "monthly.csv",
        "requirements.json",
        "slices.csv",
        "tests.json",
    ]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["labels"]["2024-03"]["raw_check"].startswith("md5 of the stored raw file")
    assert manifest["labels"]["2024-04"]["source"].startswith("feature table built from")
    assert manifest["serving_fits"]["2"]["error"] is None
    assert manifest["serving_fits"]["2"]["reproduction"] == "exact"
    assert manifest["serving_fit_reproduction"] == {
        "exact": 2,
        "within_tolerance": 0,
        "not_used": 0,
    }
    assert "Reproduced exactly: 2; within a relative difference of 1e-12 (used): 0" in (
        out / "analysis.md"
    ).read_text(encoding="utf-8")
    detail = {r["month"]: r for r in manifest["monthly_detail"]}
    assert detail["2024-03"]["rows"] == 300
    assert detail["2024-04"]["rows_by_version"] == {"1": 150, "2": 150}
    assert detail["2024-04"]["E_b"] is not None
    tests = json.loads((out / "tests.json").read_text(encoding="utf-8"))
    assert tests["tests"]["loop_below_l0"]["cannot_reach_significance"] is True
    stored = store.read_parquet("features", features_key("2024-04"))
    assert detail["2024-04"]["online"]["unmatched_labels"] == len(stored) - 300


def test_loop_events_from_driver_records(tmp_path: Path) -> None:
    gate_fail = {  # the quality_gate result is the gate report itself (real run)
        "verdict": "reject",
        "passed": False,
        "reasons": ["iii"],
        "conditions": [
            {"id": "i", "name": "b0", "verdict": "pass"},
            {"id": "iii", "name": "champion", "verdict": "fail"},
        ],
    }

    def training(run_id: str, step: str, *, registered: str | None, gate: Any) -> dict:
        tasks = {
            t: {"state": "success"}
            for t in ("decide_retrain", "temporal_split", "quality_gate", "register_challenger")
        }
        return {
            "dag_id": "training",
            "run_id": run_id,
            "step": step,
            "state": "success",
            "start_date": f"2026-12-09T0{len(run_id)}:00:00Z",
            "tasks": tasks,
            "results": {
                "decide_retrain": {"batch": "2024-02", "decision": "retrain", "reasons": ["drift"]},
                "check_split": f"ml-{run_id}",
                "quality_gate": gate,
                "register_challenger": {"registered_version": registered},
            },
        }

    runs = [
        training("t1", "2024-02/day-03", registered=None, gate=gate_fail),
        training("t22", "2024-02/day-09", registered="3", gate={"verdict": "pass"}),
        {
            "dag_id": "promotion",
            "run_id": "p1",
            "step": "2024-02/day-10",
            "conf": {"version": 3},
            "tasks": {"finalize": {"state": "success"}},
            "start_date": "2026-12-09T05:00:00Z",
        },
        {
            "dag_id": "promotion",
            "run_id": "p2",
            "step": "2024-02/day-12",
            "conf": {"version": 4},
            "tasks": {"revert": {"state": "success"}},
            "start_date": "2026-12-09T06:00:00Z",
        },
        {"dag_id": "training", "run_id": "t9", "step": "2024-03/day-01", "tasks": {}},
    ]
    mlflow_runs = [
        {
            "run_id": "ml-t1",
            "tags": {
                "batch": "2024-02",
                "gate_verdict": "reject",
                "rejection_reasons": "iii: champion",
            },
        },
        {
            "run_id": "ml-t22",
            "tags": {"batch": "2024-02", "gate_verdict": "pass", "registered_version": "3"},
        },
    ]
    run = an.ReplayRun.load(
        replay_folder(tmp_path / "r", ["2024-02", "2024-03"], ["2024-02/ingest"], runs=runs)
    )
    collected = an.Collected.load(collected_folder(tmp_path / "r", runs=mlflow_runs))
    events = an.loop_events(run, collected, ["2024-02"])
    assert [(e["run_id"], e["event"], e["value"]) for e in events] == [
        ("t1", "retraining_decision", "retrain"),
        ("t1", "training", "2024-02"),
        ("t1", "gate_verdict", "reject"),
        ("t22", "retraining_decision", "retrain"),
        ("t22", "training", "2024-02"),
        ("t22", "gate_verdict", "pass"),
        ("t22", "registered_challenger", "3"),
        ("p1", "promotion", 3),
        ("p2", "rollback", 4),
    ]
    assert events[2]["detail"]["failing_conditions"] == ["iii:champion"]
    assert events[2]["detail"]["rejection_reasons"] == "iii: champion"


def test_gate_failures_of_a_passed_gate_are_empty() -> None:
    passed = {
        "verdict": "pass",
        "passed": True,
        "reasons": ["(i) passed: ..."],
        "conditions": [{"id": "i", "name": "margin", "verdict": "pass"}],
    }
    assert an._gate_failures(passed) == []
    assert an._gate_failures({"passed": False, "reasons": ["(i) FAILED"]}) == ["(i) FAILED"]


def test_data_dir_before_or_after_the_command(tmp_path: Path) -> None:
    from harness.__main__ import _parser

    before = _parser().parse_args(["--data-dir", "d1", "replay", "analyse", "--run", "r"])
    after = _parser().parse_args(["replay", "analyse", "--run", "r", "--data-dir", "d2"])
    assert before.data_dir == Path("d1")
    assert after.data_dir == Path("d2")
    none = _parser().parse_args(["replay", "analyse", "--run", str(tmp_path)])
    assert an.main(none) == 2
