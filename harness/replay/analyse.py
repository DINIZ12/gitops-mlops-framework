"""``python -m harness replay analyse``: offline analysis of a collected replay (M4 brief 7).

Inputs: the driver's result files of a replay folder, its newest ``collected-*`` folder (taken
with ``--keep-predictions`` and ``--keep-models``) and the stored data of the main checkout
(``--data-dir``). The models are the ones the cluster trained, loaded from the collected
folder; nothing is trained. Output: a new folder ``analysis-<UTC stamp>/`` in the replay
folder; nothing else is written. Nothing is tuned.

Definitions (report Section 5, Eq. (14) to (16), Table 21; M4 brief 7):

* Replayed months: months whose month-end step (``<m>/ingest``, which waits for the runs of
  the asset event) is done. Other months of the plan are cut off and left out.
* Evaluation rows of month m: the label rows that the framework's join
  (:func:`mlops_framework.monitoring.performance.online_error`) pairs with a live record of
  the kept prediction log of month m. Labels: the stored feature table of the main checkout
  (unchanged month, checked by file hashes) or the table built from the shifted file the
  driver kept (scenario month).
* ``E_m``: MAE of the served (clipped) predictions on the evaluation rows (Eq. 14).
* ``E_m^B``, ``E_m^b``: MAE of B0 and of variant (b) of the serving fit of each row (the
  training run of the registered version that answered it, loaded from the collected model
  files after the checks of :class:`CollectedModels`), serving clip.
* ``E_m^0``: MAE of variant (a) of registered version 1 (L0, the reference fit), serving clip.
* ``rho_B = 1 - sum E_m / sum E_m^B``, ``rho_L = 1 - sum E_m / sum E_m^0`` (Eq. 15).
* Three one-sided Wilcoxon signed-rank tests with the Holm adjustment (L739).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import math
import re
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Protocol

log = logging.getLogger("harness.replay")

REPO_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_DAGS = ("ingestion", "training", "monitoring", "promotion")
#: Family-wise level of the three tests and the pair count below which the tests are
#: computed but marked "cannot reach significance" (M4 brief 7). The count is of the pairs
#: with a non-zero difference: the test (``zero_method="wilcox"``) drops zero differences.
ALPHA = 0.05
MIN_PAIRS = 6
#: Largest relative difference between a re-computed and a logged validation MAE with which a
#: serving fit is still used (decision of 9 December 2026): the models are trained in the
#: Linux container and scored on the Windows host. Exact equality stays the primary result.
REPRODUCTION_REL_TOL = 1e-12
#: Why a DAG run is listed apart from the figures of PR5, PR6 and PR11.
NOT_IN_RECORD = "not in the driver's record"
MONTH_CUT_OFF = "month cut off"
OUTSIDE_WINDOW = "outside the time window"
#: Targets of the requirements (report Table 21).
PR4_MINUTES = 30.0
PR5_MINUTES = 30.0
PR6_SECONDS = 300.0
PR11_SHARE = 0.95
RHO_B_TARGET = 0.15
#: Metric names of the cost records (docs/training.md, docs/monitoring.md).
COST_CPU = "cost_cpu_time_s"
COST_MEMORY = "cost_peak_rss_mb"
COST_ENERGY = "cost_energy_kwh"
#: Task ids of the DAGs (brief 3.8).
QUARANTINE_TASK = "quarantine_and_alert"
REVERT_TASK = "revert"


class AnalysisError(RuntimeError):
    """The analysis cannot start (missing or inconsistent inputs)."""


class ReproductionError(RuntimeError):
    """A serving fit cannot be reproduced exactly; the analysis stops for that version."""


class LabelError(RuntimeError):
    """The labels of a month cannot be established as the cluster ingested them."""


# --------------------------------------------------------------------------- small helpers
def iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="seconds")


def parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        moment = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def minutes_between(start: Any, end: Any) -> float | None:
    a, b = parse_time(start), parse_time(end)
    return None if a is None or b is None else (b - a).total_seconds() / 60.0


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def month_of(day: str | date) -> str:
    return str(day)[:7]


def next_month(month: str) -> str:
    year, mon = (int(p) for p in month.split("-"))
    return f"{year + 1}-01" if mon == 12 else f"{year}-{mon + 1:02d}"


def _num(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(out) else out


# --------------------------------------------------------------------------- statistics
def holm(pvalues: Mapping[str, float | None]) -> dict[str, float | None]:
    """Holm step-down adjusted p-values (Holm 1979), written out.

    With the m defined p-values sorted ascending, p_(1) <= ... <= p_(m), the adjusted value
    of the i-th is ``max_{j <= i} min(1, (m - j + 1) * p_(j))``. A ``None`` (test not
    computable) stays ``None`` and does not count in m.
    """
    defined = sorted(((p, k) for k, p in pvalues.items() if p is not None), key=lambda t: t[0])
    m = len(defined)
    out: dict[str, float | None] = dict.fromkeys(pvalues)
    running = 0.0
    for j, (p, key) in enumerate(defined, start=1):
        running = max(running, min(1.0, (m - j + 1) * p))
        out[key] = running
    return out


def scipy_auto_method(d: Sequence[float]) -> str:
    """The method ``scipy.stats.wilcoxon(method="auto")`` uses for differences ``d``.

    Rule of SciPy 1.18 (``scipy/stats/_wilcoxon.py``): more than 50 differences ->
    ``asymptotic``; otherwise ``exact`` without ties or zeros; with ties or zeros a
    permutation test for at most 13 differences, else ``asymptotic``.
    """
    values = [float(v) for v in d]
    if len(values) > 50:
        return "asymptotic"
    nonzero = [abs(v) for v in values if v != 0]
    zeros = len(values) - len(nonzero)
    ties = len(set(nonzero)) < len(nonzero)
    if not ties and zeros == 0:
        return "exact"
    return "permutation" if len(values) <= 13 else "asymptotic"


def wilcoxon_less(x: Sequence[float], y: Sequence[float]) -> dict[str, Any]:
    """One-sided Wilcoxon signed-rank test of ``x < y`` on paired values (SciPy)."""
    import scipy
    from scipy import stats

    d = [float(a) - float(b) for a, b in zip(x, y, strict=True)]
    zeros = sum(1 for v in d if v == 0)
    out: dict[str, Any] = {
        "pairs": len(d),
        "zero_differences": zeros,
        "differences": d,
        "statistic": None,
        "pvalue": None,
        "method": None,
        "zero_method": "wilcox",
        "scipy_version": scipy.__version__,
        "note": None,
    }
    if len(d) - zeros == 0:
        out["note"] = "no pair with a non-zero difference: not computable"
        return out
    res = stats.wilcoxon(x, y, alternative="less", zero_method="wilcox", method="auto")
    out["statistic"] = float(res.statistic)
    out["pvalue"] = float(res.pvalue)
    out["method"] = scipy_auto_method(d)
    return out


TESTS = (
    ("variant_b_below_b0", "E_b", "E_B", "E_m^b < E_m^B (H2b)"),
    ("loop_below_variant_b", "E", "E_b", "E_m < E_m^b (H2b)"),
    ("loop_below_l0", "E", "E_0", "E_m < E_m^0 (H3)"),
)


def run_tests(monthly: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The three tests with the Holm adjustment, and the effect sizes of Eq. (15)."""
    results: dict[str, dict[str, Any]] = {}
    for name, xk, yk, hypothesis in TESTS:
        rows = [r for r in monthly if r.get(xk) is not None and r.get(yk) is not None]
        res = wilcoxon_less([r[xk] for r in rows], [r[yk] for r in rows])
        nonzero = len(rows) - res["zero_differences"]
        res.update(
            {
                "hypothesis": hypothesis,
                "x": xk,
                "y": yk,
                "alternative": "less (x < y)",
                "months": [r["month"] for r in rows],
                "nonzero_pairs": nonzero,
                "cannot_reach_significance": nonzero < MIN_PAIRS,
            }
        )
        results[name] = res
    adjusted = holm({k: v["pvalue"] for k, v in results.items()})
    for name, res in results.items():
        res["pvalue_holm"] = adjusted[name]
        res["significant"] = adjusted[name] is not None and adjusted[name] < ALPHA
    return {
        "family_wise_level": ALPHA,
        "adjustment": "Holm",
        "min_pairs": MIN_PAIRS,
        "tests": results,
        "effect_sizes": effect_sizes(monthly),
    }


def effect_sizes(monthly: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out = {}
    for name, other, target, rule in (
        ("rho_B", "E_B", RHO_B_TARGET, ">= 0.15 (PR9, H2a)"),
        ("rho_L", "E_0", 0.0, "> 0 (H3)"),
    ):
        rows = [r for r in monthly if r.get("E") is not None and r.get(other) is not None]
        num, den = sum(r["E"] for r in rows), sum(r[other] for r in rows)
        value = 1.0 - num / den if rows and den else None
        met = None if value is None else (value >= target if name == "rho_B" else value > target)
        out[name] = {
            "value": value,
            "sum_E": num if rows else None,
            f"sum_{other}": den if rows else None,
            "months": [r["month"] for r in rows],
            "target": rule,
            "met": met,
        }
    return out


# --------------------------------------------------------------------------- inputs
@dataclass
class ReplayRun:
    """The driver's files of one replay folder."""

    folder: Path
    state: dict[str, Any]
    summary: dict[str, Any]
    records: dict[str, Any]
    runs: list[dict[str, Any]]
    timeline: list[dict[str, Any]]
    days: list[dict[str, Any]]

    @classmethod
    def load(cls, folder: Path) -> ReplayRun:
        need = ("state.json", "records.json")
        missing = [n for n in need if not (folder / n).is_file()]
        if missing:
            raise AnalysisError(f"{folder} is not a replay folder (missing {', '.join(missing)})")
        state = read_json(folder / "state.json")
        records = read_json(folder / "records.json")
        summary = read_json(folder / "summary.json") if (folder / "summary.json").is_file() else {}
        days = [{"date": k, **records["days"][k]} for k in sorted(records.get("days") or {})]
        return cls(
            folder=folder,
            state=state,
            summary=summary,
            records=records,
            runs=list((records.get("runs") or {}).values()),
            timeline=list(records.get("timeline") or []),
            days=days,
        )

    @property
    def plan_months(self) -> list[str]:
        return list((self.state.get("plan") or {}).get("months") or [])

    @property
    def scenario_month(self) -> str | None:
        return (self.state.get("plan") or {}).get("scenario_month")

    def replayed_months(self) -> tuple[list[str], list[str]]:
        """(replayed months, months cut off by the end of the replay)."""
        done = set(self.state.get("done") or [])
        replayed = [m for m in self.plan_months if f"{m}/ingest" in done]
        return replayed, [m for m in self.plan_months if m not in replayed]

    def month_end(self, month: str) -> datetime | None:
        """End of the month-end step ``<month>/ingest`` (timeline), the end of a month."""
        ends = [
            parse_time(e.get("finished_utc"))
            for e in self.timeline
            if e.get("step") == f"{month}/ingest" and e.get("status") == "done"
        ]
        return max((t for t in ends if t is not None), default=None)

    def run_month(self) -> dict[str, str]:
        """Month of every recorded DAG run (from the step that recorded it)."""
        return {str(r["run_id"]): str(r.get("step", ""))[:7] for r in self.runs if r.get("step")}

    def pending_run_month(self) -> dict[str, str]:
        """Month of the run the driver had started for its current step (``state.pending``),
        which is not in ``records.json`` when the driver was stopped before recording it."""
        pending = self.state.get("pending") or {}
        if pending.get("run_id") and pending.get("step"):
            return {str(pending["run_id"]): str(pending["step"])[:7]}
        return {}


# --------------------------------------------------------------------------- run scope
def run_time(r: Mapping[str, Any]) -> datetime | None:
    """Start of a DAG run; for a run that has not started, the time it was due or queued."""
    for key in ("start_date", "run_after", "queued_at", "logical_date"):
        moment = parse_time(r.get(key))
        if moment is not None:
            return moment
    return None


@dataclass(frozen=True)
class RunScope:
    """Where a collected DAG run belongs for PR5, PR6 and PR11.

    ``reason`` ``None``: a run of the driver's record of a replayed month, counted.
    :data:`NOT_IN_RECORD`: the driver did not record the run (started by hand, or by an event
    the driver did not wait for) and it started inside the time window of the replay; counted
    as before, and listed by run id. :data:`MONTH_CUT_OFF` (the month of the step that recorded
    or started the run is not replayed) and :data:`OUTSIDE_WINDOW` (not recorded and started
    before the start or after the end of the replay): left out and listed with the reason.
    """

    month: str | None
    reason: str | None
    in_record: bool

    @property
    def counted(self) -> bool:
        return self.reason in (None, NOT_IN_RECORD)


def run_scope(
    r: Mapping[str, Any],
    recorded: Mapping[str, str],
    pending: Mapping[str, str],
    months: Sequence[str],
    since: datetime | None,
    until: datetime | None,
) -> RunScope:
    run_id = str(r["run_id"])
    if run_id in recorded:
        month = recorded[run_id]
        return RunScope(month, None if month in months else MONTH_CUT_OFF, True)
    if run_id in pending:
        month = pending[run_id]
        return RunScope(month, NOT_IN_RECORD if month in months else MONTH_CUT_OFF, False)
    start = run_time(r)
    if start is not None and (
        (since is not None and start < since) or (until is not None and start > until)
    ):
        return RunScope(None, OUTSIDE_WINDOW, False)
    return RunScope(None, NOT_IN_RECORD, False)


def excluded_run(r: Mapping[str, Any], scope: RunScope) -> dict[str, Any]:
    return {
        "dag_id": r.get("dag_id"),
        "run_id": r.get("run_id"),
        "month": scope.month,
        "state": r.get("state"),
        "start_date": r.get("start_date"),
        "run_after": r.get("run_after"),
        "triggered_by": r.get("triggered_by"),
        "reason": scope.reason,
    }


def time_window(since: datetime | None, until: datetime | None) -> dict[str, str | None]:
    return {
        "since": None if since is None else iso(since),
        "until": None if until is None else iso(until),
    }


@dataclass
class Collected:
    """The files of one ``collected-*`` folder."""

    folder: Path
    manifest: dict[str, Any]
    mlflow_runs: list[dict[str, Any]]
    versions: list[dict[str, Any]]
    dag_runs: list[dict[str, Any]]
    tasks: dict[tuple[str, str], list[dict[str, Any]]]
    pull_requests: list[dict[str, Any]]

    @classmethod
    def newest(cls, run: Path) -> Path:
        found = sorted(p for p in run.glob("collected-*") if p.is_dir())
        if not found:
            raise AnalysisError(
                f"no collected-* folder in {run} (python -m harness replay collect)"
            )
        return found[-1]

    @classmethod
    def load(cls, folder: Path) -> Collected:
        manifest = read_json(folder / "manifest.json")
        if not manifest.get("options", {}).get("keep_predictions"):
            raise AnalysisError(
                f"{folder} was collected without --keep-predictions: the prediction log is "
                "needed for the evaluation rows"
            )
        if not manifest.get("options", {}).get("keep_models"):
            raise AnalysisError(
                f"{folder} was collected without --keep-models: the models of the analysis "
                "come from the collected folder"
            )
        if not (folder / "predictions" / "objects").is_dir():
            raise AnalysisError(f"{folder}: no predictions/objects (prediction log not kept)")

        def optional(rel: str, key: str) -> list[dict[str, Any]]:
            path = folder / rel
            return list(read_json(path).get(key) or []) if path.is_file() else []

        tasks: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for entry in optional("airflow/task_instances.json", "runs"):
            tasks[(str(entry["dag_id"]), str(entry["run_id"]))] = list(entry.get("tasks") or [])
        return cls(
            folder=folder,
            manifest=manifest,
            mlflow_runs=optional("mlflow/runs.json", "runs"),
            versions=optional("mlflow/versions.json", "versions"),
            dag_runs=optional("airflow/dag_runs.json", "dag_runs"),
            tasks=tasks,
            pull_requests=optional("github/pull_requests.json", "pull_requests"),
        )

    def performance_report(self, month: str) -> dict[str, Any] | None:
        path = self.folder / "monitoring" / "objects" / "performance" / month / "report.json"
        return read_json(path) if path.is_file() else None

    def cluster_items(self, name: str) -> list[dict[str, Any]]:
        path = self.folder / "cluster" / name
        if not path.is_file():
            return []
        data = read_json(path)
        return list((data.get("items") if isinstance(data, Mapping) else data) or [])

    def etag(self, bucket: str, key: str) -> str | None:
        path = self.folder / "stores" / f"{bucket}.csv"
        if not path.is_file():
            return None
        for row in read_csv(path):
            if row.get("key") == key:
                return row.get("etag") or None
        return None

    def task(self, dag_id: str, run_id: str, task_id: str) -> dict[str, Any] | None:
        for t in self.tasks.get((dag_id, run_id), []):
            if t.get("task_id") == task_id:
                return t
        return None


# --------------------------------------------------------------------------- versions
@dataclass(frozen=True)
class VersionInfo:
    """What the collected MLflow data say about one registered version."""

    version: str
    run_id: str | None
    batch: str | None
    seed: int | None
    val_mae: float | None
    b0_val_mae: float | None
    variant_b_val_mae: float | None
    fault: bool
    validation_month: str | None = None


def version_infos(collected: Collected) -> dict[str, VersionInfo]:
    runs = {r["run_id"]: r for r in collected.mlflow_runs}
    out = {}
    for v in collected.versions:
        run = runs.get(v.get("run_id")) or {}
        tags = {**(run.get("tags") or {}), **(v.get("tags") or {})}
        metrics = run.get("metrics") or {}
        seed = tags.get("seed")
        out[str(v["version"])] = VersionInfo(
            version=str(v["version"]),
            run_id=v.get("run_id"),
            batch=tags.get("batch"),
            seed=int(seed) if seed not in (None, "") else None,
            val_mae=_num(metrics.get("val_mae")),
            b0_val_mae=_num(metrics.get("b0_val_mae")),
            variant_b_val_mae=_num(metrics.get("variant_b_val_mae")),
            fault=bool(tags.get("harness_fault")),
            validation_month=tags.get("validation_month"),
        )
    return out


class Predictor(Protocol):
    def predict(self, frame: Any) -> Any: ...


@dataclass
class ServingFit:
    """Reproduced fit of a serving version: variant (a), variant (b) and B0."""

    version: str
    batch: str
    seed: int
    a: Predictor
    b: Predictor
    b0: Predictor
    checks: dict[str, Any]


class ModelProvider(Protocol):
    def serving_fit(self, info: VersionInfo) -> ServingFit: ...

    def l0(self) -> tuple[Predictor, dict[str, Any]]: ...


# --------------------------------------------------------------------------- models
#: Validation MAE of the reference fit (batch 2023-12, seed 42): version 1 must give it.
REFERENCE_MAE = 2.668716115371728


def relative_difference(scored: float, logged: float | None) -> float | None:
    """``|scored - logged| / |logged|`` (``None`` without a logged value or with 0 logged)."""
    if logged is None or logged == 0:
        return None
    return abs(scored - logged) / abs(logged)


def reproduction_kind(scored: float, logged: float | None) -> str | None:
    """``exact`` (equal floats), ``within_tolerance`` (relative difference at most
    :data:`REPRODUCTION_REL_TOL`) or ``None`` (not reproduced: the version is not used)."""
    if logged is None:
        return None
    if scored == logged:
        return "exact"
    rel = relative_difference(scored, logged)
    return "within_tolerance" if rel is not None and rel <= REPRODUCTION_REL_TOL else None


class CollectedModels:
    """Serving fits and L0 from the model files the collector kept (``--keep-models``).

    Before a version is used: (i) the LF-normalised text hash of each collected booster
    equals the ``booster_sha256`` of the training run (stage record ``stages/fit.json``) for
    variant (a) and (b); (ii) variant (a), variant (b) and B0, scored on the validation month
    of the training with the labels of :class:`Labels`, give the logged validation MAE
    exactly (``reproduction: "exact"``) or with a relative difference of at most
    :data:`REPRODUCTION_REL_TOL` (``"within_tolerance"``, both floats and the difference are
    recorded); a larger difference stops the version. B0 comes from the run's
    ``b0/b0_table.parquet``; when the run has none it is fitted again with the framework's
    ``fit_baseline`` on the window's feature tables.
    """

    def __init__(
        self,
        collected: Collected,
        infos: Mapping[str, VersionInfo],
        tables: Callable[[str], Any],
        config: Any,
    ) -> None:
        self.collected, self.infos, self.tables, self.config = collected, infos, tables, config

    def folder(self, version: str) -> Path:
        return self.collected.folder / "mlflow" / "models" / f"v{version}"

    def serving_fit(self, info: VersionInfo) -> ServingFit:
        import pandas as pd

        from mlops_framework.common.lineage import model_text_sha256
        from mlops_framework.model.predictor import DurationPredictor
        from mlops_framework.training.baseline import ZonePairMedian
        from mlops_framework.training.data import plan_batch
        from mlops_framework.training.pipeline import evaluate_predictions, fit_baseline

        v = info.version
        if info.fault:
            raise ReproductionError(
                f"version {v} is a faulty copy (tag harness_fault): not a trained model"
            )
        if info.batch is None or info.validation_month is None or info.val_mae is None:
            raise ReproductionError(
                f"version {v}: the collected MLflow data give no batch, validation month "
                "and val_mae"
            )
        folder = self.folder(v)
        record_path = folder / "stage_fit.json"
        if not record_path.is_file():
            raise ReproductionError(f"version {v}: no stage record stages/fit.json collected")
        record = read_json(record_path)
        variants = (record.get("outputs") or record).get("variants") or {}
        checks: dict[str, Any] = {"folder": folder.as_posix()}
        predictors = {}
        for variant in ("a", "b"):
            booster = folder / variant / "booster.txt"
            if not booster.is_file():
                raise ReproductionError(
                    f"version {v}: no model files of variant ({variant}) in the collected "
                    "folder (collect with --keep-models)"
                )
            logged = (variants.get(variant) or {}).get("booster_sha256")
            text_sha = model_text_sha256(booster)
            checks[f"booster_sha256_{variant}"] = {"collected": text_sha, "logged": logged}
            if text_sha != logged:
                raise ReproductionError(
                    f"version {v}: booster of variant ({variant}) has text hash {text_sha}, "
                    f"the run logged {logged}"
                )
            predictors[variant] = DurationPredictor.load(
                folder / variant, num_threads=self.config.num_threads
            )
        b0_file = folder / "b0" / "b0_table.parquet"
        if b0_file.is_file():
            b0 = ZonePairMedian.from_frame(pd.read_parquet(b0_file))
            checks["b0_source"] = "b0/b0_table.parquet of the run"
        else:
            plan = plan_batch(info.batch, self.config)
            try:
                frames = {m: self.tables(str(m)) for m in plan.months_used}
            except LabelError as exc:
                raise ReproductionError(f"version {v}: {exc}") from None
            b0 = fit_baseline(plan, frames, self.config).b0
            checks["b0_source"] = "fitted again with fit_baseline (no table in the run)"
        try:
            validation = self.tables(info.validation_month)
        except LabelError as exc:
            raise ReproductionError(f"version {v}: {exc}") from None
        kinds = []
        for name, model, logged_mae in (
            ("a", predictors["a"], info.val_mae),
            ("b", predictors["b"], info.variant_b_val_mae),
            ("b0", b0, info.b0_val_mae),
        ):
            mae = evaluate_predictions(validation, model.predict(validation), self.config).mae
            kind = reproduction_kind(mae, logged_mae)
            checks[f"val_mae_{name}"] = {
                "scored": mae,
                "logged": logged_mae,
                "difference": None if logged_mae is None else mae - logged_mae,
                "relative_difference": relative_difference(mae, logged_mae),
                "reproduction": kind,
            }
            if kind is None:
                raise ReproductionError(
                    f"version {v}: {name} scored on {info.validation_month} gives MAE "
                    f"{mae!r}, the run logged {logged_mae!r}"
                )
            kinds.append(kind)
        checks["reproduction"] = "exact" if set(kinds) == {"exact"} else "within_tolerance"
        checks["reproduction_rel_tol"] = REPRODUCTION_REL_TOL
        return ServingFit(
            version=v,
            batch=info.batch,
            seed=info.seed if info.seed is not None else -1,
            a=predictors["a"],
            b=predictors["b"],
            b0=b0,
            checks=checks,
        )

    def l0(self) -> tuple[Predictor, dict[str, Any]]:
        info = self.infos.get("1")
        if info is None:
            raise AnalysisError("version 1 (L0) is not in the collected MLflow data")
        if info.val_mae != REFERENCE_MAE:
            raise AnalysisError(
                f"version 1 logged validation MAE {info.val_mae!r}, not the reference "
                f"{REFERENCE_MAE!r}"
            )
        try:
            fit = self.serving_fit(info)
        except ReproductionError as exc:
            raise AnalysisError(f"L0 cannot be used: {exc}") from None
        return fit.a, {
            "version": "1",
            "batch": info.batch,
            "seed": info.seed,
            "val_mae": info.val_mae,
            **fit.checks,
        }


# --------------------------------------------------------------------------- labels
class Labels:
    """Feature tables of the replayed months as the cluster ingested them."""

    def __init__(
        self, store: Any, contract: Any, run: ReplayRun, collected: Collected, work: Path
    ) -> None:
        self.store, self.contract, self.run, self.collected = store, contract, run, collected
        self.work = work
        self.info: dict[str, dict[str, Any]] = {}
        self._tables: dict[str, Any] = {}

    def table(self, month: str) -> Any:
        if month not in self._tables:
            if month == self.run.scenario_month:
                self._tables[month] = self._scenario(month)
            else:
                self._tables[month] = self._stored(month)
        return self._tables[month]

    def _stored(self, month: str) -> Any:
        from mlops_framework.common.storage import raw_key
        from mlops_framework.features.pipeline import features_key, meta_key

        raw_path = Path(self.store.path("raw", raw_key(month)))
        feat_path = Path(self.store.path("features", features_key(month)))
        if not raw_path.is_file() or not feat_path.is_file():
            raise LabelError(f"{month}: no stored raw file or feature table in the main checkout")
        raw_sha = file_sha256(raw_path)
        meta = self.store.read_json("features", meta_key(month))
        etag = self.collected.etag("raw", raw_key(month))
        raw_md5 = file_md5(raw_path)
        info: dict[str, Any] = {
            "source": "stored feature table of the main checkout",
            "raw_sha256": raw_sha,
            "features_meta_source_sha256": meta.get("source_sha256"),
            "raw_md5": raw_md5,
            "cluster_raw_etag": etag,
            "feature_table_sha256": file_sha256(feat_path),
            "feature_table_md5": file_md5(feat_path),
            "cluster_features_etag": self.collected.etag("features", features_key(month)),
        }
        if meta.get("source_sha256") != raw_sha:
            raise LabelError(f"{month}: the stored feature table was not built from the raw file")
        if etag is None:
            raise LabelError(f"{month}: the collected index of the bucket raw has no {month}")
        if "-" in etag:
            info["raw_check"] = "not comparable (multipart ETag)"
        elif etag != raw_md5:
            raise LabelError(
                f"{month}: the cluster's raw file (ETag {etag}) differs from the stored one "
                f"(md5 {raw_md5})"
            )
        else:
            info["raw_check"] = "md5 of the stored raw file equals the cluster's ETag"
        info["feature_table_md5_equals_cluster_etag"] = (
            info["cluster_features_etag"] == info["feature_table_md5"]
        )
        self.info[month] = info
        return self.store.read_parquet("features", features_key(month))

    def _scenario(self, month: str) -> Any:
        from mlops_framework.common.storage import DataStore, raw_key
        from mlops_framework.features.pipeline import features_key, features_month
        from mlops_framework.validation.pipeline import validate_month

        entry = (self.run.records.get("files") or {}).get(month) or {}
        if not entry.get("path"):
            raise LabelError(f"{month}: the driver kept no shifted file of the scenario month")
        path = self.run.folder / entry["path"]
        sha = file_sha256(path)
        if sha != entry.get("sha256"):
            raise LabelError(f"{month}: the kept shifted file differs from the recorded hash")
        tmp = DataStore.local(self.work / "scenario-store")
        tmp.write_bytes("raw", raw_key(month), path.read_bytes())
        report = validate_month(month, tmp, self.contract)
        if report.status == "fail":
            raise LabelError(f"{month}: the shifted file fails the contract")
        features_month(month, tmp, contract=self.contract)
        feat_path = Path(tmp.path("features", features_key(month)))
        self.info[month] = {
            "source": "feature table built from the shifted file kept by the driver",
            "shifted_file": entry["path"],
            "shifted_file_sha256": sha,
            "scenario": entry.get("scenario"),
            "validation_status": report.status,
            "feature_table_sha256": file_sha256(feat_path),
            "feature_table_md5": file_md5(feat_path),
            "cluster_features_etag": self.collected.etag("features", features_key(month)),
        }
        self.info[month]["feature_table_md5_equals_cluster_etag"] = (
            self.info[month]["cluster_features_etag"] == self.info[month]["feature_table_md5"]
        )
        return tmp.read_parquet("features", features_key(month))


# --------------------------------------------------------------------------- evaluation rows
def evaluation_rows(log_frame: Any, labels: Any) -> tuple[Any, dict[str, Any]]:
    """Label rows paired with live log records (the framework's join), with the served value.

    The pairing repeats the steps of ``online_error`` on its own frames to keep the row
    numbers; the result is checked against ``online_error`` (count and MAE).
    """
    import numpy as np

    from mlops_framework.features.columns import TARGET
    from mlops_framework.monitoring.performance import (
        label_join_frame,
        log_join_frame,
        online_error,
    )

    online = online_error(log_frame, labels)
    labels = labels.reset_index(drop=True)
    log_f = log_join_frame(log_frame)
    lab = label_join_frame(labels)
    lab["row"] = np.arange(len(lab))
    pairs = log_f.merge(lab.loc[:, ["key", "pair", "row", TARGET]], on=["key", "pair"])
    versions_per_key = pairs.groupby("key")["model_version"].nunique()
    pairs_per_key = pairs.groupby("key").size()
    excluded = versions_per_key.index[(versions_per_key > 1) & (pairs_per_key > 1)]
    kept = pairs.loc[~pairs["key"].isin(excluded)]
    rows = labels.iloc[kept["row"].to_numpy()].reset_index(drop=True)
    rows["served"] = kept["prediction"].to_numpy(dtype="float64")
    rows["model_version"] = kept["model_version"].astype(str).to_numpy()
    mae = float(np.mean(np.abs(rows["served"] - rows[TARGET]))) if len(rows) else None
    if len(rows) != online["matched"] or (
        mae is not None and abs(mae - float(online["mae"])) > 1e-12
    ):
        raise AnalysisError(
            f"evaluation rows ({len(rows)}, MAE {mae}) differ from online_error "
            f"({online['matched']}, MAE {online['mae']})"
        )
    return rows, online


def repeated_keys(log_frame: Any, labels: Any) -> dict[str, int]:
    """Live log records whose trip key (``monitoring.performance.JOIN_KEY``) occurs more than
    once in the month's log, and the label rows with such a key.

    ``online_error`` pairs the n-th log record of a key (log order: ``ts``, ``request_id``,
    ``trip_index``) with the n-th label row of that key. A trip sent twice therefore pairs once:
    its second record has no label row left and is counted in ``unmatched_log``, so it does not
    enter ``E``. ``log_records_beyond_labels`` counts such records (per key, log records
    minus label rows, when positive).
    """
    from mlops_framework.monitoring.performance import label_join_frame, log_join_frame

    log_n = log_join_frame(log_frame)["key"].value_counts()
    lab_n = label_join_frame(labels)["key"].value_counts()
    repeated = log_n[log_n > 1]
    beyond = (log_n - lab_n.reindex(log_n.index, fill_value=0)).clip(lower=0)
    return {
        "log_records_repeated_key": int(repeated.sum()),
        "label_rows_repeated_key": int(lab_n.reindex(repeated.index, fill_value=0).sum()),
        "log_records_beyond_labels": int(beyond.sum()),
    }


DUPLICATES_NOTE = (
    "Repeated trips in the prediction log: `log_records_repeated_key` counts the live records "
    "whose trip key (the join key of `monitoring.performance`) occurs more than once in the "
    "month's log, `label_rows_repeated_key` the label rows with such a key, and "
    "`log_records_beyond_labels` the records left over when each label row is paired once. "
    "`E` is computed exactly as the framework's `online_error`: it pairs the n-th log record of "
    "a key (log order ts, request_id, trip_index) with the n-th label row of that key, so a "
    "trip sent twice is paired once (with its first record) and its second record is counted "
    "in `unmatched_log`; it does not enter `E`. A key served by more than one model version "
    "with more than one pair is left out of `E` by the framework (`excluded_keys`)."
)


def clipped_mae(pred: Any, y: Any, low: float, high: float) -> float:
    import numpy as np

    return float(np.mean(np.abs(np.clip(np.asarray(pred, dtype="float64"), low, high) - y)))


def month_errors(
    rows: Any,
    fits: Mapping[str, ServingFit | ReproductionError],
    l0: Predictor,
    clip: tuple[float, float],
) -> dict[str, Any]:
    """``E``, ``E_B``, ``E_b``, ``E_0`` of one month's evaluation rows."""
    import numpy as np

    from mlops_framework.features.columns import TARGET

    low, high = clip
    y = rows[TARGET].to_numpy(dtype="float64")
    out: dict[str, Any] = {
        "rows": len(rows),
        "E": float(np.mean(np.abs(rows["served"].to_numpy() - y))) if len(rows) else None,
        "E_B": None,
        "E_b": None,
        "E_0": clipped_mae(l0.predict(rows), y, low, high) if len(rows) else None,
        "rows_by_version": dict(Counter(rows["model_version"])),
        "unreproduced_versions": [],
    }
    versions = sorted(set(rows["model_version"]))
    failed = [v for v in versions if not isinstance(fits.get(v), ServingFit)]
    out["unreproduced_versions"] = failed
    if failed or not len(rows):
        return out
    pred_b0 = np.empty(len(rows))
    pred_b = np.empty(len(rows))
    for v in versions:
        mask = (rows["model_version"] == v).to_numpy()
        fit = fits[v]
        assert isinstance(fit, ServingFit)
        part = rows.loc[mask]
        pred_b0[mask] = fit.b0.predict(part)
        pred_b[mask] = fit.b.predict(part)
    out["E_B"] = clipped_mae(pred_b0, y, low, high)
    out["E_b"] = clipped_mae(pred_b, y, low, high)
    return out


# --------------------------------------------------------------------------- DAG-run facts
def _state(tasks: Sequence[Mapping[str, Any]], task_id: str) -> str | None:
    for t in tasks:
        if t.get("task_id") == task_id:
            return t.get("state")
    return None


def _result(tasks: Sequence[Mapping[str, Any]], task_id: str) -> Any:
    for t in tasks:
        if t.get("task_id") == task_id:
            return t.get("return_value")
    return None


def classify_run(dag_id: str, state: str | None, tasks: Sequence[Mapping[str, Any]]) -> str:
    """PR11 class of a final run.

    ``success``; ``failed_as_designed`` (an ``ingestion`` run whose only failed task is
    ``quarantine_and_alert``: the batch failed the contract; a ``promotion`` run whose
    ``wait_rollout`` succeeded with result ``aborted`` and whose ``revert`` succeeded: the
    canary was aborted and reverted); ``failed`` (every other failed run, also a failed or
    timed-out ``wait_rollout`` followed by ``revert`` and a promotion pull request not merged
    because its checks failed); ``not_final`` (queued or running).
    """
    if state == "success":
        return "success"
    if state != "failed":
        return "not_final"
    failed = {str(t.get("task_id")) for t in tasks if t.get("state") == "failed"}
    if dag_id == "ingestion" and failed == {QUARANTINE_TASK}:
        return "failed_as_designed"
    rollout = _result(tasks, "wait_rollout")
    if (
        dag_id == "promotion"
        and _state(tasks, "wait_rollout") == "success"
        and isinstance(rollout, Mapping)
        and rollout.get("result") == "aborted"
        and _state(tasks, REVERT_TASK) == "success"
    ):
        return "failed_as_designed"
    return "failed"


def failure_reason(dag_id: str, tasks: Sequence[Mapping[str, Any]]) -> str | None:
    """A reason recorded by the run itself: the ``wait_merge`` reason of a promotion pull
    request that was not merged (``checks_failed``: the checks of the pull request failed)."""
    if dag_id != "promotion" or _state(tasks, "not_merged") != "failed":
        return None
    merge = _result(tasks, "wait_merge")
    reason = merge.get("reason") if isinstance(merge, Mapping) else None
    return f"not_merged: {reason}"


def pr11(
    collected: Collected,
    run: ReplayRun,
    months: Sequence[str],
    since: datetime | None = None,
    until: datetime | None = None,
) -> dict[str, Any]:
    """PR11 over the collected runs of the pipeline DAGs; see :class:`RunScope` for the runs
    that are left out (cut-off month, outside the time window ``[since, until]``)."""
    recorded, pending = run.run_month(), run.pending_run_month()
    rows, excluded = [], []
    for r in collected.dag_runs:
        if r.get("dag_id") not in PIPELINE_DAGS:
            continue
        tasks = collected.tasks.get((str(r["dag_id"]), str(r["run_id"])), [])
        scope = run_scope(r, recorded, pending, months, since, until)
        if not scope.counted:
            excluded.append(excluded_run(r, scope))
            continue  # a cut-off month is left out of every statistic, and so is a run outside
        cls = classify_run(str(r["dag_id"]), r.get("state"), tasks)
        rows.append(
            {
                "dag_id": r["dag_id"],
                "run_id": r["run_id"],
                "month": scope.month or "not recorded by the driver",
                "state": r.get("state"),
                "class": cls,
                "failed_tasks": sorted(
                    str(t.get("task_id")) for t in tasks if t.get("state") == "failed"
                ),
                "upstream_failed_tasks": sorted(
                    str(t.get("task_id")) for t in tasks if t.get("state") == "upstream_failed"
                ),
                "reason": failure_reason(str(r["dag_id"]), tasks) if cls == "failed" else None,
                "in_driver_record": scope.in_record,
            }
        )
    final = [r for r in rows if r["class"] != "not_final"]
    ok = [r for r in final if r["class"] in ("success", "failed_as_designed")]
    final_in = [r for r in final if r["in_driver_record"]]
    ok_in = [r for r in ok if r["in_driver_record"]]
    share_in = len(ok_in) / len(final_in) if final_in else None
    by_dag: dict[str, Counter[str]] = defaultdict(Counter)
    for r in rows:
        by_dag[r["dag_id"]][str(r["state"])] += 1
    interventions = [
        {
            "step": e.get("step"),
            "status": e.get("status"),
            "utc": e.get("finished_utc"),
            "detail": e.get("detail"),
        }
        for e in run.timeline
        if e.get("status") in ("stopped", "interrupted")
    ] + [{"resumed_utc": t} for t in run.state.get("resumed") or []]
    share = len(ok) / len(final) if final else None
    return {
        "target": f">= {PR11_SHARE:.0%} of the final runs finish without manual help",
        "final_runs": len(final),
        "without_manual_help": len(ok),
        "share": share,
        "met": None if share is None else share >= PR11_SHARE,
        "by_dag_and_state": {k: dict(v) for k, v in by_dag.items()},
        "failed_runs": [r for r in rows if r["class"] == "failed"],
        "not_final_runs": [r for r in rows if r["class"] == "not_final"],
        "manual_interventions": interventions,
        "runs": rows,
        "time_window": time_window(since, until),
        "excluded_runs": excluded,
        "excluded_counts": dict(Counter(str(e["reason"]) for e in excluded)),
        "not_in_driver_record": {
            "runs": [r["run_id"] for r in rows if not r["in_driver_record"]],
            "final_runs": len(final) - len(final_in),
            "without_manual_help": len(ok) - len(ok_in),
        },
        "driver_record_only": {
            "final_runs": len(final_in),
            "without_manual_help": len(ok_in),
            "share": share_in,
            "met": None if share_in is None else share_in >= PR11_SHARE,
        },
    }


def _training_batch(r: Mapping[str, Any], tasks: Sequence[Mapping[str, Any]]) -> str | None:
    resolved = _result(tasks, "resolve_batch")
    if isinstance(resolved, Mapping) and resolved.get("batch"):
        return str(resolved["batch"])
    conf = r.get("conf") or {}
    if conf.get("batch"):
        return str(conf["batch"])
    for event in r.get("asset_events") or []:
        month = ((event or {}).get("extra") or {}).get("month")
        if month:
            return str(month)
    return None


def _ingestion_month(r: Mapping[str, Any], tasks: Sequence[Mapping[str, Any]]) -> str | None:
    resolved = _result(tasks, "resolve_month")
    if isinstance(resolved, Mapping) and resolved.get("month"):
        return str(resolved["month"])
    conf = r.get("conf") or {}
    return str(conf["month"]) if conf.get("month") else None


def _end(task: Mapping[str, Any] | None) -> str | None:
    return None if task is None else task.get("end_date")


def _seconds(start: Any, end: Any) -> float | None:
    minutes = minutes_between(start, end)
    return None if minutes is None else minutes * 60.0


def _training_end(tasks: Sequence[Mapping[str, Any]]) -> tuple[str | None, str | None]:
    """(task, end) of the outcome of a training run: ``register_challenger`` when its result
    holds a registered version, else ``quality_gate`` when the gate gave a verdict."""
    register = next((x for x in tasks if x.get("task_id") == "register_challenger"), None)
    gate = next((x for x in tasks if x.get("task_id") == "quality_gate"), None)
    registered = (register or {}).get("return_value")
    if (
        register is not None
        and register.get("state") == "success"
        and isinstance(registered, Mapping)
        and registered.get("registered_version") is not None
    ):
        return "register_challenger", _end(register)
    if gate is not None and gate.get("state") in ("success", "failed"):
        return "quality_gate", _end(gate)
    return None, None


def training_facts(t: Mapping[str, Any], tasks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What one training run did: trigger, times, decision and outcome (no verdict)."""
    decided = _result(tasks, "decide_retrain")
    dec = decided if isinstance(decided, Mapping) else {}
    decision = dec.get("decision") or (
        "skip" if _state(tasks, "skip_and_log") == "success" else None
    )
    resolved = _result(tasks, "resolve_batch")
    trigger = (resolved.get("trigger") if isinstance(resolved, Mapping) else None) or dec.get(
        "trigger"
    )
    gate = _result(tasks, "quality_gate")
    report = gate.get("gate", gate) if isinstance(gate, Mapping) else None
    registered = _result(tasks, "register_challenger")
    end_task, end = _training_end(tasks)
    if end_task == "register_challenger":
        outcome = "registered"
    elif end_task == "quality_gate":
        outcome = "gate_verdict"  # a rejection: the gate ran, no version was registered
    elif decision == "skip":
        outcome = "skipped"
    else:
        outcome = "no_gate_verdict"
    return {
        "run_id": t.get("run_id"),
        "run_type": t.get("run_type"),
        "triggered_by": t.get("triggered_by"),
        "trigger": trigger or (t.get("conf") or {}).get("reason"),
        "state": t.get("state"),
        "start": t.get("start_date"),
        "end": t.get("end_date"),
        "seconds": _seconds(t.get("start_date"), t.get("end_date")),
        "decision": decision,
        "decision_reasons": dec.get("reasons"),
        "outcome": outcome,
        "outcome_task": end_task,
        "outcome_utc": end,
        "gate_verdict": report.get("verdict") if isinstance(report, Mapping) else None,
        "registered_version": registered.get("registered_version")
        if isinstance(registered, Mapping)
        else None,
    }


def pr4(collected: Collected, months: Sequence[str]) -> dict[str, Any]:
    """PR4 per replayed ingestion run, with the facts behind it (no verdict rule).

    ``minutes`` (the measured value): start of the ingestion run to the registered challenger
    or the gate verdict of the first training run of the batch that started after it (the run
    of the asset event). ``direct_training``: that run. ``deferred_training``: when the first
    run did not decide ``retrain`` (it skipped, or failed before a decision), the first later
    training run of the batch that decided ``retrain`` and started before the next ingestion
    run of the same month; ``deferred_sum_seconds`` is then the ingestion run's duration plus
    that training run's duration (start to end of each DAG run).
    """
    trainings = []
    for t in collected.dag_runs:
        if t.get("dag_id") != "training":
            continue
        t_tasks = collected.tasks.get(("training", str(t["run_id"])), [])
        t_start = parse_time(t.get("start_date") or t.get("run_after"))
        trainings.append((t_start, _training_batch(t, t_tasks), t, t_tasks))
    ingestions = []
    for r in collected.dag_runs:
        if r.get("dag_id") != "ingestion":
            continue
        tasks = collected.tasks.get(("ingestion", str(r["run_id"])), [])
        ingestions.append((_ingestion_month(r, tasks), parse_time(r.get("start_date")), r))
    values = []
    for month, start, r in ingestions:
        if month not in months:
            continue
        candidates = [
            (t_start, t, t_tasks)
            for t_start, batch, t, t_tasks in trainings
            if batch == month and start and t_start and t_start >= start
        ]
        entry: dict[str, Any] = {
            "month": month,
            "ingestion_run_id": r["run_id"],
            "ingestion_state": r.get("state"),
            "ingestion_start": r.get("start_date"),
            "training_run_id": None,
            "end_task": None,
            "end": None,
            "minutes": None,
        }
        direct, after = None, start
        if candidates:
            after, t, t_tasks = min(candidates, key=lambda c: c[0])
            entry["training_run_id"] = t["run_id"]
            end_task, end = _training_end(t_tasks)
            if end_task is not None:
                entry.update(end_task=end_task, end=end)
            else:
                entry["note"] = "no gate verdict in this training run (decision skip or failure)"
            direct = training_facts(t, t_tasks)
        else:
            entry["note"] = "no training run of this batch after the ingestion run"
        entry["minutes"] = minutes_between(entry["ingestion_start"], entry["end"])
        entry["met"] = None if entry["minutes"] is None else entry["minutes"] <= PR4_MINUTES
        entry["ingestion_end"] = r.get("end_date")
        entry["ingestion_seconds"] = _seconds(r.get("start_date"), r.get("end_date"))
        entry["direct_training"] = direct
        deferred = None
        if direct is None or direct["decision"] != "retrain":
            next_ingest = min(
                (s for m, s, _ in ingestions if m == month and s and start and s > start),
                default=None,
            )
            found = [
                (t_start, t, t_tasks)
                for t_start, batch, t, t_tasks in trainings
                if batch == month
                and after
                and t_start
                and t_start > after
                and (next_ingest is None or t_start < next_ingest)
                and training_facts(t, t_tasks)["decision"] == "retrain"
            ]
            if found:
                _, t, t_tasks = min(found, key=lambda c: c[0])
                deferred = training_facts(t, t_tasks)
        entry["deferred_training"] = deferred
        if direct is not None and direct["decision"] == "retrain":
            entry["path"] = "direct"
        elif deferred is not None:
            entry["path"] = "deferred"
        elif direct is not None and direct["decision"] == "skip":
            entry["path"] = "skipped"
        else:
            entry["path"] = "not_trained"
        sum_s = None
        if (
            deferred is not None
            and entry["ingestion_seconds"] is not None
            and deferred["seconds"] is not None
        ):
            sum_s = entry["ingestion_seconds"] + deferred["seconds"]
        entry["deferred_sum_seconds"] = sum_s
        entry["deferred_sum_minutes"] = None if sum_s is None else sum_s / 60.0
        values.append(entry)
    measured = [v for v in values if v["minutes"] is not None]
    return {
        "target": f"<= {PR4_MINUTES:g} minutes from the start of ingestion to the registered "
        "challenger (or the gate verdict)",
        "values": values,
        "measured": len(measured),
        "met_all": all(v["met"] for v in measured) if measured else None,
        "max_minutes": max((v["minutes"] for v in measured), default=None),
        "paths": dict(Counter(v["path"] for v in values)),
    }


_ABORT_REVISION = re.compile(r"update to revision (\d+)")
VERSION_LABEL = "mlops-framework/model-version"


def _event_time(event: Mapping[str, Any]) -> datetime | None:
    return parse_time(event.get("eventTime") or event.get("firstTimestamp"))


def abort_to_stable(
    events: Sequence[Mapping[str, Any]],
    replicasets: Sequence[Mapping[str, Any]],
    version: Any,
    since: datetime | None,
    observed: datetime | None,
) -> dict[str, Any]:
    """Seconds from the Rollout's abort to the last pod of the canary ReplicaSet deleted.

    Abort: the last ``RolloutAborted`` event of the Rollout ``model-api`` (``firstTimestamp``)
    between the start of ``wait_rollout`` and 60 s after the abort that ``wait_rollout``
    observed. Canary: the ReplicaSet owned by the Rollout whose label
    ``mlops-framework/model-version`` is the promoted version (the newest created before the
    abort); it must have ``status.replicas`` 0 in the collected snapshot. Stable: the last
    ``SuccessfulDelete`` event ("Deleted pod: ...") of that ReplicaSet after the abort.
    Kubernetes timestamps have a resolution of one second and events are kept for about one
    hour; an event that Kubernetes combined (``count`` > 1) has no time of its own and is
    not used.
    """
    out: dict[str, Any] = {
        "abort_to_stable_seconds": None,
        "abort_event_utc": None,
        "aborted_revision": None,
        "canary_replicaset": None,
        "canary_last_pod_deleted_utc": None,
        "abort_to_stable_source": "cluster/events-serving.json (Rollout RolloutAborted, "
        "ReplicaSet SuccessfulDelete: firstTimestamp, count) and cluster/replicasets-serving.json "
        f"(metadata.labels.{VERSION_LABEL}, metadata.creationTimestamp, metadata.owners, "
        "status.replicas)",
        "abort_to_stable_reason": None,
    }
    if not events:
        out["abort_to_stable_reason"] = "no collected events of the namespace serving"
        return out
    if observed is None:
        out["abort_to_stable_reason"] = "wait_rollout gives no time of the abort"
        return out
    timed = sorted(
        ((t, e) for e in events for t in [_event_time(e)] if t is not None),
        key=lambda pair: pair[0],
    )
    aborts = [
        (t, e)
        for t, e in timed
        if e.get("reason") == "RolloutAborted"
        and (e.get("object") or {}).get("kind") == "Rollout"
        and (since is None or t >= since)
        and t.timestamp() <= observed.timestamp() + 60
    ]
    if not aborts:
        out["abort_to_stable_reason"] = (
            "no RolloutAborted event of this rollout in the collected events (Kubernetes keeps "
            "events for about one hour; collect within an hour of the rollback)"
        )
        return out
    at, abort = aborts[-1]
    found = _ABORT_REVISION.search(str(abort.get("message")))
    out.update(abort_event_utc=iso(at), aborted_revision=found.group(1) if found else None)
    candidates = []
    for rs in replicasets:
        meta = rs.get("metadata") or {}
        created = parse_time(meta.get("creationTimestamp"))
        owned = any(o.get("kind") == "Rollout" for o in meta.get("owners") or [])
        label = str((meta.get("labels") or {}).get(VERSION_LABEL))
        if owned and version is not None and label == str(version) and created and created <= at:
            candidates.append((created, rs))
    if not candidates:
        out["abort_to_stable_reason"] = (
            f"no collected ReplicaSet of the Rollout labelled with version {version}"
        )
        return out
    _, canary = max(candidates, key=lambda pair: pair[0])
    name = str((canary.get("metadata") or {}).get("name"))
    out["canary_replicaset"] = name
    if (canary.get("status") or {}).get("replicas") not in (0, None):
        out["abort_to_stable_reason"] = "the canary ReplicaSet still had pods when collected"
        return out
    deletes = [
        (t, e)
        for t, e in timed
        if t >= at
        and e.get("reason") == "SuccessfulDelete"
        and (e.get("object") or {}).get("kind") == "ReplicaSet"
        and (e.get("object") or {}).get("name") == name
    ]
    if not deletes:
        out["abort_to_stable_reason"] = f"no SuccessfulDelete event of {name} after the abort"
        return out
    if any(int(e.get("count") or 1) > 1 for _, e in deletes):
        out["abort_to_stable_reason"] = (
            f"a SuccessfulDelete event of {name} was combined by Kubernetes (count > 1)"
        )
        return out
    done = deletes[-1][0]
    out.update(
        canary_last_pod_deleted_utc=iso(done), abort_to_stable_seconds=(done - at).total_seconds()
    )
    return out


def pr5_pr6(
    collected: Collected,
    run: ReplayRun,
    months: Sequence[str],
    since: datetime | None = None,
    until: datetime | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """PR5 and PR6 over the collected ``promotion`` runs; the runs left out (see
    :class:`RunScope`) are listed in ``excluded_runs`` of both."""
    prs = {int(p["number"]): p for p in collected.pull_requests if p.get("number") is not None}
    recorded, pending = run.run_month(), run.pending_run_month()
    promotions, rollbacks, excluded = [], [], []
    for r in collected.dag_runs:
        if r.get("dag_id") != "promotion":
            continue
        scope = run_scope(r, recorded, pending, months, since, until)
        if not scope.counted:
            excluded.append(excluded_run(r, scope))
            continue  # a cut-off month is left out of every statistic, and so is a run outside
        tasks = collected.tasks.get(("promotion", str(r["run_id"])), [])
        merge = _result(tasks, "wait_merge")
        opened = _result(tasks, "open_pull_request")
        rollout_task = next((t for t in tasks if t.get("task_id") == "wait_rollout"), None)
        pr_number = opened.get("pr") if isinstance(opened, Mapping) else None
        merged_at = merge.get("merged_at") if isinstance(merge, Mapping) else None
        source = "wait_merge result"
        if not merged_at and pr_number is not None and int(pr_number) in prs:
            merged_at, source = prs[int(pr_number)].get("merged"), "pull request (gh)"
        if _state(tasks, "finalize") == "success":
            minutes = minutes_between(merged_at, _end(rollout_task))
            promotions.append(
                {
                    "run_id": r["run_id"],
                    "version": (r.get("conf") or {}).get("version"),
                    "pr": pr_number,
                    "merged_at": merged_at,
                    "merged_at_source": source,
                    "wait_rollout_end": _end(rollout_task),
                    "minutes": minutes,
                    "met": None if minutes is None else minutes <= PR5_MINUTES,
                    "in_driver_record": scope.in_record,
                }
            )
        revert = next((t for t in tasks if t.get("task_id") == REVERT_TASK), None)
        if revert is not None and revert.get("state") == "success":
            rollout = _result(tasks, "wait_rollout")
            timeline = rollout.get("timeline") if isinstance(rollout, Mapping) else None
            abort_t = next(
                (e.get("t") for e in timeline or [] if isinstance(e, Mapping) and e.get("aborted")),
                None,
            )
            git_revert = None
            start, end = parse_time(revert.get("start_date")), parse_time(revert.get("end_date"))
            if start and end:
                git_revert = (end - start).total_seconds()
            stable = abort_to_stable(
                collected.cluster_items("events-serving.json"),
                collected.cluster_items("replicasets-serving.json"),
                (r.get("conf") or {}).get("version"),
                parse_time((rollout_task or {}).get("start_date")),
                parse_time(abort_t) or parse_time(_end(rollout_task)),
            )
            seconds = stable["abort_to_stable_seconds"]
            rollbacks.append(
                {
                    "run_id": r["run_id"],
                    "version": (r.get("conf") or {}).get("version"),
                    "rollout_result": rollout.get("result")
                    if isinstance(rollout, Mapping)
                    else None,
                    "abort_observed_utc": abort_t,
                    **stable,
                    "git_revert_seconds": git_revert,
                    "git_revert_measure": "duration of the task revert: revert pull request "
                    "opened, merged and rolled out (not the automatic rollback)",
                    "met": None if seconds is None else seconds <= PR6_SECONDS,
                    "in_driver_record": scope.in_record,
                }
            )
    apart = {
        "time_window": time_window(since, until),
        "excluded_runs": excluded,
        "excluded_counts": dict(Counter(str(e["reason"]) for e in excluded)),
    }
    return (
        {
            "target": f"<= {PR5_MINUTES:g} minutes from the merge of the promotion pull request "
            "to the end of wait_rollout",
            "values": promotions,
            "met_all": all(p["met"] for p in promotions if p["met"] is not None)
            if any(p["met"] is not None for p in promotions)
            else None,
            **apart,
        },
        {
            "target": f"<= {PR6_SECONDS:g} seconds from the abort of the Rollout to only stable "
            "pods (abort_to_stable_seconds); git_revert_seconds is reported beside it",
            "values": rollbacks,
            "met_all": all(p["met"] for p in rollbacks if p["met"] is not None)
            if any(p["met"] is not None for p in rollbacks)
            else None,
            **apart,
        },
    )


def pr12(collected: Collected, since: datetime | None, until: datetime | None) -> dict[str, Any]:
    """Cost records of the training and monitoring runs (Eq. 16)."""
    rows, outside = [], 0
    for r in collected.mlflow_runs:
        tags = r.get("tags") or {}
        if tags.get("role") == "challenger":
            kind = "training"
        elif tags.get("monitoring") in ("drift", "performance"):
            kind = f"monitoring:{tags['monitoring']}"
        else:
            continue
        start = parse_time(r.get("start_time"))
        if since and start and (start < since or (until is not None and start > until)):
            outside += 1
            continue
        m = r.get("metrics") or {}
        rows.append(
            {
                "run_id": r["run_id"],
                "kind": kind,
                "start_time": r.get("start_time"),
                "status": r.get("status"),
                "cpu_time_s": m.get(COST_CPU),
                "peak_rss_mb": m.get(COST_MEMORY),
                "energy_kwh": m.get(COST_ENERGY),
                "has_cost": all(m.get(k) is not None for k in (COST_CPU, COST_MEMORY, COST_ENERGY)),
            }
        )
    with_cost = [r for r in rows if r["has_cost"]]
    by_kind: dict[str, dict[str, Any]] = {}
    for kind in sorted({r["kind"] for r in rows}):
        part = [r for r in rows if r["kind"] == kind]
        by_kind[kind] = {
            "runs": len(part),
            "with_cost": sum(r["has_cost"] for r in part),
            "cpu_time_s": sum(r["cpu_time_s"] or 0 for r in part),
            "energy_kwh": sum(r["energy_kwh"] or 0 for r in part),
        }
    share = len(with_cost) / len(rows) if rows else None
    return {
        "target": "100 % of the training and monitoring runs carry CPU time, peak memory and "
        "energy",
        "metrics": [COST_CPU, COST_MEMORY, COST_ENERGY],
        "runs": len(rows),
        "with_cost": len(with_cost),
        "share": share,
        "met": None if share is None else share == 1.0,
        "cpu_time_s_sum": sum(r["cpu_time_s"] or 0 for r in rows),
        "energy_kwh_sum": sum(r["energy_kwh"] or 0 for r in rows),
        "by_kind": by_kind,
        "runs_outside_replay": outside,
        "values": rows,
    }


# --------------------------------------------------------------------------- loop events
def _gate_failures(result: Any) -> list[str]:
    if not isinstance(result, Mapping):
        return []
    report = result.get("gate") if isinstance(result.get("gate"), Mapping) else result
    out = []
    for c in report.get("conditions") or []:
        if isinstance(c, Mapping) and c.get("verdict") == "fail":
            out.append(f"{c.get('id')}:{c.get('name')}")
    if not report.get("conditions") and report.get("passed") is False:
        out = [str(x) for x in report.get("reasons") or []]
    return out


def _check_split_run_id(results: Mapping[str, Any]) -> str | None:
    value = results.get("check_split")
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return value.get("run_id")
    split = results.get("temporal_split")
    return split.get("run_id") if isinstance(split, Mapping) else None


def loop_events(run: ReplayRun, collected: Collected, months: Sequence[str]) -> list[dict]:
    """One row per loop event, from the driver's run records (month = step of the record)."""
    from harness.replay.output import promotion_outcome

    mlflow = {r["run_id"]: r for r in collected.mlflow_runs}
    events: list[dict[str, Any]] = []
    for r in sorted(run.runs, key=lambda x: str(x.get("start_date") or x.get("run_after") or "")):
        month = str(r.get("step", ""))[:7]
        if month not in months:
            continue
        tasks = r.get("tasks") or {}
        results = r.get("results") or {}
        base = {
            "month": month,
            "utc": r.get("start_date"),
            "dag_id": r["dag_id"],
            "run_id": r["run_id"],
        }

        def state(task: str, tasks: Mapping[str, Any] = tasks) -> str | None:
            return (tasks.get(task) or {}).get("state")

        if r["dag_id"] == "training":
            decision = results.get("decide_retrain")
            dec = decision if isinstance(decision, Mapping) else {}
            reasons = dec.get("reasons")
            events.append(
                {
                    **base,
                    "event": "retraining_decision",
                    "value": dec.get("decision")
                    or ("skip" if state("skip_and_log") == "success" else None),
                    "detail": {
                        "reasons": reasons,
                        "batch": dec.get("batch"),
                        "trigger": dec.get("trigger"),
                        "conf": r.get("conf"),
                    },
                }
            )
            if state("temporal_split") == "success":
                mlflow_run = mlflow.get(_check_split_run_id(results) or "") or {}
                tags = mlflow_run.get("tags") or {}
                events.append(
                    {
                        **base,
                        "event": "training",
                        "value": tags.get("batch") or dec.get("batch"),
                        "detail": {
                            "mlflow_run_id": mlflow_run.get("run_id"),
                            "state": r.get("state"),
                        },
                    }
                )
                if state("quality_gate") in ("success", "failed"):
                    gate = results.get("quality_gate")
                    report = gate.get("gate", gate) if isinstance(gate, Mapping) else None
                    verdict = tags.get("gate_verdict") or (
                        report.get("verdict") if isinstance(report, Mapping) else None
                    )
                    events.append(
                        {
                            **base,
                            "event": "gate_verdict",
                            "value": verdict,
                            "detail": {
                                "failing_conditions": _gate_failures(gate),
                                "rejection_reasons": tags.get("rejection_reasons"),
                            },
                        }
                    )
                if state("register_challenger") == "success":
                    reg = results.get("register_challenger")
                    version = tags.get("registered_version") or (
                        reg.get("registered_version") if isinstance(reg, Mapping) else None
                    )
                    if version is not None:
                        events.append(
                            {
                                **base,
                                "event": "registered_challenger",
                                "value": version,
                                "detail": {},
                            }
                        )
        elif r["dag_id"] == "promotion":
            outcome = promotion_outcome(r)
            kind = {"promoted": "promotion", "rolled_back": "rollback"}.get(
                outcome, "promotion_run"
            )
            events.append(
                {
                    **base,
                    "event": kind,
                    "value": (r.get("conf") or {}).get("version"),
                    "detail": {"outcome": outcome, "state": r.get("state")},
                }
            )
    for d in run.days:
        if month_of(d["date"]) in months and d.get("serving_version") is not None:
            events.append(
                {
                    "month": month_of(d["date"]),
                    "utc": d["date"],
                    "dag_id": None,
                    "run_id": None,
                    "event": "champion_by_date",
                    "value": d.get("serving_version"),
                    "detail": {},
                }
            )
    return events


# --------------------------------------------------------------------------- output
def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf, fieldnames=list(columns), lineterminator="\n", extrasaction="ignore"
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                c: json.dumps(row.get(c), sort_keys=True, default=str)
                if isinstance(row.get(c), dict | list)
                else row.get(c)
                for c in columns
            }
        )
    path.write_text(buf.getvalue(), encoding="utf-8")


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")


MONTHLY_COLUMNS = (
    "month",
    "rows",
    "versions",
    "E",
    "E_B",
    "E_b",
    "E_0",
    "report_online_mae",
    "report_difference",
    "report_status",
    "log_records_repeated_key",
    "label_rows_repeated_key",
    "log_records_beyond_labels",
    "unmatched_log",
    "excluded_keys",
    "trainings",
    "promotions",
    "rollbacks",
    "unreproduced_versions",
    "labels_source",
)


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _counts(counts: Mapping[str, int] | None) -> str:
    return ", ".join(f"{k} {n}" for k, n in sorted((counts or {}).items())) or "none"


def reproduction_counts(reproduction: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    """Serving fits by result: ``exact``, ``within_tolerance`` (both used) and ``not_used``."""
    out = {"exact": 0, "within_tolerance": 0, "not_used": 0}
    for info in reproduction.values():
        kind = "not_used" if info.get("error") else info.get("reproduction") or "exact"
        out[kind] += 1
    return out


def _reproduction_text(info: Mapping[str, Any]) -> str:
    if info.get("reproduction") != "within_tolerance":
        return "reproduced exactly"
    parts = [
        f"{name}: scored {c['scored']!r}, logged {c['logged']!r}, difference {c['difference']!r}"
        for name in ("a", "b", "b0")
        for c in [info.get(f"val_mae_{name}") or {}]
        if c.get("reproduction") == "within_tolerance"
    ]
    tol = f"{REPRODUCTION_REL_TOL:g}"
    return f"reproduced within a relative difference of {tol} ({'; '.join(parts)})"


def render_markdown(result: Mapping[str, Any]) -> str:
    """``analysis.md``: definitions and tables, no interpretation."""
    lines = [
        "# Analysis of a collected replay",
        "",
        f"Replay folder: `{result['run']}`; collected folder: `{result['collected']}`; "
        f"written {result['written_utc']}.",
        "",
        "Definitions (report Section 5, Eq. (14) to (16), Table 21; M4 brief 7): `E` = MAE "
        "of the served, clipped predictions on the evaluation rows (rows of the month's "
        "labels that the framework's join pairs with a live prediction-log record) (Eq. 14); "
        "`E_B`, `E_b` = MAE of B0 and of variant (b) of the serving fit of each row; `E_0` = "
        "MAE of variant (a) of the reference fit L0 (batch 2023-12, seed 42); all with the "
        "serving clip. `rho_B = 1 - sum E / sum E_B`, `rho_L = 1 - sum E / sum E_0` "
        "(Eq. 15). Three one-sided Wilcoxon signed-rank tests with the Holm adjustment, "
        f"family-wise level {ALPHA} (L739); fewer than {MIN_PAIRS} pairs: computed and "
        'marked "cannot reach significance".',
        "",
        f"Replayed months: {', '.join(result['months']) or 'none'}. Cut off by the end of "
        f"the replay (left out): {', '.join(result['months_cut_off']) or 'none'}.",
        "",
        "## Monthly values",
        "",
        "| Month | Rows | Versions | E | E_B | E_b | E_0 | Report | Difference |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in result["monthly"]:
        lines.append(
            f"| {r['month']} | {r['rows']} | {_fmt(r['versions'])} | {_fmt(r['E'])} | "
            f"{_fmt(r['E_B'])} | {_fmt(r['E_b'])} | {_fmt(r['E_0'])} | "
            f"{_fmt(r['report_online_mae'])} | {_fmt(r['report_difference'])} |"
        )
    tests = result["tests"]
    lines += [
        "",
        "## Effect sizes",
        "",
        "| Name | Value | Target | Met | Months |",
        "|---|---|---|---|---|",
    ]
    for name, e in tests["effect_sizes"].items():
        lines.append(
            f"| {name} | {_fmt(e['value'])} | {e['target']} | {_fmt(e['met'])} | "
            f"{', '.join(e['months'])} |"
        )
    lines += [
        "",
        "## Tests",
        "",
        "| Test | Pairs | Zeros | Statistic | p | Method | p (Holm) | Significant | Note |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for t in tests["tests"].values():
        note = "cannot reach significance" if t["cannot_reach_significance"] else (t["note"] or "")
        lines.append(
            f"| {t['hypothesis']} | {t['pairs']} | {t['zero_differences']} | "
            f"{_fmt(t['statistic'])} | {_fmt(t['pvalue'])} | {_fmt(t['method'])} | "
            f"{_fmt(t['pvalue_holm'])} | {t['significant']} | {note} |"
        )
    req = result["requirements"]
    lines += ["", "## Requirements", "", "| Requirement | Target | Result |", "|---|---|---|"]
    lines.append(
        f"| PR4 | {req['PR4']['target']} | {req['PR4']['measured']} batches measured, "
        f"max {_fmt(req['PR4']['max_minutes'])} min, all met: "
        f"{_fmt(req['PR4']['met_all'])}; ingestion runs by path of the training: "
        f"{_counts(req['PR4'].get('paths'))} |"
    )
    lines.append(
        f"| PR5 | {req['PR5']['target']} | {len(req['PR5']['values'])} promotions, "
        f"all met: {_fmt(req['PR5']['met_all'])}; promotion runs left out: "
        f"{_counts(req['PR5'].get('excluded_counts'))} |"
    )
    lines.append(
        f"| PR6 | {req['PR6']['target']} | {len(req['PR6']['values'])} rollbacks "
        "(abort_to_stable_seconds; git_revert_seconds beside it in requirements.json), "
        f"all met: {_fmt(req['PR6']['met_all'])} |"
    )
    p11 = req["PR11"]
    not_recorded = (p11.get("not_in_driver_record") or {}).get("final_runs")
    lines.append(
        f"| PR11 | {p11['target']} | {p11['without_manual_help']} of "
        f"{p11['final_runs']} ({_fmt(p11['share'])}), met: {_fmt(p11['met'])}; of these, "
        f"not in the driver's record: {_fmt(not_recorded)}; runs left out: "
        f"{_counts(p11.get('excluded_counts'))} |"
    )
    lines.append(
        f"| PR12 | {req['PR12']['target']} | {req['PR12']['with_cost']} of "
        f"{req['PR12']['runs']}; CPU {_fmt(req['PR12']['cpu_time_s_sum'])} s, energy "
        f"{_fmt(req['PR12']['energy_kwh_sum'])} kWh |"
    )
    lines += ["", "## Loop events", "", "| Month | Event | Count |", "|---|---|---|"]
    counts = Counter(
        (e["month"], e["event"]) for e in result["events"] if e["event"] != "champion_by_date"
    )
    for (month, event), n in sorted(counts.items()):
        lines.append(f"| {month} | {event} | {n} |")
    if result["reproduction"]:
        counts = result.get("reproduction_counts") or reproduction_counts(result["reproduction"])
        lines += [
            "",
            "## Serving fits",
            "",
            f"Reproduced exactly: {counts['exact']}; within a relative difference of "
            f"{REPRODUCTION_REL_TOL:g} (used): {counts['within_tolerance']}; not used: "
            f"{counts['not_used']}.",
            "",
            "| Version | Result |",
            "|---|---|",
        ]
        for v, info in sorted(result["reproduction"].items()):
            lines.append(f"| {v} | {info.get('error') or _reproduction_text(info)} |")
    lines += [
        "",
        "## Repeated trips in the prediction log",
        "",
        DUPLICATES_NOTE,
        "",
        "| Month | Repeated-key records | Label rows | Beyond labels | Unmatched log |",
        "|---|---|---|---|---|",
    ]
    for r in result["monthly"]:
        lines.append(
            f"| {r['month']} | {_fmt(r.get('log_records_repeated_key'))} | "
            f"{_fmt(r.get('label_rows_repeated_key'))} | "
            f"{_fmt(r.get('log_records_beyond_labels'))} | {_fmt(r.get('unmatched_log'))} |"
        )
    lines += ["", "## Slices", "", result["slices_note"], ""]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- analysis
@dataclass
class AnalyseOptions:
    run: Path
    collected: Path | None = None
    data: Path | None = None


@dataclass
class Analysis:
    """Runs the analysis on loaded inputs with injected models (tests use fakes)."""

    run: ReplayRun
    collected: Collected
    labels: Callable[[str], Any]
    label_info: Callable[[], dict[str, Any]]
    models: ModelProvider
    clip: tuple[float, float]
    prediction_prefix: str
    lineage: dict[str, Any] = field(default_factory=dict)
    config: Any = None  # training configuration: slice definitions of the framework
    now: Callable[[], datetime] = lambda: datetime.now(UTC)

    def log_frame(self, month: str) -> Any:
        import fsspec

        from mlops_framework.common.config import STAGES
        from mlops_framework.common.months import Month
        from mlops_framework.common.storage import DataStore
        from mlops_framework.monitoring.performance import month_days
        from mlops_framework.monitoring.predictions import read_prediction_log

        root = (self.collected.folder / "predictions" / "objects").resolve().as_posix()
        store = DataStore(
            fsspec.filesystem("file"),
            {s: f"{root}/../_{s}" for s in STAGES} | {"predictions": root},
        )
        start, end = month_days(Month.parse(month))
        batch = read_prediction_log(store, self.prediction_prefix, start, end)
        return batch.frame, batch.counts()

    def compute(self) -> dict[str, Any]:
        months, cut_off = self.run.replayed_months()
        infos = version_infos(self.collected)
        l0, l0_info = self.models.l0()
        fits: dict[str, ServingFit | ReproductionError] = {}
        reproduction: dict[str, dict[str, Any]] = {}
        monthly: list[dict[str, Any]] = []
        errors: list[str] = []
        events = loop_events(self.run, self.collected, months)
        slices: list[dict[str, Any]] = []
        for month in months:
            try:
                labels = self.labels(month)
            except LabelError as exc:
                errors.append(str(exc))
                monthly.append(
                    {
                        "month": month,
                        "rows": 0,
                        "labels_error": str(exc),
                        "E": None,
                        "E_B": None,
                        "E_b": None,
                        "E_0": None,
                    }
                )
                continue
            frame, log_counts = self.log_frame(month)
            rows, online = evaluation_rows(frame, labels)
            repeats = repeated_keys(frame, labels)
            for v in sorted(set(rows["model_version"])):
                if v in fits:
                    continue
                info = infos.get(v)
                try:
                    if info is None:
                        raise ReproductionError(
                            f"version {v} is not in the collected MLflow data (versions.json)"
                        )
                    fits[v] = self.models.serving_fit(info)
                    reproduction[v] = {"error": None, **fits[v].checks}
                except ReproductionError as exc:
                    log.error("%s", exc)
                    fits[v] = exc
                    reproduction[v] = {"error": str(exc), "reproduction": "not_used"}
            values = month_errors(rows, fits, l0, self.clip)
            if self.config is not None and len(rows):
                import numpy as np

                l0_pred = np.clip(l0.predict(rows), *self.clip)
                slices += online_slices(
                    month, rows, rows["served"].to_numpy(), l0_pred, self.config
                )
            values["E"] = online["mae"]  # the framework's value (equal to the rows' MAE)
            report = self.collected.performance_report(month)
            report_mae = ((report or {}).get("online") or {}).get("mae")
            month_events = Counter(e["event"] for e in events if e["month"] == month)
            monthly.append(
                {
                    "month": month,
                    **values,
                    "versions": sorted(values["rows_by_version"]),
                    **repeats,
                    "unmatched_log": online["unmatched_log"],
                    "excluded_keys": online["excluded_keys"],
                    "online": online,
                    "prediction_log": log_counts,
                    "report_online_mae": report_mae,
                    "report_difference": None
                    if report_mae is None or values["E"] is None
                    else values["E"] - float(report_mae),
                    "report_status": (report or {}).get("status"),
                    "report_champion_version": (report or {}).get("champion_version"),
                    "trainings": month_events.get("training", 0),
                    "promotions": month_events.get("promotion", 0),
                    "rollbacks": month_events.get("rollback", 0),
                    "labels_source": (self.label_info().get(month) or {}).get("source"),
                }
            )
        tests = run_tests([r for r in monthly if not r.get("labels_error")])
        since = parse_time(self.run.state.get("started_utc"))
        until = parse_time(self.run.state.get("finished_utc")) or parse_time(
            self.collected.manifest.get("started_utc")
        )
        if cut_off:  # runs after the last replayed month belong to a cut-off month
            until = (self.run.month_end(months[-1]) or until) if months else since
        p5, p6 = pr5_pr6(self.collected, self.run, months, since, until)
        requirements = {
            "PR4": pr4(self.collected, months),
            "PR5": p5,
            "PR6": p6,
            "PR11": pr11(self.collected, self.run, months, since, until),
            "PR12": pr12(self.collected, since, until),
        }
        note = SLICES_NOTE if self.config is not None else "No slices: no training configuration."
        return {
            "run": self.run.folder.as_posix(),
            "collected": self.collected.folder.as_posix(),
            "written_utc": iso(self.now()),
            "months": months,
            "months_cut_off": cut_off,
            "monthly": monthly,
            "tests": tests,
            "events": events,
            "requirements": requirements,
            "slices": slices,
            "slices_note": note,
            "reproduction": reproduction,
            "reproduction_counts": reproduction_counts(reproduction),
            "l0": l0_info,
            "labels": self.label_info(),
            "errors": errors,
        }

    def write(self, out: Path, result: Mapping[str, Any], inputs: Mapping[str, Any]) -> None:
        out.mkdir(parents=False, exist_ok=False)
        monthly_rows = [
            {
                **r,
                "versions": ",".join(r.get("versions") or []),
                "unreproduced_versions": ",".join(r.get("unreproduced_versions") or []),
            }
            for r in result["monthly"]
        ]
        write_csv(out / "monthly.csv", monthly_rows, MONTHLY_COLUMNS)
        write_json(
            out / "tests.json",
            {
                "months": result["months"],
                "months_cut_off": result["months_cut_off"],
                **result["tests"],
            },
        )
        write_csv(
            out / "events.csv",
            result["events"],
            ("month", "utc", "event", "value", "dag_id", "run_id", "detail"),
        )
        write_json(
            out / "requirements.json", {"months": result["months"], **result["requirements"]}
        )
        write_csv(
            out / "slices.csv",
            result["slices"],
            SLICE_COLUMNS,
        )
        (out / "analysis.md").write_text(render_markdown(result), encoding="utf-8")
        write_json(
            out / "manifest.json",
            {
                "format": 1,
                "written_utc": result["written_utc"],
                **self.lineage,
                "inputs": inputs,
                "months": result["months"],
                "months_cut_off": result["months_cut_off"],
                "monthly_detail": result["monthly"],
                "labels": result["labels"],
                "serving_fits": result["reproduction"],
                "serving_fit_reproduction": result["reproduction_counts"],
                "l0": result["l0"],
                "errors": result["errors"],
            },
        )


SLICE_COLUMNS = ("month", "series", "slice_kind", "slice_value", "rows", "mae", "eligible")


def online_slices(month: str, rows: Any, served: Any, l0_pred: Any, config: Any) -> list[dict]:
    """MAE per slice of the loop and of L0 on the evaluation rows of a month.

    Slices, minimum count and function are the framework's (``training.evaluation`` through
    ``evaluate_predictions``: ``config.evaluation.slices`` and ``min_slice_size``), as in the
    training evaluation and the gate.
    """
    from mlops_framework.training.pipeline import evaluate_predictions

    out: list[dict[str, Any]] = []
    if not len(rows):
        return out
    for series, pred in (("loop", served), ("l0", l0_pred)):
        for s in evaluate_predictions(rows, pred, config).slices:
            out.append(
                {
                    "month": month,
                    "series": series,
                    "slice_kind": s.column,
                    "slice_value": s.value,
                    "rows": s.n,
                    "mae": s.mae,
                    "eligible": s.eligible,
                }
            )
    return out


SLICES_NOTE = (
    "Online slices computed by the analysis on the evaluation rows (loop: the served, clipped "
    "predictions; l0: variant (a) of version 1 with the serving clip), with the framework's "
    "slice definitions, minimum count and function (training.evaluation). They are not values "
    "of the stored performance reports, which hold no slices."
)


# --------------------------------------------------------------------------- wiring
def input_hashes(run: ReplayRun, collected: Collected) -> dict[str, Any]:
    files = {}
    for name in (
        "state.json",
        "records.json",
        "summary.json",
        "dag_runs.json",
        "days.json",
        "timeline.json",
    ):
        path = run.folder / name
        if path.is_file():
            files[f"run/{name}"] = file_sha256(path)
    for rel in (
        "manifest.json",
        "mlflow/runs.json",
        "mlflow/versions.json",
        "mlflow/models/index.csv",
        "airflow/dag_runs.json",
        "airflow/task_instances.json",
        "github/pull_requests.json",
        "predictions/index.csv",
        "stores/raw.csv",
        "stores/features.csv",
    ):
        path = collected.folder / rel
        if path.is_file():
            files[f"collected/{rel}"] = file_sha256(path)
    for _month, entry in sorted((run.records.get("files") or {}).items()):
        if entry.get("path") and (run.folder / entry["path"]).is_file():
            files[f"run/{entry['path']}"] = file_sha256(run.folder / entry["path"])
    return files


def _settings() -> Any:
    """The configuration (``configs/``, ``MLOPS_CONFIG_DIR``); a seam for the tests."""
    from mlops_framework.common.config import Settings

    return Settings()


def build_analysis(options: AnalyseOptions) -> tuple[Analysis, dict[str, Any], Any]:
    from harness.replay.driver import default_lineage
    from mlops_framework.common.storage import DataStore

    run = ReplayRun.load(options.run)
    collected = Collected.load(options.collected or Collected.newest(options.run))
    if options.data is None or not (options.data / "features").is_dir():
        raise AnalysisError(f"no stored data at {options.data} (--data-dir <main checkout>/data)")
    settings = _settings()
    store = DataStore.local(options.data)
    work = tempfile.TemporaryDirectory(prefix="replay-analyse-")
    labels = Labels(store, settings.contract, run, collected, Path(work.name))
    infos = version_infos(collected)
    models = CollectedModels(collected, infos, labels.table, settings.training)
    analysis = Analysis(
        run=run,
        collected=collected,
        labels=labels.table,
        label_info=lambda: labels.info,
        models=models,
        clip=(settings.serving.clip.min_minutes, settings.serving.clip.max_minutes),
        prediction_prefix=settings.monitoring.prediction_log.prefix,
        lineage=default_lineage(),
        config=settings.training,
    )
    inputs = {"data_dir": options.data.as_posix(), "files": input_hashes(run, collected)}
    return analysis, inputs, work


def add_analyse_parser(rsub: Any) -> None:
    p = rsub.add_parser("analyse", help="offline analysis of a collected replay (M4 brief 7)")
    p.add_argument("--run", type=Path, required=True, help="replay output folder")
    p.add_argument(
        "--collected",
        type=Path,
        default=None,
        help="collected folder (default: the newest collected-* in --run)",
    )
    p.add_argument(
        "--data-dir",
        dest="data_dir",
        type=Path,
        default=argparse.SUPPRESS,  # also given before the command: python -m harness --data-dir
        help="stored data of the main checkout (its data/ folder; required here or as the "
        "harness option)",
    )


def main(args: Any) -> int:
    """``replay analyse``: exit code 0, 1 (a month or version not analysed), 2 (inputs)."""
    data_dir = getattr(args, "data_dir", None)
    if data_dir is None:
        log.error("replay analyse needs --data-dir (the data/ folder of the main checkout)")
        return 2
    options = AnalyseOptions(run=Path(args.run), collected=args.collected, data=Path(data_dir))
    try:
        analysis, inputs, work = build_analysis(options)
        with work:
            result = analysis.compute()
            stamp = analysis.now().strftime("%Y%m%dT%H%M%SZ")
            out = options.run / f"analysis-{stamp}"
            analysis.write(out, result, inputs)
    except AnalysisError as exc:
        log.error("%s", exc)
        return 2
    failed = [v for v, r in result["reproduction"].items() if r.get("error")] + result["errors"]
    print(
        json.dumps(
            {
                "folder": out.as_posix(),
                "months": result["months"],
                "months_cut_off": result["months_cut_off"],
                "not_analysed": failed,
                "serving_fit_reproduction": result["reproduction_counts"],
            },
            indent=2,
        )
    )
    return 1 if failed else 0
