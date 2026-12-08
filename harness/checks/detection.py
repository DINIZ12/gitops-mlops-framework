"""PR7A and PR7B: offline detection tests of the monitoring (M4 brief section 5, D37, D40).

PR7A (input drift): for each test month ``m`` the champion is variant (a) of batch ``m-1``
(seed 42). The requests of the month are replayed day by day into a temporary store, with
the three input-shift scenarios S1-S3 of R5 applied from day 1 and the unchanged month as
paired control, and the framework's daily drift check runs on the 7-day windows. The
false-alarm series replays the held-out half of each champion's training months against a
reference built from the other half.

PR7B (concept shift): the monthly performance check of month ``m`` with the labels shifted
by S4 (inputs unchanged) and with the unchanged labels as paired control.

Every limit and window size comes from ``configs/monitoring.yaml`` (``ctx.monitoring``);
the drift scores, the persistence rule, the join and the performance condition come from
:mod:`mlops_framework.monitoring`.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from typing import Any

import numpy as np
import pandas as pd

from harness import REFERENCE_BATCH, REFERENCE_SEED, sensitivity
from harness.checks.shift import (
    R5_SEED,
    S1_FACTOR,
    S2_BOROUGH,
    S2_FACTOR,
    S3_FACTOR,
    S4_COVERAGE,
    S4_FACTOR,
)
from harness.detection import (
    SPLIT_SEED,
    Accepted,
    DailyRun,
    accept,
    by_day,
    daily_runs,
    detection_delay,
    held_out_mask,
    inside_run_dates,
    is_attributable,
    temporary_store,
    within,
    write_log_day,
)
from harness.env import HarnessContext, json_hash
from harness.fits import FitRecord, FitRequest, base_model, fit
from harness.frames import aligned_from_raw, request_view
from harness.results import CheckOutput
from harness.scenarios import (
    NIGHT_HOURS,
    busiest_zones,
    concept_shift,
    resample_rows,
    scale_distance,
)
from mlops_framework.common.config import MonitoringConfig
from mlops_framework.common.months import Month
from mlops_framework.common.schema import enforce_schema
from mlops_framework.common.storage import DataStore
from mlops_framework.features import REQUEST_FIELDS, TARGET, borough_of, build_serving_frame
from mlops_framework.features.pipeline import features_key
from mlops_framework.model.predictor import DurationPredictor
from mlops_framework.monitoring.drift import compute_drift, store_drift_report
from mlops_framework.monitoring.performance import ChampionInfo, compute_performance
from mlops_framework.monitoring.reference import publish_reference
from mlops_framework.training.data import load_features, plan_batch
from mlops_framework.training.pipeline import evaluate_predictions
from mlops_framework.validation.pipeline import batch_key

log = logging.getLogger("harness.detection")

#: Test months of D40 (the first five later months of R5).
TEST_MONTHS: tuple[str, ...] = ("2024-01", "2024-07", "2025-01", "2025-07", "2026-01")
#: Input scenarios of PR7A; ``control`` is the unchanged month.
INPUT_SCENARIOS: tuple[str, ...] = ("control", "S1", "S2", "S3")
#: PR7A counts a run as detected when its delay is at most this many daily runs.
DETECTION_DAYS = 7
#: Targets of the report (PR7a, PR7b).
TARGET_DETECTED = 14
TARGET_FALSE_ALARM_SHARE = 0.05
TARGET_PR7B_DETECTED = 4
#: Variants of the labels in PR7B; the first one is the primary result.
LABEL_VARIANTS: tuple[str, ...] = ("control", "S4", "S4_with_over_60")

PR7A_PARAMETERS: dict[str, Any] = {
    "test_months": list(TEST_MONTHS),
    "champion": "variant (a) of batch m-1, seed 42, production training configuration",
    "scenarios": {
        "S1": {"trip_distance_factor": S1_FACTOR},
        "S2": {"pickup_borough": S2_BOROUGH, "weight": S2_FACTOR, "seed": R5_SEED},
        "S3": {"pickup_hours": list(NIGHT_HOURS), "weight": S3_FACTOR, "seed": R5_SEED},
    },
    "detection_days": DETECTION_DAYS,
    "split_seed": SPLIT_SEED,
    "targets": {"detected_within_7": TARGET_DETECTED, "false_alarm_share_max": 0.05},
}
PR7B_PARAMETERS: dict[str, Any] = {
    "test_months": list(TEST_MONTHS),
    "champion": "variant (a) of batch m-1, seed 42, production training configuration",
    "S4": {"coverage": S4_COVERAGE, "factor": S4_FACTOR},
    "label_variants": list(LABEL_VARIANTS),
    "targets": {"detected": TARGET_PR7B_DETECTED},
}

METHOD = {
    "requests": (
        "The requests of a month are the rows of its validated batch (stage validated, "
        "canonical schema) whose pick-up time lies in the month; rows with a pick-up time "
        "outside the month are not sent and are counted. Each row becomes the JSON body of "
        "one trip (the eight request fields, pick-up time as naive ISO 8601) and is checked "
        "with the service's request model (model_api.schemas.build_request_models with "
        "configs/serving.yaml); refused trips are counted by reason. An accepted trip is "
        "logged as the API logs it (trip_record), with the champion's raw and clipped "
        "prediction, in one prediction-log object per pick-up date, traffic class live."
    ),
    "day_of_a_request": (
        "The pick-up date of the trip as sent (date part of pickup_datetime); this is the "
        "partition the API writes and the drift window reads."
    ),
    "S1": (
        f"Request level: trip_distance x {S1_FACTOR} in every request of month m "
        "(harness.scenarios.scale_distance); no other field changes. A scaled distance above "
        "the service limit is refused by the request model and counted."
    ),
    "S2": (
        "Request level, resampling: the in-month requests of month m are resampled with "
        f"replacement to the same count (harness.scenarios.resample_rows, seed {R5_SEED}); a "
        f"request whose PULocationID lies in borough {S2_BOROUGH} (features.borough_of) has "
        f"weight {S2_FACTOR:g}, every other request weight 1. Request fields are not changed; "
        "a drawn request keeps its own pick-up time, so its day is its original pick-up date."
    ),
    "S3": (
        f"As S2, weight {S3_FACTOR:g} for requests whose pick-up hour (hour of the naive New "
        f"York pick-up time, the feature pickup_hour) is in {list(NIGHT_HOURS)}."
    ),
    "S4": (
        f"Labels only: the durations of the trips of month m's feature table that start in the "
        f"busiest pick-up zones (smallest set covering >= {S4_COVERAGE:.0%} of the trips of "
        f"that table, harness.scenarios.busiest_zones) are multiplied by {S4_FACTOR} "
        "(harness.scenarios.concept_shift). Primary variant 'S4': trips whose shifted duration "
        "exceeds the record rule's maximum (max_duration_min of the data contract) are "
        "dropped, as the feature stage would drop them; variant 'S4_with_over_60' keeps them."
    ),
    "held_out_split": (
        "For each of the champion's three training months the rows of its validated batch "
        "are split at trip level: a permutation from numpy default_rng([split_seed, "
        "month index]) puts its first floor(n/2) rows into the first half, the rest into the "
        "second; no row is in both. The reference is published (publish_reference) from "
        "feature tables that hold the rows of the stored feature table whose source row is "
        "in the first half; the requests are the second-half rows with a pick-up time in the "
        "month."
    ),
    "daily_runs": (
        "Run k = 0 has run date = day 1 of m (window = the last window_days days of m-1); "
        "run k = 1..K has run date = the day after day k. The window is the window_days days "
        "before the run date; days of m-1 carry the real, unshifted requests of m-1's "
        "validated batch. Each report is stored before the next run, so the persistence rule "
        "reads the previous day's report (compute_drift and store_drift_report)."
    ),
}


# --------------------------------------------------------------------------- champions
@dataclass
class Champion:
    """The champion of a test month: a cached harness fit of batch ``m-1``."""

    test_month: Month
    batch: Month
    window: tuple[Month, ...]
    predictor: DurationPredictor
    reference_mae: float
    record: FitRecord | None = None

    @property
    def version(self) -> str:
        """Version label used for the reference key and the prediction log."""
        return f"harness-{self.batch}"

    def summary(self) -> dict[str, Any]:
        info = self.record.info if self.record is not None else {}
        return {
            "test_month": str(self.test_month),
            "batch": str(self.batch),
            "seed": info.get("seed", REFERENCE_SEED),
            "training_window": [str(m) for m in self.window],
            "validation_month": str(self.batch),
            "reference_mae": self.reference_mae,
            "n_trees": info.get("n_trees"),
            "fit_dir": None if self.record is None else self.record.directory.name,
            "fit_cache_entry": info.get("key"),
            "from_cache": None if self.record is None else self.record.from_cache,
            "fit_wall_s": info.get("fit_wall_s"),
            "training_config_sha256": info.get("training_config_sha256"),
            "fit_code_sha256": info.get("fit_code_sha256"),
            "version_label": self.version,
        }


def champion(ctx: HarnessContext, test_month: str | Month) -> Champion:
    """Variant (a) of batch ``m-1``, seed 42, through the harness fit cache.

    For 2024-01 this is M0 (batch 2023-12), whose MAE is asserted against the reference.
    """
    m = Month.parse(test_month)

    def build() -> Champion:
        batch = m.shift(-1)
        if str(batch) == REFERENCE_BATCH:
            model = base_model(ctx)
            record, predictor = model.record, model.predictor
        else:
            log.info("champion of %s: fit of batch %s (cache or new fit)", m, batch)
            record = fit(ctx, FitRequest(str(batch), REFERENCE_SEED))
            predictor = record.predictor(ctx.config.num_threads)
        plan = plan_batch(batch, ctx.config)
        return Champion(m, batch, plan.window, predictor, record.mae, record)

    return ctx.memo(f"detection_champion_{m}", build)


# --------------------------------------------------------------------------- requests
def monitoring_config(ctx: HarnessContext) -> MonitoringConfig:
    if ctx.monitoring is None:
        raise RuntimeError("the harness context has no monitoring configuration")
    return ctx.monitoring


def trip_model(ctx: HarnessContext) -> Any:
    """The ``Trip`` request model of the service, built from ``configs/serving.yaml``."""
    from model_api.schemas import build_request_models

    return ctx.memo("trip_model", lambda: build_request_models(ctx.serving.request)[0])


def canonical_batch(ctx: HarnessContext, month: str | Month) -> pd.DataFrame:
    """The validated batch of ``month`` in the canonical schema (row positions kept)."""
    m = Month.parse(month)

    def build() -> pd.DataFrame:
        raw = ctx.store.read_parquet("validated", batch_key(m)).reset_index(drop=True)
        columns = ctx.contract.columns
        frame = enforce_schema(raw, required=columns.required, optional=columns.optional).frame
        if len(frame) != len(raw):
            raise RuntimeError(f"{m}: the canonical schema changed the row count")
        return frame

    return ctx.memo(f"detection_canonical_{m}", build)


def in_month(requests: pd.DataFrame, month: str | Month) -> np.ndarray:
    """Rows whose pick-up time lies in ``month``."""
    start, end = Month.parse(month).bounds()
    pickup = requests["pickup_datetime"]
    return ((pickup >= start) & (pickup < end)).fillna(False).to_numpy(dtype=bool)


@dataclass
class MonthRequests:
    """In-month requests of a validated batch and the count of rows outside the month."""

    month: Month
    requests: pd.DataFrame
    batch_rows: int
    outside_month: int


def month_requests(ctx: HarnessContext, month: str | Month) -> MonthRequests:
    m = Month.parse(month)

    def build() -> MonthRequests:
        view = request_view(canonical_batch(ctx, m))
        keep = in_month(view, m)
        return MonthRequests(
            m, view.loc[keep].reset_index(drop=True), len(view), int((~keep).sum())
        )

    return ctx.memo(f"detection_requests_{m}", build)


def apply_input_scenario(name: str, requests: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Scenario ``name`` applied to the request rows of a month (see :data:`METHOD`)."""
    if name == "control":
        return requests, {}
    if name == "S1":
        out = scale_distance(requests, S1_FACTOR)
        return out, {"trip_distance_factor": S1_FACTOR}
    if name == "S2":
        mask = (borough_of(requests["PULocationID"]) == S2_BOROUGH).to_numpy(dtype=bool)
        out, stats = resample_rows(requests, mask, S2_FACTOR, R5_SEED)
        return out, {"pickup_borough": S2_BOROUGH, **stats}
    if name == "S3":
        hours = pd.to_datetime(requests["pickup_datetime"]).dt.hour.to_numpy()
        out, stats = resample_rows(requests, np.isin(hours, NIGHT_HOURS), S3_FACTOR, R5_SEED)
        return out, {"pickup_hours": list(NIGHT_HOURS), **stats}
    raise ValueError(f"unknown input scenario {name!r}")


def predictions(
    ctx: HarnessContext, model: Champion, records: Sequence[dict[str, Any]]
) -> list[tuple[float, float, bool]]:
    """``(raw, clipped, was_clipped)`` of the champion for accepted trips (serving path)."""
    if not records:
        return []
    frame = build_serving_frame(
        pd.DataFrame(list(records), columns=list(REQUEST_FIELDS)), variant="a"
    )
    raw = np.asarray(model.predictor.predict(frame), dtype="float64")
    lo, hi = ctx.serving.clip.min_minutes, ctx.serving.clip.max_minutes
    clipped = np.clip(raw, lo, hi)
    return list(
        zip(raw.tolist(), clipped.tolist(), ((raw < lo) | (raw > hi)).tolist(), strict=True)
    )


@dataclass
class Replay:
    """Accepted requests of one replayed month with the champion's predictions."""

    accepted: Accepted
    predictions: list[tuple[float, float, bool]]
    scenario: dict[str, Any]


def replay_month(
    ctx: HarnessContext, model: Champion, month: str | Month, scenario: str = "control"
) -> Replay:
    """Requests of ``month`` under ``scenario``, checked by the request model and predicted."""
    m = Month.parse(month)

    def build() -> Replay:
        requests, info = apply_input_scenario(scenario, month_requests(ctx, m).requests)
        accepted = accept(requests, trip_model(ctx))
        return Replay(accepted, predictions(ctx, model, accepted.records), info)

    if scenario != "control":
        return build()  # used once; the unchanged months are shared by PR7A and PR7B
    return ctx.memo(f"detection_replay_{model.batch}_{m}", build)


def write_replay(
    store: DataStore,
    replay: Replay,
    days: Sequence[date] | None,
    *,
    prefix: str,
    model_name: str,
    version: str,
) -> dict[str, int]:
    """Write the replay's records of ``days`` (all when ``None``) to the prediction log."""
    counts = {}
    for day, positions in by_day(replay.accepted.records).items():
        if days is not None and day not in days:
            continue
        write_log_day(
            store,
            prefix,
            day,
            [replay.accepted.records[i] for i in positions],
            [replay.predictions[i] for i in positions],
            model_name=model_name,
            version=version,
        )
        counts[day.isoformat()] = len(positions)
    return counts


# --------------------------------------------------------------------------- drift runs
def publish_tables(
    store: DataStore,
    tables: dict[Month, pd.DataFrame],
    config: MonitoringConfig,
    *,
    model_name: str,
    version: str,
    now: datetime,
) -> dict[str, Any]:
    """Write ``tables`` as feature tables of ``store`` and publish their reference data."""
    for month, table in tables.items():
        store.write_parquet(table, "features", features_key(month))
    months = sorted(tables, key=lambda m: m.index)
    return publish_reference(
        store,
        model=model_name,
        version=version,
        run_id=None,
        train_window=f"{months[0]}..{months[-1]}",
        features=config.drift.features,
        now=now,
    )


def run_at(day: date) -> datetime:
    """Fixed report time of a run date (02:00 UTC, the schedule of the monitoring DAG)."""
    return datetime.combine(day, time(2, 0), tzinfo=UTC)


def drift_series(
    store: DataStore,
    run_dates: Sequence[date],
    config: MonitoringConfig,
    *,
    model_name: str,
    version: str,
) -> list[dict[str, Any]]:
    """Daily drift reports for ``run_dates`` in order, each stored before the next."""
    reports = []
    for day in run_dates:
        report = compute_drift(
            day,
            store=store,
            config=config,
            model=model_name,
            champion_version=version,
            now=run_at(day),
        )
        store_drift_report(store, report)
        reports.append(report)
    return reports


def report_row(report: dict[str, Any]) -> dict[str, Any]:
    """Flat CSV row of a drift report (score per monitored feature)."""
    row = {
        "run_date": report["date"],
        "window_start": report["window"]["start"],
        "window_end_exclusive": report["window"]["end"],
        "window_rows": report["window"]["rows"],
        "status": report["status"],
    }
    for feature in report["features"]:
        row[f"score_{feature['name']}"] = feature["score"]
    row["drifted_features"] = ";".join(report["drifted_features"])
    row["persistent_features"] = ";".join(report["persistent_features"])
    row["significant_drift"] = bool(report["significant_drift"])
    return row


def month_runs(
    ctx: HarnessContext, model: Champion, scenario: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Daily runs of one test month under one scenario: day rows and request counts."""
    config = monitoring_config(ctx)
    m, prev = model.test_month, model.test_month.shift(-1)
    name, prefix = ctx.serving.model.name, config.prediction_log.prefix
    runs: list[DailyRun] = daily_runs(m, config.drift.window_days)
    tail = _dates_between(runs[0].window_start, runs[0].window_end)
    before = replay_month(ctx, model, prev)
    current = replay_month(ctx, model, m, scenario)
    with temporary_store(f"pr7a-{m}-{scenario}") as store:
        reference = publish_tables(
            store,
            {w: ctx.features(w) for w in model.window},
            config,
            model_name=name,
            version=model.version,
            now=run_at(runs[0].run_date),
        )
        sent_before = write_replay(
            store, before, tail, prefix=prefix, model_name=name, version=model.version
        )
        sent = write_replay(
            store, current, None, prefix=prefix, model_name=name, version=model.version
        )
        reports = drift_series(
            store, [r.run_date for r in runs], config, model_name=name, version=model.version
        )
    rows = []
    for run, report in zip(runs, reports, strict=True):
        day_k = date.fromordinal(run.run_date.toordinal() - 1)
        trips = 0 if run.k == 0 else sent.get(day_k.isoformat(), 0)
        rows.append(
            {
                "month": str(m),
                "scenario": scenario,
                "k": run.k,
                **report_row(report),
                "requests_on_day_k": trips,
            }
        )
    counts = {
        "month": str(m),
        "scenario": scenario,
        "scenario_info": current.scenario,
        "requests": current.accepted.counts(),
        "requests_logged_in_month": int(sum(sent.values())),
        "previous_month_tail": {
            "month": str(prev),
            "days": [d.isoformat() for d in tail],
            "requests_logged": int(sum(sent_before.values())),
            "requests_of_month": before.accepted.counts(),
        },
        "reference": {k: reference[k] for k in ("months", "rows", "content_sha256")},
    }
    return rows, counts


def _dates_between(start: date, end: date) -> list[date]:
    return [date.fromordinal(o) for o in range(start.toordinal(), end.toordinal())]


def run_summary(
    month: str, scenario: str, rows: Sequence[dict[str, Any]], control: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """One row per (month, scenario): delay, causing features, within 7, attributable."""
    flags = {int(r["k"]): bool(r["significant_drift"]) for r in rows}
    control_flags = {int(r["k"]): bool(r["significant_drift"]) for r in control}
    k_star = detection_delay(flags)
    at = next((r for r in rows if int(r["k"]) == k_star), None)
    return {
        "month": month,
        "scenario": scenario,
        "k_star": k_star,
        "run_date_at_k_star": None if at is None else at["run_date"],
        "features_at_k_star": None if at is None else at["persistent_features"],
        "drifted_at_k_star": None if at is None else at["drifted_features"],
        "detected_within_7": within(k_star, DETECTION_DAYS),
        "attributable": None if scenario == "control" else is_attributable(k_star, control_flags),
        "significant_runs": sum(1 for k, f in flags.items() if k >= 1 and f),
        "runs_ok": sum(1 for r in rows if int(r["k"]) >= 1 and r["status"] == "ok"),
        "runs": sum(1 for r in rows if int(r["k"]) >= 1),
    }


# --------------------------------------------------------------------------- false alarms
def held_out_halves(
    ctx: HarnessContext, month: Month
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """First-half feature rows and second-half in-month requests of a training month."""
    canonical = canonical_batch(ctx, month)
    aligned = aligned_from_raw(canonical, month, ctx.contract, stored=ctx.features(month))
    if aligned.matches_stored is not True or aligned.source_rows is None:
        raise RuntimeError(f"{month}: the table rebuilt from the validated batch differs")
    first = held_out_mask(len(canonical), SPLIT_SEED, month)
    table = aligned.table.loc[first[aligned.source_rows]].reset_index(drop=True)
    view = request_view(canonical)
    keep = ~first & in_month(view, month)
    requests = view.loc[keep].reset_index(drop=True)
    info = {
        "month": str(month),
        "batch_rows": len(canonical),
        "first_half_rows": int(first.sum()),
        "second_half_rows": int((~first).sum()),
        "feature_rows": len(aligned.table),
        "reference_rows": len(table),
        "second_half_outside_month": int((~first & ~in_month(view, month)).sum()),
        "second_half_requests": len(requests),
    }
    return table, requests, info


def false_alarm_runs(
    ctx: HarnessContext, model: Champion
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Daily runs on the held-out halves of the champion's training months."""
    config = monitoring_config(ctx)
    name, prefix = ctx.serving.model.name, config.prediction_log.prefix
    tables, months_info, records, preds, refused = {}, [], [], [], []
    for month in model.window:
        table, requests, info = held_out_halves(ctx, month)
        accepted = accept(requests, trip_model(ctx))
        info["requests"] = accepted.counts()
        tables[month] = table
        months_info.append(info)
        records += accepted.records
        preds += predictions(ctx, model, accepted.records)
        refused.append(accepted.refused)
    replay = Replay(Accepted(records, len(records), 0), preds, {})
    run_dates = inside_run_dates(model.window, config.drift.window_days)
    with temporary_store(f"pr7a-fa-{model.batch}") as store:
        reference = publish_tables(
            store, tables, config, model_name=name, version=model.version, now=run_at(run_dates[0])
        )
        write_replay(store, replay, None, prefix=prefix, model_name=name, version=model.version)
        reports = drift_series(store, run_dates, config, model_name=name, version=model.version)
    rows = [
        {"champion_test_month": str(model.test_month), "batch": str(model.batch), **report_row(r)}
        for r in reports
    ]
    ok = [r for r in rows if r["status"] == "ok"]
    significant = sum(1 for r in ok if r["significant_drift"])
    summary = {
        "champion_test_month": str(model.test_month),
        "batch": str(model.batch),
        "months": [str(m) for m in model.window],
        "split": months_info,
        "refused_requests": int(sum(refused)),
        "reference": {k: reference[k] for k in ("months", "rows", "content_sha256")},
        "first_run_date": run_dates[0].isoformat(),
        "last_run_date": run_dates[-1].isoformat(),
        "runs": len(rows),
        "runs_ok": len(ok),
        "runs_significant": significant,
        "false_alarm_share": significant / len(ok) if ok else None,
    }
    return rows, summary


# --------------------------------------------------------------------------- PR7A
def config_record(ctx: HarnessContext) -> dict[str, Any]:
    config = monitoring_config(ctx).model_dump(mode="json")
    return {
        "monitoring": config,
        "monitoring_sha256": json_hash(config),
        "request_limits": ctx.serving.request.model_dump(mode="json"),
        "clip": ctx.serving.clip.model_dump(mode="json"),
        "max_duration_min": ctx.contract.record_rules.max_duration_min,
    }


def versions() -> dict[str, str]:
    """Python and package versions of the run."""
    import platform
    from importlib.metadata import PackageNotFoundError, version

    out = {"python": platform.python_version()}
    for name in (
        "mlops-framework",
        "model-api",
        "lightgbm",
        "numpy",
        "pandas",
        "scipy",
        "pydantic",
    ):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "not installed"
    return out


def run_pr7a(ctx: HarnessContext, months: Sequence[str] = TEST_MONTHS) -> CheckOutput:
    """Drift detection on S1-S3 with paired controls, and the false-alarm series."""
    champions = [champion(ctx, m) for m in months]
    day_rows: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []
    request_counts: list[dict[str, Any]] = []
    for model in champions:
        per: dict[str, list[dict[str, Any]]] = {}
        for scenario in INPUT_SCENARIOS:
            log.info("PR7A %s %s", model.test_month, scenario)
            rows, counts = month_runs(ctx, model, scenario)
            per[scenario] = rows
            day_rows += rows
            request_counts.append(counts)
        for scenario in INPUT_SCENARIOS:
            run_rows.append(
                run_summary(str(model.test_month), scenario, per[scenario], per["control"])
            )

    fa_rows: list[dict[str, Any]] = []
    fa_summaries: list[dict[str, Any]] = []
    for model in champions:
        log.info("PR7A false alarms, champion of %s", model.test_month)
        rows, summary = false_alarm_runs(ctx, model)
        fa_rows += rows
        fa_summaries.append(summary)

    summary_rows = pr7a_summary(run_rows, fa_summaries)
    overall = summary_rows[-1]
    analysis, analysis_csv = sensitivity_analysis(ctx, day_rows, fa_rows)
    return CheckOutput(
        results={
            "method": METHOD,
            "config": config_record(ctx),
            "versions": versions(),
            "champions": [c.summary() for c in champions],
            "requests": request_counts,
            "runs": run_rows,
            "false_alarms": fa_summaries,
            "summary": summary_rows,
            "targets": {
                "detected_within_7": {
                    "target": f">= {TARGET_DETECTED} of {len(months) * 3}",
                    "value": overall["detected_within_7"],
                    "met": overall["detected_within_7"] >= TARGET_DETECTED,
                },
                "false_alarm_share": {
                    "target": f"<= {TARGET_FALSE_ALARM_SHARE}",
                    "value": overall["false_alarm_share"],
                    "met": overall["false_alarm_share"] is not None
                    and overall["false_alarm_share"] <= TARGET_FALSE_ALARM_SHARE,
                },
            },
            "sensitivity_after_the_fact": analysis,
        },
        table=summary_rows,
        csv_rows=run_rows,
        extra_csv={
            "days": day_rows,
            "false_alarms": fa_rows,
            "summary": summary_rows,
            **analysis_csv,
        },
        notes=[METHOD["S1"], METHOD["S2"], METHOD["S3"], METHOD["held_out_split"]],
    )


def sensitivity_analysis(
    ctx: HarnessContext,
    day_rows: Sequence[dict[str, Any]],
    fa_rows: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """D43 variants on the stored daily scores (analysis after the fact, not the test of record)."""
    drift = monitoring_config(ctx).drift
    features = [f.name for f in drift.features]
    month_series: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in day_rows:
        month_series.setdefault((row["month"], row["scenario"]), []).append(row)
    fa_series: dict[str, list[dict[str, Any]]] = {}
    for row in fa_rows:
        fa_series.setdefault(row["champion_test_month"], []).append(row)
    check = sensitivity.reproduction_check(
        [*month_series.values(), *fa_series.values()],
        features,
        drift.threshold,
        drift.persistence_days,
    )
    summaries, runs, fas = [], [], []
    for variant in sensitivity.variants(features):
        summary, run, fa = sensitivity.evaluate(
            month_series,
            fa_series,
            variant,
            drift.persistence_days,
            detection_days=DETECTION_DAYS,
            target_detected=TARGET_DETECTED,
            target_share=TARGET_FALSE_ALARM_SHARE,
        )
        summaries.append(summary)
        runs += run
        fas += fa
    stats = [
        {"label": sensitivity.LABEL, **r} for r in sensitivity.score_statistics(fa_series, features)
    ]
    result = {
        "label": sensitivity.LABEL,
        "decision": "D43 (owner, 2026-12-08): variants fixed before any result was known",
        "method": sensitivity.__doc__,
        "persistence_days": drift.persistence_days,
        "window_days": drift.window_days,
        "reproduction_check": check,
        "variants": summaries,
        "held_out_score_statistics": stats,
    }
    csv = {
        "sensitivity_after_the_fact_summary": summaries,
        "sensitivity_after_the_fact_runs": runs,
        "sensitivity_after_the_fact_false_alarms": fas,
        "sensitivity_after_the_fact_held_out_scores": stats,
    }
    return result, csv


def pr7a_summary(
    runs: Sequence[dict[str, Any]], false_alarms: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """One row per champion and one overall row."""
    rows = []
    for fa in false_alarms:
        month = fa["champion_test_month"]
        shifted = [r for r in runs if r["month"] == month and r["scenario"] != "control"]
        control = next((r for r in runs if r["month"] == month and r["scenario"] == "control"), {})
        rows.append(
            {
                "champion": month,
                "batch": fa["batch"],
                "shifted_runs": len(shifted),
                "detected_within_7": sum(1 for r in shifted if r["detected_within_7"]),
                "detected_at_all": sum(1 for r in shifted if r["k_star"] is not None),
                "attributable": sum(1 for r in shifted if r["attributable"]),
                "control_k_star": control.get("k_star"),
                "fa_runs_ok": fa["runs_ok"],
                "fa_runs_significant": fa["runs_significant"],
                "false_alarm_share": fa["false_alarm_share"],
            }
        )
    ok = sum(r["fa_runs_ok"] for r in rows)
    significant = sum(r["fa_runs_significant"] for r in rows)
    rows.append(
        {
            "champion": "overall",
            "batch": None,
            "shifted_runs": sum(r["shifted_runs"] for r in rows),
            "detected_within_7": sum(r["detected_within_7"] for r in rows),
            "detected_at_all": sum(r["detected_at_all"] for r in rows),
            "attributable": sum(r["attributable"] for r in rows),
            "control_k_star": None,
            "fa_runs_ok": ok,
            "fa_runs_significant": significant,
            "false_alarm_share": significant / ok if ok else None,
        }
    )
    return rows


# --------------------------------------------------------------------------- PR7B
def label_tables(ctx: HarnessContext, month: Month) -> tuple[dict[str, pd.DataFrame], dict]:
    """The label variants of month ``month`` (control, S4, S4 with trips over the maximum)."""
    labels = ctx.features(month)
    zones, covered = busiest_zones(labels["PULocationID"], S4_COVERAGE)
    shifted, mask = concept_shift(labels, zones, S4_FACTOR)
    limit = ctx.contract.record_rules.max_duration_min
    over = shifted[TARGET].to_numpy(dtype="float64") > limit
    info = {
        "zones": zones,
        "trip_share_in_zones": covered,
        "shifted_trips": int(mask.sum()),
        "over_max_after_shift": int(over.sum()),
        "max_duration_min": limit,
        "rows_control": len(labels),
    }
    tables = {
        "control": labels,
        "S4": shifted.loc[~over].reset_index(drop=True),
        "S4_with_over_60": shifted,
    }
    return tables, info


def performance_check(
    ctx: HarnessContext, model: Champion, labels: pd.DataFrame, replay: Replay
) -> dict[str, Any]:
    """``compute_performance`` of the test month on a store with ``labels`` and the log."""
    config = monitoring_config(ctx)
    m = model.test_month
    name, prefix = ctx.serving.model.name, config.prediction_log.prefix
    with temporary_store(f"pr7b-{m}") as store:
        store.write_parquet(labels, "features", features_key(m))
        write_replay(store, replay, None, prefix=prefix, model_name=name, version=model.version)

        def evaluate(version: str, month: Month) -> dict[str, Any]:
            frame = load_features(store, month)
            metrics = evaluate_predictions(frame, model.predictor.predict(frame), ctx.config)
            return {"mae": metrics.mae, "rows": len(frame)}

        champion_info = ChampionInfo(model.version, model.reference_mae, str(model.batch))
        end = Month.parse(m).shift(1)
        return compute_performance(
            m,
            store=store,
            config=config,
            champion=champion_info,
            evaluate=evaluate,
            now=run_at(date(end.year, end.month, 1)),
        )


def performance_row(month: str, variant: str, report: dict[str, Any]) -> dict[str, Any]:
    online, logged = report["online"], report["prediction_log"] or {}
    return {
        "month": month,
        "labels": variant,
        "status": report["status"],
        "champion_mae": report["champion_mae"],
        "reference_mae": report["reference_mae"],
        "ratio": report["ratio"],
        "margin": report["margin"],
        "limit": (1 + report["margin"]) * report["reference_mae"],
        "performance_condition": report["performance_condition"],
        "label_rows": report["rows"],
        "log_records": logged.get("live_records"),
        "rows_joined": online["matched"],
        "unmatched_log": online["unmatched_log"],
        "unmatched_labels": online["unmatched_labels"],
        "excluded_records": online["excluded_records"],
        "online_mae": online["mae"],
    }


def run_pr7b(ctx: HarnessContext, months: Sequence[str] = TEST_MONTHS) -> CheckOutput:
    """Concept shift S4 on the labels of each test month, with the paired control."""
    rows, shifts, request_counts, reports = [], [], [], {}
    for month in months:
        model = champion(ctx, month)
        replay = replay_month(ctx, model, model.test_month)
        request_counts.append({"month": str(model.test_month), **replay.accepted.counts()})
        tables, info = label_tables(ctx, model.test_month)
        shifts.append({"month": str(model.test_month), **info})
        for variant in LABEL_VARIANTS:
            log.info("PR7B %s %s", model.test_month, variant)
            report = performance_check(ctx, model, tables[variant], replay)
            reports[f"{model.test_month}|{variant}"] = report
            rows.append(performance_row(str(model.test_month), variant, report))
    summary = pr7b_summary(rows)
    return CheckOutput(
        results={
            "method": {k: METHOD[k] for k in ("requests", "day_of_a_request", "S4")},
            "config": config_record(ctx),
            "versions": versions(),
            "champions": [champion(ctx, m).summary() for m in months],
            "requests": request_counts,
            "s4": shifts,
            "rows": rows,
            "reports": reports,
            "summary": summary,
            "target": {
                "target": f">= {TARGET_PR7B_DETECTED} of {len(months)}",
                "value": summary["detected"]["S4"],
                "met": summary["detected"]["S4"] >= TARGET_PR7B_DETECTED,
            },
        },
        table=rows,
        csv_rows=rows,
        notes=[METHOD["S4"]],
    )


def pr7b_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Counts of months whose performance condition holds, per label variant."""
    detected = {
        v: sum(1 for r in rows if r["labels"] == v and r["performance_condition"])
        for v in LABEL_VARIANTS
    }
    months = sorted({r["month"] for r in rows})
    return {"months": len(months), "detected": detected}
