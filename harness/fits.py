"""Model fits through the framework's training pipeline, cached on disk outside git.

A fit is :func:`mlops_framework.training.pipeline.fit_and_evaluate` with variant (a) only,
the production configuration and a seed; optionally the window rows are subsampled first
(check R4). The fitted predictor, the B0 table and a ``fit.json`` with the metrics are kept
under ``<cache_dir>/fits/<name>/``. The cache key hashes the batch, seed, subsample, the
training configuration and the source of the framework packages a fit depends on, so a
cached fit is reused only for the same code and configuration.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from harness import REFERENCE_BATCH, REFERENCE_MAE, REFERENCE_SEED
from harness.env import HarnessContext, fit_code_hash, json_hash
from harness.results import to_jsonable
from mlops_framework.common.months import Month
from mlops_framework.model.predictor import DurationPredictor
from mlops_framework.training.baseline import ZonePairMedian
from mlops_framework.training.data import BatchPlan, load_months, plan_batch
from mlops_framework.training.pipeline import config_hash, fit_and_evaluate

FIT_FILE = "fit.json"
B0_FILE = "b0_table.parquet"
#: Tolerance when comparing M0's MAE with the reference (it must reproduce exactly).
REFERENCE_TOLERANCE = 1e-12


class ReferenceMismatchError(RuntimeError):
    """M0 does not reproduce the reference MAE; the checks that use M0 must stop."""


@dataclass(frozen=True)
class FitRequest:
    """One fit: batch, seed and an optional subsample of the window rows."""

    batch: str
    seed: int
    fraction: float | None = None
    sample_seed: int | None = None

    def key(self, ctx: HarnessContext) -> str:
        """Cache key (hex)."""
        return json_hash(
            {
                "batch": self.batch,
                "seed": self.seed,
                "fraction": self.fraction,
                "sample_seed": self.sample_seed,
                "variants": ["a"],
                "training_config_sha256": config_hash(ctx.config),
                "fit_code_sha256": fit_code_hash(),
            }
        )

    def name(self, ctx: HarnessContext) -> str:
        """Readable cache folder name."""
        frac = "" if self.fraction is None else f"_f{self.fraction:g}_s{self.sample_seed}"
        return f"{self.batch}_seed{self.seed}{frac}_{self.key(ctx)[:12]}"


@dataclass
class FitRecord:
    """Numbers of one fit plus access to the stored predictor and B0."""

    directory: Path
    info: dict[str, Any]
    from_cache: bool

    @property
    def mae(self) -> float:
        return float(self.info["metrics"]["mae"])

    @property
    def b0_mae(self) -> float:
        return float(self.info["b0_metrics"]["mae"])

    @property
    def n_trees(self) -> int:
        return int(self.info["n_trees"])

    def predictor(self, num_threads: int) -> DurationPredictor:
        """The fitted variant (a) model, loaded from its three files."""
        return DurationPredictor.load(self.directory, num_threads=num_threads)

    def b0(self) -> ZonePairMedian:
        """The baseline B0 fitted on the same window."""
        return ZonePairMedian.from_frame(pd.read_parquet(self.directory / B0_FILE))


def subsample_window(
    frames: Mapping[Month, pd.DataFrame], plan: BatchPlan, fraction: float, seed: int
) -> dict[Month, pd.DataFrame]:
    """Keep a seeded random ``fraction`` of every window month (row order kept).

    The validation month is never touched. Each month draws from its own generator
    (seed, month index), so the result does not depend on the order of the months.
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    out = dict(frames)
    for month in plan.window:
        frame = frames[month]
        rng = np.random.default_rng([seed, month.index])
        n_keep = round(fraction * len(frame))
        keep = np.sort(rng.choice(len(frame), size=n_keep, replace=False))
        out[month] = frame.iloc[keep].reset_index(drop=True)
    return out


def _load(directory: Path) -> dict[str, Any] | None:
    path = directory / FIT_FILE
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fit(ctx: HarnessContext, request: FitRequest) -> FitRecord:
    """Fit (or load from the cache) variant (a) for ``request``."""
    directory = ctx.cache_dir / "fits" / request.name(ctx)
    cached = _load(directory)
    if cached is not None and cached.get("key") == request.key(ctx):
        return FitRecord(directory=directory, info=cached, from_cache=True)

    plan = plan_batch(request.batch, ctx.config)
    frames = load_months(ctx.store, plan.months_used)
    if request.fraction is not None:
        frames = subsample_window(frames, plan, request.fraction, int(request.sample_seed or 0))
    started_wall, started_cpu = time.perf_counter(), time.process_time()
    result = fit_and_evaluate(plan, frames, ctx.config, request.seed, variants=("a",))
    wall, cpu = time.perf_counter() - started_wall, time.process_time() - started_cpu
    challenger = result.challenger

    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    challenger.predictor.save(directory)
    result.b0.to_frame().to_parquet(directory / B0_FILE, index=False)
    info = {
        "key": request.key(ctx),
        "batch": request.batch,
        "seed": request.seed,
        "fraction": request.fraction,
        "sample_seed": request.sample_seed,
        "plan": plan.to_dict(),
        "rows": result.rows,
        "window_rows": int(sum(len(frames[m]) for m in plan.window)),
        "metrics": challenger.metrics.to_dict(),
        "b0_metrics": result.b0_metrics.to_dict(),
        "theta": challenger.theta,
        "n_trees": challenger.n_trees,
        "inner_mae": challenger.search.best.inner_mae,
        "stopped_early": challenger.search.best.stopped_early,
        "behaviour": challenger.behaviour.to_dict(),
        "b0_coverage": result.b0_coverage,
        "unseen_validation": result.unseen_validation,
        "search": challenger.search.table().to_dict(orient="records"),
        "fit_wall_s": wall,
        "fit_cpu_s": cpu,
        "num_threads": ctx.config.num_threads,
        "training_config_sha256": config_hash(ctx.config),
        "fit_code_sha256": fit_code_hash(),
    }
    (directory / FIT_FILE).write_text(
        json.dumps(to_jsonable(info), indent=2) + "\n", encoding="utf-8"
    )
    return FitRecord(directory=directory, info=_load(directory) or {}, from_cache=False)


@dataclass
class BaseModel:
    """M0 with its predictor and B0 loaded, and the reference comparison."""

    record: FitRecord
    predictor: DurationPredictor
    b0: ZonePairMedian
    reload_mae: float

    def summary(self) -> dict[str, Any]:
        """The M0 facts recorded in every check that uses it."""
        return {
            "batch": REFERENCE_BATCH,
            "seed": REFERENCE_SEED,
            "fit_dir": self.record.directory.name,
            "mae": self.record.mae,
            "reference_mae": REFERENCE_MAE,
            "reload_mae": self.reload_mae,
            "b0_mae": self.record.b0_mae,
            "n_trees": self.record.n_trees,
        }


def base_model(ctx: HarnessContext) -> BaseModel:
    """M0: batch 2023-12, seed 42, production configuration (fitted once, then cached).

    Raises:
        ReferenceMismatchError: the MAE on 2023-12 is not the reference value, or the
            reloaded model does not reproduce it.
    """

    def build() -> BaseModel:
        record = fit(ctx, FitRequest(REFERENCE_BATCH, REFERENCE_SEED))
        if abs(record.mae - REFERENCE_MAE) > REFERENCE_TOLERANCE:
            raise ReferenceMismatchError(
                f"M0 MAE {record.mae!r} differs from the reference {REFERENCE_MAE!r}"
            )
        predictor = record.predictor(ctx.config.num_threads)
        validation = ctx.features(REFERENCE_BATCH)
        y = validation["duration_min"].to_numpy(dtype="float64")
        reload_mae = float(np.mean(np.abs(y - predictor.predict(validation))))
        if abs(reload_mae - REFERENCE_MAE) > REFERENCE_TOLERANCE:
            raise ReferenceMismatchError(
                f"reloaded M0 gives MAE {reload_mae!r}, not {REFERENCE_MAE!r}"
            )
        return BaseModel(record=record, predictor=predictor, b0=record.b0(), reload_mae=reload_mae)

    return ctx.memo("base_model", build)
