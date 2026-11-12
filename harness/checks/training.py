"""Checks that fit models: M0 (base model), V1 (rolling origin), V2 (seeds), R4 (less data)."""

from __future__ import annotations

from typing import Any

from harness import REFERENCE_BATCH, REFERENCE_MAE, REFERENCE_SEED
from harness.checks.common import describe, relative_improvement
from harness.env import HarnessContext
from harness.fits import FitRecord, FitRequest, base_model, fit
from harness.results import CheckOutput
from mlops_framework.common.months import month_range

V1_BATCHES = [str(m) for m in month_range("2023-04", "2023-12")]
V2_SEEDS = [42, 7, 123, 2024, 31337]
R4_FRACTIONS = [0.5, 0.25, 0.1]
R4_SAMPLE_SEED = 42


def _fit_row(record: FitRecord) -> dict[str, Any]:
    info = record.info
    return {
        "batch": info["batch"],
        "train_window": f"{info['plan']['train_window'][0]}..{info['plan']['train_window'][-1]}",
        "window_rows": info["window_rows"],
        "validation_rows": info["metrics"]["n"],
        "mae": record.mae,
        "rmse": info["metrics"]["rmse"],
        "b0_mae": record.b0_mae,
        "relative_improvement": relative_improvement(record.mae, record.b0_mae),
        "k_star": record.n_trees,
        "stopped_early": info["stopped_early"],
        "inner_mae": info["inner_mae"],
        "behaviour_passed": info["behaviour"]["passed"],
        "min_raw_prediction": info["behaviour"]["min_prediction"],
        "max_raw_prediction": info["behaviour"]["max_prediction"],
        "behaviour_reasons": "; ".join(info["behaviour"]["reasons"]),
        "rare_or_unseen_pairs": info["unseen_validation"].get("zone_pair"),
        "fit_wall_s": info["fit_wall_s"],
        "from_cache": record.from_cache,
    }


def run_m0(ctx: HarnessContext) -> CheckOutput:
    """Fit (or load) M0 and confirm it reproduces the reference MAE, also after a reload."""
    model = base_model(ctx)
    info = model.record.info
    row = {**_fit_row(model.record), "reference_mae": REFERENCE_MAE}
    row["equals_reference"] = model.record.mae == REFERENCE_MAE
    row["reload_mae"] = model.reload_mae
    results = {
        "m0": model.summary(),
        "fit": {k: info[k] for k in ("plan", "rows", "theta", "n_trees", "inner_mae")},
        "metrics": info["metrics"],
        "b0_metrics": info["b0_metrics"],
        "behaviour": info["behaviour"],
        "unseen_validation": info["unseen_validation"],
        "fit_wall_s": info["fit_wall_s"],
        "fit_cpu_s": info["fit_cpu_s"],
        "from_cache": model.record.from_cache,
        "search": info["search"],
    }
    notes = [
        f"M0 = batch {REFERENCE_BATCH}, seed {REFERENCE_SEED}, variant (a) only, production "
        "configuration; cached under data/harness_cache/fits/ (git-ignored).",
    ]
    return CheckOutput(results=results, table=[row], notes=notes)


def run_v1(ctx: HarnessContext) -> CheckOutput:
    """Rolling-origin validation: nine batches 2023-04 .. 2023-12, window 3, seed 42."""
    base_model(ctx)  # stop early if M0 (the 2023-12 fold) does not match the reference
    rows = [_fit_row(fit(ctx, FitRequest(b, REFERENCE_SEED))) for b in V1_BATCHES]
    aggregate = {
        key: describe([r[key] for r in rows])
        for key in ("mae", "b0_mae", "relative_improvement", "k_star", "rmse")
    }
    capped = sum(1 for r in rows if not r["stopped_early"])
    failed = [r["batch"] for r in rows if not r["behaviour_passed"]]
    notes = [
        f"Behaviour tests (gate condition iv) on raw predictions failed in {len(failed)} of "
        f"{len(rows)} folds ({', '.join(failed) or 'none'}); see behaviour_reasons.",
        "Fold 2023-12 is M0 itself.",
        f"{capped} of {len(rows)} folds selected a configuration that reached the "
        f"{ctx.config.search.max_trees}-tree cap (stopped_early = false).",
        "std is the sample standard deviation (ddof = 1) over the folds.",
    ]
    return CheckOutput(
        results={"folds": rows, "aggregate": aggregate},
        table=rows,
        csv_rows=rows,
        notes=notes,
    )


def run_v2(ctx: HarnessContext) -> CheckOutput:
    """Seed sensitivity on batch 2023-12."""
    base_model(ctx)
    rows = []
    for seed in V2_SEEDS:
        record = fit(ctx, FitRequest(REFERENCE_BATCH, seed))
        row = {"seed": seed, **_fit_row(record)}
        row.update({f"theta_{k}": v for k, v in record.info["theta"].items()})
        rows.append(row)
    maes = [r["mae"] for r in rows]
    stats = describe(maes)
    stats["range"] = stats["max"] - stats["min"]
    notes = [
        "The seed drives both the sampled search configurations and every LightGBM random "
        "source, so a different seed can select different hyper-parameters.",
        "B0 has no randomness: its MAE is the same for every seed.",
    ]
    return CheckOutput(
        results={"seeds": rows, "mae": stats, "k_star": describe([r["k_star"] for r in rows])},
        table=rows,
        csv_rows=rows,
        notes=notes,
    )


def run_r4(ctx: HarnessContext) -> CheckOutput:
    """Reduced training data: seeded 50/25/10 % of the window rows, same pipeline."""
    model = base_model(ctx)
    rows = [{"fraction": 1.0, **_fit_row(model.record)}]
    for fraction in R4_FRACTIONS:
        record = fit(ctx, FitRequest(REFERENCE_BATCH, REFERENCE_SEED, fraction, R4_SAMPLE_SEED))
        row = {"fraction": fraction, **_fit_row(record)}
        row["delta_mae_vs_full"] = record.mae - model.record.mae
        rows.append(row)
    notes = [
        "Each window month keeps the same seeded fraction of its rows; the validation month "
        "2023-12 is unchanged. The search, the rare-pair rule (< 30 trips -> rare) and B0 "
        "all run on the reduced window.",
        "fit_wall_s is the wall time of fit_and_evaluate (search + refit + evaluation) "
        "when the fit was computed; a cached fit keeps its original time.",
    ]
    return CheckOutput(results={"fractions": rows}, table=rows, csv_rows=rows, notes=notes)
