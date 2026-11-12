"""Input robustness of M0: R1 distance noise, R2 missing optional fields, R3 unseen
categories, R6 extreme but valid requests."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from harness import REFERENCE_BATCH
from harness.checks.common import (
    change,
    known_pairs,
    m0_and_clean,
    range_shares,
    rare_or_unseen,
    target,
)
from harness.env import HarnessContext
from harness.frames import column_differences, mae, serving_inputs
from harness.results import CheckOutput
from harness.scenarios import (
    noisy_distance,
    rebuild_table,
    replace_pickup_zone,
    set_missing,
    write_scenario,
)
from mlops_framework.features import MODEL_INPUTS_A, load_zone_lookup
from mlops_framework.training.data import plan_batch

R1_SIGMAS = [0.05, 0.10, 0.20]
R1_SEED = 42
OPTIONAL_FIELDS = ["passenger_count", "RatecodeID", "trip_type"]
#: Highest share of trips missing the optional fields in the real stream (2025-07..2026-08).
R2_PARTIAL_SHARE = 0.156
R2_SEED = 42
R3_SHARES = [0.01, 0.05, 0.20]
R3_SEED = 42
UNKNOWN_ZONES = [264, 265]


def _clean_parity(ctx: HarnessContext) -> dict[str, Any]:
    """M0 on the base month rebuilt through the serving path, versus the stored table."""
    model, aligned, _, clean_mae = m0_and_clean(ctx)

    def build() -> dict[str, Any]:
        rebuilt = rebuild_table(aligned.table, aligned.requests)
        rebuilt_pred = model.predictor.predict(rebuilt)
        return {
            "rows": len(aligned.table),
            "differing_rows_per_input": column_differences(rebuilt, aligned.table),
            "mae_stored_table": clean_mae,
            "mae_serving_rebuild": mae(target(aligned.table), rebuilt_pred),
        }

    return ctx.memo("clean_parity", build)


def _scenario(
    ctx: HarnessContext, name: str, requests: pd.DataFrame, seed: int, params: dict[str, Any]
) -> pd.DataFrame:
    """Rebuild the base month from changed requests, store it and return the table."""
    _, aligned, _, _ = m0_and_clean(ctx)
    table = rebuild_table(aligned.table, requests)
    write_scenario(
        ctx.scenarios_dir,
        name,
        table,
        source_month=REFERENCE_BATCH,
        seed=seed,
        parameters=params,
        source_rows=len(aligned.table),
    )
    return table


# --------------------------------------------------------------------------- R1
def run_r1(ctx: HarnessContext) -> CheckOutput:
    """Multiplicative log-normal noise on trip_distance of 2023-12."""
    model, aligned, _, clean_mae = m0_and_clean(ctx)
    y = target(aligned.table)
    rows = []
    for sigma in R1_SIGMAS:
        requests = noisy_distance(aligned.requests, sigma, R1_SEED)
        name = f"R1_noise_sigma{sigma:.2f}"
        table = _scenario(ctx, name, requests, R1_SEED, {"sigma": sigma})
        diffs = column_differences(table, aligned.table)
        pred = model.predictor.predict(table)
        new_mae = mae(y, pred)
        factor = table["trip_distance"].to_numpy() / aligned.table["trip_distance"].to_numpy()
        rows.append(
            {
                "sigma": sigma,
                "mae": new_mae,
                **change(new_mae, clean_mae),
                "median_abs_log_factor": float(np.median(np.abs(np.log(factor)))),
                "distance_over_100": int((table["trip_distance"] > 100).sum()),
                "changed_inputs": sorted(k for k, v in diffs.items() if v),
                "rows": len(table),
            }
        )
    notes = [
        "Noise factor exp(sigma * Z), Z standard normal per trip (one seed, so the three "
        "levels use the same Z); the target and every other request field are unchanged; "
        "the model inputs are rebuilt with build_serving_frame.",
        "B0 does not use the distance, so its MAE does not change.",
    ]
    return CheckOutput(
        results={"clean": _clean_parity(ctx), "m0_mae": clean_mae, "levels": rows},
        table=rows,
        csv_rows=rows,
        notes=notes,
    )


# --------------------------------------------------------------------------- R2
def run_r2(ctx: HarnessContext) -> CheckOutput:
    """Optional request fields missing, one at a time, all three, and for 15.6 % of trips."""
    model, aligned, clean_pred, clean_mae = m0_and_clean(ctx)
    y = target(aligned.table)
    cases = [(f"{c}_missing", [c], 1.0) for c in OPTIONAL_FIELDS]
    cases += [
        ("all_three_missing", OPTIONAL_FIELDS, 1.0),
        ("all_three_missing_15.6pct", OPTIONAL_FIELDS, R2_PARTIAL_SHARE),
    ]
    rows = []
    for name, columns, share in cases:
        requests, affected = set_missing(aligned.requests, columns, share, R2_SEED)
        table = _scenario(
            ctx, f"R2_{name}", requests, R2_SEED, {"columns": columns, "share": share}
        )
        pred = model.predictor.predict(table)
        new_mae = mae(y, pred)
        before_aff = mae(y[affected], clean_pred[affected])
        after_aff = mae(y[affected], pred[affected])
        rows.append(
            {
                "case": name,
                "share_selected": share,
                "affected_trips": int(affected.sum()),
                "mae_all": new_mae,
                **change(new_mae, clean_mae),
                "mae_affected_before": before_aff,
                "mae_affected_after": after_aff,
                "delta_affected": after_aff - before_aff,
                "missing_block_share": float(table["missing_block"].mean()),
                "changed_inputs": sorted(
                    k for k, v in column_differences(table, aligned.table).items() if v
                ),
            }
        )
    notes = [
        "Affected trips: selected trips where at least one of the fields had a value before.",
        "In serving, missing_block is 1 when passenger_count and RatecodeID are both null, so "
        "cases that remove both also switch the missing-block indicator on.",
        f"Base MAE {clean_mae:.6f} (M0 on the stored 2023-12 table).",
    ]
    return CheckOutput(
        results={"clean": _clean_parity(ctx), "m0_mae": clean_mae, "cases": rows},
        table=rows,
        csv_rows=rows,
        notes=notes,
    )


# --------------------------------------------------------------------------- R3
def _absent_zones(ctx: HarnessContext) -> tuple[list[int], list[int]]:
    """Lookup zone ids (1..263) that never occur in M0's window, and the window's ids."""
    plan = plan_batch(REFERENCE_BATCH, ctx.config)
    seen: set[int] = set()
    for month in plan.window:
        frame = ctx.features(month)
        for column in ("PULocationID", "DOLocationID"):
            ids = pd.to_numeric(frame[column], errors="coerce").dropna().astype("int64")
            seen |= set(ids.tolist())
    real = [int(z) for z in load_zone_lookup().index if int(z) not in UNKNOWN_ZONES]
    return sorted(set(real) - seen), sorted(seen)


def run_r3(ctx: HarnessContext) -> CheckOutput:
    """Rare/unseen zone pairs in 2023-12, and synthetic unseen pick-up zones."""
    model, aligned, clean_pred, clean_mae = m0_and_clean(ctx)
    table, y = aligned.table, target(aligned.table)
    b0_pred = model.b0.predict(table)
    rare = rare_or_unseen(table, model)
    unseen = ~table["zone_pair"].astype("str").isin(set(model.b0.medians.index)).to_numpy()
    groups = {
        "rare_or_unseen": rare,
        "unseen_in_window": unseen,
        "rare_seen_in_window": rare & ~unseen,
        "frequent": ~rare,
        "all": np.ones(len(table), dtype=bool),
    }
    real_rows = [
        {
            "group": name,
            "trips": int(mask.sum()),
            "share": float(mask.mean()),
            "m0_mae": mae(y[mask], clean_pred[mask]),
            "b0_mae": mae(y[mask], b0_pred[mask]),
        }
        for name, mask in groups.items()
    ]

    absent, seen = _absent_zones(ctx)
    replacement = absent or UNKNOWN_ZONES
    low, high = ctx.serving.clip.min_minutes, ctx.serving.clip.max_minutes
    synth_rows = []
    for share in R3_SHARES:
        requests, selected = replace_pickup_zone(aligned.requests, replacement, share, R3_SEED)
        scenario = _scenario(
            ctx,
            f"R3_unseen_pickup_{share:.2f}",
            requests,
            R3_SEED,
            {"share": share, "zones": replacement},
        )
        pred = model.predictor.predict(scenario)
        shares = range_shares(pred, low, high)
        sel_shares = range_shares(pred[selected], low, high)
        b0_new = model.b0.predict(scenario)
        finite = np.isfinite(pred)
        synth_rows.append(
            {
                "share": share,
                "replaced_trips": int(selected.sum()),
                "m0_mae": mae(y[finite], pred[finite]),
                **change(mae(y[finite], pred[finite]), clean_mae),
                "m0_mae_replaced_before": mae(y[selected], clean_pred[selected]),
                "m0_mae_replaced_after": mae(y[selected], pred[selected]),
                "b0_mae": mae(y, b0_new),
                "b0_mae_replaced_after": mae(y[selected], b0_new[selected]),
                "non_finite_share": shares["non_finite_share"],
                "outside_1_60_share": shares["outside_share"],
                "outside_1_60_share_replaced": sel_shares["outside_share"],
                "min_prediction": shares["min"],
                "max_prediction": shares["max"],
                "unseen_pickup_ids_mapped_missing": model.predictor.state.unseen_counts(
                    scenario
                ).get("PULocationID"),
            }
        )
    notes = [
        f"M0 keeps {len(known_pairs(model))} zone pairs (>= 30 trips in its window); every "
        "other pair, rare or never seen, is mapped to 'rare'. B0 uses every pair seen in the "
        "window, however rare, and the global median for unseen pairs.",
        (
            f"{len(absent)} real lookup zones (1..263) never occur in the window 2023-09..11 "
            f"at pick-up or drop-off: {absent}."
            if absent
            else "Every real lookup zone occurs in the window; zones 264/265 were used instead."
        ),
        "A replaced pick-up zone also changes zone_pair; the drop-off zone is kept.",
    ]
    results = {
        "m0_mae": clean_mae,
        "rare_pairs_reference_count": model.record.info["unseen_validation"].get("zone_pair"),
        "real_split": real_rows,
        "absent_zones": absent,
        "replacement_zones": replacement,
        "window_zone_count": len(seen),
        "synthetic": synth_rows,
    }
    table_rows = [{"part": "real", **r} for r in real_rows] + [
        {"part": "synthetic", **r} for r in synth_rows
    ]
    return CheckOutput(results=results, table=table_rows, csv_rows=table_rows, notes=notes)


# --------------------------------------------------------------------------- R6
R6_DISTANCES = [0.01, 0.1, 1.0, 10.0, 50.0, 100.0]
#: (case, pick-up zone, drop-off zone): busiest pair of 2023-12 (East Harlem North ->
#: South), the same zone, JFK -> Times Sq/Theatre District, and the unknown zones.
R6_ZONE_CASES = [
    ("typical_74_75", 74, 75),
    ("same_zone_74_74", 74, 74),
    ("airport_jfk_to_manhattan_132_230", 132, 230),
    ("unknown_264_264", 264, 264),
    ("unknown_265_265", 265, 265),
]
#: Wednesday, Saturday and Christmas Day (a Monday) in December 2023.
R6_DAYS = [("weekday", "2023-12-06"), ("weekend", "2023-12-09"), ("holiday", "2023-12-25")]
R6_OPTIONAL = {
    "present": {"passenger_count": 1, "RatecodeID": 1, "trip_type": 1},
    "missing": {"passenger_count": None, "RatecodeID": None, "trip_type": None},
}


def request_grid() -> pd.DataFrame:
    """Every combination of distance, zone case, hour, day type and optional fields."""
    records = []
    for case, pu, do in R6_ZONE_CASES:
        for day_type, day in R6_DAYS:
            for hour in range(24):
                for optional, fields in R6_OPTIONAL.items():
                    for distance in R6_DISTANCES:
                        records.append(
                            {
                                "zone_case": case,
                                "day_type": day_type,
                                "optional": optional,
                                "pickup_datetime": pd.Timestamp(day) + pd.Timedelta(hours=hour),
                                "PULocationID": pu,
                                "DOLocationID": do,
                                "trip_distance": distance,
                                "VendorID": 2,
                                **fields,
                            }
                        )
    return pd.DataFrame(records)


def run_r6(ctx: HarnessContext) -> CheckOutput:
    """A grid of extreme but valid requests through build_serving_frame and M0."""
    model, _, _, _ = m0_and_clean(ctx)
    grid = request_grid()
    inputs = serving_inputs(grid)
    pred = model.predictor.predict(inputs)
    grid = grid.assign(prediction=pred)
    low, high = ctx.serving.clip.min_minutes, ctx.serving.clip.max_minutes
    shares = range_shares(pred, low, high)
    by_distance = grid.groupby("trip_distance")["prediction"].mean()
    steps = np.diff(by_distance.to_numpy())
    series_keys = ["zone_case", "day_type", "pickup_datetime", "optional"]
    series = grid.sort_values("trip_distance").groupby(series_keys)["prediction"]
    non_monotone = series.apply(lambda s: bool((np.diff(s.to_numpy()) < 0).any()))
    per_case = (
        grid.groupby(["zone_case", "trip_distance"])["prediction"]
        .agg(["mean", "min", "max"])
        .reset_index()
    )
    case_monotone = {
        case: bool((np.diff(g.sort_values("trip_distance")["mean"].to_numpy()) >= 0).all())
        for case, g in per_case.groupby("zone_case")
    }
    extremes = grid.sort_values("prediction")
    show = ["zone_case", "day_type", "optional", "pickup_datetime", "trip_distance", "prediction"]
    results = {
        "requests": len(grid),
        "all_finite": bool(np.isfinite(pred).all()),
        "prediction_range": shares,
        "would_be_clipped_share": shares["outside_share"],
        "mean_by_distance": {str(k): float(v) for k, v in by_distance.items()},
        "mean_rises_with_distance": bool((steps >= 0).all()),
        "mean_by_distance_monotone_per_zone_case": case_monotone,
        "series_non_monotone_in_distance": int(non_monotone.sum()),
        "series_total": len(non_monotone),
        "outside_by_zone_case": {
            case: float(((g["prediction"] < low) | (g["prediction"] > high)).mean())
            for case, g in grid.groupby("zone_case")
        },
        "lowest": extremes.head(5)[show].astype({"pickup_datetime": "str"}).to_dict("records"),
        "highest": extremes.tail(5)[show].astype({"pickup_datetime": "str"}).to_dict("records"),
        "unseen_categories": model.predictor.state.unseen_counts(inputs),
        "model_inputs": list(MODEL_INPUTS_A),
    }
    table = [
        {
            "requests": len(grid),
            "all_finite": results["all_finite"],
            "min_prediction": shares["min"],
            "max_prediction": shares["max"],
            "below_1_share": shares["below_min_share"],
            "above_60_share": shares["above_max_share"],
            "would_be_clipped_share": shares["outside_share"],
            "mean_rises_with_distance": results["mean_rises_with_distance"],
            "series_non_monotone": f"{int(non_monotone.sum())}/{len(non_monotone)}",
        }
    ]
    notes = [
        f"Grid: {len(R6_DISTANCES)} distances x {len(R6_ZONE_CASES)} zone cases x 24 hours x "
        f"{len(R6_DAYS)} day types x {len(R6_OPTIONAL)} optional-field states, VendorID 2.",
        "A series is one (zone case, day, hour, optional state) across the six distances.",
        "The model has no monotone constraint, so a non-monotone series is a finding, not a "
        "bug in the harness.",
    ]
    csv_rows = per_case.rename(columns={"mean": "mean_pred", "min": "min_pred", "max": "max_pred"})
    return CheckOutput(
        results=results, table=table, csv_rows=csv_rows.to_dict("records"), notes=notes
    )
