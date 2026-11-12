"""R5 distribution shift: four synthetic scenarios of 2023-12 and real later months."""

from __future__ import annotations

from typing import Any

import numpy as np

from harness import REFERENCE_BATCH
from harness.checks.common import (
    change,
    m0_and_clean,
    rare_or_unseen,
    relative_improvement,
    target,
)
from harness.env import HarnessContext
from harness.frames import mae
from harness.results import CheckOutput
from harness.scenarios import (
    AIRPORT_ZONES,
    NIGHT_HOURS,
    busiest_zones,
    concept_shift,
    rebuild_table,
    resample_rows,
    scale_distance,
    write_scenario,
    zone_ids,
)
from mlops_framework.features import MODEL_INPUTS_A
from mlops_framework.training.gate import behaviour_tests

R5_SEED = 42
S1_FACTOR = 1.20
S2_FACTOR = 50.0
S3_FACTOR = 3.0
S4_COVERAGE = 0.5
S4_FACTOR = 1.25
LATER_MONTHS = ["2024-01", "2024-07", "2025-01", "2025-07", "2026-01", "2026-08"]


def _row(name: str, table: Any, model: Any, base: dict[str, float], **extra: Any) -> dict[str, Any]:
    y = target(table)
    m0 = mae(y, model.predictor.predict(table))
    b0 = mae(y, model.b0.predict(table))
    return {
        "scenario": name,
        "rows": len(table),
        "m0_mae": m0,
        "m0_delta": m0 - base["m0"],
        "m0_delta_pct": change(m0, base["m0"])["delta_pct"],
        "b0_mae": b0,
        "b0_delta": b0 - base["b0"],
        "b0_delta_pct": change(b0, base["b0"])["delta_pct"],
        **extra,
    }


def _store(ctx: HarnessContext, name: str, table: Any, source_rows: int, params: dict) -> dict:
    return write_scenario(
        ctx.scenarios_dir,
        name,
        table,
        source_month=REFERENCE_BATCH,
        seed=params.pop("seed", None),
        parameters=params,
        source_rows=source_rows,
    )


def synthetic_scenarios(ctx: HarnessContext) -> tuple[list[dict], list[dict]]:
    """S1-S4 on 2023-12: result rows and the manifests of the stored datasets."""
    model, aligned, _, base_mae = m0_and_clean(ctx)
    table, n = aligned.table, len(aligned.table)
    base = {"m0": base_mae, "b0": mae(target(table), model.b0.predict(table))}
    rows, manifests = [_row("S0_unshifted", table, model, base)], []

    s1 = rebuild_table(table, scale_distance(aligned.requests, S1_FACTOR))
    changed = [c for c in MODEL_INPUTS_A if not s1[c].equals(table[c])]
    manifests.append(_store(ctx, "S1_covariate_distance_x1.2", s1, n, {"factor": S1_FACTOR}))
    rows.append(_row("S1_covariate", s1, model, base, changed_inputs=changed))

    airport = np.isin(zone_ids(table["PULocationID"]), AIRPORT_ZONES)
    s2, s2_stats = resample_rows(table, airport, S2_FACTOR, R5_SEED)
    params2 = {"zones": list(AIRPORT_ZONES), "seed": R5_SEED, **s2_stats}
    manifests.append(_store(ctx, "S2_categorical_airport_pickups", s2, n, params2))
    rows.append(_row("S2_categorical", s2, model, base, **s2_stats))

    night = np.isin(table["pickup_hour"].to_numpy(), NIGHT_HOURS)
    s3, s3_stats = resample_rows(table, night, S3_FACTOR, R5_SEED)
    params3 = {"hours": list(NIGHT_HOURS), "seed": R5_SEED, **s3_stats}
    manifests.append(_store(ctx, "S3_temporal_night", s3, n, params3))
    rows.append(_row("S3_temporal", s3, model, base, **s3_stats))

    zones, covered = busiest_zones(table["PULocationID"], S4_COVERAGE)
    s4, shifted = concept_shift(table, zones, S4_FACTOR)
    over_60 = target(s4) > ctx.contract.record_rules.max_duration_min
    params4 = {"zones": zones, "coverage": covered, "factor": S4_FACTOR}
    manifests.append(_store(ctx, "S4_concept_busiest_zones_x1.25", s4, n, params4))
    s4_extra = {
        "zones": zones,
        "trip_share_in_zones": covered,
        "shifted_trips": int(shifted.sum()),
        "over_60_after_shift": int(over_60.sum()),
        "inputs_identical": all(s4[c].equals(table[c]) for c in MODEL_INPUTS_A),
    }
    rows.append(_row("S4_concept_with_over_60", s4, model, base, **s4_extra))
    kept = s4.loc[~over_60].reset_index(drop=True)
    rows.append(_row("S4_concept_without_over_60", kept, model, base, **s4_extra))
    return rows, manifests


def later_months(ctx: HarnessContext) -> list[dict[str, Any]]:
    """M0 and its never-refitted B0 on real later months."""
    model, aligned, base_pred, base_mae = m0_and_clean(ctx)
    rows = []
    months = [(REFERENCE_BATCH, aligned.table, base_pred)]
    months += [(m, ctx.features(m), None) for m in LATER_MONTHS]
    for month, table, pred in months:
        if pred is None:
            pred = model.predictor.predict(table)
        y = target(table)
        m0, b0 = mae(y, pred), mae(y, model.b0.predict(table))
        behaviour = behaviour_tests(
            pred, table["trip_distance"].to_numpy(), ctx.config.gate.behaviour
        )
        rows.append(
            {
                "month": month,
                "rows": len(table),
                "m0_mae": m0,
                "b0_mae": b0,
                "relative_improvement": relative_improvement(m0, b0),
                "m0_delta_vs_2023_12": m0 - base_mae,
                "rare_or_unseen_pair_share": float(rare_or_unseen(table, model).mean()),
                "behaviour_passed": behaviour.passed,
                "behaviour_min_prediction": behaviour.min_prediction,
                "behaviour_n_non_positive": behaviour.n_non_positive,
                "behaviour_share_within_1_60": behaviour.share_within_range,
                "behaviour_monotone": behaviour.monotone_ok,
                "behaviour_reasons": "; ".join(behaviour.reasons),
            }
        )
    return rows


def run_r5(ctx: HarnessContext) -> CheckOutput:
    """Synthetic shift scenarios S1-S4 and the real later months."""
    synthetic, manifests = synthetic_scenarios(ctx)
    real = later_months(ctx)
    notes = [
        f"S1: trip_distance x {S1_FACTOR} in every request, inputs rebuilt with "
        "build_serving_frame, durations unchanged.",
        f"S2: rows resampled with replacement (same row count), weight {S2_FACTOR:g} for "
        f"pick-ups in airport zones {list(AIRPORT_ZONES)} (EWR, JFK, LaGuardia), 1 otherwise. "
        "Green taxis rarely pick up at airports, so few distinct trips are repeated many times "
        "(see distinct_target_rows_after).",
        f"S3: same resampling, weight {S3_FACTOR:g} for pick-up hours {list(NIGHT_HOURS)}.",
        f"S4: durations of trips starting in the busiest pick-up zones (smallest set covering "
        f">= {S4_COVERAGE:.0%} of trips) x {S4_FACTOR}; every model input unchanged. The "
        "record rule (duration <= 60 min) would drop trips above 60 min in production, so the "
        "MAE is given with and without them.",
        "Later months: M0 and B0 are never refitted; B0 is the zone-pair median table of the "
        "M0 window. Behaviour tests use the gate's thresholds on raw predictions.",
    ]
    table = [{"part": "synthetic", **r} for r in synthetic] + [{"part": "real", **r} for r in real]
    csv_rows = [{"part": "real", **r} for r in real]
    return CheckOutput(
        results={"synthetic": synthetic, "manifests": manifests, "later_months": real},
        table=table,
        csv_rows=csv_rows,
        notes=notes,
    )
