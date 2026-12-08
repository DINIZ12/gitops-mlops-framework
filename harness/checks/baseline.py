"""L0: error of the never-retrained first model on every month of the stream (hypothesis H3).

The reference fit M0 (batch 2023-12, seed 42, from the harness fit cache; its validation MAE
must equal the reference value, see :func:`harness.fits.base_model`) is scored on every month
from 2024-01 to 2026-08, on the stored feature table of the month, as R5's real later months
are (``ctx.features(month)``, ``mae(target, predictor.predict)``). Per month: rows, MAE of
variant (a) (the production model) and MAE of the baseline B0, both from the same fit.

Variant (b) is not part of the harness fit (``fit_and_evaluate`` runs with ``variants=("a",)``),
so it is not scored here; it is compared in the replay analysis instead.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from harness.checks.common import relative_improvement, target
from harness.env import HarnessContext
from harness.fits import BaseModel, base_model
from harness.frames import mae
from harness.results import CheckOutput
from mlops_framework.common.months import Month

FIRST_MONTH = "2024-01"
LAST_MONTH = "2026-08"


def stream_months(first: str = FIRST_MONTH, last: str = LAST_MONTH) -> list[str]:
    """Months ``first..last`` inclusive, as ``YYYY-MM``."""
    out, month, end = [], Month.parse(first), Month.parse(last)
    while month <= end:
        out.append(str(month))
        month = month.shift(1)
    return out


L0_MONTHS: list[str] = stream_months()


def score_months(
    ctx: HarnessContext, model: BaseModel, months: Sequence[str]
) -> list[dict[str, Any]]:
    """One row per month: rows, MAE of variant (a) and MAE of B0 (same fit object)."""
    rows = []
    for month in months:
        table = ctx.features(month)
        y = target(table)
        m0, b0 = mae(y, model.predictor.predict(table)), mae(y, model.b0.predict(table))
        rows.append(
            {
                "month": month,
                "rows": len(table),
                "m0_mae": m0,
                "b0_mae": b0,
                "relative_improvement": relative_improvement(m0, b0),
            }
        )
    return rows


def run_l0(ctx: HarnessContext) -> CheckOutput:
    """The never-retrained M0 on the 32 months 2024-01 .. 2026-08."""
    model = base_model(ctx)
    rows = score_months(ctx, model, L0_MONTHS)
    notes = [
        "M0 (batch 2023-12, seed 42) is never refitted; B0 is the zone-pair median table of "
        "its window. Each month is scored on its stored feature table, as R5 does.",
        "Variant (b) is not part of the harness fit and is compared in the replay analysis.",
    ]
    return CheckOutput(
        results={"model": model.summary(), "months": rows},
        table=rows,
        csv_rows=rows,
        notes=notes,
    )
