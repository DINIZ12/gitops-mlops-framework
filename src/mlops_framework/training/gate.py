"""Behaviour tests and the promotion gate of Eq. (8) (report Section 5.6, PR8).

Both are pure functions over plain inputs (arrays and :class:`Metrics`), and both return
JSON-serialisable reports. The gate passes only when every applicable condition holds:

(i)   MAE_c <= (1 - delta) * MAE_champion
(ii)  MAE_c < MAE_B0
(iii) MAE_c(s) <= (1 + epsilon) * MAE_champion(s) for every eligible slice s
(iv)  behaviour tests on the raw (unclipped) predictions of month t pass.

Without a champion only (ii) and (iv) apply, and the report says so.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mlops_framework.common.config import BehaviourSettings
from mlops_framework.training.evaluation import Metrics

#: Absolute tolerance when checking that decile means do not decrease (float noise only).
MONOTONE_TOLERANCE = 1e-9


@dataclass(frozen=True)
class BehaviourResult:
    """Outcome of the behaviour tests on raw predictions."""

    n: int
    min_prediction: float
    max_prediction: float
    n_non_positive: int
    non_positive_share: float
    max_non_positive_share: float
    share_within_range: float
    range: tuple[float, float]
    min_within_range_share: float
    decile_mean_predictions: list[float]
    decile_distance_bounds: list[tuple[float, float]]
    min_decile_step: float
    all_positive: bool
    within_range_ok: bool
    monotone_ok: bool
    reasons: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """All three behaviour tests hold."""
        return self.all_positive and self.within_range_ok and self.monotone_ok

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        return {
            "passed": self.passed,
            "n": self.n,
            "all_positive": self.all_positive,
            "n_non_positive": self.n_non_positive,
            "non_positive_share": self.non_positive_share,
            "max_non_positive_share": self.max_non_positive_share,
            "min_prediction": self.min_prediction,
            "max_prediction": self.max_prediction,
            "range": list(self.range),
            "share_within_range": self.share_within_range,
            "min_within_range_share": self.min_within_range_share,
            "within_range_ok": self.within_range_ok,
            "decile_mean_predictions": self.decile_mean_predictions,
            "decile_distance_bounds": [list(b) for b in self.decile_distance_bounds],
            "min_decile_step": self.min_decile_step,
            "monotone_ok": self.monotone_ok,
            "reasons": list(self.reasons),
        }


def behaviour_tests(
    predictions: np.ndarray, trip_distance: np.ndarray, settings: BehaviourSettings
) -> BehaviourResult:
    """Behaviour tests (iv) on raw predictions of the validation month.

    * at most ``max_non_positive_share`` of the predictions are <= 0 (a share equal to the
      limit passes);
    * at least ``min_within_range_share`` of them lie in [min_prediction, max_prediction];
    * the mean prediction does not decrease over the ``distance_deciles`` groups of trip
      distance. Groups are equal-size groups of the rows sorted by distance (stable sort),
      so ties at a boundary cannot leave a group empty.
    """
    pred = np.asarray(predictions, dtype="float64")
    dist = np.asarray(trip_distance, dtype="float64")
    k = settings.distance_deciles
    if pred.shape != dist.shape:
        raise ValueError("predictions and trip_distance must have the same length")
    if pred.size < k:
        raise ValueError(f"need at least {k} predictions for the decile test, got {pred.size}")
    if not np.all(np.isfinite(pred)):
        raise ValueError("predictions contain NaN or infinite values")
    low, high = settings.min_prediction, settings.max_prediction
    n_non_positive = int((pred <= 0).sum())
    share_within = float(((pred >= low) & (pred <= high)).mean())
    order = np.argsort(dist, kind="stable")
    groups = np.array_split(order, k)
    means = [float(pred[g].mean()) for g in groups]
    bounds = [(float(dist[g].min()), float(dist[g].max())) for g in groups]
    steps = np.diff(means)
    min_step = float(steps.min())
    non_positive_share = n_non_positive / int(pred.size)
    all_positive = non_positive_share <= settings.max_non_positive_share
    within_ok = share_within >= settings.min_within_range_share
    monotone_ok = min_step >= -MONOTONE_TOLERANCE
    reasons = []
    if not all_positive:
        reasons.append(
            f"{n_non_positive} raw predictions ({non_positive_share:.4%}) are <= 0 "
            f"(allowed {settings.max_non_positive_share:.4%}; min {pred.min():.4f})"
        )
    if not within_ok:
        reasons.append(
            f"only {share_within:.4%} of raw predictions lie in [{low}, {high}] "
            f"(required {settings.min_within_range_share:.2%})"
        )
    if not monotone_ok:
        worst = int(np.argmin(steps))
        reasons.append(
            f"mean prediction decreases from distance decile {worst + 1} to {worst + 2} "
            f"({means[worst]:.4f} -> {means[worst + 1]:.4f})"
        )
    return BehaviourResult(
        n=int(pred.size),
        min_prediction=float(pred.min()),
        max_prediction=float(pred.max()),
        n_non_positive=n_non_positive,
        non_positive_share=non_positive_share,
        max_non_positive_share=settings.max_non_positive_share,
        share_within_range=share_within,
        range=(low, high),
        min_within_range_share=settings.min_within_range_share,
        decile_mean_predictions=means,
        decile_distance_bounds=bounds,
        min_decile_step=min_step,
        all_positive=all_positive,
        within_range_ok=within_ok,
        monotone_ok=monotone_ok,
        reasons=reasons,
    )


@dataclass(frozen=True)
class GateCondition:
    """One condition of the gate."""

    id: str
    name: str
    applies: bool
    passed: bool | None
    values: dict[str, Any]
    margin: float | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "applies": self.applies,
            "verdict": "n/a" if not self.applies else ("pass" if self.passed else "fail"),
            "passed": self.passed,
            "values": self.values,
            "margin": self.margin,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class GateReport:
    """Structured result of the gate."""

    passed: bool
    champion_present: bool
    conditions: list[GateCondition]
    reasons: list[str]
    parameters: dict[str, Any]

    @property
    def verdict(self) -> str:
        """``"pass"`` or ``"reject"``."""
        return "pass" if self.passed else "reject"

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        return {
            "verdict": self.verdict,
            "passed": self.passed,
            "champion_present": self.champion_present,
            "applicable_conditions": [c.id for c in self.conditions if c.applies],
            "parameters": self.parameters,
            "conditions": [c.to_dict() for c in self.conditions],
            "reasons": list(self.reasons),
        }


def evaluate_gate(
    *,
    challenger: Metrics,
    b0: Metrics,
    behaviour: BehaviourResult,
    champion: Metrics | None,
    champion_margin: float,
    slice_tolerance: float,
) -> GateReport:
    """Apply Eq. (8) to the metrics of challenger, champion and B0 on month ``t``.

    Eligible slices are those of the challenger's metrics with ``eligible`` set (size of
    the slice in month ``t`` >= the minimum slice size); challenger and champion are
    evaluated on the same rows, so the sizes are the same for both.
    """
    has_champion = champion is not None
    conditions: list[GateCondition] = []
    na = "not applicable: no champion (initial model)"

    # (i) overall improvement over the champion
    if champion is not None:
        limit = (1 - champion_margin) * champion.mae
        ok = challenger.mae <= limit
        conditions.append(
            GateCondition(
                id="i",
                name="challenger MAE <= (1 - delta) * champion MAE",
                applies=True,
                passed=ok,
                values={
                    "challenger_mae": challenger.mae,
                    "champion_mae": champion.mae,
                    "delta": champion_margin,
                    "limit": limit,
                },
                margin=limit - challenger.mae,
                detail=f"{challenger.mae:.4f} vs limit {limit:.4f}",
            )
        )
    else:
        conditions.append(
            GateCondition(
                "i",
                "challenger MAE <= (1 - delta) * champion MAE",
                False,
                None,
                {"challenger_mae": challenger.mae},
                None,
                na,
            )
        )

    # (ii) better than the baseline B0
    ok = challenger.mae < b0.mae
    conditions.append(
        GateCondition(
            id="ii",
            name="challenger MAE < B0 MAE",
            applies=True,
            passed=ok,
            values={"challenger_mae": challenger.mae, "b0_mae": b0.mae},
            margin=b0.mae - challenger.mae,
            detail=f"{challenger.mae:.4f} vs B0 {b0.mae:.4f}",
        )
    )

    # (iii) no eligible slice much worse than the champion
    if champion is not None:
        champion_slices = champion.slice_map()
        rows, failed = [], []
        for s in challenger.slices:
            if not s.eligible:
                continue
            ref = champion_slices.get(s.key)
            if ref is None:
                failed.append(f"{s.key}: champion has no metric for this slice")
                rows.append(
                    {
                        "slice": s.key,
                        "n": s.n,
                        "challenger_mae": s.mae,
                        "champion_mae": None,
                        "limit": None,
                        "margin": None,
                        "passed": False,
                    }
                )
                continue
            limit = (1 + slice_tolerance) * ref.mae
            passed = s.mae <= limit
            if not passed:
                failed.append(f"{s.key}: {s.mae:.4f} > {limit:.4f}")
            rows.append(
                {
                    "slice": s.key,
                    "n": s.n,
                    "challenger_mae": s.mae,
                    "champion_mae": ref.mae,
                    "limit": limit,
                    "margin": limit - s.mae,
                    "passed": passed,
                }
            )
        margins = [r["margin"] for r in rows if r["margin"] is not None]
        ineligible = [s.key for s in challenger.slices if not s.eligible]
        conditions.append(
            GateCondition(
                id="iii",
                name="challenger slice MAE <= (1 + epsilon) * champion slice MAE",
                applies=True,
                passed=not failed,
                values={
                    "epsilon": slice_tolerance,
                    "min_slice_size": challenger.min_slice_size,
                    "eligible_slices": rows,
                    "ineligible_slices": ineligible,
                },
                margin=min(margins) if margins else None,
                detail=(
                    "; ".join(failed) if failed else f"{len(rows)} eligible slices within tolerance"
                ),
            )
        )
    else:
        conditions.append(
            GateCondition(
                "iii",
                "challenger slice MAE <= (1 + epsilon) * champion slice MAE",
                False,
                None,
                {},
                None,
                na,
            )
        )

    # (iv) behaviour tests
    conditions.append(
        GateCondition(
            id="iv",
            name="behaviour tests on raw predictions",
            applies=True,
            passed=behaviour.passed,
            values=behaviour.to_dict(),
            margin=behaviour.share_within_range - behaviour.min_within_range_share,
            detail="all behaviour tests pass" if behaviour.passed else "; ".join(behaviour.reasons),
        )
    )

    applicable = [c for c in conditions if c.applies]
    passed = all(bool(c.passed) for c in applicable)
    reasons = []
    if not has_champion:
        reasons.append("no champion: only conditions (ii) and (iv) apply")
    for c in applicable:
        status = "passed" if c.passed else "FAILED"
        reasons.append(f"({c.id}) {status}: {c.name} -- {c.detail}")
    return GateReport(
        passed=passed,
        champion_present=has_champion,
        conditions=conditions,
        reasons=reasons,
        parameters={
            "delta": champion_margin,
            "epsilon": slice_tolerance,
            "min_slice_size": challenger.min_slice_size,
        },
    )
