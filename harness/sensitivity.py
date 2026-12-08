"""Sensitivity of the PR7A verdicts to the drift limit and to the zone features (D43).

ANALYSIS AFTER THE FACT, NOT THE TEST OF RECORD. The test of record is PR7A with the values
of ``configs/monitoring.yaml``. The variants below were fixed by the owner (decision D43,
2026-12-08) before any of their results was known; none is added, dropped or reordered.

The variants are evaluated on the stored daily scores of the same runs (no new drift
computation). The rule applied to the scores is the framework's rule of
:mod:`mlops_framework.monitoring.drift`: a feature is drifted when the run has status ``ok``
and its score is at least the limit; it is persistent when it was also drifted in each of the
``persistence_days - 1`` previous daily reports, which count only when they exist and have
status ``ok``; the input data are significantly drifted when at least one monitored feature
is persistent. :func:`reproduction_check` proves on every run of the test of record that this
post-processing gives exactly the framework's verdicts for the configured limit and all
features.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from datetime import date, timedelta
from typing import Any

from harness.detection import detection_delay, is_attributable, within

LABEL = "analysis after the fact, not the test of record"
LIMITS: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25, 0.30)
ZONE_FEATURES: tuple[str, ...] = ("PULocationID", "DOLocationID")
FEATURE_SETS: tuple[str, ...] = ("all eight", "six without PULocationID and DOLocationID")


def variants(features: Sequence[str]) -> list[dict[str, Any]]:
    """The ten variants of D43 in their fixed order (limit, then feature set)."""
    sets = {
        FEATURE_SETS[0]: list(features),
        FEATURE_SETS[1]: [f for f in features if f not in ZONE_FEATURES],
    }
    return [
        {
            "variant": f"limit {limit:.2f}, {name}",
            "limit": limit,
            "feature_set": name,
            "features": sets[name],
        }
        for limit in LIMITS
        for name in FEATURE_SETS
    ]


def _split(text: Any) -> list[str]:
    return [p for p in str(text or "").split(";") if p]


def verdicts(
    rows: Sequence[dict[str, Any]],
    features: Sequence[str],
    limit: float,
    persistence_days: int,
) -> list[dict[str, Any]]:
    """Drifted, persistent and significant per row of one series (rows in run-date order).

    A row needs ``run_date``, ``status`` and ``score_<feature>``. The previous reports of a
    row are the rows of the ``persistence_days - 1`` days before its run date (missing when
    the series has no such row).
    """
    drifted_by_day: dict[date, set[str] | None] = {}
    out = []
    for row in rows:
        day = date.fromisoformat(str(row["run_date"]))
        ok = row["status"] == "ok"
        drifted = set()
        if ok:
            for name in features:
                score = row.get(f"score_{name}")
                if score is not None and score == score and float(score) >= limit:
                    drifted.add(name)
        history = [
            drifted_by_day.get(day - timedelta(days=back)) for back in range(1, persistence_days)
        ]
        persistent = {
            name for name in drifted if all(prev is not None and name in prev for prev in history)
        }
        drifted_by_day[day] = drifted if ok else None
        order = [f for f in features if f in drifted]
        out.append(
            {
                "drifted": order,
                "persistent": [f for f in order if f in persistent],
                "significant": bool(persistent),
            }
        )
    return out


def reproduction_check(
    series: Sequence[Sequence[dict[str, Any]]],
    features: Sequence[str],
    limit: float,
    persistence_days: int,
) -> dict[str, Any]:
    """Compare the post-processed verdicts with the framework's on every row of ``series``."""
    rows, mismatches = 0, []
    for rows_of in series:
        for row, got in zip(
            rows_of, verdicts(rows_of, features, limit, persistence_days), strict=True
        ):
            rows += 1
            want = {
                "drifted": _split(row["drifted_features"]),
                "persistent": _split(row["persistent_features"]),
                "significant": bool(row["significant_drift"]),
            }
            if got != want:
                mismatches.append({"run_date": row["run_date"], "framework": want, "replayed": got})
    return {
        "variant": f"limit {limit:.2f}, all eight",
        "rows_compared": rows,
        "mismatches": len(mismatches),
        "first_mismatches": mismatches[:5],
        "reproduces_framework": not mismatches,
    }


def evaluate(
    month_series: dict[tuple[str, str], list[dict[str, Any]]],
    fa_series: dict[str, list[dict[str, Any]]],
    variant: dict[str, Any],
    persistence_days: int,
    *,
    detection_days: int,
    target_detected: int,
    target_share: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Summary row, run rows and false-alarm rows of one variant."""
    feats, limit = variant["features"], variant["limit"]
    flags: dict[tuple[str, str], dict[int, bool]] = {}
    for key, rows in month_series.items():
        got = verdicts(rows, feats, limit, persistence_days)
        flags[key] = {int(r["k"]): g["significant"] for r, g in zip(rows, got, strict=True)}
    runs = []
    for (month, scenario), f in flags.items():
        if scenario == "control":
            continue
        k_star = detection_delay(f)
        runs.append(
            {
                "label": LABEL,
                "variant": variant["variant"],
                "month": month,
                "scenario": scenario,
                "k_star": k_star,
                "detected_within_7": within(k_star, detection_days),
                "attributable": is_attributable(k_star, flags[(month, "control")]),
                "control_k_star": detection_delay(flags[(month, "control")]),
            }
        )
    fa_rows, ok_total, sig_total = [], 0, 0
    for champ, rows in fa_series.items():
        got = verdicts(rows, feats, limit, persistence_days)
        ok = sum(1 for r in rows if r["status"] == "ok")
        sig = sum(
            1 for r, g in zip(rows, got, strict=True) if r["status"] == "ok" and g["significant"]
        )
        ok_total, sig_total = ok_total + ok, sig_total + sig
        fa_rows.append(
            {
                "label": LABEL,
                "variant": variant["variant"],
                "champion": champ,
                "runs_ok": ok,
                "runs_significant": sig,
                "false_alarm_share": sig / ok if ok else None,
            }
        )
    share = sig_total / ok_total if ok_total else None
    detected = sum(1 for r in runs if r["detected_within_7"])
    attributable = sum(1 for r in runs if r["attributable"])
    summary = {
        "label": LABEL,
        "variant": variant["variant"],
        "limit": limit,
        "features": variant["feature_set"],
        "shifted_runs": len(runs),
        "detected_within_7": detected,
        "attributable": attributable,
        "fa_runs_ok": ok_total,
        "fa_runs_significant": sig_total,
        "false_alarm_share": share,
        "detected_target_met": detected >= target_detected,
        "false_alarm_target_met": share is not None and share <= target_share,
        "both_pr7a_targets_met": detected >= target_detected
        and share is not None
        and share <= target_share,
    }
    return summary, runs, fa_rows


def score_statistics(
    fa_series: dict[str, list[dict[str, Any]]], features: Sequence[str]
) -> list[dict[str, Any]]:
    """Median and maximum daily score per monitored feature on each held-out series."""
    out = []
    for champ, rows in fa_series.items():
        for name in features:
            values = [
                float(r[f"score_{name}"])
                for r in rows
                if r["status"] == "ok" and r.get(f"score_{name}") is not None
            ]
            out.append(
                {
                    "champion": champ,
                    "feature": name,
                    "runs": len(values),
                    "median_score": statistics.median(values) if values else None,
                    "max_score": max(values) if values else None,
                }
            )
    return out
