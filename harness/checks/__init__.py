"""The check registry: fixed ids, titles, seeds and parameters."""

from __future__ import annotations

from harness import REFERENCE_BATCH, REFERENCE_SEED
from harness.checks import baseline, contract, detection, inputs, shift, training
from harness.results import Check

CHECKS: tuple[Check, ...] = (
    Check(
        "M0",
        "Base model M0 (batch 2023-12, seed 42) and the reference MAE",
        REFERENCE_SEED,
        {"batch": REFERENCE_BATCH, "variants": ["a"]},
        training.run_m0,
    ),
    Check(
        "V1",
        "Rolling-origin validation 2023-04 .. 2023-12 (window 3)",
        REFERENCE_SEED,
        {"batches": training.V1_BATCHES, "variants": ["a"]},
        training.run_v1,
    ),
    Check(
        "V2",
        "Seed sensitivity on batch 2023-12",
        REFERENCE_SEED,
        {"batch": REFERENCE_BATCH, "seeds": training.V2_SEEDS, "variants": ["a"]},
        training.run_v2,
    ),
    Check(
        "R1",
        "Log-normal noise on trip_distance",
        inputs.R1_SEED,
        {"month": REFERENCE_BATCH, "sigmas": inputs.R1_SIGMAS},
        inputs.run_r1,
    ),
    Check(
        "R2",
        "Missing optional inputs (passenger_count, RatecodeID, trip_type)",
        inputs.R2_SEED,
        {"month": REFERENCE_BATCH, "partial_share": inputs.R2_PARTIAL_SHARE},
        inputs.run_r2,
    ),
    Check(
        "R3",
        "Rare/unseen zone pairs and unseen pick-up zones",
        inputs.R3_SEED,
        {"month": REFERENCE_BATCH, "shares": inputs.R3_SHARES},
        inputs.run_r3,
    ),
    Check(
        "R4",
        "Reduced training data (50/25/10 % of the window rows)",
        REFERENCE_SEED,
        {"batch": REFERENCE_BATCH, "fractions": training.R4_FRACTIONS, "variants": ["a"]},
        training.run_r4,
    ),
    Check(
        "R5",
        "Distribution shift: synthetic S1-S4 and real later months",
        shift.R5_SEED,
        {
            "month": REFERENCE_BATCH,
            "s1_factor": shift.S1_FACTOR,
            "s2": {"pickup_borough": shift.S2_BOROUGH, "factor": shift.S2_FACTOR},
            "s3_factor": shift.S3_FACTOR,
            "s4": {"coverage": shift.S4_COVERAGE, "factor": shift.S4_FACTOR},
            "later_months": shift.LATER_MONTHS,
        },
        shift.run_r5,
    ),
    Check(
        "R6",
        "Extreme but valid requests through the serving feature path",
        REFERENCE_SEED,
        {"distances": inputs.R6_DISTANCES, "zone_cases": inputs.R6_ZONE_CASES},
        inputs.run_r6,
    ),
    Check(
        "R7",
        "Corrupted batches against the data contract (FR2)",
        contract.R7_SEED,
        {"month": REFERENCE_BATCH, "faults": [f.id for f in contract.FAULTS]},
        contract.run_r7,
    ),
    Check(
        "PR7A",
        "Offline drift detection: S1-S3 in five test months, paired controls, false alarms",
        REFERENCE_SEED,
        detection.PR7A_PARAMETERS,
        detection.run_pr7a,
    ),
    Check(
        "PR7B",
        "Offline performance check: concept shift S4 in five test months, paired controls",
        REFERENCE_SEED,
        detection.PR7B_PARAMETERS,
        detection.run_pr7b,
    ),
    Check(
        "L0",
        "Never-retrained first model (M0) on every month 2024-01 .. 2026-08",
        REFERENCE_SEED,
        {"batch": REFERENCE_BATCH, "variants": ["a"], "months": baseline.L0_MONTHS},
        baseline.run_l0,
    ),
)


def by_id(check_id: str) -> Check:
    """The check with id ``check_id`` (case-insensitive)."""
    for check in CHECKS:
        if check.id.lower() == check_id.lower():
            return check
    raise KeyError(f"unknown check {check_id!r}; known: {[c.id for c in CHECKS]}")
