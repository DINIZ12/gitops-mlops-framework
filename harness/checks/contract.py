"""R7: corrupted copies of the real raw 2023-12 batch against the data contract (FR2)."""

from __future__ import annotations

from harness import REFERENCE_BATCH
from harness.corrupt import CONTROL, FAULTS, run_fault
from harness.env import HarnessContext
from harness.results import CheckOutput
from mlops_framework.common.storage import raw_key

R7_SEED = 42


def run_r7(ctx: HarnessContext) -> CheckOutput:
    """Validate each corrupted copy with the real pipeline in a temporary local store."""
    key = raw_key(REFERENCE_BATCH)
    raw = ctx.store.read_parquet("raw", key)
    raw_bytes = ctx.store.read_bytes("raw", key)
    rows = [
        run_fault(fault, raw, REFERENCE_BATCH, ctx.contract, seed=R7_SEED, raw_bytes=raw_bytes)
        for fault in (CONTROL, *FAULTS)
    ]
    faults = [r for r in rows if r["fault"] != CONTROL.id]
    handled = sum(r["as_expected"] for r in faults)
    mismatches = [r["fault"] for r in faults if not r["as_expected"]]
    notes = [
        "Expected verdicts were written down from configs/data_contract.yaml (contract "
        f"{ctx.contract.contract_version}) in harness/corrupt.py before the first run.",
        "As expected = same overall status and, for warn/fail, the expected check among "
        "the checks at that status.",
        f"{handled} of {len(faults)} faults handled as expected"
        + (f"; mismatches: {', '.join(mismatches)}." if mismatches else "."),
    ]
    results = {
        "source": key,
        "rows_source": len(raw),
        "faults": len(faults),
        "handled_as_expected": handled,
        "mismatches": mismatches,
        "runs": rows,
    }
    csv_rows = [
        {k: (", ".join(v) if isinstance(v, list) else v) for k, v in r.items()} for r in rows
    ]
    table = [
        {
            k: r[k]
            for k in (
                "fault",
                "expected_status",
                "expected_check",
                "actual_status",
                "fired",
                "routed_to",
                "as_expected",
            )
        }
        for r in rows
    ]
    return CheckOutput(results=results, table=table, csv_rows=csv_rows, notes=notes)
