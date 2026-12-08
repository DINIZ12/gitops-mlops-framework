"""Check the framework's drift statistics against Evidently 0.7.23 (decision D14).

Evidently 0.7.23 cannot be imported next to the project's pandas 3.1.1, so this script runs in
a separate, fully pinned environment (``tests/monitoring/evidently-requirements.txt``:
evidently 0.7.23, pandas 3.0.6, numpy 2.5.4, Python 3.13):

    uv run --isolated --no-project --python 3.13 \\
        --with-requirements tests/monitoring/evidently-requirements.txt \\
        python scripts/check_drift_reference.py

It loads ``src/mlops_framework/monitoring/stats.py`` by file path (the module imports only
NumPy and SciPy), builds fixed seeded samples, computes every column's drift score with
Evidently (``Report([DataDriftPreset()])``, explicit column kinds, default methods for a
reference of more than 1,000 rows) and with the framework, and fails unless every pair agrees
within a relative tolerance of 1e-9 and Evidently chose the statistic the framework uses for
the column's kind. The last line of stdout is a one-line JSON summary; exit code 1 on failure.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import warnings
from importlib import metadata
from pathlib import Path
from types import ModuleType
from typing import Any

REPO = Path(__file__).resolve().parents[1]
STATS_FILE = REPO / "src" / "mlops_framework" / "monitoring" / "stats.py"
RELATIVE_TOLERANCE = 1e-9
SEED = 20261208
N_REFERENCE = 5000
N_CURRENT = 2000


def load_stats(path: Path = STATS_FILE) -> ModuleType:
    """The framework's statistics module, loaded without importing the framework."""
    spec = importlib.util.spec_from_file_location("_drift_stats", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_samples() -> tuple[Any, Any, dict[str, str], dict[str, str]]:
    """Reference and current frames, the kind of every column and what it exercises."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(SEED)
    nr, nc = N_REFERENCE, N_CURRENT

    def with_gaps(values: Any, share: float, *, infinite: int = 0) -> Any:
        out = np.asarray(values, dtype="float64").copy()
        idx = rng.choice(out.size, size=int(share * out.size), replace=False)
        out[idx] = np.nan
        if infinite:
            free = np.flatnonzero(np.isfinite(out))
            spots = rng.choice(free, size=infinite, replace=False)
            out[spots[: infinite // 2]] = np.inf
            out[spots[infinite // 2 :]] = -np.inf
        return out

    def categories(labels: list[str], weights: list[float], n: int) -> Any:
        p = np.asarray(weights, dtype="float64")
        return rng.choice(np.asarray(labels, dtype=object), size=n, p=p / p.sum())

    def with_missing(values: Any, share: float) -> Any:
        out = np.asarray(values, dtype=object).copy()
        idx = rng.choice(out.size, size=int(share * out.size), replace=False)
        out[idx] = None
        return out

    zones = [str(z) for z in range(1, 41)]
    zone_w = list(rng.uniform(0.5, 3.0, size=len(zones)))
    zone_w_shift = [w * (4.0 if i < 5 else 1.0) for i, w in enumerate(zone_w)]
    hours = np.arange(24)
    hour_w = np.r_[np.full(6, 0.5), np.full(18, 1.5)]
    hour_w_shift = np.r_[np.full(6, 2.0), np.full(18, 1.0)]

    reference = {
        "num_no_shift": rng.normal(3.0, 2.0, nr),
        "num_shift": rng.normal(3.0, 2.0, nr),
        "num_missing_inf": with_gaps(rng.lognormal(1.0, 0.6, nr), 0.05, infinite=6),
        "num_hours_shift": rng.choice(hours, size=nr, p=hour_w / hour_w.sum()).astype("int64"),
        "num_constant_reference": np.full(nr, 1.0),
        "cat_no_shift": categories(zones, zone_w, nr),
        "cat_shift": categories(zones, zone_w, nr),
        "cat_one_side_only": categories(["1", "2", "3", "4", "99"], [5, 3, 1, 1, 0.5], nr),
        "cat_missing": with_missing(categories(["1", "2", "unknown"], [6, 3, 1], nr), 0.08),
    }
    current = {
        "num_no_shift": rng.normal(3.0, 2.0, nc),
        "num_shift": rng.normal(3.6, 2.4, nc),
        "num_missing_inf": with_gaps(rng.lognormal(1.2, 0.6, nc), 0.12, infinite=4),
        "num_hours_shift": rng.choice(hours, size=nc, p=hour_w_shift / hour_w_shift.sum()).astype(
            "int64"
        ),
        "num_constant_reference": rng.integers(1, 11, nc).astype("float64"),
        "cat_no_shift": categories(zones, zone_w, nc),
        "cat_shift": categories(zones, zone_w_shift, nc),
        "cat_one_side_only": categories(["1", "2", "3", "5", "6"], [5, 3, 1, 1, 1], nc),
        "cat_missing": with_missing(categories(["1", "2", "unknown"], [4, 4, 2], nc), 0.15),
    }
    kinds = {
        name: ("numerical" if name.startswith("num_") else "categorical") for name in reference
    }
    purpose = {
        "num_no_shift": "same distribution, different draws",
        "num_shift": "mean and spread shifted",
        "num_missing_inf": "5 %/12 % missing values and +-inf on both sides, shifted",
        "num_hours_shift": "integer hours 0-23, night share raised",
        "num_constant_reference": "constant reference: norm at its lower bound 0.001",
        "cat_no_shift": "40 zones, same weights, different draws",
        "cat_shift": "40 zones, five zones four times as frequent",
        "cat_one_side_only": "categories 4 and 99 only in the reference, 5 and 6 only in current",
        "cat_missing": "8 %/15 % missing values, 'unknown' as a category",
    }
    ref = pd.DataFrame(reference)
    cur = pd.DataFrame(current)
    return ref, cur, kinds, purpose


def evidently_scores(ref: Any, cur: Any, kinds: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Score and method of every column from an Evidently 0.7.23 ``DataDriftPreset`` report."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(
        numerical_columns=[c for c, k in kinds.items() if k == "numerical"],
        categorical_columns=[c for c, k in kinds.items() if k == "categorical"],
    )
    report = Report([DataDriftPreset()])
    snapshot = report.run(
        Dataset.from_pandas(cur, data_definition=definition),
        Dataset.from_pandas(ref, data_definition=definition),
    )
    out: dict[str, dict[str, Any]] = {}
    for metric in snapshot.dict()["metrics"]:
        config = metric.get("config", {})
        column = config.get("column")
        if column in kinds and "method" in config:
            out[column] = {
                "method": config["method"],
                "threshold": config.get("threshold"),
                "score": float(metric["value"]),
            }
    return out


def compare(stats: ModuleType) -> dict[str, Any]:
    """Run both implementations on the samples and collect the comparison."""
    import numpy as np
    import pandas as pd
    import scipy

    ref, cur, kinds, purpose = build_samples()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        evidently = evidently_scores(ref, cur, kinds)
    columns: list[dict[str, Any]] = []
    problems: list[str] = []
    for name, kind in kinds.items():
        ours = stats.drift_score(kind, ref[name].to_numpy(), cur[name].to_numpy())
        theirs = evidently.get(name)
        row: dict[str, Any] = {
            "column": name,
            "kind": kind,
            "sample": purpose[name],
            "framework_statistic": stats.STATISTICS[kind],
            "framework": ours,
        }
        if theirs is None:
            problems.append(f"{name}: no Evidently score")
            columns.append(row)
            continue
        diff = abs(ours - theirs["score"])
        scale = max(abs(ours), abs(theirs["score"]))
        rel = 0.0 if diff == 0 else diff / scale
        row |= {
            "evidently_method": theirs["method"],
            "evidently": theirs["score"],
            "abs_diff": diff,
            "rel_diff": rel,
            "drifted_at_0.1": ours >= 0.1,
        }
        if theirs["method"] != stats.EVIDENTLY_NAMES[kind]:
            problems.append(f"{name}: Evidently used {theirs['method']!r}")
        if not math.isclose(ours, theirs["score"], rel_tol=RELATIVE_TOLERANCE, abs_tol=0.0):
            problems.append(f"{name}: framework {ours!r} != Evidently {theirs['score']!r}")
        columns.append(row)
    rel_diffs = [c["rel_diff"] for c in columns if "rel_diff" in c]
    return {
        "check": "drift statistics vs Evidently",
        "status": "pass" if not problems else "fail",
        "relative_tolerance": RELATIVE_TOLERANCE,
        "max_rel_diff": max(rel_diffs) if rel_diffs else None,
        "columns_compared": len(rel_diffs),
        "seed": SEED,
        "n_reference": len(ref),
        "n_current": len(cur),
        "versions": {
            "python": sys.version.split()[0],
            "evidently": metadata.version("evidently"),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "columns": columns,
        "problems": problems,
    }


def main() -> int:
    summary = compare(load_stats())
    for row in summary["columns"]:
        print(
            f"{row['column']:24} {row['kind']:11} framework {row['framework']:.17g} "
            f"evidently {row.get('evidently', float('nan')):.17g} "
            f"rel {row.get('rel_diff', float('nan')):.3g}",
            file=sys.stderr,
        )
    print(json.dumps(summary, separators=(",", ":")))
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
