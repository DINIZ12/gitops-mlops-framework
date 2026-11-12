"""Retrain a registered model version from its recorded versions and compare (FR11, PR10).

Usage (from the repository root)::

    uv run python scripts/check_reproducibility.py --version 1 [--output repro.json]

Steps:

1. read the version's lineage tags (batch, seed, git commit, source/config/lock hashes and
   the raw data hashes of every month used);
2. compare them with the current checkout and data; every mismatch is reported (and makes
   the script exit 2 unless ``--allow-mismatch``), because then the retrain does not use the
   recorded versions;
3. retrain the same batch with the same seed (``register=False``; the run is tagged
   ``purpose=reproducibility-check``);
4. compare every metric of the registered run with the new run (absolute and relative
   difference; PR10 asks for |relative difference| <= 1 %) and the SHA-256 of the two
   LightGBM booster files.

The tracking URI and storage come from ``configs/`` and the ``MLOPS_*`` environment.
Exit code: 0 when every compared metric is within the tolerance, 1 otherwise, 2 on a
lineage mismatch.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

#: Run metrics that measure cost or depend on the registry state, not on the model.
EXCLUDED_PREFIXES = ("cost_", "champion_val_", "gate_passed")


def _compare_lineage(tags: dict[str, str], store: Any, config: Any) -> dict[str, Any]:
    from mlops_framework.common.lineage import git_info, lock_hash
    from mlops_framework.common.months import Month
    from mlops_framework.training.data import raw_data_hashes
    from mlops_framework.training.pipeline import config_hash, source_tree_hash

    recorded_hashes = json.loads(tags["data_hashes"])
    months = [Month.parse(m) for m in sorted(recorded_hashes)]
    git = git_info()
    current = {
        "git_commit": git.commit,
        "lock_hash": lock_hash(),
        "training_config_sha256": config_hash(config),
        "source_sha256": source_tree_hash(),
        "data_hashes": raw_data_hashes(store, months),
    }
    checks = {}
    for key, value in current.items():
        recorded = recorded_hashes if key == "data_hashes" else tags.get(key)
        checks[key] = {"recorded": recorded, "current": value, "match": recorded == value}
    checks["git_dirty"] = {"recorded": tags.get("git_dirty"), "current": git.as_tags()["git_dirty"]}
    return checks


def _booster_sha256(name: str, version: str) -> str:
    """SHA-256 of the booster file inside a registered model version."""
    import mlflow.artifacts

    from mlops_framework.common.hashing import sha256_file

    # A ``models:/m-<id>`` source with a sub-path is read as a registered-model name by
    # download_artifacts, so download the version and pick the file locally.
    root = mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{name}/{version}")
    return sha256_file(Path(root) / "artifacts" / "booster.txt")


def compare_metrics(
    recorded: dict[str, float], new: dict[str, float], tolerance: float
) -> dict[str, Any]:
    """Absolute and relative difference of every metric present in both runs."""
    rows = {}
    for key in sorted(set(recorded) & set(new)):
        if key.startswith(EXCLUDED_PREFIXES):
            continue
        a, b = float(recorded[key]), float(new[key])
        diff = b - a
        rel = 0.0 if diff == 0 else (math.inf if a == 0 else diff / abs(a))
        rows[key] = {
            "recorded": a,
            "retrained": b,
            "abs_diff": diff,
            "rel_diff": rel,
            "within_tolerance": abs(rel) <= tolerance,
        }
    rel_values = [abs(r["rel_diff"]) for r in rows.values()]
    return {
        "n_metrics": len(rows),
        "n_identical": sum(r["abs_diff"] == 0 for r in rows.values()),
        "max_abs_rel_diff": max(rel_values) if rel_values else None,
        "all_within_tolerance": all(r["within_tolerance"] for r in rows.values()),
        "only_in_recorded": sorted(
            k for k in set(recorded) - set(new) if not k.startswith(EXCLUDED_PREFIXES)
        ),
        "only_in_retrained": sorted(
            k for k in set(new) - set(recorded) if not k.startswith(EXCLUDED_PREFIXES)
        ),
        "metrics": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True, help="Registered model version.")
    parser.add_argument("--tolerance", type=float, default=0.01, help="Relative (PR10: 0.01).")
    parser.add_argument(
        "--allow-mismatch",
        action="store_true",
        help="Retrain even if the lineage does not match the checkout/data.",
    )
    parser.add_argument("--no-energy", action="store_true", help="Skip CodeCarbon.")
    parser.add_argument("--output", type=Path, help="Also write the report JSON here.")
    args = parser.parse_args(argv)

    from mlops_framework.common.mlflow_env import prepare_mlflow_client_env

    prepare_mlflow_client_env()
    import mlflow
    from mlflow import MlflowClient

    from mlops_framework.common.config import Settings
    from mlops_framework.common.logging import setup_logging
    from mlops_framework.common.storage import DataStore
    from mlops_framework.training.pipeline import train_batch

    setup_logging()
    settings = Settings()
    names = settings.base.mlflow
    mlflow.set_tracking_uri(names.tracking_uri)
    client = MlflowClient()
    mv = client.get_model_version(names.registered_model_name, args.version)
    tags = dict(mv.tags)
    store = DataStore.from_settings(settings.base.storage)
    lineage = _compare_lineage(tags, store, settings.training)
    mismatched = [k for k, v in lineage.items() if v.get("match") is False]
    report: dict[str, Any] = {
        "version": str(mv.version),
        "batch": tags.get("batch"),
        "seed": tags.get("seed"),
        "recorded_run_id": mv.run_id,
        "lineage": lineage,
        "lineage_mismatches": mismatched,
    }
    if mismatched and not args.allow_mismatch:
        report["result"] = "not retrained: lineage mismatch"
        print(json.dumps(report, indent=2, default=str))
        return 2

    summary = train_batch(
        tags["batch"],
        settings=settings,
        seed=int(tags["seed"]),
        register=False,
        energy=not args.no_energy,
        run_tags={"purpose": "reproducibility-check", "reproduces_version": str(mv.version)},
    )
    recorded_metrics = client.get_run(mv.run_id).data.metrics
    new_metrics = client.get_run(summary.run_id).data.metrics
    comparison = compare_metrics(recorded_metrics, new_metrics, args.tolerance)
    recorded_booster = _booster_sha256(names.registered_model_name, str(mv.version))
    report.update(
        {
            "retrained_run_id": summary.run_id,
            "retrained_gate_verdict": summary.gate["verdict"],
            "retrained_champion_version": summary.champion_version,
            "booster_sha256": {
                "recorded": recorded_booster,
                "retrained": summary.booster_sha256["a"],
                "identical": recorded_booster == summary.booster_sha256["a"],
            },
            "n_trees": summary.n_trees,
            "theta": summary.theta,
            "comparison": comparison,
            "retrain_cost": summary.cost,
            "pr10_met": comparison["all_within_tolerance"],
        }
    )
    text = json.dumps(report, indent=2, default=str)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if comparison["all_within_tolerance"] else 1


if __name__ == "__main__":
    sys.exit(main())
