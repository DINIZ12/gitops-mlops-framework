"""Retrain a registered model version from its recorded versions and compare (FR11, PR10).

Usage (from the repository root)::

    uv run python scripts/check_reproducibility.py --version 1 [--output repro.json]

Steps:

1. read the version's lineage tags (batch, seed, git commit, source/config/lock hashes and
   the raw data hashes of every month used);
2. compare them with the current checkout and data; every mismatch is reported (and makes
   the script exit 2 unless ``--allow-mismatch``), because then the retrain does not use the
   recorded versions. The recorded SHA-256 of each month is compared with the hash
   recomputed from the raw file (a ``null`` on either side is a mismatch), and the chain
   raw file -> validated batch -> feature table must be intact;
3. retrain the same batch with the same seed (``register=False``; the run is tagged
   ``purpose=reproducibility-check``);
4. compare every metric of the registered run with the new run (absolute and relative
   difference; PR10 asks for |relative difference| <= 1 %) and the SHA-256 of the two
   LightGBM booster files.

The tracking URI and storage come from ``configs/`` and the ``MLOPS_*`` environment. For an
MLflow server with login (the Compose stack), the service login is read from ``--env-file``
(default ``compose/.env``: ``MLFLOW_SERVICE_USER`` / ``MLFLOW_SERVICE_PASSWORD``) into this
process's ``MLFLOW_TRACKING_USERNAME`` / ``MLFLOW_TRACKING_PASSWORD``; values already in the
environment win, and nothing is set when the file has no service password.
Exit code: 0 when every compared metric is within the tolerance, 1 otherwise, 2 on a
lineage mismatch. The report is printed and, with ``--output``, written to that file in
every case (on a lineage mismatch with ``pr10_met: null`` and ``result`` set).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Run metrics that measure cost or depend on the registry state, not on the model.
EXCLUDED_PREFIXES = ("cost_", "champion_val_", "gate_passed")


def compare_data_hashes(recorded: dict[str, Any], store: Any) -> dict[str, Any]:
    """Recorded raw-file SHA-256 of each month against the hash recomputed from the file.

    A ``null`` on either side (no hash recorded, or no raw file now) is a mismatch. The chain
    raw file -> validated batch -> feature table is checked as well (``chain``), because the
    retrain refuses to run on a broken chain.
    """
    from mlops_framework.common.months import Month
    from mlops_framework.ingestion.ingest import read_meta
    from mlops_framework.training.data import DataLineageError, raw_sha256, verify_data_chain

    months = [Month.parse(m) for m in sorted(recorded)]
    current: dict[str, dict[str, Any]] = {}
    sha_match: dict[str, bool] = {}
    for m in months:
        entry = recorded[str(m)]
        was = entry.get("sha256") if isinstance(entry, dict) else None
        now = raw_sha256(store, m)
        ingest = read_meta(store, m)
        current[str(m)] = {
            "sha256": now,
            "dvc_md5": ingest.current.dvc_md5 if ingest else None,
            "version": ingest.current.version if ingest else None,
            "rows": ingest.current.row_count if ingest else None,
        }
        sha_match[str(m)] = was is not None and now is not None and was == now
    try:
        verify_data_chain(store, months)
        chain: dict[str, Any] = {"ok": True}
    except DataLineageError as exc:
        chain = {"ok": False, "month": exc.month, "link": exc.link, "error": str(exc)}
    return {
        "recorded": recorded,
        "current": current,
        "sha256_match": sha_match,
        "chain": chain,
        "match": bool(months) and all(sha_match.values()) and chain["ok"],
    }


def _compare_lineage(tags: dict[str, str], store: Any, config: Any) -> dict[str, Any]:
    from mlops_framework.common.lineage import git_info, lock_hash
    from mlops_framework.training.pipeline import config_hash, source_tree_hash

    git = git_info()
    current = {
        "git_commit": git.commit,
        "lock_hash": lock_hash(),
        "training_config_sha256": config_hash(config),
        "source_sha256": source_tree_hash(),
    }
    checks: dict[str, Any] = {}
    for key, value in current.items():
        recorded = tags.get(key)
        checks[key] = {"recorded": recorded, "current": value, "match": recorded == value}
    checks["data_hashes"] = compare_data_hashes(json.loads(tags.get("data_hashes") or "{}"), store)
    checks["git_dirty"] = {"recorded": tags.get("git_dirty"), "current": git.as_tags()["git_dirty"]}
    return checks


def write_report(report: dict[str, Any], output: Path | None) -> None:
    """Print the report JSON on stdout and, when ``output`` is given, write it there too."""
    text = json.dumps(report, indent=2, default=str)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)


def _booster_sha256(name: str, version: str) -> str:
    """SHA-256 of the booster file inside a registered model version (LF-normalised text)."""
    import mlflow.artifacts

    from mlops_framework.common.lineage import model_text_sha256

    # A ``models:/m-<id>`` source with a sub-path is read as a registered-model name by
    # download_artifacts, so download the version and pick the file locally.
    root = mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{name}/{version}")
    return model_text_sha256(Path(root) / "artifacts" / "booster.txt")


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


def apply_mlflow_login(env_file: Path) -> list[str]:
    """Put the service login of ``env_file`` into this process's environment (no override).

    Returns the names of the variables that were set (never their values).
    """
    path = Path(__file__).resolve().parent / "compose_env.py"
    spec = importlib.util.spec_from_file_location("_compose_env", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    login = module.mlflow_login_env(module.read_env_file(env_file))
    if not login or "MLFLOW_TRACKING_USERNAME" in os.environ:
        return []
    for key, value in login.items():
        os.environ.setdefault(key, value)
    return sorted(login)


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
    parser.add_argument(
        "--env-file",
        type=Path,
        default=REPO_ROOT / "compose" / ".env",
        help="Compose env file with the MLflow service login (default compose/.env).",
    )
    args = parser.parse_args(argv)
    apply_mlflow_login(args.env_file)

    from mlops_framework.common.mlflow_env import prepare_mlflow_client_env

    prepare_mlflow_client_env()
    import mlflow
    from mlflow import MlflowClient

    from mlops_framework.common.config import Settings
    from mlops_framework.common.logging import setup_logging
    from mlops_framework.common.storage import DataStore
    from mlops_framework.training.data import DataLineageError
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
        report["pr10_met"] = None
        write_report(report, args.output)
        return 2

    try:
        summary = train_batch(
            tags["batch"],
            settings=settings,
            seed=int(tags["seed"]),
            register=False,
            energy=not args.no_energy,
            run_tags={"purpose": "reproducibility-check", "reproduces_version": str(mv.version)},
        )
    except DataLineageError as exc:  # a deliberate refusal: one line, no traceback
        print(f"error: {exc}", file=sys.stderr)
        return 1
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
    write_report(report, args.output)
    return 0 if comparison["all_within_tolerance"] else 1


if __name__ == "__main__":
    sys.exit(main())
