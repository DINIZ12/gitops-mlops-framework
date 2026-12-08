"""``python -m harness replay run | dag-run``: argument parsing and wiring of the clients."""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from harness.replay.clients import (
    AirflowClient,
    ModelApiClient,
    ObjectStoreClient,
    Redactor,
    ReplayError,
    read_env_file,
)
from harness.replay.driver import (
    DEFAULT_SOURCE,
    ReplayDriver,
    ReplayOptions,
    dag_run,
    default_lineage,
)
from harness.replay.watch import Runtime, RunWatcher

log = logging.getLogger("harness.replay")

REPO_ROOT = Path(__file__).resolve().parents[2]
_MONTH = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
DAG_IDS = ("ingestion", "monitoring", "training", "promotion", "cluster_smoke")


def _month(text: str) -> str:
    if not _MONTH.fullmatch(text):
        raise argparse.ArgumentTypeError(f"not a month YYYY-MM: {text!r}")
    return text


def _positive(text: str) -> float:
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return value


def add_parser(sub: Any) -> None:
    """The ``replay`` command and its two sub-commands."""
    replay = sub.add_parser("replay", help="closed-loop replay against the cluster (brief 3.9)")
    rsub = replay.add_subparsers(dest="replay_command", required=True)

    run = rsub.add_parser("run", help="replay months day by day (resumable)")
    run.add_argument("--months", nargs="+", type=_month, required=True, metavar="YYYY-MM")
    run.add_argument(
        "--scenario",
        default=None,
        metavar="ID@YYYY-MM",
        help="R5 shift scenario (S1..S4 or full id) for one replayed month",
    )
    run.add_argument("--mirror", type=Path, required=True, help="local TLC mirror directory")
    _service_options(run)
    run.add_argument("--object-store", default="http://127.0.0.1:18333")
    run.add_argument(
        "--source-in-cluster",
        default=DEFAULT_SOURCE,
        help=f"ingestion source inside the cluster (default {DEFAULT_SOURCE})",
    )
    run.add_argument(
        "--out",
        type=Path,
        default=None,
        help="new folder under reports/replay/ (default: UTC time stamp)",
    )
    run.add_argument("--resume", action="store_true", help="continue the replay in --out")
    run.add_argument(
        "--days",
        nargs=2,
        type=int,
        default=None,
        metavar=("FIRST", "LAST"),
        help="replay only these days of each month (short tests)",
    )
    run.add_argument("--trips-per-request", type=int, default=100)
    run.add_argument(
        "--settle-seconds",
        type=float,
        default=12.0,
        help="wait after a day's requests before monitoring (12)",
    )
    run.add_argument(
        "--asset-wait",
        type=float,
        default=180.0,
        help="seconds to wait for the runs of the asset event (180)",
    )
    run.add_argument(
        "--strict-counts",
        action="store_true",
        help="stop when the drift window's row count differs from the trips sent",
    )

    one = rsub.add_parser("dag-run", help="start one DAG run through the REST API")
    one.add_argument("--dag", required=True, choices=DAG_IDS)
    one.add_argument("--conf", default="{}", help="run parameters as a JSON object")
    one.add_argument(
        "--wait", action="store_true", help="wait for the run and for the runs it triggers"
    )
    one.add_argument(
        "--mirror",
        type=Path,
        default=None,
        help="TLC mirror (only for the background load during a rollout)",
    )
    _service_options(one)

    from harness.replay.collect import add_collect_parser

    add_collect_parser(rsub)

    from harness.replay.analyse import add_analyse_parser

    add_analyse_parser(rsub)


def _service_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--api", default="http://127.0.0.1:18000")
    p.add_argument("--airflow", default="http://127.0.0.1:18081")
    p.add_argument(
        "--env-file",
        type=Path,
        default=REPO_ROOT / "deploy" / ".env",
        help="Airflow admin login and object-store keys (deploy/.env)",
    )
    p.add_argument("--background-month", type=_month, default="2023-12")
    p.add_argument(
        "--background-rate",
        type=float,
        default=5.0,
        help="warm-up requests per second during a rollout (5)",
    )
    p.add_argument(
        "--run-limit", type=_positive, default=3600.0, help="seconds one DAG run may take (3600)"
    )
    p.add_argument(
        "--wait-limit",
        type=_positive,
        default=10800.0,
        help="seconds one waiting period may take (10800)",
    )
    p.add_argument("--poll", type=_positive, default=10.0, help="poll interval in seconds (10)")


def _require(env: Mapping[str, str], keys: tuple[str, ...], path: Path) -> None:
    missing = [k for k in keys if not env.get(k)]
    if missing:
        raise ReplayError(f"{path}: missing {', '.join(missing)}")


def options_from_args(args: argparse.Namespace) -> ReplayOptions:
    """:class:`ReplayOptions` of ``replay run``."""
    scenario = scenario_month = None
    if args.scenario:
        scenario, sep, scenario_month = args.scenario.partition("@")
        if not sep or not _MONTH.fullmatch(scenario_month):
            raise ReplayError("--scenario must be ID@YYYY-MM")
    if args.out is None:
        if args.resume:
            raise ReplayError("--resume needs --out")
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        args.out = REPO_ROOT / "reports" / "replay" / stamp
    if args.trips_per_request < 1:
        raise ReplayError("--trips-per-request must be >= 1")
    if args.days and not 1 <= args.days[0] <= args.days[1] <= 31:
        raise ReplayError("--days FIRST LAST with 1 <= FIRST <= LAST <= 31")
    if list(args.months) != sorted(set(args.months)):
        raise ReplayError("--months must be distinct and in calendar order")
    return ReplayOptions(
        months=list(args.months),
        mirror=args.mirror,
        out=args.out,
        scenario=scenario,
        scenario_month=scenario_month,
        api=args.api,
        airflow=args.airflow,
        object_store=args.object_store,
        source_in_cluster=args.source_in_cluster,
        env_file=args.env_file,
        resume=args.resume,
        days=tuple(args.days) if args.days else None,
        trips_per_request=args.trips_per_request,
        background_month=args.background_month,
        background_rate=args.background_rate,
        run_limit_s=args.run_limit,
        wait_limit_s=args.wait_limit,
        poll_s=args.poll,
        settle_s=args.settle_seconds,
        asset_wait_s=args.asset_wait,
        strict_counts=args.strict_counts,
    )


def _airflow(base: str, env: Mapping[str, str], path: Path, redact: Redactor) -> AirflowClient:
    _require(env, ("AIRFLOW_ADMIN_USER", "AIRFLOW_ADMIN_PASSWORD"), path)
    return AirflowClient(
        base, env["AIRFLOW_ADMIN_USER"], env["AIRFLOW_ADMIN_PASSWORD"], redact=redact
    )


def build_driver(options: ReplayOptions) -> ReplayDriver:
    """The driver with the real clients and the production configuration."""
    from mlops_framework.common.config import Settings

    settings = Settings()
    limit = settings.serving.request.max_batch_size
    if options.trips_per_request > limit:
        raise ReplayError(f"--trips-per-request above the API limit of {limit}")
    env = read_env_file(options.env_file)
    redact = Redactor()
    _require(env, ("S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY"), options.env_file)
    store = ObjectStoreClient(
        options.object_store,
        env["S3_ACCESS_KEY_ID"],
        env["S3_SECRET_ACCESS_KEY"],
        env.get("S3_REGION") or "us-east-1",
        redact=redact,
    )
    return ReplayDriver(
        options,
        api=ModelApiClient(options.api),
        airflow=_airflow(options.airflow, env, options.env_file, redact),
        store=store,
        contract=settings.contract,
        limits=settings.serving.request,
        background_api=ModelApiClient(options.api, timeout_s=10.0, not_ready_tries=1),
        redact=redact,
        lineage=default_lineage(),
    )


def _background_source(args: argparse.Namespace) -> Any:
    import pandas as pd

    from harness.replay import trips as tripmod
    from mlops_framework.common.config import Settings

    settings = Settings()

    def load() -> list[dict[str, Any]]:
        raw = pd.read_parquet(tripmod.mirror_file(args.mirror, args.background_month))
        return tripmod.background_trips(
            raw, args.background_month, settings.contract, settings.serving.request
        )

    return load


def main(args: argparse.Namespace) -> int:
    """Run a ``replay`` sub-command; exit code 0, 1 (stopped), 2 (bad options), 130 (Ctrl-C)."""
    if args.replay_command == "collect":
        from harness.replay.collect import main as collect_main

        return collect_main(args)
    if args.replay_command == "analyse":
        from harness.replay.analyse import main as analyse_main

        return analyse_main(args)
    try:
        if args.replay_command == "run":
            try:
                options = options_from_args(args)
            except ReplayError as exc:
                log.error("%s", exc)
                return 2
            driver = build_driver(options)
            try:
                summary = driver.run()
            except ReplayError as exc:
                log.error("replay stopped: %s (resume with --resume --out %s)", exc, options.out)
                return 1
            print(json.dumps(summary, indent=2, default=str))
            return 0
        try:
            conf = json.loads(args.conf)
        except json.JSONDecodeError as exc:
            log.error("--conf is not JSON: %s", exc)
            return 2
        if not isinstance(conf, dict):
            log.error("--conf must be a JSON object")
            return 2
        env = read_env_file(args.env_file)
        redact = Redactor()
        airflow = _airflow(args.airflow, env, args.env_file, redact)
        watcher = RunWatcher(airflow, Runtime(), args.poll)
        if args.mirror is not None and args.background_rate > 0:
            watcher.background_api = ModelApiClient(args.api, timeout_s=10.0, not_ready_tries=1)
            watcher.background_trips = _background_source(args)
            watcher.background_rate = args.background_rate
        result = dag_run(
            airflow,
            watcher,
            args.dag,
            conf,
            wait=args.wait,
            run_limit_s=args.run_limit,
            wait_limit_s=args.wait_limit,
        )
        print(json.dumps(result, indent=2, default=str))
        return 1 if result.get("failures") else 0
    except ReplayError as exc:
        log.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        log.error("interrupted")
        return 130
