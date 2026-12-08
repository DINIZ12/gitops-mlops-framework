"""Command line: ``python -m harness list | run (--all | --only ID ...) [--force] | summary``,
``faults ...`` and ``replay run | dag-run`` (see ``docs/replay.md``)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from harness.checks import CHECKS, by_id
from harness.env import HarnessContext
from harness.fits import ReferenceMismatchError
from harness.results import result_path, run_check
from harness.summary import write_summary
from mlops_framework.common.logging import setup_logging

log = logging.getLogger("harness")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m harness", description=__doc__)
    parser.add_argument("--reports-dir", type=Path, default=None, help="result folder")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="stored data, fit cache and scenario store (default: <repository>/data)",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list the checks and whether a result file exists")
    run = sub.add_parser("run", help="run checks (resumable)")
    which = run.add_mutually_exclusive_group(required=True)
    which.add_argument("--all", action="store_true", help="run every check in order")
    which.add_argument("--only", nargs="+", metavar="ID", help="run these checks")
    run.add_argument("--force", action="store_true", help="recompute existing results")
    sub.add_parser("summary", help="write summary.json and summary.md")
    faults = sub.add_parser("faults", help="faulty model versions for the rollback tests")
    fsub = faults.add_subparsers(dest="faults_command", required=True)
    reg = fsub.add_parser("register", help="register a faulty copy of a model version")
    reg.add_argument("--kind", required=True, choices=("failing", "slow"))
    reg.add_argument("--delay-ms", type=int, default=300, help="wait of a slow version (300)")
    reg.add_argument("--from-version", type=int, required=True, help="version to copy")
    reg.add_argument("--alias", default=None, help="alias to set on the new version")
    reg.add_argument("--model", default=None, help="registered model (default: configuration)")
    lst = fsub.add_parser("list", help="list the versions with the tag harness_fault")
    lst.add_argument("--model", default=None)
    rem = fsub.add_parser("remove", help="delete a faulty version (never the champion)")
    rem.add_argument("--version", type=int, required=True)
    rem.add_argument("--model", default=None)
    from harness.replay.cli import add_parser as add_replay

    add_replay(sub)
    return parser


def _faults(args: argparse.Namespace) -> int:
    from harness import faults

    try:
        if args.faults_command == "register":
            result: object = faults.register_faulty_version(
                kind=args.kind,
                from_version=args.from_version,
                delay_ms=args.delay_ms,
                alias=args.alias,
                model=args.model,
            )
        elif args.faults_command == "list":
            result = faults.list_faulty_versions(args.model)
        else:
            result = faults.remove_faulty_version(args.version, args.model)
    except faults.FaultError as exc:
        log.error("refused: %s", exc)
        return 1
    print(json.dumps(result, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns the process exit code."""
    args = _parser().parse_args(argv)
    setup_logging()
    if args.command == "faults":
        return _faults(args)
    if args.command == "replay":
        from harness.replay.cli import main as replay_main

        return replay_main(args)
    if args.command == "list":
        ctx = HarnessContext.default(reports_dir=args.reports_dir, data_dir=args.data_dir)
        for check in CHECKS:
            exists = result_path(ctx.reports_dir, check.id).is_file()
            print(f"{check.id:4}  {'result' if exists else '-     '}  {check.title}")
        return 0
    if args.command == "summary":
        ctx = HarnessContext.default(reports_dir=args.reports_dir, data_dir=args.data_dir)
        json_path, md_path = write_summary(ctx.reports_dir, CHECKS)
        print(json_path)
        print(md_path)
        return 0

    ctx = HarnessContext.default(
        force=args.force, reports_dir=args.reports_dir, data_dir=args.data_dir
    )
    checks = list(CHECKS) if args.all else [by_id(c) for c in args.only]
    failed = []
    for check in checks:
        log.info("check %s: %s", check.id, check.title)
        try:
            envelope, ran = run_check(check, ctx)
        except ReferenceMismatchError as exc:
            log.error("check %s stopped: %s", check.id, exc)
            failed.append(check.id)
            break
        state = "computed" if ran else "up to date (use --force to recompute)"
        print(f"{check.id}: {state}, wall time {envelope['wall_time_s']:.1f} s")
    write_summary(ctx.reports_dir, CHECKS)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
