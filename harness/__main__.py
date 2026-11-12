"""Command line: ``python -m harness list | run (--all | --only ID ...) [--force] | summary``."""

from __future__ import annotations

import argparse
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
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list the checks and whether a result file exists")
    run = sub.add_parser("run", help="run checks (resumable)")
    which = run.add_mutually_exclusive_group(required=True)
    which.add_argument("--all", action="store_true", help="run every check in order")
    which.add_argument("--only", nargs="+", metavar="ID", help="run these checks")
    run.add_argument("--force", action="store_true", help="recompute existing results")
    sub.add_parser("summary", help="write summary.json and summary.md")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns the process exit code."""
    args = _parser().parse_args(argv)
    setup_logging()
    if args.command == "list":
        ctx = HarnessContext.default(reports_dir=args.reports_dir)
        for check in CHECKS:
            exists = result_path(ctx.reports_dir, check.id).is_file()
            print(f"{check.id:3}  {'result' if exists else '-     '}  {check.title}")
        return 0
    if args.command == "summary":
        ctx = HarnessContext.default(reports_dir=args.reports_dir)
        json_path, md_path = write_summary(ctx.reports_dir, CHECKS)
        print(json_path)
        print(md_path)
        return 0

    ctx = HarnessContext.default(force=args.force, reports_dir=args.reports_dir)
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
