"""Run the CI stages of ``.github/workflows/ci.yml`` on this machine (requirement FR6).

The workflows run on GitHub Actions (repository DINIZ12/gitops-mlops-framework). This script
runs the same stages in the same order, on this machine, with the same tools: Python tools
through ``uv run`` (the locked environment) and everything else in version-pinned containers.
It prints one line per stage
and writes ``reports/ci/ci-local-<UTC timestamp>.json``. The exit code is 1 when a required
stage fails.

    uv run python scripts/ci_local.py                          # all stages
    uv run python scripts/ci_local.py --stages lint,unit       # a subset (aliases allowed)
    uv run python scripts/ci_local.py --skip build,scan        # everything except these
    uv run python scripts/ci_local.py --list                   # stage names
    uv run python scripts/ci_local.py selftest --workdir <dir> # faulty-change self-test

``selftest`` copies the committed tree (``git archive HEAD``) plus the CI files of the working
tree to ``--workdir`` (outside the repository), plants one fault at a time, runs the relevant
stages on the copy and records which stage went red
(``reports/ci/faulty-change-selftest-<UTC timestamp>.json``).

Only the standard library is used, so the script also runs with a bare ``python``.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------- pinned tools
# Same images (tag + digest) as .github/workflows/ci.yml; keep the two in step.
TRIVY_IMAGE = (
    "aquasec/trivy:0.76.2@sha256:8f6bb947dbc528902e11f2f5be52f7b519f6a39d5d148f41166f2040499768fb"
)
ACTIONLINT_IMAGE = (
    "rhysd/actionlint:1.7.12"
    "@sha256:b1934ee5f1c509618f2508e6eb47ee0d3520686341fec936f3b79331f9315667"
)
GITLEAKS_IMAGE = (
    "ghcr.io/gitleaks/gitleaks:v8.30.1"
    "@sha256:c00b6bd0aeb3071cbcb79009cb16a60dd9e0a7c60e2be9ab65d25e6bc8abbb7f"
)
HADOLINT_IMAGE = (
    "hadolint/hadolint:v2.15.1"
    "@sha256:32dac94127fd60b7b7e3fbfc65e1383b9b5e25c9bfd7b8536de7a539fe68a12d"
)
AIRFLOW_IMAGE = (
    "apache/airflow:3.3.2-python3.13"
    "@sha256:e9982ad3f49a60418622e1baf80c34b0daf3fa5091a336cb5ee61f0cdd189371"
)

#: name -> (Dockerfile, image repository, build context relative to the repository root).
IMAGES: dict[str, tuple[str, str, str]] = {
    "training": ("docker/training/Dockerfile", "mlops-training", "."),
    "model-api": ("services/model-api/Dockerfile", "mlops-model-api", "."),
    "mlflow": ("docker/mlflow/Dockerfile", "mlops-mlflow", "docker/mlflow"),
}
IMAGE_TAG = "ci"

#: Unit-test groups, named after the FR6 stages. "other" = every test not in a named group.
UNIT_GROUPS: dict[str, tuple[str, ...]] = {
    "data-contract": ("tests/validation",),
    "features-common": ("tests/features", "tests/common"),
    "model-behaviour": ("tests/training", "tests/model", "tests/registry"),
    "api": ("services/model-api/tests",),
}
TEST_ROOTS: tuple[str, ...] = ("tests", "services/model-api/tests")
COVERAGE_MIN = 85.0
#: The drift-statistics check runs Evidently in its own hash-pinned environment (decision D14).
DRIFT_REQUIREMENTS = "tests/monitoring/evidently-requirements.txt"
DRIFT_SCRIPT = "scripts/check_drift_reference.py"
DRIFT_PYTHON = "3.13"

STAGES: tuple[str, ...] = (
    "lint",
    "secrets",
    *(f"unit:{g}" for g in (*UNIT_GROUPS, "other")),
    "coverage",
    "drift-reference",
    "dag-integrity",
    "workflow-lint",
    "dockerfile-lint",
    "helm-lint",
    *(f"build:{i}" for i in IMAGES),
    *(f"scan:{i}" for i in IMAGES),
)
ALIASES: dict[str, tuple[str, ...]] = {
    "unit": (*(s for s in STAGES if s.startswith("unit:")), "coverage"),
    "build": tuple(s for s in STAGES if s.startswith("build:")),
    "scan": tuple(s for s in STAGES if s.startswith("scan:")),
}
BLOCKING_SEVERITIES = ("CRITICAL", "HIGH")
SEVERITIES = ("CRITICAL", "HIGH", "MEDIUM", "LOW", "UNKNOWN")


# --------------------------------------------------------------------------- data types
@dataclass
class StageResult:
    """Outcome of one stage. ``status`` is pass, fail or skip."""

    name: str
    status: str
    duration_s: float = 0.0
    summary: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    commands: list[str] = field(default_factory=list)
    required: bool = True


@dataclass(frozen=True)
class CmdResult:
    """Exit code and captured output of one command."""

    args: tuple[str, ...]
    code: int
    stdout: str
    stderr: str

    @property
    def text(self) -> str:
        return self.stdout + self.stderr

    def shown(self) -> str:
        return " ".join(f'"{a}"' if " " in a else a for a in self.args)


@dataclass
class Context:
    """Settings shared by every stage of one run."""

    repo: Path
    work: Path
    trivy_cache: Path
    helm: str | None
    tag: str = IMAGE_TAG
    git_commit: str = "unknown"
    coverage_files: list[Path] = field(default_factory=list)


# --------------------------------------------------------------------------- pure helpers
def expand_stages(selection: str | None, skip: str | None = None) -> list[str]:
    """Stage names in run order for ``--stages`` / ``--skip`` (comma lists, aliases allowed)."""

    def names(text: str | None) -> set[str]:
        out: set[str] = set()
        for raw in (text or "").split(","):
            item = raw.strip()
            if not item:
                continue
            if item in ALIASES:
                out.update(ALIASES[item])
            elif item in STAGES:
                out.add(item)
            else:
                raise ValueError(f"unknown stage {item!r}; known: {', '.join(STAGES)}")
        return out

    chosen = names(selection) if selection else set(STAGES)
    chosen -= names(skip)
    return [s for s in STAGES if s in chosen]


def parse_pytest_summary(text: str) -> dict[str, int]:
    """Counts from pytest's last summary line (passed, failed, errors, skipped, deselected)."""
    counts = dict.fromkeys(("passed", "failed", "errors", "skipped", "deselected", "xfailed"), 0)
    lines = [ln for ln in text.splitlines() if re.search(r"\d+ (passed|failed|error)", ln)]
    if not lines:
        return counts
    for number, word in re.findall(r"(\d+) (\w+)", lines[-1]):
        key = {"error": "errors"}.get(word, word)
        if key in counts:
            counts[key] = int(number)
    return counts


def failed_test_ids(text: str) -> list[str]:
    """Test ids of the ``FAILED``/``ERROR`` lines of pytest's short summary (``-ra``)."""
    ids = re.findall(r"^(?:FAILED|ERROR) (\S+)", text, re.MULTILINE)
    return list(dict.fromkeys(ids))


def unit_paths(repo: Path, group: str) -> tuple[list[str], list[str]]:
    """``(paths, ignores)`` for a test group; empty paths means nothing to run."""
    if group != "other":
        return [p for p in UNIT_GROUPS[group] if (repo / p).is_dir()], []
    named = {p for paths in UNIT_GROUPS.values() for p in paths}
    roots = [p for p in TEST_ROOTS if (repo / p).is_dir() and p not in named]
    ignores = [p for p in sorted(named) if (repo / p).is_dir()]
    return roots, ignores


def vuln_origin(result_class: str, result_type: str, pkg_path: str) -> str:
    """Where a vulnerable package comes from, for the fix proposal."""
    if result_class == "os-pkgs":
        return "base image (Debian package)"
    if result_type == "gobinary":
        return f"Go binary {pkg_path or '?'}"
    if "/.venv/" in pkg_path or pkg_path.startswith(("opt/venv", "app/.venv")):
        return "Python dependency (uv.lock)"
    if "site-packages" in pkg_path or "dist-packages" in pkg_path:
        return "base image Python (pip/setuptools of python:*-slim)"
    return f"{result_type or result_class} {pkg_path}".strip()


def layer_commands(report: Mapping[str, Any]) -> dict[str, str]:
    """Layer DiffID -> the Dockerfile instruction that created it (from the image history)."""
    meta = report.get("Metadata") or {}
    history = (meta.get("ImageConfig") or {}).get("history") or []
    created = [h for h in history if not h.get("empty_layer")]
    return {
        str(diff_id): " ".join(str(h.get("created_by", "")).split())[:100]
        for diff_id, h in zip(meta.get("DiffIDs") or [], created, strict=False)
    }


def summarise_trivy(report: Mapping[str, Any]) -> dict[str, Any]:
    """Counts by severity with/without a fix, plus the blocking (fixable CRITICAL/HIGH) list.

    Each row names the image layer (Dockerfile instruction) that brought the package in, which
    tells a base-image package from one of our own install steps.
    """
    layers = layer_commands(report)
    with_fix: Counter[str] = Counter()
    without_fix: Counter[str] = Counter()
    blocking: dict[tuple[str, str, str], dict[str, str]] = {}
    rows: list[dict[str, str]] = []
    for result in report.get("Results") or []:
        cls, typ = str(result.get("Class", "")), str(result.get("Type", ""))
        for v in result.get("Vulnerabilities") or []:
            sev = str(v.get("Severity", "UNKNOWN"))
            fixed = str(v.get("FixedVersion") or "")
            (with_fix if fixed else without_fix)[sev] += 1
            row = {
                "id": str(v.get("VulnerabilityID", "")),
                "severity": sev,
                "package": str(v.get("PkgName", "")),
                "installed": str(v.get("InstalledVersion", "")),
                "fixed": fixed,
                "origin": vuln_origin(cls, typ, str(v.get("PkgPath", ""))),
                "layer": layers.get(str((v.get("Layer") or {}).get("DiffID", "")), ""),
            }
            rows.append(row)
            if fixed and sev in BLOCKING_SEVERITIES:
                blocking[(row["id"], row["package"], row["installed"])] = row
    return {
        "with_fix": {s: with_fix.get(s, 0) for s in SEVERITIES},
        "without_fix": {s: without_fix.get(s, 0) for s in SEVERITIES},
        "total": len(rows),
        "blocking": sorted(blocking.values(), key=lambda r: (r["severity"], r["package"], r["id"])),
        "rows": rows,
    }


def summarise_hadolint(findings: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts by level and a short list of ``code line message`` strings."""
    levels = Counter(str(f.get("level", "?")) for f in findings)
    return {
        "by_level": dict(sorted(levels.items())),
        "findings": [f"{f.get('code')} line {f.get('line')}: {f.get('message')}" for f in findings],
    }


def summarise_misconfig(report: Mapping[str, Any]) -> dict[str, Any]:
    """Failed Trivy misconfiguration checks of one Dockerfile, by severity."""
    failures = [
        m
        for r in report.get("Results") or []
        for m in r.get("Misconfigurations") or []
        if m.get("Status", "FAIL") == "FAIL"
    ]
    return {
        "failures_by_severity": dict(Counter(str(m.get("Severity")) for m in failures)),
        "failures": [f"{m.get('ID')} {m.get('Severity')}: {m.get('Title')}" for m in failures],
    }


def last_json_line(text: str) -> dict[str, Any] | None:
    """The last line of ``text`` that parses as a JSON object."""
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


def utc_stamp(now: datetime | None = None) -> str:
    """Compact UTC timestamp for file names, e.g. ``20261112T173000Z``."""
    return (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")


# --------------------------------------------------------------------------- running commands
def _env() -> dict[str, str]:
    """Environment for child processes: no inherited virtualenv, UTF-8 output."""
    env = {k: v for k, v in os.environ.items() if k not in {"VIRTUAL_ENV", "PYTHONHOME"}}
    env["PYTHONIOENCODING"] = "utf-8"
    env["NO_COLOR"] = "1"
    return env


def run(
    args: Sequence[str],
    cwd: Path,
    *,
    timeout: float = 1800,
    stdin: str | None = None,
    extra_env: Mapping[str, str] | None = None,
) -> CmdResult:
    """Run a command and capture its output (never raises on a non-zero exit)."""
    env = _env() | dict(extra_env or {})
    try:
        proc = subprocess.run(
            list(args),
            cwd=cwd,
            input=stdin,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
            check=False,
        )
    except FileNotFoundError as exc:
        return CmdResult(tuple(args), 127, "", f"command not found: {exc}")
    except subprocess.TimeoutExpired:
        return CmdResult(tuple(args), 124, "", f"timed out after {timeout} s")
    return CmdResult(tuple(args), proc.returncode, proc.stdout or "", proc.stderr or "")


def uv(ctx: Context, *args: str, extra_env: Mapping[str, str] | None = None) -> CmdResult:
    """A tool from the project's locked environment (``uv run --no-sync``)."""
    return run(["uv", "run", "--no-sync", *args], ctx.repo, extra_env=extra_env)


def bind(source: Path, target: str, *, readonly: bool = True) -> list[str]:
    """``--mount`` arguments of a bind mount (works with spaces in Windows paths)."""
    spec = f"type=bind,source={source},target={target}"
    return ["--mount", spec + (",readonly" if readonly else "")]


def docker_run(
    image: str, *args: str, mounts: Iterable[str] = (), entrypoint: str = ""
) -> list[str]:
    """``docker run --rm`` argument list of a short-lived tool container."""
    head = ["docker", "run", "--rm", *mounts]
    if entrypoint:
        head += ["--entrypoint", entrypoint]
    return [*head, image, *args]


def tail(text: str, lines: int = 15) -> str:
    """The last lines of a command output, for the report."""
    return "\n".join(text.strip().splitlines()[-lines:])


# --------------------------------------------------------------------------- stages
def stage_lint(ctx: Context) -> StageResult:
    check = uv(ctx, "ruff", "check", ".", "--output-format", "concise")
    fmt = uv(ctx, "ruff", "format", "--check", ".")
    findings = len([ln for ln in check.stdout.splitlines() if re.match(r".+:\d+:\d+: ", ln)])
    unformatted = len([ln for ln in fmt.text.splitlines() if ln.startswith("Would reformat")])
    ok = check.code == 0 and fmt.code == 0
    return StageResult(
        "lint",
        "pass" if ok else "fail",
        summary=f"ruff check: {findings} findings, format: {unformatted} files to reformat",
        details={
            "ruff_check_findings": findings,
            "ruff_format_files": unformatted,
            "output": tail(check.text + fmt.text),
        },
        commands=[check.shown(), fmt.shown()],
    )


def stage_secrets(ctx: Context) -> StageResult:
    has_git = (ctx.repo / ".git").exists()
    report = ctx.work / "gitleaks.json"
    mode = ["git", "/repo"] if has_git else ["dir", "/repo"]
    cfg = ["--config", "/repo/.gitleaks.toml"] if (ctx.repo / ".gitleaks.toml").is_file() else []
    cmd = docker_run(
        GITLEAKS_IMAGE,
        *mode,
        *cfg,
        "--no-banner",
        "--redact",
        "--log-level",
        "error",
        "--report-format",
        "json",
        "--report-path",
        "/out/gitleaks.json",
        mounts=[*bind(ctx.repo, "/repo"), *bind(ctx.work, "/out", readonly=False)],
    )
    res = run(cmd, ctx.repo, timeout=600)
    findings = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else []
    listed = [f"{f.get('RuleID')} {f.get('File')}:{f.get('StartLine')}" for f in findings]
    ok = res.code == 0 and not findings
    return StageResult(
        "secrets",
        "pass" if ok else "fail",
        summary=f"gitleaks ({mode[0]} mode): {len(findings)} findings",
        details={
            "mode": mode[0],
            "findings": len(findings),
            "list": listed,
            "output": tail(res.text),
        },
        commands=[res.shown()],
    )


def stage_unit(ctx: Context, group: str) -> StageResult:
    name = f"unit:{group}"
    paths, ignores = unit_paths(ctx.repo, group)
    if not paths:
        return StageResult(name, "skip", summary="no test folder", required=False)
    cov_file = ctx.work / f".coverage.{group}"
    args = [
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "--cov",
        "--cov-report=",
        *paths,
        *(f"--ignore={p}" for p in ignores),
    ]
    res = uv(ctx, *args, extra_env={"COVERAGE_FILE": str(cov_file)})
    counts = parse_pytest_summary(res.text)
    failed_tests = failed_test_ids(res.text)
    cov = None
    if cov_file.is_file():
        ctx.coverage_files.append(cov_file)
        rep = uv(ctx, "coverage", "report", "--format=total", "--precision=2",
                 extra_env={"COVERAGE_FILE": str(cov_file)})  # fmt: skip
        cov = float(rep.stdout.strip()) if rep.code == 0 and rep.stdout.strip() else None
    ok = res.code == 0 and counts["failed"] == 0 and counts["errors"] == 0
    return StageResult(
        name,
        "pass" if ok else "fail",
        summary=(
            f"{counts['passed']} passed, {counts['failed']} failed, {counts['errors']} errors, "
            f"{counts['deselected']} deselected, coverage {cov}%"
        ),
        details={
            **counts,
            "paths": paths,
            "ignored": ignores,
            "coverage_percent_of_package": cov,
            "exit_code": res.code,
            "failed_tests": failed_tests[:30],
            "output": tail(res.text, 25) if not ok else tail(res.text, 3),
        },
        commands=[res.shown()],
    )


def stage_coverage(ctx: Context) -> StageResult:
    files = [f for f in ctx.coverage_files if f.is_file()]
    if not files:
        return StageResult("coverage", "skip", summary="no unit stage ran", required=False)
    total = ctx.work / ".coverage.total"
    env = {"COVERAGE_FILE": str(total)}
    comb = uv(ctx, "coverage", "combine", "--keep", *map(str, files), extra_env=env)
    rep = uv(ctx, "coverage", "report", "--format=total", "--precision=2", extra_env=env)
    pct = float(rep.stdout.strip()) if rep.code == 0 and rep.stdout.strip() else None
    groups = len(files)
    complete = groups == len(UNIT_GROUPS) + 1
    ok = pct is not None and (pct >= COVERAGE_MIN or not complete)
    return StageResult(
        "coverage",
        "pass" if ok else "fail",
        summary=f"combined coverage {pct}% over {groups} groups (minimum {COVERAGE_MIN}%)",
        details={
            "coverage_percent": pct,
            "minimum": COVERAGE_MIN,
            "groups_combined": groups,
            "threshold_applied": complete,
            "output": tail(comb.text + rep.text, 5),
        },
        commands=[comb.shown(), rep.shown()],
    )


def drift_reference_command() -> list[str]:
    """``uv run`` command of the drift-statistics check (same as the ``drift-reference`` job)."""
    return [
        "uv",
        "run",
        "--isolated",
        "--no-project",
        "--python",
        DRIFT_PYTHON,
        "--with-requirements",
        DRIFT_REQUIREMENTS,
        "python",
        DRIFT_SCRIPT,
    ]


def stage_drift_reference(ctx: Context) -> StageResult:
    if not (ctx.repo / DRIFT_SCRIPT).is_file():
        return StageResult("drift-reference", "skip", summary="no check script", required=False)
    res = run(drift_reference_command(), ctx.repo, timeout=1800)
    summary = last_json_line(res.stdout) or {}
    ok = res.code == 0 and summary.get("status") == "pass"
    versions = summary.get("versions", {})
    return StageResult(
        "drift-reference",
        "pass" if ok else "fail",
        summary=(
            f"{summary.get('columns_compared', '?')} columns vs Evidently "
            f"{versions.get('evidently', '?')}, max relative difference "
            f"{summary.get('max_rel_diff', '?')} "
            f"(tolerance {summary.get('relative_tolerance', '?')})"
        ),
        details={
            "status": summary.get("status"),
            "max_rel_diff": summary.get("max_rel_diff"),
            "versions": versions,
            "problems": summary.get("problems", ["check produced no summary"]),
            "output": "" if ok else tail(res.text, 20),
        },
        commands=[res.shown()],
    )


def stage_dag_integrity(ctx: Context) -> StageResult:
    dags, checker = ctx.repo / "dags", ctx.repo / "tests" / "dags" / "check_dags.py"
    if not dags.is_dir():
        return StageResult("dag-integrity", "skip", summary="no dags/ folder", required=False)
    cmd = docker_run(
        AIRFLOW_IMAGE,
        "/opt/ci/check_dags.py",
        "/opt/airflow/dags",
        mounts=[
            *bind(dags, "/opt/airflow/dags"),
            *bind(checker.parent, "/opt/ci"),
            "-e",
            "AIRFLOW__CORE__LOAD_EXAMPLES=False",
        ],
        entrypoint="python",
    )
    res = run(cmd, ctx.repo, timeout=900)
    summary = last_json_line(res.stdout) or {}
    problems = summary.get("problems", ["checker produced no summary"])
    ok = res.code == 0 and summary.get("status") == "pass"
    return StageResult(
        "dag-integrity",
        "pass" if ok else "fail",
        summary=(
            f"{summary.get('files', '?')} files, {summary.get('dags', '?')} DAGs, "
            f"{summary.get('tasks', '?')} tasks, {len(problems)} problems"
        ),
        details={**summary, "output": "" if ok else tail(res.text, 20)},
        commands=[res.shown()],
    )


def stage_workflow_lint(ctx: Context) -> StageResult:
    if not (ctx.repo / ".github" / "workflows").is_dir():
        return StageResult("workflow-lint", "skip", summary="no workflows", required=False)
    cmd = docker_run(
        ACTIONLINT_IMAGE,
        "-format",
        "{{json .}}",
        mounts=[*bind(ctx.repo, "/repo"), "--workdir", "/repo"],
    )
    res = run(cmd, ctx.repo, timeout=300)
    try:
        findings = json.loads(res.stdout or "[]")
    except json.JSONDecodeError:
        findings = [{"message": tail(res.text, 5)}]
    listed = [
        f"{f.get('filepath')}:{f.get('line')} [{f.get('kind')}] {f.get('message')}"
        for f in findings
    ]
    ok = res.code == 0 and not findings
    files = sorted(p.name for p in (ctx.repo / ".github" / "workflows").glob("*.y*ml"))
    return StageResult(
        "workflow-lint",
        "pass" if ok else "fail",
        summary=f"actionlint: {len(findings)} findings in {len(files)} workflows",
        details={"findings": len(findings), "list": listed, "workflows": files},
        commands=[res.shown()],
    )


def stage_dockerfile_lint(ctx: Context) -> StageResult:
    details: dict[str, Any] = {}
    commands: list[str] = []
    ok = True
    cfg = ctx.repo / ".hadolint.yaml"
    for name, (dockerfile, _, _) in IMAGES.items():
        path = ctx.repo / dockerfile
        if not path.is_file():
            ok = False
            details[name] = {"error": f"{dockerfile} not found"}
            continue
        mounts = bind(cfg, "/cfg/hadolint.yaml") if cfg.is_file() else []
        lint_args = ["hadolint", "--format", "json", "-"]
        if cfg.is_file():
            lint_args[1:1] = ["--config", "/cfg/hadolint.yaml"]
        hado = run(
            docker_run(HADOLINT_IMAGE, *lint_args, mounts=["-i", *mounts]),
            ctx.repo,
            stdin=path.read_text(encoding="utf-8"),
            timeout=300,
        )
        try:
            hado_sum = summarise_hadolint(json.loads(hado.stdout or "[]"))
        except json.JSONDecodeError:
            hado_sum = {"by_level": {}, "findings": [tail(hado.text, 5)]}
        misconf = run(
            docker_run(
                TRIVY_IMAGE,
                "config",
                "--quiet",
                "--format",
                "json",
                "--severity",
                ",".join(BLOCKING_SEVERITIES),
                f"/repo/{dockerfile}",
                mounts=[*bind(ctx.repo, "/repo"), *trivy_cache_mount(ctx)],
            ),
            ctx.repo,
            timeout=900,
        )
        mis_sum = summarise_misconfig(last_json_line_block(misconf.stdout))
        file_ok = hado.code == 0 and misconf.code == 0 and not mis_sum["failures"]
        ok &= file_ok
        details[name] = {
            "dockerfile": dockerfile,
            "hadolint": hado_sum,
            "hadolint_exit": hado.code,
            "trivy_config": mis_sum,
            "status": "pass" if file_ok else "fail",
        }
        commands += [hado.shown(), misconf.shown()]
    counts = {n: d.get("hadolint", {}).get("by_level", {}) for n, d in details.items()}
    mis = {n: d.get("trivy_config", {}).get("failures_by_severity", {}) for n, d in details.items()}
    return StageResult(
        "dockerfile-lint",
        "pass" if ok else "fail",
        summary=f"hadolint {counts}; trivy config HIGH/CRITICAL failures {mis}",
        details=details,
        commands=commands,
    )


def last_json_line_block(text: str) -> dict[str, Any]:
    """Trivy prints one (multi-line) JSON document; return it or an empty dict."""
    try:
        return json.loads(text) if text.strip() else {}
    except json.JSONDecodeError:
        return {}


def trivy_cache_mount(ctx: Context) -> list[str]:
    """Host directory for the Trivy database cache (outside the repository)."""
    ctx.trivy_cache.mkdir(parents=True, exist_ok=True)
    return bind(ctx.trivy_cache, "/root/.cache/trivy", readonly=False)


def stage_helm_lint(ctx: Context) -> StageResult:
    charts_dir = ctx.repo / "deploy" / "charts"
    charts = (
        sorted(p.parent for p in charts_dir.glob("*/Chart.yaml")) if charts_dir.is_dir() else []
    )
    if not charts:
        return StageResult(
            "helm-lint", "skip", summary="deploy/charts has no chart yet", required=False
        )
    if not ctx.helm:
        return StageResult("helm-lint", "fail", summary="charts found but no helm binary")
    details: dict[str, Any] = {}
    commands: list[str] = []
    ok = True
    for chart in charts:
        lint = run([ctx.helm, "lint", str(chart)], ctx.repo, timeout=300)
        chart_ok = lint.code == 0
        info: dict[str, Any] = {"lint_exit": lint.code, "output": tail(lint.text, 8)}
        # Charts with required values render fully only with the chart-testing convention
        # <chart>/ci/*-values.yaml; without such a file `helm lint` is the whole check.
        ci_values = sorted((chart / "ci").glob("*values.yaml"))
        info["ci_values_files"] = [v.name for v in ci_values]
        for values in ci_values:
            tmpl = run([ctx.helm, "template", "ci", str(chart), "-f", str(values)], ctx.repo)
            chart_ok &= tmpl.code == 0
            info[f"template_{values.name}"] = {
                "exit": tmpl.code,
                "kinds": sorted(set(re.findall(r"^kind: (\w+)", tmpl.stdout, re.MULTILINE))),
            }
            commands.append(tmpl.shown())
        info["status"] = "pass" if chart_ok else "fail"
        ok &= chart_ok
        details[chart.name] = info
        commands.insert(0, lint.shown())
    templated = sum(len(d["ci_values_files"]) for d in details.values())
    return StageResult(
        "helm-lint",
        "pass" if ok else "fail",
        summary=(
            f"{len(charts)} charts ({', '.join(c.name for c in charts)}) linted; "
            f"{templated} ci values files templated"
        ),
        details=details,
        commands=commands,
    )


def image_ref(ctx: Context, name: str) -> str:
    return f"{IMAGES[name][1]}:{ctx.tag}"


def stage_build(ctx: Context, name: str) -> StageResult:
    dockerfile, _, context = IMAGES[name]
    ref = image_ref(ctx, name)
    text = (ctx.repo / dockerfile).read_text(encoding="utf-8")
    build_args = ["--build-arg", f"GIT_COMMIT={ctx.git_commit}"] if "ARG GIT_COMMIT" in text else []
    res = run(
        [
            "docker",
            "build",
            "--no-cache",  # as in CI: a cached apt-get upgrade layer never takes new fixes
            "--file",
            dockerfile,
            "--tag",
            ref,
            *build_args,
            context,
        ],
        ctx.repo,
        timeout=3600,
    )
    details: dict[str, Any] = {"image": ref, "dockerfile": dockerfile, "exit_code": res.code}
    if res.code == 0:
        info = run(
            ["docker", "image", "inspect", "--format", "{{.Id}} {{.Size}}", ref], ctx.repo
        ).stdout.split()
        if len(info) == 2:
            # With the containerd image store, inspect's Size is the compressed content size;
            # `docker image ls` shows the unpacked size on disk.
            details |= {"image_id": info[0], "content_size_bytes": int(info[1])}
            details["content_size_mb"] = round(int(info[1]) / 1e6, 1)
        listed = run(["docker", "image", "ls", "--format", "{{.Size}}", ref], ctx.repo)
        details["disk_size"] = listed.stdout.strip() or None
    else:
        details["output"] = tail(res.text, 25)
    return StageResult(
        f"build:{name}",
        "pass" if res.code == 0 else "fail",
        summary=(
            f"{ref} content {details.get('content_size_mb', '?')} MB, "
            f"on disk {details.get('disk_size', '?')}"
        ),
        details=details,
        commands=[res.shown()],
    )


def stage_scan(ctx: Context, name: str) -> StageResult:
    ref = image_ref(ctx, name)
    present = run(["docker", "image", "inspect", ref], ctx.repo)
    if present.code != 0:
        return StageResult(f"scan:{name}", "fail", summary=f"{ref} not built")
    ignore = ctx.repo / ".trivyignore"
    args = ["image", "--scanners", "vuln", "--format", "json", "--quiet"]
    if ignore.is_file():
        args += ["--ignorefile", "/repo/.trivyignore"]
    res = run(
        docker_run(
            TRIVY_IMAGE,
            *args,
            ref,
            mounts=[
                "-v",
                "/var/run/docker.sock:/var/run/docker.sock",
                *bind(ctx.repo, "/repo"),
                *trivy_cache_mount(ctx),
            ],
        ),
        ctx.repo,
        timeout=1800,
    )
    report = last_json_line_block(res.stdout)
    if res.code != 0 or not report:
        return StageResult(
            f"scan:{name}",
            "fail",
            summary="trivy did not produce a report",
            details={"output": tail(res.text, 20)},
            commands=[res.shown()],
        )
    s = summarise_trivy(report)
    ctx.work.joinpath(f"trivy-{name}.rows.json").write_text(json.dumps(s["rows"]), "utf-8")
    blocking = s["blocking"]
    os_meta = (report.get("Metadata") or {}).get("OS") or {}
    return StageResult(
        f"scan:{name}",
        "fail" if blocking else "pass",
        summary=(
            f"{ref}: fixable CRITICAL/HIGH {len(blocking)}; with fix {s['with_fix']}; "
            f"without fix {s['without_fix']}"
        ),
        details={
            "image": ref,
            "os": f"{os_meta.get('Family', '?')} {os_meta.get('Name', '?')}",
            "total": s["total"],
            "with_fix": s["with_fix"],
            "without_fix": s["without_fix"],
            "blocking": blocking,
            "trivy_db_updated": ((report.get("Metadata") or {}).get("DB") or {}).get("UpdatedAt"),
        },
        commands=[res.shown()],
    )


STAGE_FUNCS: dict[str, Callable[[Context], StageResult]] = {
    "lint": stage_lint,
    "secrets": stage_secrets,
    **{f"unit:{g}": (lambda c, g=g: stage_unit(c, g)) for g in (*UNIT_GROUPS, "other")},
    "coverage": stage_coverage,
    "drift-reference": stage_drift_reference,
    "dag-integrity": stage_dag_integrity,
    "workflow-lint": stage_workflow_lint,
    "dockerfile-lint": stage_dockerfile_lint,
    "helm-lint": stage_helm_lint,
    **{f"build:{i}": (lambda c, i=i: stage_build(c, i)) for i in IMAGES},
    **{f"scan:{i}": (lambda c, i=i: stage_scan(c, i)) for i in IMAGES},
}


# --------------------------------------------------------------------------- run orchestration
def find_helm() -> str | None:
    """``helm`` from PATH, else the usual per-user install location on this machine."""
    found = shutil.which("helm")
    if found:
        return found
    local = Path.home() / ".local" / "bin" / "helm.exe"
    return str(local) if local.is_file() else None


def git_state(repo: Path) -> dict[str, Any]:
    """Commit and dirty flag (read-only git commands); unknown outside a repository."""
    head = run(["git", "rev-parse", "HEAD"], repo)
    if head.code != 0:
        return {"commit": "unknown", "dirty": None}
    status = run(["git", "status", "--porcelain"], repo)
    return {"commit": head.stdout.strip(), "dirty": bool(status.stdout.strip())}


def run_stages(ctx: Context, names: Sequence[str], echo: bool = True) -> list[StageResult]:
    """Run the stages in order; one printed line per stage."""
    results: list[StageResult] = []
    for name in names:
        start = time.perf_counter()
        try:
            res = STAGE_FUNCS[name](ctx)
        except Exception as exc:  # a crashing stage is a failed stage, the run goes on
            res = StageResult(name, "fail", summary=f"stage crashed: {exc!r}")
        res.duration_s = round(time.perf_counter() - start, 1)
        results.append(res)
        if echo:
            print(f"{res.status.upper():4} {name:22} {res.duration_s:7.1f}s  {res.summary}")
            sys.stdout.flush()
    return results


def overall(results: Sequence[StageResult]) -> str:
    """fail if a required stage failed, else pass."""
    return "fail" if any(r.status == "fail" and r.required for r in results) else "pass"


def write_report(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return path


def cmd_run(args: argparse.Namespace) -> int:
    names = expand_stages(args.stages, args.skip)
    repo = Path(args.repo).resolve()
    work = Path(tempfile.mkdtemp(prefix="ci-local-"))
    ctx = Context(
        repo=repo,
        work=work,
        trivy_cache=Path(args.trivy_cache),
        helm=args.helm or find_helm(),
        tag=args.tag,
    )
    git = git_state(repo)
    ctx.git_commit = git["commit"]
    started = datetime.now(UTC)
    print(f"ci-local: {len(names)} stages on {repo} (commit {git['commit'][:12]})")
    t0 = time.perf_counter()
    results = run_stages(ctx, names)
    status = overall(results)
    payload = {
        "kind": "ci-local",
        "started_utc": started.isoformat(timespec="seconds"),
        "duration_s": round(time.perf_counter() - t0, 1),
        "status": status,
        "repo": repo.name,
        "git": git,
        "host": {
            "platform": platform.platform(),
            "cpus": os.cpu_count(),
            "python": platform.python_version(),
            "note": "shared machine: other jobs may have been running during this run",
        },
        "tools": {
            "trivy": TRIVY_IMAGE,
            "actionlint": ACTIONLINT_IMAGE,
            "gitleaks": GITLEAKS_IMAGE,
            "hadolint": HADOLINT_IMAGE,
            "airflow": AIRFLOW_IMAGE,
            "helm": ctx.helm,
        },
        "stages": [asdict(r) for r in results],
    }
    if not args.no_report:
        out = write_report(Path(args.report_dir) / f"ci-local-{utc_stamp(started)}.json", payload)
        print(f"report: {out}")
        if args.trivy_rows:
            for name in IMAGES:
                rows = work / f"trivy-{name}.rows.json"
                if rows.is_file():
                    csv_path = out.with_name(f"{out.stem}-trivy-{name}.csv")
                    write_rows_csv(json.loads(rows.read_text("utf-8")), csv_path)
                    print(f"report: {csv_path}")
    shutil.rmtree(work, ignore_errors=True)
    print(f"ci-local: {status.upper()} in {payload['duration_s']} s")
    return 0 if status == "pass" else 1


def write_rows_csv(rows: Sequence[Mapping[str, str]], path: Path) -> None:
    """Every vulnerability row of one image as CSV (sorted, deduplicated)."""
    keys = ("severity", "id", "package", "installed", "fixed", "origin", "layer")
    unique = sorted({tuple(r[k] for k in keys) for r in rows})
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(keys)
    writer.writerows(unique)
    path.write_text(buf.getvalue(), encoding="utf-8")


# ------------------------------------------------------------------ faulty-change self-test
#: Files of the CI engineer copied from the working tree on top of ``git archive HEAD``.
CI_FILES: tuple[str, ...] = (
    ".github",
    "scripts/ci_local.py",
    "tests/dags",
    "tests/ci",
    ".gitleaks.toml",
    ".hadolint.yaml",
    ".trivyignore",
    ".pre-commit-config.yaml",
)

BROKEN_DAG = '''"""Planted fault: a DAG file whose import fails."""

import pendulum
from airflow.sdk import dag, task

import mlops_framework_does_not_exist  # noqa: F401


@dag(dag_id="selftest_broken", schedule=None, start_date=pendulum.datetime(2026, 1, 1))
def selftest_broken() -> None:
    @task
    def noop() -> None:
        return None

    noop()


selftest_broken()
'''


@dataclass(frozen=True)
class Fault:
    """One planted fault: replace ``old`` by ``new`` in ``path`` (``old=None`` creates it)."""

    id: str
    title: str
    path: str
    old: str | None
    new: str
    expected: str
    stages: tuple[str, ...]


SELFTEST_ENV = "CI_FAULT_SELFTEST"  # not MLOPS_*: tests/conftest.py clears those
CODE_STAGES = ("lint", *ALIASES["unit"][:-1], "dag-integrity")
FAULTS: tuple[Fault, ...] = (
    Fault(
        "1-lint",
        "lint error: unused import added to common/months.py",
        "src/mlops_framework/common/months.py",
        "import re\n",
        "import os\nimport re\n",
        "lint",
        CODE_STAGES,
    ),
    Fault(
        "2a-record-rule-config",
        "record rule: max_duration_min 60 -> 90 in configs/data_contract.yaml",
        "configs/data_contract.yaml",
        "max_duration_min: 60.0",
        "max_duration_min: 90.0",
        "unit:data-contract",
        CODE_STAGES,
    ),
    Fault(
        "2b-record-rule-default",
        "record rule: RecordRules.max_duration_min default 60 -> 90 in common/config.py",
        "src/mlops_framework/common/config.py",
        "max_duration_min: float = 60.0",
        "max_duration_min: float = 90.0",
        "unit:features-common",
        CODE_STAGES,
    ),
    Fault(
        "3a-tolerance-fail",
        "contract tolerance: non_positive_duration fail 0.01 -> 0.10",
        "configs/data_contract.yaml",
        "non_positive_duration:                { fail: 0.01 }",
        "non_positive_duration:                { fail: 0.10 }",
        "unit:data-contract",
        CODE_STAGES,
    ),
    Fault(
        "3b-tolerance-warn",
        "contract tolerance: duration_over_60min warn 0.03 -> 0.05",
        "configs/data_contract.yaml",
        "duration_over_60min:                  { warn: 0.03, fail: 0.10 }",
        "duration_over_60min:                  { warn: 0.05, fail: 0.10 }",
        "unit:data-contract",
        CODE_STAGES,
    ),
    Fault(
        "4a-api-distance",
        "API validation removed: trip_distance gt=0",
        "services/model-api/src/model_api/schemas.py",
        "            gt=0,\n",
        "",
        "unit:api",
        CODE_STAGES,
    ),
    Fault(
        "4b-api-batch-size",
        "API validation removed: max trips per request",
        "services/model-api/src/model_api/schemas.py",
        "            max_length=limits.max_batch_size,\n",
        "",
        "unit:api",
        CODE_STAGES,
    ),
    Fault(
        "5-dag-import-error",
        "DAG file with an import error (dags/selftest_broken.py)",
        "dags/selftest_broken.py",
        None,
        BROKEN_DAG,
        "dag-integrity",
        CODE_STAGES,
    ),
    Fault(
        "6-gate-operator",
        "gate condition (i): <= flipped to >=",
        "src/mlops_framework/training/gate.py",
        "        ok = challenger.mae <= limit\n",
        "        ok = challenger.mae >= limit\n",
        "unit:model-behaviour",
        CODE_STAGES,
    ),
    Fault(
        "7a-dockerfile-root",
        "model-api Dockerfile runs as root (USER line removed)",
        "services/model-api/Dockerfile",
        "USER 10001:10001\n",
        "",
        "dockerfile-lint",
        ("dockerfile-lint",),
    ),
    Fault(
        "7b-vulnerable-package",
        "model-api image gets a known-vulnerable package (urllib3 1.26.4, CVE-2021-33503)",
        "services/model-api/Dockerfile",
        # Planted in the builder stage with uv: the runtime stage has no pip, so a
        # ``RUN pip install`` there fails the build and the scan never sees the package.
        "    uv sync --frozen --no-dev --package model-api --no-editable\n",
        "    uv sync --frozen --no-dev --package model-api --no-editable\n"
        "RUN uv pip install --python /app/.venv/bin/python urllib3==1.26.4\n",
        "scan:model-api",
        ("dockerfile-lint", "build:model-api", "scan:model-api"),
    ),
)


def apply_fault(root: Path, fault: Fault) -> str | None:
    """Plant the fault; returns the original text (``None`` if the file was created)."""
    target = root / fault.path
    if fault.old is None:
        if target.exists():
            raise FileExistsError(f"{fault.path} already exists")
        target.write_text(fault.new, encoding="utf-8", newline="\n")
        return None
    original = target.read_text(encoding="utf-8")
    hits = original.count(fault.old)
    if hits != 1:
        raise ValueError(f"{fault.id}: expected 1 occurrence in {fault.path}, found {hits}")
    target.write_text(original.replace(fault.old, fault.new), encoding="utf-8", newline="\n")
    return original


def revert_fault(root: Path, fault: Fault, original: str | None) -> None:
    target = root / fault.path
    if original is None:
        target.unlink(missing_ok=True)
    else:
        target.write_text(original, encoding="utf-8", newline="\n")


def _blocking_ids(stage: Mapping[str, Any]) -> set[str]:
    return {f"{b['id']} {b['package']}" for b in stage.get("details", {}).get("blocking", [])}


def judge(
    fault: Fault,
    stages: Sequence[Mapping[str, Any]],
    control: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Which stages went red because of the fault, compared with the control run.

    A stage counts when it fails now but passed in the control run. A scan stage that was
    already red in the control run counts when new blocking vulnerabilities appear.
    """
    before = {s["name"]: s for s in control}
    failed = [s["name"] for s in stages if s["status"] == "fail"]
    new: list[str] = []
    added: dict[str, list[str]] = {}
    for s in stages:
        if s["status"] != "fail":
            continue
        ref = before.get(s["name"])
        if ref is None or ref["status"] != "fail":
            new.append(s["name"])
        elif extra := sorted(_blocking_ids(s) - _blocking_ids(ref)):
            new.append(s["name"])
            added[s["name"]] = extra
    return {
        "fault": fault.id,
        "title": fault.title,
        "expected_stage": fault.expected,
        "failed_stages": failed,
        "new_failures": new,
        "new_blocking_vulnerabilities": added,
        "caught": bool(new),
        "caught_by_expected_stage": fault.expected in new,
    }


def failing_checks(stage: Mapping[str, Any]) -> list[str]:
    """The individual checks behind a failed stage: test ids, DAG problems, findings."""
    det = stage.get("details", {})
    if det.get("failed_tests"):
        return list(det["failed_tests"])
    if det.get("problems"):
        return list(det["problems"])
    if det.get("blocking"):
        return [f"{b['id']} {b['package']} {b['installed']}" for b in det["blocking"]]
    misconfig = [
        f for name in IMAGES for f in det.get(name, {}).get("trivy_config", {}).get("failures", [])
    ]
    if misconfig:
        return misconfig
    lines = str(det.get("output", "")).splitlines()
    errors = [line for line in lines if line.startswith("ERROR")]
    return errors[-1:] or lines[:1]


def remove_tree(path: Path) -> None:
    """``shutil.rmtree`` that also deletes read-only files (git objects on Windows)."""

    def clear_and_retry(func: Callable[..., Any], target: str, _exc: BaseException) -> None:
        os.chmod(target, stat.S_IWRITE)
        func(target)

    shutil.rmtree(path, onexc=clear_and_retry)


def make_copy(repo: Path, dest: Path) -> list[str]:
    """``git archive HEAD`` unpacked into ``dest`` plus the CI files of the working tree."""
    if dest.exists():
        remove_tree(dest)
    dest.mkdir(parents=True)
    archive = subprocess.run(
        ["git", "archive", "--format=tar", "HEAD"], cwd=repo, capture_output=True, check=True
    )
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
        tar.extractall(dest, filter="data")
    overlaid: list[str] = []
    for rel in CI_FILES:
        src = repo / rel
        if src.is_dir():
            shutil.copytree(
                src, dest / rel, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__")
            )
        elif src.is_file():
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / rel)
        else:
            continue
        overlaid.append(rel)
    return overlaid


def prepare_copy(copy: Path) -> list[CmdResult]:
    """Locked environment and a private git repository inside the copy (never the original)."""
    ident = ["-c", "user.name=ci-selftest", "-c", "user.email=ci-selftest@localhost"]
    steps = [
        ["uv", "sync", "--frozen", "--all-extras", "--all-packages"],
        ["git", "init", "-q"],
        ["git", "add", "-A"],
        ["git", *ident, "commit", "-q", "-m", "selftest base"],
    ]
    out: list[CmdResult] = []
    for step in steps:
        res = run(step, copy, timeout=1800)
        out.append(res)
        if res.code != 0:
            raise RuntimeError(f"{res.shown()} failed: {tail(res.text, 10)}")
    return out


def run_on_copy(copy: Path, stages: Sequence[str], report_dir: Path, trivy_cache: str) -> dict:
    """Run this script on the copy and return its JSON report."""
    before = set(report_dir.glob("ci-local-*.json")) if report_dir.is_dir() else set()
    script = copy / "scripts" / "ci_local.py"
    cmd = [
        sys.executable,
        str(script),
        "--repo",
        str(copy),
        "--stages",
        ",".join(stages),
        "--report-dir",
        str(report_dir),
        "--trivy-cache",
        trivy_cache,
    ]
    # The guard test that checks the fault anchors are still present would fail on purpose
    # while a fault is planted; the variable tells it to step aside.
    res = run(cmd, copy, timeout=7200, extra_env={SELFTEST_ENV: "1"})
    print(tail(res.stdout, len(stages) + 3))
    new = sorted(set(report_dir.glob("ci-local-*.json")) - before)
    if not new:
        raise RuntimeError(f"no report from the copy: {tail(res.text, 20)}")
    return json.loads(new[-1].read_text(encoding="utf-8"))


def cmd_selftest(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    work = Path(args.workdir).resolve()
    if work == repo or repo in work.parents:
        raise SystemExit("--workdir must be outside the repository")
    wanted = {f.strip() for f in (args.faults or "").split(",") if f.strip()}
    faults = [f for f in FAULTS if not wanted or f.id in wanted or f.id.split("-")[0] in wanted]
    started = datetime.now(UTC)
    copy, inner_reports = work / "tree", work / "reports"
    print(f"selftest: copying HEAD of {repo} to {copy}")
    overlaid = make_copy(repo, copy)
    prepare_copy(copy)
    control_stages = [s for s in STAGES if any(s in f.stages for f in faults)]
    print(f"selftest: control run on the unmodified copy ({len(control_stages)} stages)")
    control = run_on_copy(copy, control_stages, inner_reports, args.trivy_cache)
    rows: list[dict[str, Any]] = []
    for fault in faults:
        print(f"selftest: fault {fault.id}: {fault.title}")
        original = apply_fault(copy, fault)
        try:
            t0 = time.perf_counter()
            report = run_on_copy(copy, fault.stages, inner_reports, args.trivy_cache)
            row = judge(fault, report["stages"], control["stages"])
            row["stages_run"] = list(fault.stages)
            row["duration_s"] = round(time.perf_counter() - t0, 1)
            row["stage_summaries"] = {
                s["name"]: s["summary"] for s in report["stages"] if s["status"] == "fail"
            }
            row["failing_checks"] = {
                s["name"]: failing_checks(s) for s in report["stages"] if s["status"] == "fail"
            }
        finally:
            revert_fault(copy, fault, original)
        rows.append(row)
        print(
            f"  expected {row['expected_stage']}, new failures {row['new_failures']}, "
            f"caught={row['caught']}"
        )
    payload = {
        "kind": "faulty-change-selftest",
        "started_utc": started.isoformat(timespec="seconds"),
        "source_commit": git_state(repo)["commit"],
        "copy": "git archive HEAD + CI files from the working tree: " + ", ".join(overlaid),
        "note": "shared machine: other jobs may have been running during this run",
        "control_run": {
            "status": control["status"],
            "stages": {s["name"]: s["status"] for s in control["stages"]},
            "summaries": {s["name"]: s["summary"] for s in control["stages"]},
        },
        "results": rows,
        "caught": sum(r["caught"] for r in rows),
        "caught_by_expected_stage": sum(r["caught_by_expected_stage"] for r in rows),
        "faults": len(rows),
    }
    out = write_report(
        Path(args.report_dir) / f"faulty-change-selftest-{utc_stamp(started)}.json", payload
    )
    print(f"report: {out}")
    if not args.keep:
        remove_tree(copy)
    return 0 if all(r["caught"] for r in rows) else 1


# --------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    default_cache = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache"))
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=str(REPO), help="repository root (default: this one)")
    parser.add_argument("--report-dir", default=str(REPO / "reports" / "ci"))
    parser.add_argument(
        "--trivy-cache",
        default=str(default_cache / "mlops-ci" / "trivy-cache"),
        help="host folder for the Trivy database (outside the repository)",
    )
    sub = parser.add_subparsers(dest="command")
    parser.add_argument("--stages", help="comma list of stages or aliases (default: all)")
    parser.add_argument("--skip", help="comma list of stages or aliases to leave out")
    parser.add_argument("--tag", default=IMAGE_TAG, help="image tag of build/scan stages")
    parser.add_argument("--helm", help="helm binary (default: PATH or ~/.local/bin/helm.exe)")
    parser.add_argument("--no-report", action="store_true", help="do not write the JSON report")
    parser.add_argument(
        "--trivy-rows", action="store_true", help="also write every vulnerability as CSV"
    )
    parser.add_argument("--list", action="store_true", help="print the stage names and exit")
    st = sub.add_parser("selftest", help="faulty-change self-test on a copy of HEAD")
    st.add_argument("--workdir", required=True, help="scratch folder outside the repository")
    st.add_argument("--faults", help="comma list of fault ids or numbers (default: all)")
    st.add_argument("--keep", action="store_true", help="keep the copy afterwards")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list:
        print("\n".join(STAGES))
        print("aliases: " + ", ".join(f"{k}={'+'.join(v)}" for k, v in ALIASES.items()))
        return 0
    if args.command == "selftest":
        return cmd_selftest(args)
    return cmd_run(args)


if __name__ == "__main__":
    sys.exit(main())
