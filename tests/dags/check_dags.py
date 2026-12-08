"""DAG integrity check (CI stage "dag-integrity").

Run inside the pinned Airflow image, with the DAG folder mounted read-only:

    docker run --rm --entrypoint python \
        --mount type=bind,source=<repo>/dags,target=/opt/airflow/dags,readonly \
        --mount type=bind,source=<repo>/tests/dags,target=/opt/ci,readonly \
        apache/airflow:3.3.2-python3.13 /opt/ci/check_dags.py /opt/airflow/dags

It imports every ``*.py`` file of the folder with Airflow's ``BundleDagBag`` (safe mode off,
so a file is imported even if it does not mention "dag"), which puts the folder on
``sys.path`` as the DAG processor does for a DAG bundle, so DAG files can import a helper module
of the folder (``dags/mlops_pod.py``). It fails when:

* a file raises an import error;
* a ``dag_id`` is defined twice (in one or several files);
* a task has an empty owner (Airflow's default owner ``airflow`` counts as set);
* a file imports a heavy library at module level (it slows every parse of the scheduler);
* a file takes longer than ``--max-parse-seconds`` to import.

The operator modules of :data:`PROVIDER_MODULES` are imported once before the files are timed
(their import, about 4 s in the image, is the same for every DAG that builds pipeline pods and
would otherwise be charged to whichever file comes first); the summary reports it as
``provider_import_seconds``.

The last line on stdout is a JSON summary. Only the standard library is imported at module
level, so the pure functions can be unit-tested in the project environment without Airflow.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

#: Top-level packages that must only be imported inside task functions.
HEAVY_MODULES: frozenset[str] = frozenset(
    {
        "lightgbm",
        "mlflow",
        "mlops_framework",
        "numpy",
        "pandas",
        "pyarrow",
        "scipy",
        "sklearn",
        "tensorflow",
        "torch",
    }
)
DEFAULT_MAX_PARSE_SECONDS = 5.0
#: Imported before the files are timed (see the module docstring).
PROVIDER_MODULES: tuple[str, ...] = ("airflow.providers.cncf.kubernetes.operators.pod",)


@dataclass(frozen=True)
class TaskInfo:
    """One task of a parsed DAG."""

    task_id: str
    owner: str


@dataclass(frozen=True)
class DagInfo:
    """One parsed DAG and the file it came from."""

    dag_id: str
    fileloc: str
    tasks: tuple[TaskInfo, ...] = ()


@dataclass
class IntegrityReport:
    """Result of the check; ``problems`` empty means the stage passes."""

    files: int
    dags: int
    tasks: int
    dag_ids: list[str]
    parse_seconds: dict[str, float]
    problems: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict[str, object]:
        out = asdict(self)
        out["status"] = "pass" if self.passed else "fail"
        return out


def heavy_top_level_imports(
    source: str, heavy: frozenset[str] = HEAVY_MODULES
) -> list[tuple[int, str]]:
    """Heavy modules imported at module level, as ``(line, module)`` pairs.

    Imports inside functions and classes are fine (they run only when a task runs). Imports
    inside a module-level ``if``/``try``/``with`` block still run at parse time and count.
    """
    found: list[tuple[int, str]] = []

    def visit(statements: Iterable[ast.stmt]) -> None:
        for node in statements:
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module] if node.module and node.level == 0 else []
            else:
                names = []
            found.extend((node.lineno, name) for name in names if name.split(".", 1)[0] in heavy)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            for name in ("body", "orelse", "finalbody"):
                block = getattr(node, name, None)
                if isinstance(block, list):
                    visit(item for item in block if isinstance(item, ast.stmt))
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.ExceptHandler):
                    visit(child.body)

    visit(ast.parse(source).body)
    return sorted(set(found))


def duplicate_dag_ids(dag_ids: Sequence[str]) -> list[str]:
    """dag ids that occur more than once, sorted."""
    return sorted(dag_id for dag_id, n in Counter(dag_ids).items() if n > 1)


def evaluate(
    dags: Sequence[DagInfo],
    import_errors: Mapping[str, str],
    heavy_imports: Mapping[str, Sequence[tuple[int, str]]],
    parse_seconds: Mapping[str, float],
    *,
    files: int,
    max_parse_seconds: float = DEFAULT_MAX_PARSE_SECONDS,
) -> IntegrityReport:
    """Turn the parse results into a report with one problem string per violation."""
    problems: list[str] = []
    for path, error in sorted(import_errors.items()):
        first_line = error.strip().splitlines()[-1] if error.strip() else "unknown error"
        problems.append(f"import error in {path}: {first_line}")
    ids = [d.dag_id for d in dags]
    problems.extend(f"duplicate dag_id {dag_id!r}" for dag_id in duplicate_dag_ids(ids))
    for d in dags:
        problems.extend(
            f"task {d.dag_id}.{t.task_id} has no owner" for t in d.tasks if not t.owner.strip()
        )
    for path, hits in sorted(heavy_imports.items()):
        problems.extend(
            f"heavy top-level import {module!r} in {path}:{line}" for line, module in hits
        )
    for path, seconds in sorted(parse_seconds.items()):
        if seconds > max_parse_seconds:
            problems.append(f"{path} took {seconds:.2f} s to import (> {max_parse_seconds} s)")
    if files and not dags and not import_errors:
        problems.append("no DAG found in the DAG folder")
    return IntegrityReport(
        files=files,
        dags=len(dags),
        tasks=sum(len(d.tasks) for d in dags),
        dag_ids=sorted(ids),
        parse_seconds={k: round(v, 3) for k, v in sorted(parse_seconds.items())},
        problems=problems,
    )


def dag_files(folder: Path) -> list[Path]:
    """Python files Airflow would consider, without ``__pycache__`` and hidden folders."""
    return sorted(
        p
        for p in folder.rglob("*.py")
        # the filter looks at the path below the DAG folder: a checkout under a hidden parent
        # (".claude/worktrees/...") must not hide every DAG
        if not any(part.startswith((".", "__pycache__")) for part in p.relative_to(folder).parts)
    )


def import_providers(modules: Sequence[str] = PROVIDER_MODULES) -> float:
    """Import the provider modules once; seconds it took."""
    import importlib

    start = time.perf_counter()
    for name in modules:
        importlib.import_module(name)
    return time.perf_counter() - start


def _parse_with_airflow(folder: Path) -> tuple[list[DagInfo], dict[str, str], dict[str, float]]:
    """Import every file like the DAG processor (only available inside the Airflow image)."""
    # imported here: not in the project venv. BundleDagBag = DagBag + the folder on sys.path.
    from airflow.dag_processing.dagbag import BundleDagBag

    dags: list[DagInfo] = []
    errors: dict[str, str] = {}
    seconds: dict[str, float] = {}
    for path in dag_files(folder):
        start = time.perf_counter()
        bag = BundleDagBag(dag_folder=str(path), bundle_path=folder, safe_mode=False)
        seconds[path.name] = time.perf_counter() - start
        errors.update({Path(k).name: str(v) for k, v in bag.import_errors.items()})
        for dag in bag.dags.values():
            tasks = tuple(TaskInfo(t.task_id, str(t.owner or "")) for t in dag.tasks)
            dags.append(DagInfo(dag.dag_id, Path(dag.fileloc).name, tasks))
    return dags, errors, seconds


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="DAG folder")
    parser.add_argument("--max-parse-seconds", type=float, default=DEFAULT_MAX_PARSE_SECONDS)
    args = parser.parse_args(argv)
    files = dag_files(args.folder)
    heavy = {
        p.name: hits
        for p in files
        if (hits := heavy_top_level_imports(p.read_text(encoding="utf-8")))
    }
    provider_seconds = import_providers()
    dags, errors, seconds = _parse_with_airflow(args.folder)
    report = evaluate(
        dags,
        errors,
        heavy,
        seconds,
        files=len(files),
        max_parse_seconds=args.max_parse_seconds,
    )
    for problem in report.problems:
        print(f"FAIL {problem}")
    summary = {**report.to_dict(), "provider_import_seconds": round(provider_seconds, 3)}
    print(json.dumps(summary, sort_keys=True))
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
