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
* a file takes longer than ``--max-parse-seconds`` to import;
* a DAG named in the expected description (``expected_dags.json`` next to this file) differs
  from it: schedule, ``max_active_runs``, parameters (name, default, JSON-schema type), and per
  task its operator class, downstream task ids, trigger rule, retries and the resource class
  of a pipeline pod; or such a DAG is missing;
* with the time schedules switched off (decision D44, ``MLOPS_DAG_TIME_SCHEDULES=off``, a second
  parse of the folder), a DAG of :data:`SCHEDULES_OFF` does not get the schedule named there, or
  any other part of a DAG's shape differs from the default parse.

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
import os
import sys
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

#: Decision D44: environment variable of the DAG files (dags/pipeline_constants.py) and the
#: schedule each DAG must have when it is "off"; every other DAG keeps its default schedule.
TIME_SCHEDULES_ENV = "MLOPS_DAG_TIME_SCHEDULES"
SCHEDULES_OFF: dict[str, str] = {
    "ingestion": "NullTimetable",
    "monitoring": "AssetTriggeredTimetable assets=['validated-batch']",
}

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
EXPECTED_FILE = Path(__file__).with_name("expected_dags.json")
RESOURCE_CLASS_LABEL = "mlops-framework/resource-class"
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
    shape: dict[str, Any] | None = None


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


def shape_differences(
    dag_id: str, expected: Mapping[str, Any], actual: Mapping[str, Any]
) -> list[str]:
    """One problem string per difference between the expected and the parsed DAG shape."""
    problems: list[str] = []
    for key in sorted(set(expected) | set(actual)):
        if key == "tasks":
            continue
        if expected.get(key) != actual.get(key):
            problems.append(
                f"dag {dag_id}: {key} is {actual.get(key)!r}, expected {expected.get(key)!r}"
            )
    want, got = expected.get("tasks", {}), actual.get("tasks", {})
    for task_id in sorted(set(want) - set(got)):
        problems.append(f"dag {dag_id}: task {task_id} is missing")
    for task_id in sorted(set(got) - set(want)):
        problems.append(f"dag {dag_id}: unexpected task {task_id}")
    for task_id in sorted(set(want) & set(got)):
        for key in sorted(set(want[task_id]) | set(got[task_id])):
            if want[task_id].get(key) != got[task_id].get(key):
                problems.append(
                    f"dag {dag_id}: task {task_id} {key} is {got[task_id].get(key)!r}, "
                    f"expected {want[task_id].get(key)!r}"
                )
    return problems


def schedules_off_differences(
    default: Sequence[DagInfo],
    off: Sequence[DagInfo],
    schedules_off: Mapping[str, str] = SCHEDULES_OFF,
) -> list[str]:
    """Problems of the parse with the time schedules off (D44) against the default parse."""
    problems: list[str] = []
    by_id = {d.dag_id: d.shape or {} for d in off}
    for d in default:
        if d.dag_id not in by_id:
            problems.append(f"schedules off: dag {d.dag_id} not found")
            continue
        want = dict(d.shape or {})
        if d.dag_id in schedules_off:
            if want.get("schedule") == schedules_off[d.dag_id]:
                problems.append(
                    f"schedules off: dag {d.dag_id} has the same schedule by default "
                    f"({want.get('schedule')!r})"
                )
            want["schedule"] = schedules_off[d.dag_id]
        problems.extend(
            f"schedules off: {p}" for p in shape_differences(d.dag_id, want, by_id[d.dag_id])
        )
    return problems


def evaluate(
    dags: Sequence[DagInfo],
    import_errors: Mapping[str, str],
    heavy_imports: Mapping[str, Sequence[tuple[int, str]]],
    parse_seconds: Mapping[str, float],
    *,
    files: int,
    max_parse_seconds: float = DEFAULT_MAX_PARSE_SECONDS,
    expected: Mapping[str, Mapping[str, Any]] | None = None,
) -> IntegrityReport:
    """Turn the parse results into a report with one problem string per violation."""
    problems: list[str] = []
    by_id = {d.dag_id: d for d in dags}
    for dag_id, want in sorted((expected or {}).items()):
        if dag_id not in by_id:
            if not import_errors:
                problems.append(f"expected dag {dag_id!r} not found")
            continue
        problems.extend(shape_differences(dag_id, want, by_id[dag_id].shape or {}))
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


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
    except TypeError:
        return repr(value)
    return value


def asset_names(condition: Any) -> list[str]:
    """Names of the assets in an asset condition (``AssetAll``/``AssetAny`` or one asset)."""
    if condition is None:
        return []
    nested = getattr(condition, "objects", None)
    if nested is not None:
        return sorted(n for obj in nested for n in asset_names(obj))
    return [str(getattr(condition, "name", condition))]


def schedule_text(timetable: Any) -> str:
    """``<class>[ <cron> <tz>][ assets=[...]][ timetable=(...)]`` of a timetable."""
    parts = [type(timetable).__name__]
    expression = getattr(timetable, "expression", None)
    if expression is not None:
        parts.append(f"{expression} {getattr(timetable, 'timezone', '')}".strip())
    names = asset_names(getattr(timetable, "asset_condition", None))
    if names:
        parts.append(f"assets={names}")
    inner = getattr(timetable, "timetable", None)
    if inner is not None:
        parts.append(f"timetable=({schedule_text(inner)})")
    return " ".join(parts)


def dag_shape(dag: Any) -> dict[str, Any]:
    """Schedule, run limit, parameters and tasks of a parsed DAG (inside the Airflow image)."""
    params = {}
    for name in sorted(dag.params.keys()):
        param = dag.params.get_param(name)
        params[name] = {
            "default": _jsonable(param.value if param.has_value else None),
            "type": _jsonable(param.schema.get("type")),
        }
    timetable = dag.timetable
    tasks = {}
    for t in dag.tasks:
        labels = getattr(t, "labels", None) or {}
        tasks[t.task_id] = {
            "operator": type(t).__name__,
            "downstream": sorted(t.downstream_task_ids),
            "trigger_rule": str(getattr(t.trigger_rule, "value", t.trigger_rule)),
            "retries": int(t.retries or 0),
            "resource_class": labels.get(RESOURCE_CLASS_LABEL),
        }
    return {
        "schedule": schedule_text(timetable),
        "max_active_runs": dag.max_active_runs,
        "params": params,
        "tasks": tasks,
    }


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
            dags.append(DagInfo(dag.dag_id, Path(dag.fileloc).name, tasks, dag_shape(dag)))
    return dags, errors, seconds


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="DAG folder")
    parser.add_argument("--max-parse-seconds", type=float, default=DEFAULT_MAX_PARSE_SECONDS)
    parser.add_argument(
        "--expected", type=Path, default=EXPECTED_FILE, help="expected DAG shapes (JSON)"
    )
    parser.add_argument(
        "--dump", action="store_true", help="print the parsed shapes of the expected DAGs"
    )
    args = parser.parse_args(argv)
    expected = (
        json.loads(args.expected.read_text(encoding="utf-8")) if args.expected.is_file() else {}
    )
    files = dag_files(args.folder)
    heavy = {
        p.name: hits
        for p in files
        if (hits := heavy_top_level_imports(p.read_text(encoding="utf-8")))
    }
    provider_seconds = import_providers()
    dags, errors, seconds = _parse_with_airflow(args.folder)
    previous = os.environ.get(TIME_SCHEDULES_ENV)
    os.environ[TIME_SCHEDULES_ENV] = "off"
    try:
        off_dags, off_errors, _ = _parse_with_airflow(args.folder)
    finally:
        if previous is None:
            os.environ.pop(TIME_SCHEDULES_ENV, None)
        else:
            os.environ[TIME_SCHEDULES_ENV] = previous
    report = evaluate(
        dags,
        errors,
        heavy,
        seconds,
        files=len(files),
        max_parse_seconds=args.max_parse_seconds,
        expected=expected,
    )
    report.problems.extend(f"schedules off: import error in {k}" for k in sorted(off_errors))
    if not errors:
        report.problems.extend(schedules_off_differences(dags, off_dags))
    if args.dump:
        shapes = {d.dag_id: d.shape for d in dags if d.dag_id in expected}
        print(json.dumps(shapes, indent=2, sort_keys=True))
    for problem in report.problems:
        print(f"FAIL {problem}")
    summary = {
        **report.to_dict(),
        "provider_import_seconds": round(provider_seconds, 3),
        "schedules_off": {
            d.dag_id: (d.shape or {}).get("schedule") for d in off_dags if d.dag_id in SCHEDULES_OFF
        },
    }
    print(json.dumps(summary, sort_keys=True))
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
