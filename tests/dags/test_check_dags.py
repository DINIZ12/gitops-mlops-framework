"""Unit tests of the DAG integrity checker and offline (static) checks of the real DAG folder.

The checker itself imports Airflow only inside the pinned image (CI stage "dag-integrity");
here only its pure functions run, plus static checks that need no Airflow.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[2]
DAG_FOLDER = REPO / "dags"


def _load_checker() -> ModuleType:
    path = Path(__file__).with_name("check_dags.py")
    spec = importlib.util.spec_from_file_location("_ci_check_dags", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


cd = _load_checker()


def _literal_dag_ids(source: str) -> list[str]:
    """``dag_id="..."`` keyword arguments with a string literal, in source order."""
    return [
        kw.value.value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        for kw in node.keywords
        if kw.arg == "dag_id" and isinstance(kw.value, ast.Constant)
    ]


# --------------------------------------------------------------------------- pure functions
def test_heavy_import_at_module_level_is_found() -> None:
    src = "import os\nimport pandas as pd\nfrom sklearn.linear_model import Ridge\n"
    assert cd.heavy_top_level_imports(src) == [(2, "pandas"), (3, "sklearn.linear_model")]


def test_heavy_import_inside_task_function_is_allowed() -> None:
    src = "def task():\n    import pandas\n\nclass X:\n    import numpy\n"
    assert cd.heavy_top_level_imports(src) == []


def test_heavy_import_inside_module_level_try_and_if_counts() -> None:
    src = (
        "try:\n    import mlflow\nexcept ImportError:\n    import numpy\n"
        "if True:\n    from lightgbm import LGBMRegressor\n"
    )
    assert cd.heavy_top_level_imports(src) == [(2, "mlflow"), (4, "numpy"), (6, "lightgbm")]


def test_relative_and_light_imports_are_ignored() -> None:
    src = "from . import pandas\nimport pendulum\nfrom airflow.sdk import dag\n"
    assert cd.heavy_top_level_imports(src) == []


def test_duplicate_dag_ids() -> None:
    assert cd.duplicate_dag_ids(["a", "b", "a", "c", "b"]) == ["a", "b"]
    assert cd.duplicate_dag_ids(["a"]) == []


def _dag(dag_id: str, *owners: str) -> object:
    tasks = tuple(cd.TaskInfo(f"t{i}", o) for i, o in enumerate(owners))
    return cd.DagInfo(dag_id, f"{dag_id}.py", tasks)


def test_evaluate_passes_a_clean_folder() -> None:
    report = cd.evaluate([_dag("a", "airflow")], {}, {}, {"a.py": 0.1}, files=1)
    assert report.passed
    assert report.to_dict()["status"] == "pass"
    assert (report.dags, report.tasks) == (1, 1)


@pytest.mark.parametrize(
    ("dags", "errors", "heavy", "seconds", "needle"),
    [
        ([], {"b.py": "Traceback\nModuleNotFoundError: x"}, {}, {}, "import error in b.py"),
        ([_dag("a", "x"), _dag("a", "y")], {}, {}, {}, "duplicate dag_id 'a'"),
        ([_dag("a", " ")], {}, {}, {}, "has no owner"),
        ([_dag("a", "x")], {}, {"a.py": [(3, "pandas")]}, {}, "heavy top-level import"),
        ([_dag("a", "x")], {}, {}, {"a.py": 9.0}, "to import"),
        ([], {}, {}, {}, "no DAG found"),
    ],
)
def test_evaluate_reports_each_violation(dags, errors, heavy, seconds, needle) -> None:
    report = cd.evaluate(dags, errors, heavy, seconds, files=1, max_parse_seconds=5.0)
    assert not report.passed
    assert any(needle in p for p in report.problems), report.problems


def test_dag_files_skips_cache_and_hidden(tmp_path: Path) -> None:
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "x.py").write_text("")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "y.py").write_text("")
    (tmp_path / "real.py").write_text("")
    assert [p.name for p in cd.dag_files(tmp_path)] == ["real.py"]


def test_dag_files_works_below_a_hidden_parent_folder(tmp_path: Path) -> None:
    folder = tmp_path / ".claude" / "worktrees" / "w1" / "dags"
    (folder / "__pycache__").mkdir(parents=True)
    (folder / "__pycache__" / "x.py").write_text("")
    (folder / ".hidden").mkdir()
    (folder / ".hidden" / "y.py").write_text("")
    (folder / "real.py").write_text("")
    assert [p.name for p in cd.dag_files(folder)] == ["real.py"]


# --------------------------------------------------------------------------- real DAG folder
DAG_FILES = cd.dag_files(DAG_FOLDER)


def test_dag_folder_is_not_empty() -> None:
    assert DAG_FILES, f"no DAG file in {DAG_FOLDER}"


@pytest.mark.parametrize("path", DAG_FILES, ids=lambda p: p.name)
def test_dag_file_compiles_and_has_no_heavy_top_level_import(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    compile(source, str(path), "exec")
    assert cd.heavy_top_level_imports(source) == []


def test_literal_dag_ids_are_unique_across_files() -> None:
    ids = [i for p in DAG_FILES for i in _literal_dag_ids(p.read_text(encoding="utf-8"))]
    assert cd.duplicate_dag_ids(ids) == []


# --------------------------------------------------------------------------- expected shapes
EXPECTED = cd.EXPECTED_FILE
PIPELINE_DAGS = ("ingestion", "training", "monitoring", "promotion")


def _shape(**tasks: dict[str, object]) -> dict[str, object]:
    return {"schedule": "NullTimetable", "max_active_runs": 1, "params": {}, "tasks": tasks}


def test_shape_differences() -> None:
    want = _shape(a={"downstream": ["b"], "trigger_rule": "all_success"}, b={"downstream": []})
    assert cd.shape_differences("d", want, want) == []
    got = _shape(a={"downstream": [], "trigger_rule": "all_done"}, c={"downstream": []})
    got["max_active_runs"] = 2
    problems = cd.shape_differences("d", want, got)
    assert "dag d: max_active_runs is 2, expected 1" in problems
    assert "dag d: task b is missing" in problems
    assert "dag d: unexpected task c" in problems
    assert any("task a downstream is []" in p for p in problems)
    assert any("task a trigger_rule is 'all_done'" in p for p in problems)


def test_evaluate_compares_expected_shapes() -> None:
    dag = cd.DagInfo("d", "d.py", (cd.TaskInfo("a", "mlops"),), _shape(a={"downstream": []}))
    assert cd.evaluate([dag], {}, {}, {}, files=1, expected={"d": dag.shape}).passed
    report = cd.evaluate([dag], {}, {}, {}, files=1, expected={"d": _shape(), "e": _shape()})
    assert "dag d: unexpected task a" in report.problems
    assert "expected dag 'e' not found" in report.problems
    # an import error already explains a missing DAG
    report = cd.evaluate([], {"e.py": "boom"}, {}, {}, files=1, expected={"e": _shape()})
    assert not any("not found" in p for p in report.problems)


def test_schedule_text_and_asset_names() -> None:
    class Cron:
        expression, timezone = "0 2 * * *", "UTC"

    class Asset:
        def __init__(self, name: str) -> None:
            self.name = name

    class All:
        objects = (Asset("b"), Asset("a"))

    class Both:
        asset_condition = All()
        timetable = Cron()

    assert cd.schedule_text(Cron()) == "Cron 0 2 * * * UTC"
    assert cd.schedule_text(Both()) == "Both assets=['a', 'b'] timetable=(Cron 0 2 * * * UTC)"
    assert cd.asset_names(None) == []


def test_expected_description_covers_the_four_pipeline_dags() -> None:
    import json

    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))
    assert sorted(expected) == sorted(PIPELINE_DAGS)
    for dag_id, shape in expected.items():
        assert shape["max_active_runs"] == 1, dag_id
        tasks = shape["tasks"]
        for task_id, info in tasks.items():
            assert set(info["downstream"]) <= set(tasks), (dag_id, task_id)
    # the resource class "training" only for train_lightgbm (brief 3.8)
    training_class = [
        (d, t)
        for d, s in expected.items()
        for t, info in s["tasks"].items()
        if info["resource_class"] == "training"
    ]
    assert training_class == [("training", "train_lightgbm")]
    assert expected["training"]["schedule"] == "AssetTriggeredTimetable assets=['validated-batch']"
    assert expected["monitoring"]["schedule"] == (
        "AssetOrTimeSchedule assets=['validated-batch'] "
        "timetable=(CronTriggerTimetable 0 2 * * * UTC)"
    )
    assert expected["ingestion"]["schedule"] == "CronDataIntervalTimetable 0 0 1 * * UTC"
    assert expected["promotion"]["schedule"] == "NullTimetable"


@pytest.mark.parametrize("name", ["ingestion.py", "training.py", "monitoring.py", "promotion.py"])
def test_pipeline_dag_imports_only_airflow_stdlib_and_dag_modules(name: str) -> None:
    # pipeline_logic: stdlib-only module of the folder (D44 switch read at parse time)
    allowed = {
        "airflow",
        "pendulum",
        "mlops_pod",
        "pipeline_constants",
        "pipeline_logic",
        "__future__",
    }
    tree = ast.parse((DAG_FOLDER / name).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            modules = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        else:
            continue
        for module in modules:
            top = module.split(".", 1)[0]
            assert top in allowed or top in sys.stdlib_module_names, (name, module)


# --------------------------------------------------------------------------- D44 schedules off
def _info(dag_id: str, schedule: str, **tasks: dict[str, object]) -> object:
    shape = _shape(**tasks)
    shape["schedule"] = schedule
    return cd.DagInfo(dag_id, f"{dag_id}.py", (cd.TaskInfo("a", "mlops"),), shape)


def test_schedules_off_expectations_match_the_default_file() -> None:
    import json

    expected = json.loads((Path(cd.__file__).parent / "expected_dags.json").read_text("utf-8"))
    assert cd.TIME_SCHEDULES_ENV == "MLOPS_DAG_TIME_SCHEDULES"
    assert set(cd.SCHEDULES_OFF) == {"ingestion", "monitoring"}
    # the default file keeps the time schedules (D44: the DAG files' default)
    assert "CronDataIntervalTimetable" in expected["ingestion"]["schedule"]
    assert "CronTriggerTimetable" in expected["monitoring"]["schedule"]
    assert cd.SCHEDULES_OFF["ingestion"] == "NullTimetable"
    assert "CronTriggerTimetable" not in cd.SCHEDULES_OFF["monitoring"]
    assert "validated-batch" in cd.SCHEDULES_OFF["monitoring"]


def test_schedules_off_differences() -> None:
    default = [
        _info("ingestion", "CronDataIntervalTimetable 0 0 1 * * UTC", a={"downstream": []}),
        _info("training", "AssetTriggeredTimetable assets=['validated-batch']"),
    ]
    good = [
        _info("ingestion", "NullTimetable", a={"downstream": []}),
        _info("training", "AssetTriggeredTimetable assets=['validated-batch']"),
    ]
    rules = {"ingestion": "NullTimetable"}
    assert cd.schedules_off_differences(default, good, rules) == []
    # the switch had no effect
    problems = cd.schedules_off_differences(default, default, rules)
    assert problems == [
        "schedules off: dag ingestion: schedule is 'CronDataIntervalTimetable 0 0 1 * * UTC', "
        "expected 'NullTimetable'"
    ]
    # the switch changed something else, or a DAG vanished
    bad = [_info("ingestion", "NullTimetable", a={"downstream": ["x"]})]
    problems = cd.schedules_off_differences(default, bad, rules)
    assert any("task a downstream" in p for p in problems)
    assert "schedules off: dag training not found" in problems
    # a rule that equals the default schedule is a mistake of the rule
    same = cd.schedules_off_differences(good, good, rules)
    assert same == [
        "schedules off: dag ingestion has the same schedule by default ('NullTimetable')"
    ]
