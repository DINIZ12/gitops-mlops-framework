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
