"""The deliberate refusals of the data path end a command with ``error: <message>``, exit 1.

``FeatureInputError`` (``features build``) and ``DataLineageError`` (``training run``) used to
leave the command with a traceback. Other exceptions must keep theirs.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

import mlops_framework.cli as cli
from mlops_framework.cli import app, is_data_path_refusal
from mlops_framework.common.months import Month
from mlops_framework.features.pipeline import FeatureInputError
from mlops_framework.training.data import DataLineageError

runner = CliRunner()


@pytest.fixture
def empty_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("MLOPS_STORAGE_ROOT", str(root))
    return root


def _one_error_line(stderr: str) -> str:
    lines = [line for line in stderr.splitlines() if line.startswith("error: ")]
    assert len(lines) == 1, stderr
    assert "Traceback" not in stderr
    return lines[0]


def test_features_build_reports_a_missing_validated_batch_cleanly(empty_store: Path) -> None:
    result = runner.invoke(app, ["features", "build", "--month", "2024-04"])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "2024-04" in _one_error_line(result.stderr)


def test_features_build_range_stops_at_the_first_failing_month(empty_store: Path) -> None:
    result = runner.invoke(app, ["features", "build", "--from", "2024-04", "--to", "2024-06"])
    assert result.exit_code == 1
    assert result.stdout == ""
    line = _one_error_line(result.stderr)
    assert "2024-04" in line  # the first month; 2024-05 and 2024-06 were never tried
    assert "2024-05" not in line


def test_training_run_reports_a_broken_data_chain_cleanly(
    empty_store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLOPS_MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["training", "run", "--batch", "2024-04", "--no-energy"])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "data lineage" in _one_error_line(result.stderr)
    assert not (tmp_path / "m.db").exists()  # it stopped before MLflow


def test_only_the_two_refusals_are_caught() -> None:
    assert is_data_path_refusal(FeatureInputError("x"))
    assert is_data_path_refusal(DataLineageError(Month.parse("2024-04"), "raw", "missing"))
    assert not is_data_path_refusal(RuntimeError("x"))
    assert not is_data_path_refusal(ValueError("x"))


def test_other_errors_keep_their_traceback(monkeypatch: pytest.MonkeyPatch) -> None:
    import typer

    broken = typer.Typer(cls=cli._MlopsGroup)

    @broken.command()
    def boom() -> None:
        raise RuntimeError("not a refusal")

    @broken.command()
    def other() -> None:  # a second command keeps ``boom`` from being the only one
        pass

    result = runner.invoke(broken, ["boom"])
    assert isinstance(result.exception, RuntimeError)
