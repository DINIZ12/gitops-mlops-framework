"""Replace with retry of the replay outputs, and the ``registered`` flag of a training run."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import pytest

from harness.replay import fileops
from harness.replay.output import training_summary


def _flaky_replace(monkeypatch: pytest.MonkeyPatch, failures: int, error: OSError) -> list[int]:
    calls: list[int] = []
    real = os.replace

    def fake(src: Any, dst: Any) -> None:
        calls.append(1)
        if len(calls) <= failures:
            raise error
        real(src, dst)

    monkeypatch.setattr(fileops.os, "replace", fake)
    return calls


def _files(tmp_path: Path) -> tuple[Path, Path]:
    src, dst = tmp_path / ".state.json.tmp", tmp_path / "state.json"
    src.write_text("new", encoding="utf-8")
    dst.write_text("old", encoding="utf-8")
    return src, dst


def test_succeeds_after_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    src, dst = _files(tmp_path)
    calls = _flaky_replace(monkeypatch, 3, PermissionError(13, "Access is denied"))
    sleeps: list[float] = []
    with caplog.at_level(logging.WARNING, logger="harness.replay"):
        fileops.replace_file(src, dst, sleep=sleeps.append)
    assert dst.read_text(encoding="utf-8") == "new"
    assert not src.exists()
    assert len(calls) == 4
    assert sleeps == [0.1] * 3
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "4 tries" in warnings[0]


def test_first_try_logs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    src, dst = _files(tmp_path)
    sleeps: list[float] = []
    with caplog.at_level(logging.WARNING, logger="harness.replay"):
        fileops.replace_file(src, dst, sleep=sleeps.append)
    assert dst.read_text(encoding="utf-8") == "new"
    assert sleeps == []
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]


def test_raises_the_last_error_after_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst = _files(tmp_path)
    calls = _flaky_replace(monkeypatch, 10_000, PermissionError(13, "Access is denied"))
    sleeps: list[float] = []
    with pytest.raises(PermissionError, match="Access is denied"):
        fileops.replace_file(src, dst, sleep=sleeps.append)
    assert len(sleeps) == 50  # 5 s in total, every 0.1 s
    assert sum(sleeps) == pytest.approx(5.0)
    assert len(calls) == 51
    assert dst.read_text(encoding="utf-8") == "old"


def test_other_errors_are_not_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src, dst = _files(tmp_path)
    calls = _flaky_replace(monkeypatch, 1, FileNotFoundError(2, "missing"))
    sleeps: list[float] = []
    with pytest.raises(FileNotFoundError):
        fileops.replace_file(src, dst, sleep=sleeps.append)
    assert len(calls) == 1
    assert sleeps == []


def _training(register_state: str, result: dict[str, Any] | None) -> dict[str, Any]:
    results: dict[str, Any] = {"quality_gate": {"passed": result is not None}}
    if result is not None:
        results["register_challenger"] = result
    return {
        "run_id": "manual__1",
        "state": "success",
        "conf": {"batch": "2024-01", "reason": "drift"},
        "tasks": {
            "temporal_split": {"state": "success"},
            "quality_gate": {"state": "success"},
            "register_challenger": {"state": register_state},
        },
        "results": results,
    }


def test_rejected_run_is_not_registered() -> None:
    # The task succeeds after a gate rejection; its result holds no registered version.
    record = _training("success", {"gate": {"verdict": "reject"}, "registered_version": None})
    record["results"]["quality_gate"] = {"passed": False}
    assert training_summary(record)["registered"] is False


def test_registered_only_with_a_version() -> None:
    assert training_summary(_training("success", {"registered_version": "2"}))["registered"]
    assert training_summary(_training("success", None))["registered"] is False
    assert training_summary(_training("skipped", None))["registered"] is False
