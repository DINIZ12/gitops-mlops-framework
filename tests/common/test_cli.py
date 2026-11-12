from __future__ import annotations

import json
import sys
import types

import typer
from typer.testing import CliRunner

from mlops_framework import cli

runner = CliRunner()


def test_info_text() -> None:
    result = runner.invoke(cli.app, ["info"])
    assert result.exit_code == 0, result.output
    assert "mlops_framework: " in result.output
    assert "config_dir: " in result.output
    assert "git_commit: " in result.output


def test_info_json() -> None:
    result = runner.invoke(cli.app, ["info", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["storage"]["kind"] == "local"
    assert data["packages"]["pandas"].startswith("3.")
    assert len(data["lock_hash"]) == 64


def test_register_subcommands_adds_existing_component(monkeypatch) -> None:
    sub = typer.Typer()

    @sub.command()
    def hello() -> None:
        typer.echo("hello from fake")

    pkg = types.ModuleType("mlops_framework.fakecomp")
    pkg.__path__ = []  # mark as package
    mod = types.ModuleType("mlops_framework.fakecomp.cli")
    mod.app = sub
    monkeypatch.setitem(sys.modules, "mlops_framework.fakecomp", pkg)
    monkeypatch.setitem(sys.modules, "mlops_framework.fakecomp.cli", mod)

    root = typer.Typer()

    @root.command()
    def other() -> None:
        """Keeps root a group."""

    added = cli._register_subcommands(root, ("fakecomp", "does_not_exist"))
    assert added == ["fakecomp"]
    result = runner.invoke(root, ["fakecomp", "hello"])
    assert result.exit_code == 0, result.output
    assert "hello from fake" in result.output


def test_register_subcommands_skips_missing_dependency(monkeypatch, capsys) -> None:
    def fake_import(name: str):
        raise ModuleNotFoundError("No module named 'mlflow'", name="mlflow")

    monkeypatch.setattr(cli.importlib, "import_module", fake_import)
    assert cli._register_subcommands(typer.Typer(), ("training",)) == []
    assert "skipping 'training'" in capsys.readouterr().err
