"""``mlops`` command-line entry point.

Component CLIs register themselves: for every name in :data:`SUBCOMMANDS`, if the module
``mlops_framework.<name>.cli`` exists and defines a Typer ``app``, it is added as
``mlops <name> ...``. Component authors only add their own ``cli.py`` (and should keep
heavy imports inside their command functions so ``mlops --help`` stays fast).
"""

from __future__ import annotations

import importlib
import json
import platform
import sys
from importlib import metadata
from typing import Annotated

import typer

from mlops_framework import __version__
from mlops_framework.common.config import Settings
from mlops_framework.common.lineage import git_info, lock_hash
from mlops_framework.common.logging import setup_logging
from mlops_framework.common.storage import DataStore

SUBCOMMANDS: tuple[str, ...] = (
    "ingestion",
    "profiling",
    "validation",
    "features",
    "training",
    "registry",
)
_VERSIONED_PACKAGES = (
    "pandas",
    "numpy",
    "pyarrow",
    "pydantic",
    "fsspec",
    "mlflow",
    "lightgbm",
    "scikit-learn",
    "pandera",
    "dvc",
)

_REGISTERED: list[str] = []

app = typer.Typer(
    name="mlops",
    help="MLOps framework for NYC green-taxi trip-duration models.",
    no_args_is_help=True,
    add_completion=False,
)


@app.callback()
def _main(
    log_level: Annotated[
        str | None, typer.Option("--log-level", help="Logging level (default: INFO).")
    ] = None,
) -> None:
    setup_logging(log_level)


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def collect_info() -> dict[str, object]:
    """Versions, config locations, storage and lineage of this installation."""
    settings = Settings()
    base = settings.base
    git = git_info()
    return {
        "mlops_framework": __version__,
        "python": platform.python_version(),
        "packages": {name: _package_version(name) for name in _VERSIONED_PACKAGES},
        "config_dir": str(settings.directory),
        "storage": {
            "kind": base.storage.kind,
            "location": repr(DataStore.from_settings(base.storage)),
        },
        "mlflow_tracking_uri": base.mlflow.tracking_uri,
        "git_commit": git.commit,
        "git_dirty": git.dirty,
        "lock_hash": lock_hash(),
        "subcommands": sorted(_REGISTERED),
    }


@app.command()
def info(
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False,
) -> None:
    """Show versions, config paths, storage location and git commit."""
    data = collect_info()
    if as_json:
        typer.echo(json.dumps(data, indent=2))
        return
    for key, value in data.items():
        if isinstance(value, dict):
            typer.echo(f"{key}:")
            for sub_key, sub_value in value.items():
                typer.echo(f"  {sub_key}: {sub_value}")
        else:
            typer.echo(f"{key}: {value}")


def _register_subcommands(root: typer.Typer, names: tuple[str, ...] = SUBCOMMANDS) -> list[str]:
    """Add ``mlops_framework.<name>.cli:app`` for every component that provides one."""
    added = []
    for name in names:
        module_name = f"mlops_framework.{name}.cli"
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name and (module_name == exc.name or module_name.startswith(exc.name + ".")):
                continue  # component not built (yet)
            # The component exists but one of its dependencies is not installed
            # (e.g. the serving image without the pipeline extra).
            print(f"mlops: skipping '{name}' commands: {exc}", file=sys.stderr)
            continue
        sub_app = getattr(module, "app", None)
        if isinstance(sub_app, typer.Typer):
            root.add_typer(sub_app, name=name)
            added.append(name)
    return added


_REGISTERED.extend(_register_subcommands(app))
