"""Run context of the harness: data store, configuration, output folders and code hashes."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import pandas as pd

import mlops_framework
from mlops_framework.common.config import (
    DataContract,
    MonitoringConfig,
    ServingConfig,
    Settings,
    TrainingConfig,
)
from mlops_framework.common.lineage import git_info
from mlops_framework.common.months import Month
from mlops_framework.common.storage import DataStore
from mlops_framework.training.data import load_features
from mlops_framework.training.pipeline import config_hash, source_tree_hash

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS_ROOT = Path(__file__).resolve().parent
#: Framework sub-packages that a model fit depends on (the fit-cache key hashes only these).
FIT_PACKAGES: tuple[str, ...] = ("common", "features", "model", "training")


def tree_hash(root: Path, subdirs: Iterable[str] | None = None) -> str:
    """SHA-256 over the ``.py/.csv/.json`` files under ``root`` (path + bytes, CRLF folded).

    Same recipe as :func:`mlops_framework.training.pipeline.source_tree_hash`; ``subdirs``
    restricts it to some top-level folders of ``root``.
    """
    digest = hashlib.sha256()
    tops = None if subdirs is None else set(subdirs)
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in {".py", ".csv", ".json"}:
            continue
        rel = path.relative_to(root)
        if "__pycache__" in rel.parts or (tops is not None and rel.parts[0] not in tops):
            continue
        digest.update(rel.as_posix().encode("utf-8") + b"\x00")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\x00")
    return digest.hexdigest()


@cache
def framework_hash() -> str:
    """Source hash of the whole ``mlops_framework`` package (the framework's own recipe)."""
    return source_tree_hash()


@cache
def fit_code_hash() -> str:
    """Source hash of the framework packages a model fit depends on (:data:`FIT_PACKAGES`)."""
    return tree_hash(Path(mlops_framework.__file__).resolve().parent, FIT_PACKAGES)


@cache
def harness_hash() -> str:
    """Source hash of the harness package."""
    return tree_hash(HARNESS_ROOT)


def json_hash(obj: Any) -> str:
    """SHA-256 of the canonical JSON of ``obj``."""
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class HarnessContext:
    """Everything a check needs; built once per CLI run (tests build small ones)."""

    store: DataStore
    config: TrainingConfig
    contract: DataContract
    serving: ServingConfig
    reports_dir: Path
    cache_dir: Path
    scenarios_dir: Path
    force: bool = False
    monitoring: MonitoringConfig | None = None
    """``configs/monitoring.yaml`` (the detection checks PR7A and PR7B need it)."""
    _features: dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)
    _memo: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def default(
        cls,
        *,
        force: bool = False,
        reports_dir: Path | None = None,
        data_dir: Path | None = None,
    ) -> HarnessContext:
        """Production configuration and the repository's ``data/`` folder (or ``data_dir``).

        ``data_dir`` holds the stored stages, the fit cache (``harness_cache``) and the
        scenario store (``scenarios``); a git worktree can point it at the main checkout.
        """
        settings = Settings()
        data = Path(data_dir) if data_dir is not None else REPO_ROOT / "data"
        return cls(
            store=DataStore.local(data),
            config=settings.training,
            contract=settings.contract,
            serving=settings.serving,
            reports_dir=reports_dir or REPO_ROOT / "reports" / "robustness",
            cache_dir=data / "harness_cache",
            scenarios_dir=data / "scenarios",
            force=force,
            monitoring=settings.monitoring,
        )

    def features(self, month: str | Month) -> pd.DataFrame:
        """Stored feature table of ``month`` (read once per context; treat as read-only)."""
        key = str(Month.parse(month))
        if key not in self._features:
            self._features[key] = load_features(self.store, key)
        return self._features[key]

    def memo(self, key: str, build: Any) -> Any:
        """Value of ``build()`` computed once per context."""
        if key not in self._memo:
            self._memo[key] = build()
        return self._memo[key]

    def lineage(self) -> dict[str, Any]:
        """Code and configuration identity recorded in every result file."""
        git = git_info()
        monitoring = {}
        if self.monitoring is not None:
            dumped = self.monitoring.model_dump(mode="json")
            monitoring = {"monitoring_config_sha256": json_hash(dumped)}
        return {
            "git_commit": git.commit,
            "git_dirty": git.dirty,
            "framework_source_sha256": framework_hash(),
            "fit_code_sha256": fit_code_hash(),
            "harness_source_sha256": harness_hash(),
            "training_config_sha256": config_hash(self.config),
            "contract_sha256": json_hash(self.contract.model_dump(mode="json")),
            **monitoring,
        }

    def identity(self) -> dict[str, str]:
        """Content hashes that decide whether a stored result is still current."""
        lineage = self.lineage()
        keys = (
            "framework_source_sha256",
            "harness_source_sha256",
            "training_config_sha256",
            "contract_sha256",
            "monitoring_config_sha256",
        )
        return {k: lineage[k] for k in keys if k in lineage}
