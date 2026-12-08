"""Each constant of ``dags/pipeline_constants.py`` that mirrors a framework value equals it."""

from __future__ import annotations

import importlib
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

from mlops_framework.common.config import Settings
from mlops_framework.common.months import Month
from mlops_framework.ingestion.source import TripSource

DAGS = Path(__file__).resolve().parents[2] / "dags"


def _load() -> ModuleType:
    if str(DAGS) not in sys.path:
        sys.path.insert(0, str(DAGS))
    return importlib.import_module("pipeline_constants")


pc = _load()


@pytest.fixture(scope="module")
def settings(config_dir: Path) -> Settings:
    return Settings(config_dir)


def test_source_constants(settings: Settings) -> None:
    source = settings.base.source
    assert source.base_url == pc.TLC_BASE_URL
    assert source.trip_data_path == pc.TRIP_DATA_PATH
    # the address the DAG asks for is the one the ingest pod downloads
    src = TripSource(source, pc.CLUSTER_MIRROR_URL)
    assert src.url("2024-01") == (
        f"{pc.CLUSTER_MIRROR_URL}/{pc.TRIP_DATA_PATH.format(month='2024-01')}"
    )


def test_training_and_promotion_defaults(settings: Settings) -> None:
    assert settings.training.seed == pc.DEFAULT_SEED
    assert settings.promotion.mode == pc.DEFAULT_PROMOTION_MODE
    assert set(pc.PROMOTION_MODES) == {"auto", "manual"}
    timeouts = settings.promotion.merge_timeout_seconds
    assert {"auto": timeouts.auto, "manual": timeouts.manual} == pc.MERGE_TIMEOUT_S
    assert settings.promotion.rollout.timeout_seconds == pc.ROLLOUT_TIMEOUT_S


def test_decisions_mirror_the_decide_module() -> None:
    source = (
        Path(__file__).resolve().parents[2] / "src/mlops_framework/training/decide.py"
    ).read_text(encoding="utf-8")
    found = set(re.findall(r"\"(retrain|skip)\"", source))
    assert set(pc.DECISIONS) == found == {"retrain", "skip"}


@pytest.mark.parametrize(
    "text", ["2024-01", "2023-12", "1999-09", "2024-13", "2024-00", "2024-1", "202401", "x"]
)
def test_month_pattern_matches_month_parse(text: str) -> None:
    try:
        Month.parse(text)
        framework = True
    except ValueError:
        framework = False
    assert bool(pc.MONTH_RE.fullmatch(text)) is framework


def test_cluster_mirror_is_the_bucket_of_publish_mirror() -> None:
    script = (Path(__file__).resolve().parents[2] / "scripts/publish_mirror.py").read_text(
        encoding="utf-8"
    )
    assert pc.CLUSTER_MIRROR_URL in script
    assert pc.CLUSTER_MIRROR_URL.endswith("/" + "tlc-mirror")
