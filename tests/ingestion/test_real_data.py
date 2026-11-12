"""Integration tests on the real TLC files (skipped by default; run with ``-m integration``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from mlops_framework.common.config import BaseConfig
from mlops_framework.ingestion.ingest import ingest_month
from mlops_framework.ingestion.source import TripSource

pytestmark = pytest.mark.integration


def test_ingest_real_month_from_mirror(
    tlc_mirror: Path, base_config: BaseConfig, tmp_store
) -> None:
    source = TripSource(base_config.source, str(tlc_mirror))
    first = ingest_month("2023-01", source, tmp_store)
    assert first.status == "new"
    assert first.current.row_count == 68_211
    assert ingest_month("2023-01", source, tmp_store).status == "unchanged"


def test_cdn_publishes_2023_01_and_not_a_future_month(base_config: BaseConfig) -> None:
    """Needs network: HEAD requests against the TLC CloudFront distribution."""
    source = TripSource(base_config.source)
    head = source.head("2023-01")
    assert head is not None
    assert head.size == 1_427_002
    assert source.head("2099-01") is None
