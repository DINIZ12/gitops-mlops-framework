"""Logging setup shared by the CLI, pipelines and services."""

from __future__ import annotations

import logging
import os

LOG_LEVEL_ENV = "MLOPS_LOG_LEVEL"
_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def setup_logging(level: str | int | None = None) -> None:
    """Configure the root logger once (level from argument, ``$MLOPS_LOG_LEVEL`` or INFO)."""
    resolved = level if level is not None else os.environ.get(LOG_LEVEL_ENV, "INFO")
    if isinstance(resolved, str):
        resolved = resolved.upper()
    logging.basicConfig(level=resolved, format=_FORMAT, force=True)


def get_logger(name: str) -> logging.Logger:
    """Module logger (``get_logger(__name__)``)."""
    return logging.getLogger(name)
