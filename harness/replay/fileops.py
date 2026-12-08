"""File replace of the replay outputs, tried again while Windows holds the target open."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger("harness.replay")

RETRY_INTERVAL_S = 0.1
RETRY_LIMIT_S = 5.0


def replace_file(
    src: Path,
    dst: Path,
    *,
    sleep: Callable[[float], None] = time.sleep,
    interval_s: float = RETRY_INTERVAL_S,
    limit_s: float = RETRY_LIMIT_S,
) -> None:
    """``os.replace(src, dst)``; on ``PermissionError`` tried again every ``interval_s``.

    On Windows another program (an editor, a virus scanner, an indexer) can hold ``dst``
    open for a moment, and the replace then fails with ``WinError 5``. The replace is tried
    again until ``limit_s`` seconds of waiting have passed; then the last error is raised.
    Other errors are raised at once.
    """
    retries = round(limit_s / interval_s)  # waits of interval_s; 50 for 5 s in total
    tries = 0
    while True:
        tries += 1
        try:
            os.replace(src, dst)
        except PermissionError:
            if tries > retries:
                log.warning("replace of %s failed after %d tries", dst, tries)
                raise
            sleep(interval_s)
            continue
        if tries > 1:
            log.warning("replace of %s needed %d tries", dst, tries)
        return
