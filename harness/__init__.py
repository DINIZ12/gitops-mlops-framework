"""Evaluation harness: scenario generator and preliminary robustness checks (milestone M2).

The harness is a separate root package. It is not installed with the framework and not
copied into any image, and it uses only the public Python interfaces of ``mlops_framework``
(feature library, model wrapper, training pipeline, validation pipeline, data store). The
framework therefore contains no test-only code.

Run it from the repository root with ``uv run python -m harness --help``.
"""

from __future__ import annotations

#: Reference result of the base model M0 (batch 2023-12, seed 42, Windows host).
REFERENCE_BATCH = "2023-12"
REFERENCE_SEED = 42
REFERENCE_MAE = 2.668716115371728
