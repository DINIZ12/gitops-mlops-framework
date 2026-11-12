"""Model wrapper shared by training and serving (report Sections 5.5, brief section 7).

Imports with pandas and numpy only; :class:`DurationModel` (needs ``mlflow.pyfunc``) is
loaded on first access, and LightGBM only when a booster is loaded.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mlops_framework.model.categories import RARE, CategoryState, as_category_strings
from mlops_framework.model.predictor import (
    ARTIFACT_FILES,
    BOOSTER_FILE,
    CATEGORY_STATE_FILE,
    FEATURE_SPEC_FILE,
    DurationPredictor,
)
from mlops_framework.model.spec import (
    FeatureSpec,
    Variant,
    column_type,
    input_example,
    model_inputs,
    model_signature,
)

if TYPE_CHECKING:
    from mlops_framework.model.pyfunc import DurationModel

__all__ = [
    "ARTIFACT_FILES",
    "BOOSTER_FILE",
    "CATEGORY_STATE_FILE",
    "FEATURE_SPEC_FILE",
    "RARE",
    "CategoryState",
    "DurationModel",
    "DurationPredictor",
    "FeatureSpec",
    "Variant",
    "as_category_strings",
    "column_type",
    "input_example",
    "model_inputs",
    "model_signature",
]


def __getattr__(name: str) -> Any:
    if name == "DurationModel":
        from mlops_framework.model.pyfunc import DurationModel

        return DurationModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
