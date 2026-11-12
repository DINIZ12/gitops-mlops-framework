"""``DurationModel``: the custom MLflow pyfunc model shared by training and serving.

Logged with three artefacts (``booster``, ``category_state``, ``feature_spec``; see
:mod:`mlops_framework.model.predictor`). The class holds no state when it is pickled; the
booster is loaded in :meth:`DurationModel.load_context`. Needs ``mlflow.pyfunc``
(mlflow-skinny is enough) and lightgbm.
"""

from __future__ import annotations

import os
from typing import Any

import mlflow.pyfunc
import numpy as np
import pandas as pd

from mlops_framework.model.predictor import DurationPredictor

#: Threads LightGBM may use for a prediction call inside the pyfunc model.
NUM_THREADS_ENV = "MLOPS_MODEL_NUM_THREADS"


class DurationModel(mlflow.pyfunc.PythonModel):
    """Trip-duration model: category mapping, then LightGBM; raw minutes out (no clip)."""

    def __init__(self) -> None:
        self._predictor: DurationPredictor | None = None

    def load_context(self, context: Any) -> None:
        """Load the booster, category state and feature spec from the model artefacts."""
        artifacts = context.artifacts
        self._predictor = DurationPredictor.from_files(
            artifacts["booster"],
            artifacts["category_state"],
            artifacts["feature_spec"],
            num_threads=int(os.environ.get(NUM_THREADS_ENV, "1")),
        )

    @property
    def predictor(self) -> DurationPredictor:
        """The loaded predictor (after :meth:`load_context`)."""
        if self._predictor is None:
            raise RuntimeError("DurationModel used before load_context()")
        return self._predictor

    def predict(
        self, context: Any, model_input: pd.DataFrame, params: dict[str, Any] | None = None
    ) -> np.ndarray:
        """Raw predicted minutes (``float64``) for the model-input rows of ``model_input``.

        Column order does not matter and extra columns are ignored.
        """
        frame = model_input if isinstance(model_input, pd.DataFrame) else pd.DataFrame(model_input)
        return self.predictor.predict(frame)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_predictor"] = None
        return state
