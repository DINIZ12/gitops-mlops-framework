"""Model code stored INSIDE a faulty model version (code-based logging, MLflow 3.18).

``harness faults register`` logs this file with ``mlflow.pyfunc.log_model(python_model=<path>)``.
MLflow copies the file into the model folder and executes it when the model is loaded, so a
process that cannot import ``harness`` (the model API image) still loads the version. The file
therefore imports only the standard library, ``mlflow`` and ``mlops_framework.model``. The kind
and the delay come from the model configuration stored with the model (``model_config``).
"""

import time

import mlflow.models

from mlops_framework.model.pyfunc import DurationModel


class FaultInjectedError(RuntimeError):
    """Raised by a ``failing`` version on every prediction."""


class FaultyDurationModel(DurationModel):
    """The real duration model with an injected fault in ``predict``."""

    def predict(self, context, model_input, params=None):
        config = getattr(context, "model_config", None) or {}
        kind = config.get("fault_kind", "failing")
        if kind == "failing":
            raise FaultInjectedError("injected fault: this model version fails every prediction")
        time.sleep(float(config.get("fault_delay_ms", 0)) / 1000.0)
        return super().predict(context, model_input, params)


mlflow.models.set_model(FaultyDurationModel())
