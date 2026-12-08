"""Model class stored INSIDE a faulty model version (MLflow 3.18).

``harness faults register`` logs an INSTANCE of ``FaultyDurationModel`` with
``mlflow.pyfunc.log_model(python_model=<instance>)``, the way the framework logs its own
``DurationModel``. Before logging, this module is registered with cloudpickle "by value", so the
class itself travels inside ``python_model.pkl`` and a process that cannot import ``harness``
(the model API image) still loads the version; ``mlops_framework.model`` is pickled by reference,
as in every framework version. (Code-based logging, ``python_model=<path>``, was given up: MLflow
stores the absolute path of the file and a Linux process cannot resolve a path written on
Windows; docs/issues/cluster.md.) The file therefore imports only the standard library and
``mlops_framework.model``.
"""

import time

from mlops_framework.model.pyfunc import DurationModel


class FaultInjectedError(RuntimeError):
    """Raised by a ``failing`` version on every prediction."""


class FaultyDurationModel(DurationModel):
    """The real duration model with an injected fault in ``predict``.

    ``kind`` is ``failing`` (every prediction raises) or ``slow`` (each prediction waits
    ``delay_ms`` first, then answers like the source version).
    """

    def __init__(self, kind: str = "failing", delay_ms: float = 0.0) -> None:
        super().__init__()
        self.fault_kind = kind
        self.fault_delay_ms = float(delay_ms)

    def predict(self, context, model_input, params=None):
        if self.fault_kind == "failing":
            raise FaultInjectedError("injected fault: this model version fails every prediction")
        time.sleep(self.fault_delay_ms / 1000.0)
        return super().predict(context, model_input, params)
