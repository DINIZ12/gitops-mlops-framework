"""Monitoring: reference data, prediction log, daily drift, monthly performance (M3 brief 3.2-3.5).

Import the submodules directly (``mlops_framework.monitoring.drift`` etc.); this package module
stays light so that ``mlops --help`` imports neither SciPy, MLflow nor the Prometheus client.
``stats`` imports only NumPy and SciPy, because the Evidently check loads it by file path.
"""
