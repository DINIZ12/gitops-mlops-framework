"""Compute-cost tracking for training runs (FR14, SR1.8, PR12).

:class:`CostTracker` is a context manager that records

* wall time (``time.perf_counter``) and process CPU time (user + system of this process,
  all threads, from ``psutil``);
* peak resident memory: sampled every ``sample_interval_s`` seconds by a background thread
  (``peak_rss_mb``, the peak inside the block), plus the OS peak counter of the process
  (``process_peak_rss_mb``: ``peak_wset`` on Windows, ``ru_maxrss`` elsewhere), which covers
  the whole process lifetime and is an upper bound;
* estimated energy with CodeCarbon's ``OfflineEmissionsTracker`` (no network). If CodeCarbon
  is disabled or cannot measure, ``energy_kwh`` is ``None`` and ``energy_error`` says why.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from types import TracebackType
from typing import Any

import psutil

#: ISO 3166-1 alpha-3 code of the machine's country for CodeCarbon's carbon intensity.
#: Energy (kWh) does not depend on it; only the CO2 estimate does.
DEFAULT_COUNTRY_ISO = "TUR"
COUNTRY_ENV = "MLOPS_CODECARBON_COUNTRY"
_MB = 1024 * 1024


@dataclass
class CostReport:
    """Cost of one tracked block (JSON-serialisable via :meth:`to_dict`)."""

    wall_time_s: float | None = None
    cpu_time_s: float | None = None
    cpu_utilisation: float | None = None
    peak_rss_mb: float | None = None
    process_peak_rss_mb: float | None = None
    rss_method: str = ""
    energy_kwh: float | None = None
    emissions_kg_co2eq: float | None = None
    energy_detail: dict[str, Any] = field(default_factory=dict)
    energy_error: str | None = None
    country_iso_code: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def metrics(self, prefix: str = "cost_") -> dict[str, float]:
        """Numeric fields for MLflow (``None`` values are left out)."""
        values = {
            "wall_time_s": self.wall_time_s,
            "cpu_time_s": self.cpu_time_s,
            "peak_rss_mb": self.peak_rss_mb,
            "process_peak_rss_mb": self.process_peak_rss_mb,
            "energy_kwh": self.energy_kwh,
            "emissions_kg_co2eq": self.emissions_kg_co2eq,
        }
        return {f"{prefix}{k}": float(v) for k, v in values.items() if v is not None}


def resolve_country(configured: str | None = None) -> str:
    """Country for CodeCarbon: ``$MLOPS_CODECARBON_COUNTRY`` if set, else ``configured``.

    Falls back to :data:`DEFAULT_COUNTRY_ISO` when neither is given.
    """
    return os.environ.get(COUNTRY_ENV) or configured or DEFAULT_COUNTRY_ISO


def _os_peak_rss_mb(process: psutil.Process) -> float | None:
    info = process.memory_info()
    peak = getattr(info, "peak_wset", None)
    if peak is not None:
        return peak / _MB
    if sys.platform != "win32":
        import resource

        maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return maxrss / _MB if sys.platform == "darwin" else maxrss / 1024
    return None


class CostTracker:
    """Context manager measuring wall/CPU time, peak RSS and (optionally) energy."""

    def __init__(
        self,
        *,
        energy: bool = True,
        country_iso_code: str | None = None,
        sample_interval_s: float = 0.1,
        measure_power_secs: float = 5.0,
    ) -> None:
        self.energy = energy
        self.country_iso_code = resolve_country(country_iso_code)
        self.sample_interval_s = sample_interval_s
        self.measure_power_secs = measure_power_secs
        self.report = CostReport(country_iso_code=self.country_iso_code)
        self._process = psutil.Process()
        self._stop = threading.Event()
        self._peak_rss = 0
        self._thread: threading.Thread | None = None
        self._tracker: Any = None
        self._wall0 = 0.0
        self._cpu0 = 0.0

    def _cpu_seconds(self) -> float:
        times = self._process.cpu_times()
        return float(times.user + times.system)

    def _sample(self) -> None:
        while not self._stop.is_set():
            self._peak_rss = max(self._peak_rss, self._process.memory_info().rss)
            self._stop.wait(self.sample_interval_s)

    def _start_energy(self) -> None:
        if not self.energy:
            self.report.energy_error = "energy tracking disabled"
            return
        try:
            from codecarbon import OfflineEmissionsTracker

            logging.getLogger("codecarbon").setLevel(logging.ERROR)
            self._tracker = OfflineEmissionsTracker(
                country_iso_code=self.country_iso_code,
                save_to_file=False,
                log_level="error",
                tracking_mode="process",
                measure_power_secs=self.measure_power_secs,
            )
            self._tracker.start()
        except Exception as exc:  # CodeCarbon raises many types; record and continue.
            self._tracker = None
            self.report.energy_error = f"CodeCarbon could not start: {type(exc).__name__}: {exc}"

    def _stop_energy(self) -> None:
        if self._tracker is None:
            return
        try:
            emissions = self._tracker.stop()
            data = self._tracker.final_emissions_data
        except Exception as exc:
            self.report.energy_error = f"CodeCarbon could not stop: {type(exc).__name__}: {exc}"
            return
        if data is None or data.energy_consumed is None:
            self.report.energy_error = "CodeCarbon returned no energy data"
            return
        self.report.energy_kwh = float(data.energy_consumed)
        self.report.emissions_kg_co2eq = None if emissions is None else float(emissions)
        self.report.energy_detail = {
            "codecarbon_version": _codecarbon_version(),
            "tracking_mode": getattr(data, "tracking_mode", None),
            "cpu_energy_kwh": getattr(data, "cpu_energy", None),
            "ram_energy_kwh": getattr(data, "ram_energy", None),
            "gpu_energy_kwh": getattr(data, "gpu_energy", None),
            "cpu_power_w": getattr(data, "cpu_power", None),
            "ram_power_w": getattr(data, "ram_power", None),
            "gpu_power_w": getattr(data, "gpu_power", None),
            "cpu_model": getattr(data, "cpu_model", None),
            "gpu_model": getattr(data, "gpu_model", None),
            "cpu_measurement": _cpu_measurement_mode(self._tracker),
            "duration_s": getattr(data, "duration", None),
            "pue": getattr(data, "pue", None),
        }

    def __enter__(self) -> CostTracker:
        self._start_energy()
        self._peak_rss = self._process.memory_info().rss
        self._thread = threading.Thread(target=self._sample, name="cost-rss", daemon=True)
        self._thread.start()
        self._wall0 = time.perf_counter()
        self._cpu0 = self._cpu_seconds()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        wall = time.perf_counter() - self._wall0
        cpu = self._cpu_seconds() - self._cpu0
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._peak_rss = max(self._peak_rss, self._process.memory_info().rss)
        self._stop_energy()
        self.report.wall_time_s = wall
        self.report.cpu_time_s = cpu
        self.report.cpu_utilisation = cpu / wall if wall > 0 else None
        self.report.peak_rss_mb = self._peak_rss / _MB
        self.report.process_peak_rss_mb = _os_peak_rss_mb(self._process)
        self.report.rss_method = (
            f"sampled RSS every {self.sample_interval_s}s in a background thread (peak_rss_mb); "
            "OS peak counter for the process lifetime (process_peak_rss_mb)"
        )


def _codecarbon_version() -> str | None:
    try:
        from importlib.metadata import version

        return version("codecarbon")
    except Exception:
        return None


def _cpu_measurement_mode(tracker: Any) -> str | None:
    """How CodeCarbon measured the CPU (e.g. RAPL, Windows EMI, TDP constant)."""
    for hardware in getattr(tracker, "_hardware", []) or []:
        if type(hardware).__name__ == "CPU":
            mode = getattr(hardware, "_mode", None)
            return None if mode is None else str(mode)
    return None
