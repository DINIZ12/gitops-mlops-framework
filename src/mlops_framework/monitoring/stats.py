"""Drift statistics of report Eqs. (9)-(10), computed as Evidently 0.7.23 computes them.

This module imports only NumPy and SciPy (and the standard library). The Evidently check
(``scripts/check_drift_reference.py``) loads it by file path in an environment without the
framework, so it must not import ``mlops_framework`` or pandas.

Matched Evidently 0.7.23 code (``evidently/legacy/calculations/``):

* ``data_drift.py::get_one_column_drift``: before a statistic is computed, ``-inf`` and
  ``+inf`` are replaced by a missing value and every missing value is dropped, on each side
  separately (``replace([-np.inf, np.inf], np.nan).dropna()``). An empty side is an error.
* ``stattests/wasserstein_distance_norm.py::_wasserstein_distance_norm`` ("Wasserstein
  distance (normed)"): ``scipy.stats.wasserstein_distance(reference, current)`` divided by
  ``max(np.std(reference), 0.001)``; ``np.std`` is the population standard deviation
  (``ddof=0``) of the cleaned reference sample.
* ``stattests/jensenshannon.py::_jensenshannon`` ("Jensen-Shannon distance") with
  ``stattests/utils.py::get_binned_data(..., feel_zeroes=False)`` on the categorical path:
  the categories are the union of the distinct non-missing values of both samples; each
  side's vector holds ``count(category) / len(side)`` (0 for a category absent on that side,
  no smoothing); the score is ``scipy.spatial.distance.jensenshannon(p, q, base=None)``, i.e.
  natural logarithm, so it lies in ``[0, sqrt(ln 2)]``.

Evidently's automatic choice for a reference of more than 1,000 rows
(``stattests/registry.py::_get_default_stattest``) uses these two statistics for categorical
columns and for numerical columns with more than five distinct values. This framework always
uses the statistic of the configured kind (``configs/monitoring.yaml``); it does not switch a
numerical column with five or fewer distinct values to Jensen-Shannon.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Hashable, Iterable
from typing import Any, Literal

import numpy as np
from scipy import stats
from scipy.spatial import distance

Kind = Literal["categorical", "numerical"]

#: Lower bound of the norm of the Wasserstein distance (Evidently: ``max(std, 0.001)``).
NORM_FLOOR = 0.001
#: Statistic name per feature kind, as written into drift reports.
STATISTICS: dict[str, str] = {
    "numerical": "wasserstein_distance_normed",
    "categorical": "jensen_shannon_distance",
}
#: Evidently's display names of the same statistics (for the reference check).
EVIDENTLY_NAMES: dict[str, str] = {
    "numerical": "Wasserstein distance (normed)",
    "categorical": "Jensen-Shannon distance",
}


class EmptySampleError(ValueError):
    """A sample has no usable value after missing and infinite values are removed."""


def clean_numerical(values: Iterable[Any]) -> np.ndarray:
    """Finite values of ``values`` as ``float64`` (missing, ``nan`` and ``+-inf`` dropped)."""
    if isinstance(values, np.ndarray) and values.dtype.kind in "fiub":
        array = values.astype("float64").ravel()
    else:
        array = np.asarray([np.nan if _is_missing(v) else v for v in values], dtype="float64")
    return array[np.isfinite(array)]


def clean_categorical(values: Iterable[Any]) -> list[Hashable]:
    """Values of ``values`` without missing ones (``None``, ``nan``, ``pd.NA``, ``+-inf``)."""
    return [v for v in values if not _is_missing(v)]


def _is_missing(value: Any) -> bool:
    if value is None or type(value).__name__ in {"NAType", "NaTType"}:
        return True
    if isinstance(value, float | np.floating):
        return not math.isfinite(float(value))
    return False


def wasserstein_normed(reference: Iterable[Any], current: Iterable[Any]) -> float:
    """First Wasserstein distance divided by ``max(std(reference), 0.001)`` (Eq. 9).

    Raises:
        EmptySampleError: a side has no finite value.
    """
    ref = clean_numerical(reference)
    cur = clean_numerical(current)
    _require_values(ref.size, cur.size)
    norm = max(float(np.std(ref)), NORM_FLOOR)
    return float(stats.wasserstein_distance(ref, cur) / norm)


def category_frequencies(
    reference: Iterable[Any], current: Iterable[Any]
) -> tuple[list[Hashable], np.ndarray, np.ndarray]:
    """Categories (union of both sides) and the share of each on either side.

    Shares are ``count / n`` of the cleaned side; a category absent on one side has share 0
    there. The categories are sorted (by type name, then text) for a fixed summation order.

    Raises:
        EmptySampleError: a side has no non-missing value.
    """
    ref = clean_categorical(reference)
    cur = clean_categorical(current)
    _require_values(len(ref), len(cur))
    ref_counts, cur_counts = Counter(ref), Counter(cur)
    keys = sorted(set(ref_counts) | set(cur_counts), key=lambda k: (type(k).__name__, str(k)))
    p = np.array([ref_counts.get(k, 0) / len(ref) for k in keys], dtype="float64")
    q = np.array([cur_counts.get(k, 0) / len(cur) for k in keys], dtype="float64")
    return keys, p, q


def jensen_shannon(reference: Iterable[Any], current: Iterable[Any]) -> float:
    """Jensen-Shannon distance (natural logarithm) of the category shares (Eq. 10).

    Raises:
        EmptySampleError: a side has no non-missing value.
    """
    _, p, q = category_frequencies(reference, current)
    return float(distance.jensenshannon(p, q, base=None))


def drift_score(kind: Kind, reference: Iterable[Any], current: Iterable[Any]) -> float:
    """The score of the statistic for ``kind`` (see :data:`STATISTICS`)."""
    if kind == "numerical":
        return wasserstein_normed(reference, current)
    if kind == "categorical":
        return jensen_shannon(reference, current)
    raise ValueError(f"unknown feature kind {kind!r}")


def _require_values(n_reference: int, n_current: int) -> None:
    if n_reference == 0:
        raise EmptySampleError("the reference sample has no usable value")
    if n_current == 0:
        raise EmptySampleError("the current sample has no usable value")
