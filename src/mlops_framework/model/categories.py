"""Fitted category state: category lists and the rare zone-pair mapping (report Section 5.5).

The state is fitted on a training window and stored with the model, so that training
evaluation and serving map categories with identical code:

* every categorical feature keeps the sorted list of the values seen in the window;
* zone pairs with fewer than ``rare_pair_min_count`` trips in the window are merged into
  the category ``"rare"``; at prediction time an unseen or rare pair becomes ``"rare"``;
* an unseen value of any other categorical feature (an unseen zone id or code) becomes
  missing, which LightGBM handles as its missing-value branch.

:meth:`CategoryState.transform` returns the frame LightGBM consumes: pandas ``category``
columns with the fitted, fixed category order (so category codes are identical in training
and serving) and ``float64`` numeric columns. The module needs only pandas and numpy.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

RARE = "rare"
UNKNOWN = "unknown"
STATE_FORMAT_VERSION = 1


def natural_key(value: str) -> tuple[int, int | float, str]:
    """Sort key placing integer-like strings first in numeric order, then other strings."""
    try:
        number = int(value)
    except ValueError:
        return (1, 0, value)
    return (0, number, value)


def _sorted_categories(values: Iterable[str]) -> list[str]:
    return sorted({str(v) for v in values}, key=natural_key)


def as_category_strings(series: pd.Series) -> pd.Series:
    """Values of a categorical input as strings; nulls become ``"unknown"``.

    Accepts the feature library's ``str`` dtype as well as what arrives after a JSON
    round-trip or MLflow schema enforcement: ``object``, ``category`` or integer/float
    codes (an integral float ``132.0`` becomes ``"132"``).
    """
    if isinstance(series.dtype, pd.CategoricalDtype):
        series = series.astype(object)
    if pd.api.types.is_bool_dtype(series.dtype):
        series = series.astype("int64")
    if pd.api.types.is_numeric_dtype(series.dtype):
        numeric = pd.to_numeric(series)
        integral = numeric.dropna()
        if not np.all(np.isclose(integral.to_numpy(dtype="float64") % 1, 0)):
            raise ValueError(f"{series.name}: non-integral numeric category codes")
        out = numeric.astype("Int64").astype("str")
        return out.where(numeric.notna(), UNKNOWN)

    def to_text(value: Any) -> str:
        if value is None or (isinstance(value, float) and math.isnan(value)) or value is pd.NA:
            return UNKNOWN
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)

    return pd.Series([to_text(v) for v in series.tolist()], index=series.index, dtype="str")


@dataclass(frozen=True)
class CategoryState:
    """Category lists per categorical feature, fitted on a training window."""

    categories: dict[str, list[str]]
    pair_column: str = "zone_pair"
    rare_pair_min_count: int = 30
    rare_label: str = RARE
    n_rows: int = 0
    n_pairs_seen: int = 0
    n_rare_pairs: int = 0
    rare_rows: int = 0
    _lookup: dict[str, frozenset[str]] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        lookup = {name: frozenset(values) for name, values in self.categories.items()}
        object.__setattr__(self, "_lookup", lookup)

    # ------------------------------------------------------------------ fitting
    @classmethod
    def fit(
        cls,
        frame: pd.DataFrame,
        categorical_features: Sequence[str],
        *,
        pair_column: str = "zone_pair",
        rare_pair_min_count: int = 30,
    ) -> CategoryState:
        """Fit the category lists on ``frame`` (the training rows only)."""
        if rare_pair_min_count < 1:
            raise ValueError("rare_pair_min_count must be >= 1")
        missing = [c for c in categorical_features if c not in frame.columns]
        if missing:
            raise ValueError(f"frame lacks categorical features {missing}")
        categories: dict[str, list[str]] = {}
        n_pairs = n_rare = rare_rows = 0
        for name in categorical_features:
            values = as_category_strings(frame[name])
            if name == pair_column:
                counts = values.value_counts()
                kept = counts[counts >= rare_pair_min_count].index
                n_pairs = len(counts)
                n_rare = int((counts < rare_pair_min_count).sum())
                rare_rows = int(counts[counts < rare_pair_min_count].sum())
                categories[name] = [*_sorted_categories(kept), RARE]
            else:
                categories[name] = _sorted_categories(values.unique())
        return cls(
            categories=categories,
            pair_column=pair_column,
            rare_pair_min_count=rare_pair_min_count,
            n_rows=len(frame),
            n_pairs_seen=n_pairs,
            n_rare_pairs=n_rare,
            rare_rows=rare_rows,
        )

    @property
    def categorical_features(self) -> list[str]:
        """Names of the categorical features, in fitted order."""
        return list(self.categories)

    # ------------------------------------------------------------------ transform
    def transform(self, frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
        """Model-input frame for LightGBM, with ``columns`` in the given order.

        Categorical columns get the fitted categories (unseen/rare pair -> ``"rare"``,
        other unseen value -> missing); every other column is cast to ``float64``.
        Extra columns of ``frame`` are ignored; the index is kept.

        Raises:
            ValueError: a column is missing, or a numeric column is not numeric.
        """
        missing = [c for c in columns if c not in frame.columns]
        if missing:
            raise ValueError(f"model input lacks columns {missing}")
        out: dict[str, pd.Series] = {}
        for name in columns:
            if name in self.categories:
                out[name] = self._categorical(name, frame[name])
            else:
                out[name] = _float_column(frame[name])
        return pd.DataFrame(out, index=frame.index)

    def _categorical(self, name: str, column: pd.Series) -> pd.Series:
        values = as_category_strings(column)
        allowed = self._lookup[name]
        known = values.isin(allowed)
        if name == self.pair_column:
            values = values.where(known, self.rare_label)
        else:
            values = values.where(known, None)
        dtype = pd.CategoricalDtype(categories=self.categories[name], ordered=False)
        return pd.Series(pd.Categorical(values, dtype=dtype), index=column.index, name=name)

    def unseen_counts(self, frame: pd.DataFrame) -> dict[str, int]:
        """Rows per categorical feature whose value was not fitted (pairs: unseen or rare)."""
        counts = {}
        for name in self.categories:
            if name in frame.columns:
                values = as_category_strings(frame[name])
                counts[name] = int((~values.isin(self._lookup[name])).sum())
        return counts

    # ------------------------------------------------------------------ serialisation
    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation (deterministic ordering)."""
        return {
            "format_version": STATE_FORMAT_VERSION,
            "pair_column": self.pair_column,
            "rare_pair_min_count": self.rare_pair_min_count,
            "rare_label": self.rare_label,
            "n_rows": self.n_rows,
            "n_pairs_seen": self.n_pairs_seen,
            "n_rare_pairs": self.n_rare_pairs,
            "rare_rows": self.rare_rows,
            "categories": {name: list(values) for name, values in self.categories.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CategoryState:
        """Inverse of :meth:`to_dict`."""
        version = data.get("format_version")
        if version != STATE_FORMAT_VERSION:
            raise ValueError(f"unsupported category-state format {version!r}")
        return cls(
            categories={str(k): [str(v) for v in vs] for k, vs in data["categories"].items()},
            pair_column=str(data["pair_column"]),
            rare_pair_min_count=int(data["rare_pair_min_count"]),
            rare_label=str(data["rare_label"]),
            n_rows=int(data.get("n_rows", 0)),
            n_pairs_seen=int(data.get("n_pairs_seen", 0)),
            n_rare_pairs=int(data.get("n_rare_pairs", 0)),
            rare_rows=int(data.get("rare_rows", 0)),
        )


def _float_column(column: pd.Series) -> pd.Series:
    if isinstance(column.dtype, pd.CategoricalDtype):
        column = column.astype(object)
    try:
        numeric = pd.to_numeric(column)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{column.name}: non-numeric values ({exc})") from exc
    return pd.Series(
        numeric.to_numpy(dtype="float64", na_value=np.nan), index=column.index, name=column.name
    )
