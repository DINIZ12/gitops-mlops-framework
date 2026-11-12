"""Canonical raw schema of a green-taxi batch and :func:`enforce_schema`.

The physical schema of the TLC files changes between years (ids int64 -> int32, integer
codes double -> int64, ``string`` -> ``large_string``, the all-null ``ehail_fee`` stored as
the Arrow null type, new optional columns). :func:`enforce_schema` casts every compatible
physical type to one canonical pandas dtype and reports each coercion as a schema note; an
incompatible type or a missing required column raises :class:`SchemaError`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

ColumnKind = Literal["int32", "int64", "float", "datetime", "string"]
NoteKind = Literal["coerced", "optional_column", "unknown_column"]
ProblemKind = Literal["missing_required", "incompatible_type"]

#: Canonical string dtype (pandas 3 default ``str``: PyArrow-backed, NaN as missing value).
STRING_DTYPE = pd.StringDtype(na_value=np.nan)
DATETIME_DTYPE = np.dtype("datetime64[us]")
#: Time zone of the naive TLC timestamps; aware inputs are converted to it, then made naive.
SOURCE_TIMEZONE = "America/New_York"

#: Canonical kind of every known column.
COLUMN_KINDS: dict[str, ColumnKind] = {
    "VendorID": "int32",
    "lpep_pickup_datetime": "datetime",
    "lpep_dropoff_datetime": "datetime",
    "store_and_fwd_flag": "string",
    "RatecodeID": "int64",
    "PULocationID": "int32",
    "DOLocationID": "int32",
    "passenger_count": "int64",
    "trip_distance": "float",
    "fare_amount": "float",
    "extra": "float",
    "mta_tax": "float",
    "tip_amount": "float",
    "tolls_amount": "float",
    "ehail_fee": "float",
    "improvement_surcharge": "float",
    "total_amount": "float",
    "payment_type": "int64",
    "trip_type": "int64",
    "congestion_surcharge": "float",
    "cbd_congestion_fee": "float",
    "request_source": "string",
}

#: The 20 columns of the 2023 files except the all-null ``ehail_fee``.
REQUIRED_COLUMNS: tuple[str, ...] = (
    "VendorID",
    "lpep_pickup_datetime",
    "lpep_dropoff_datetime",
    "store_and_fwd_flag",
    "RatecodeID",
    "PULocationID",
    "DOLocationID",
    "passenger_count",
    "trip_distance",
    "fare_amount",
    "extra",
    "mta_tax",
    "tip_amount",
    "tolls_amount",
    "improvement_surcharge",
    "total_amount",
    "payment_type",
    "trip_type",
    "congestion_surcharge",
)
OPTIONAL_COLUMNS: tuple[str, ...] = ("ehail_fee", "cbd_congestion_fee", "request_source")

_INT_BOUNDS = {
    "int32": (np.iinfo(np.int32).min, np.iinfo(np.int32).max),
    "int64": (np.iinfo(np.int64).min, np.iinfo(np.int64).max),
}
_NUMERIC_OBJECT_TYPES = {"integer", "floating", "mixed-integer-float"}


def canonical_dtype(kind: ColumnKind) -> object:
    """pandas dtype of a canonical column kind."""
    return {
        "int32": pd.Int32Dtype(),
        "int64": pd.Int64Dtype(),
        "float": np.dtype("float64"),
        "datetime": DATETIME_DTYPE,
        "string": STRING_DTYPE,
    }[kind]


@dataclass(frozen=True)
class SchemaNote:
    """A non-fatal schema observation (type coercion, optional or unknown column)."""

    column: str
    kind: NoteKind
    detail: str
    from_dtype: str | None = None
    to_dtype: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        return asdict(self)


@dataclass(frozen=True)
class SchemaProblem:
    """A fatal schema finding (missing required column or incompatible type)."""

    column: str
    kind: ProblemKind
    detail: str
    dtype: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        return asdict(self)


class SchemaError(Exception):
    """Raised by :func:`enforce_schema`; carries every problem and the notes found so far."""

    def __init__(self, problems: list[SchemaProblem], notes: list[SchemaNote] | None = None):
        self.problems = list(problems)
        self.notes = list(notes or [])
        super().__init__(
            "schema check failed: "
            + "; ".join(f"{p.column}: {p.kind} ({p.detail})" for p in self.problems)
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "problems": [p.to_dict() for p in self.problems],
            "notes": [n.to_dict() for n in self.notes],
        }


class SchemaResult(NamedTuple):
    """Cast frame and the schema notes produced while casting."""

    frame: pd.DataFrame
    notes: list[SchemaNote]


class _Incompatible(Exception):
    """Internal: a column cannot be cast to its canonical kind."""


def enforce_schema(
    df: pd.DataFrame,
    *,
    required: tuple[str, ...] | list[str] = REQUIRED_COLUMNS,
    optional: tuple[str, ...] | list[str] = OPTIONAL_COLUMNS,
) -> SchemaResult:
    """Cast ``df`` to the canonical schema.

    Output columns: required columns (in ``required`` order), then the optional columns
    present, then unknown columns unchanged. Missing optional columns are not added.

    Raises:
        SchemaError: a required column is missing or any known column has an
            incompatible type. All problems are collected before raising.
    """
    unknown_known = (set(required) | set(optional)) - set(COLUMN_KINDS)
    if unknown_known:
        raise ValueError(f"no canonical kind defined for columns {sorted(unknown_known)}")

    problems: list[SchemaProblem] = []
    notes: list[SchemaNote] = []
    out: dict[str, pd.Series] = {}

    for column in required:
        if column not in df.columns:
            problems.append(SchemaProblem(column, "missing_required", "required column is absent"))

    known = [c for c in (*required, *optional) if c in df.columns]
    for column in known:
        if column in optional:
            notes.append(
                SchemaNote(
                    column,
                    "optional_column",
                    "known optional column present",
                    from_dtype=str(df[column].dtype),
                )
            )
        kind = COLUMN_KINDS[column]
        series = df[column]
        try:
            cast = _cast(series, kind)
        except _Incompatible as exc:
            problems.append(
                SchemaProblem(column, "incompatible_type", str(exc), dtype=str(series.dtype))
            )
            continue
        if str(series.dtype) != str(cast.dtype):
            notes.append(
                SchemaNote(
                    column,
                    "coerced",
                    f"cast {series.dtype} -> {cast.dtype}",
                    from_dtype=str(series.dtype),
                    to_dtype=str(cast.dtype),
                )
            )
        out[column] = cast

    known_set = set(known)
    for column in df.columns:
        if column not in known_set:
            notes.append(
                SchemaNote(
                    str(column),
                    "unknown_column",
                    "column not in the contract; kept unchanged",
                    from_dtype=str(df[column].dtype),
                )
            )
            out[str(column)] = df[column]

    if problems:
        raise SchemaError(problems=problems, notes=notes)
    frame = pd.DataFrame(out, index=df.index)
    return SchemaResult(frame=frame, notes=notes)


# --------------------------------------------------------------------------- casting
def _cast(series: pd.Series, kind: ColumnKind) -> pd.Series:
    target = canonical_dtype(kind)
    if series.isna().all():
        # An all-null column (e.g. ehail_fee stored as the Arrow null type) carries no
        # values that could be incompatible.
        return pd.Series(pd.array([None] * len(series), dtype=target), index=series.index)
    if kind in ("int32", "int64"):
        return _to_int(series, kind)
    if kind == "float":
        return _to_numeric(series).astype("float64")
    if kind == "datetime":
        return _to_datetime(series)
    return _to_string(series)


def _is_text(series: pd.Series) -> bool:
    """A string dtype, or an object column whose non-null values are all strings."""
    dtype = series.dtype
    if ptypes.is_object_dtype(dtype):
        return ptypes.infer_dtype(series, skipna=True) == "string"
    return ptypes.is_string_dtype(dtype)


def _to_numeric(series: pd.Series) -> pd.Series:
    """Numeric view of ``series`` (float64 or integer); text and booleans are rejected."""
    dtype = series.dtype
    if ptypes.is_bool_dtype(dtype):
        raise _Incompatible("boolean values in a numeric column")
    if ptypes.is_numeric_dtype(dtype):
        return series
    if (
        ptypes.is_object_dtype(dtype)
        and ptypes.infer_dtype(series, skipna=True) in _NUMERIC_OBJECT_TYPES
    ):
        return pd.to_numeric(series)
    raise _Incompatible(f"non-numeric values in a numeric column (dtype {dtype})")


def _to_int(series: pd.Series, kind: Literal["int32", "int64"]) -> pd.Series:
    numeric = _to_numeric(series)
    values = numeric.to_numpy(dtype="float64", na_value=np.nan)
    present = values[~np.isnan(values)]
    if not np.isfinite(present).all() or not np.equal(np.floor(present), present).all():
        raise _Incompatible("non-integral values in an integer code column")
    low, high = _INT_BOUNDS[kind]
    if present.size and (present.min() < low or present.max() > high):
        raise _Incompatible(f"values outside the {kind} range")
    return numeric.astype(canonical_dtype(kind))


def _to_datetime(series: pd.Series) -> pd.Series:
    dtype = series.dtype
    if isinstance(dtype, pd.DatetimeTZDtype):
        return series.dt.tz_convert(SOURCE_TIMEZONE).dt.tz_localize(None).astype(DATETIME_DTYPE)
    if isinstance(dtype, pd.ArrowDtype) and ptypes.is_datetime64_any_dtype(dtype):
        if getattr(dtype.pyarrow_dtype, "tz", None):
            converted = series.dt.tz_convert(SOURCE_TIMEZONE).dt.tz_localize(None)
            return converted.astype(DATETIME_DTYPE)
        return series.astype(DATETIME_DTYPE)
    if ptypes.is_datetime64_dtype(dtype):
        return series.astype(DATETIME_DTYPE)
    if _is_text(series):
        try:
            parsed = pd.to_datetime(series, format="ISO8601")
        except (ValueError, TypeError) as exc:
            raise _Incompatible(f"text that does not parse as timestamps ({exc})") from exc
        if isinstance(parsed.dtype, pd.DatetimeTZDtype):
            parsed = parsed.dt.tz_convert(SOURCE_TIMEZONE).dt.tz_localize(None)
        return parsed.astype(DATETIME_DTYPE)
    raise _Incompatible(f"dtype {dtype} is not a timestamp")


def _to_string(series: pd.Series) -> pd.Series:
    dtype = series.dtype
    if _is_text(series):
        return series.astype(STRING_DTYPE)
    raise _Incompatible(f"dtype {dtype} is not text")
