"""Column names and the dtype contract of the shared feature library.

Dtype contract of a model-input frame (training and serving produce exactly this):

* categorical features (:data:`CATEGORICAL_FEATURES`): pandas string dtype
  (:data:`~mlops_framework.common.schema.STRING_DTYPE`, pandas 3 ``str``), never null;
  a missing value is the literal ``"unknown"``. Integer codes are written without a decimal
  part (``RatecodeID`` 1 -> ``"1"``; ``zone_pair`` 132 -> 236 -> ``"132_236"``).
* ``trip_distance``, ``centroid_distance``, ``passenger_count``: ``float64``; NaN = missing
  (``passenger_count`` 0 and 7-9 are recoded to NaN; ``centroid_distance`` is NaN for zones
  without geometry, 264 and 265).
* ``pickup_hour``, ``day_of_week`` (Monday = 0), ``is_weekend``, ``is_holiday``,
  ``missing_block``: ``int64``, never null.

The library is stateless: category lists, the rare-pair mapping and any other fitted state
belong to the model wrapper (:mod:`mlops_framework.model`).
"""

from __future__ import annotations

#: Bump when a feature definition or the dtype contract changes.
#: 1.0.1: centroid_distance computed as sqrt(dx*dx + dy*dy) instead of hypot (bit-identical
#: on Windows and Linux; some values change in the last binary digit on Linux).
FEATURE_SET_VERSION = "1.0.1"

#: Request fields accepted by :func:`~mlops_framework.features.build_serving_frame`.
REQUEST_FIELDS: tuple[str, ...] = (
    "pickup_datetime",
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "VendorID",
    "passenger_count",
    "RatecodeID",
    "trip_type",
)
REQUIRED_REQUEST_FIELDS: tuple[str, ...] = REQUEST_FIELDS[:5]
OPTIONAL_REQUEST_FIELDS: tuple[str, ...] = REQUEST_FIELDS[5:]

#: Model inputs of variant (a), the production model (report Section 5.5), in order.
MODEL_INPUTS_A: tuple[str, ...] = (
    "PULocationID",
    "DOLocationID",
    "zone_pair",
    "trip_distance",
    "pickup_hour",
    "hour_band",
    "day_of_week",
    "is_weekend",
    "is_holiday",
    "passenger_count",
    "RatecodeID",
    "trip_type",
    "VendorID",
    "missing_block",
)
#: Variant (b): the zone-centroid distance replaces the metered trip distance.
MODEL_INPUTS_B: tuple[str, ...] = tuple(
    "centroid_distance" if c == "trip_distance" else c for c in MODEL_INPUTS_A
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "PULocationID",
    "DOLocationID",
    "zone_pair",
    "hour_band",
    "RatecodeID",
    "trip_type",
    "VendorID",
)
#: Numeric inputs of variant (a); variant (b) swaps trip_distance for centroid_distance.
NUMERIC_FEATURES: tuple[str, ...] = tuple(
    c for c in MODEL_INPUTS_A if c not in CATEGORICAL_FEATURES
)
FLOAT_FEATURES: tuple[str, ...] = ("trip_distance", "centroid_distance", "passenger_count")
INT_FEATURES: tuple[str, ...] = (
    "pickup_hour",
    "day_of_week",
    "is_weekend",
    "is_holiday",
    "missing_block",
)

TARGET = "duration_min"
#: Evaluation slices (report SR1.6; ``training.yaml`` evaluation.slices).
SLICE_COLUMNS: tuple[str, ...] = ("pickup_borough", "hour_band")
#: Kept in the feature table for analysis and slicing; never model inputs.
ANALYSIS_COLUMNS: tuple[str, ...] = (
    "pickup_datetime",
    "release_month",
    "month",
    "pickup_borough",
    "log_trip_distance",
)
#: Column order of a feature table written by :func:`build_training_table`.
FEATURE_TABLE_COLUMNS: tuple[str, ...] = (
    *MODEL_INPUTS_A,
    "centroid_distance",
    TARGET,
    *ANALYSIS_COLUMNS,
)

UNKNOWN = "unknown"

#: Hour bands (inclusive hour ranges), report Section 1.2.2.
HOUR_BANDS: tuple[tuple[str, int, int], ...] = (
    ("night", 0, 5),
    ("morning_peak", 6, 9),
    ("midday", 10, 15),
    ("evening_peak", 16, 19),
    ("evening", 20, 23),
)

#: Fields recorded only after the trip ends; they must never be model inputs (Section 4.6).
POST_TRIP_FIELDS: tuple[str, ...] = (
    "lpep_dropoff_datetime",
    "fare_amount",
    "extra",
    "mta_tax",
    "tip_amount",
    "tolls_amount",
    "ehail_fee",
    "improvement_surcharge",
    "total_amount",
    "payment_type",
    "congestion_surcharge",
    "cbd_congestion_fee",
    TARGET,
)
