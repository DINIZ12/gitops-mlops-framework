"""Serving entry point, training/serving parity and leakage guards."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from mlops_framework.common.rules import apply_record_rules
from mlops_framework.common.schema import STRING_DTYPE, enforce_schema
from mlops_framework.features import (
    CATEGORICAL_FEATURES,
    MODEL_INPUTS_A,
    MODEL_INPUTS_B,
    NUMERIC_FEATURES,
    POST_TRIP_FIELDS,
    REQUEST_FIELDS,
    TARGET,
    build_serving_frame,
    build_training_table,
)
from mlops_framework.features.columns import FLOAT_FEATURES, INT_FEATURES
from synth import make_raw_batch

TRIP = {
    "pickup_datetime": "2024-03-04T08:15:00",
    "PULocationID": 132,
    "DOLocationID": 230,
    "trip_distance": 17.2,
    "VendorID": 2,
    "passenger_count": 1,
    "RatecodeID": 1,
    "trip_type": 1,
}


def _requests_from_raw(raw: pd.DataFrame) -> pd.DataFrame:
    """The request fields of raw trip records, with their raw (file) dtypes."""
    fields = ["lpep_pickup_datetime", *REQUEST_FIELDS[1:]]
    return raw[fields].rename(columns={"lpep_pickup_datetime": "pickup_datetime"})


# --------------------------------------------------------------------------- constants
def test_model_input_constants() -> None:
    assert len(MODEL_INPUTS_A) == 14
    assert len(set(MODEL_INPUTS_A)) == 14
    assert set(MODEL_INPUTS_B) == (set(MODEL_INPUTS_A) - {"trip_distance"}) | {"centroid_distance"}
    assert set(CATEGORICAL_FEATURES) | set(NUMERIC_FEATURES) == set(MODEL_INPUTS_A)
    assert not set(CATEGORICAL_FEATURES) & set(NUMERIC_FEATURES)


# --------------------------------------------------------------------------- serving frame
def test_single_trip() -> None:
    frame = build_serving_frame(TRIP)
    assert tuple(frame.columns) == MODEL_INPUTS_A
    row = frame.iloc[0]
    assert row["zone_pair"] == "132_230"
    assert row["pickup_hour"] == 8
    assert row["hour_band"] == "morning_peak"
    assert row["day_of_week"] == 0
    assert row["is_weekend"] == 0
    assert row["missing_block"] == 0
    assert row["passenger_count"] == 1.0


def test_dtype_contract() -> None:
    frame = build_serving_frame([TRIP, {**TRIP, "passenger_count": None}], variant="b")
    assert tuple(frame.columns) == MODEL_INPUTS_B
    for column in CATEGORICAL_FEATURES:
        assert frame[column].dtype == STRING_DTYPE, column
    for column in set(FLOAT_FEATURES) & set(MODEL_INPUTS_B):
        assert frame[column].dtype == np.dtype("float64"), column
    for column in INT_FEATURES:
        assert frame[column].dtype == np.dtype("int64"), column


def test_optional_fields_absent() -> None:
    trip = {
        k: v for k, v in TRIP.items() if k not in ("passenger_count", "RatecodeID", "trip_type")
    }
    row = build_serving_frame(trip).iloc[0]
    assert np.isnan(row["passenger_count"])
    assert row["RatecodeID"] == "unknown"
    assert row["trip_type"] == "unknown"
    assert row["missing_block"] == 1


def test_missing_block_needs_both_request_block_fields_null() -> None:
    frame = build_serving_frame(
        [
            {**TRIP, "passenger_count": None, "RatecodeID": None},
            {**TRIP, "passenger_count": None},
            {**TRIP, "RatecodeID": None},
            {**TRIP, "passenger_count": 0},  # recoded to missing, but not a raw null
        ]
    )
    assert frame["missing_block"].tolist() == [1, 0, 0, 0]
    assert frame["passenger_count"].isna().tolist() == [True, True, False, True]


def test_batch_keeps_dataframe_index_and_never_filters() -> None:
    requests = pd.DataFrame(
        [TRIP, {**TRIP, "trip_distance": 0.0}, {**TRIP, "trip_distance": 250.0}],
        index=[10, 11, 12],
    )
    frame = build_serving_frame(requests)
    assert list(frame.index) == [10, 11, 12]
    assert frame["trip_distance"].tolist() == [17.2, 0.0, 250.0]


def test_timezone_aware_pickup_is_converted_to_new_york_time() -> None:
    utc = build_serving_frame({**TRIP, "pickup_datetime": "2024-03-04T13:15:00Z"})
    as_datetime = build_serving_frame(
        {**TRIP, "pickup_datetime": datetime(2024, 3, 4, 13, 15, tzinfo=UTC)}
    )
    local = build_serving_frame(TRIP)
    pd.testing.assert_frame_equal(utc, local)
    pd.testing.assert_frame_equal(as_datetime, local)


def test_mixed_precision_and_offsets_in_one_batch() -> None:
    """Each string is parsed on its own: precision, 'Z' and offsets may differ per row."""
    strings = [
        "2024-03-04T08:15:00",  # naive, whole seconds (datetime.isoformat())
        "2024-03-04T08:15:00.500000",  # naive, fractional seconds
        "2024-03-04T13:15:00Z",  # UTC
        "2024-03-10T01:30:00-05:00",  # EST, before the DST change
        "2024-03-10T03:30:00-04:00",  # EDT, after it
        "2024-03-04T14:15:00.25+01:00",  # another offset and precision
    ]
    local = [
        datetime(2024, 3, 4, 8, 15),
        datetime(2024, 3, 4, 8, 15, 0, 500000),
        datetime(2024, 3, 4, 8, 15),
        datetime(2024, 3, 10, 1, 30),
        datetime(2024, 3, 10, 3, 30),
        datetime(2024, 3, 4, 8, 15, 0, 250000),
    ]
    for variant in ("a", "b"):
        served = build_serving_frame(
            [{**TRIP, "pickup_datetime": s} for s in strings], variant=variant
        )
        expected = build_serving_frame(
            pd.DataFrame([{**TRIP, "pickup_datetime": t} for t in local]), variant=variant
        )
        pd.testing.assert_frame_equal(served, expected)
        for one, value in zip(strings, served.itertuples(index=False), strict=True):
            single = build_serving_frame({**TRIP, "pickup_datetime": one}, variant=variant)
            assert tuple(single.iloc[0]) == tuple(value)
    assert build_serving_frame([{**TRIP, "pickup_datetime": s} for s in strings])[
        "pickup_hour"
    ].tolist() == [8, 8, 8, 1, 3, 8]


def test_unknown_and_unlisted_zones() -> None:
    frame = build_serving_frame(
        [{**TRIP, "PULocationID": 264}, {**TRIP, "DOLocationID": 265}], variant="b"
    )
    assert frame["zone_pair"].tolist() == ["264_230", "132_265"]
    assert frame["centroid_distance"].isna().all()


def test_extra_fields_are_ignored() -> None:
    with_extras = build_serving_frame({**TRIP, "fare_amount": 52.0, "total_amount": 70.0})
    pd.testing.assert_frame_equal(with_extras, build_serving_frame(TRIP))


@pytest.mark.parametrize(
    ("trip", "message"),
    [
        ({k: v for k, v in TRIP.items() if k != "PULocationID"}, "required fields"),
        ({**TRIP, "pickup_datetime": None}, "must not be missing"),
        ({**TRIP, "pickup_datetime": "not a time"}, "unparseable"),
        ({**TRIP, "RatecodeID": 1.5}, "integral"),
        ({**TRIP, "trip_distance": "far"}, "non-numeric"),
    ],
)
def test_invalid_requests(trip: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build_serving_frame(trip)


# --------------------------------------------------------------------------- parity
@pytest.mark.parametrize(("era", "null_share"), [("2023", 0.07), ("2025", 0.11), ("2026", 0.15)])
def test_training_serving_parity(era: str, null_share: float) -> None:
    month = "2024-03"
    raw = make_raw_batch(
        month,
        n=4000,
        seed=21,
        era=era,
        null_share=null_share,
        passenger_zero_share=0.01,
        passenger_high_share=0.005,
        unknown_zone_share=0.03,
        duplicate_share=0.002,
    )
    table = build_training_table(raw, month).frame
    kept = apply_record_rules(enforce_schema(raw).frame, month).index
    requests = _requests_from_raw(raw.loc[kept])

    for variant, columns in (("a", MODEL_INPUTS_A), ("b", MODEL_INPUTS_B)):
        served = build_serving_frame(requests, variant=variant).reset_index(drop=True)
        pd.testing.assert_frame_equal(served, table[list(columns)])

    # The same trips, one request at a time.
    sample = requests.iloc[:25]
    singles = pd.concat(
        [build_serving_frame(dict(r)) for r in sample.to_dict(orient="records")],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(singles, table[list(MODEL_INPUTS_A)].iloc[:25])


def test_partial_block_is_the_documented_parity_gap() -> None:
    """A record with only passenger_count and RatecodeID null (payment_type etc. present)
    is not in the joint block for training, but a request cannot tell the difference."""
    month = "2024-03"
    raw = make_raw_batch(month, n=50, seed=4, null_share=0.0)
    kept = apply_record_rules(enforce_schema(raw).frame, month).index
    raw.loc[kept[0], ["passenger_count", "RatecodeID"]] = np.nan  # nulls do not affect rules
    assert raw.loc[kept[0], ["payment_type", "congestion_surcharge"]].notna().all()

    table = build_training_table(raw, month).frame
    served = build_serving_frame(_requests_from_raw(raw.loc[kept])).reset_index(drop=True)
    assert table.loc[0, "missing_block"] == 0
    assert served.loc[0, "missing_block"] == 1
    columns = [c for c in MODEL_INPUTS_A if c != "missing_block"]
    pd.testing.assert_frame_equal(served[columns], table[columns])


# --------------------------------------------------------------------------- leakage
def test_no_post_trip_field_is_a_model_input() -> None:
    leaky = set(POST_TRIP_FIELDS) | {TARGET, "lpep_dropoff_datetime", "payment_type"}
    assert not leaky & set(MODEL_INPUTS_A)
    assert not leaky & set(MODEL_INPUTS_B)
    assert not leaky & set(REQUEST_FIELDS)


def test_model_inputs_do_not_depend_on_post_trip_values_for_a_fixed_null_pattern() -> None:
    """Changing the values of post-trip fields (null pattern kept) changes no model input.

    This holds only for a fixed null pattern: ``missing_block`` is built in training from
    the contract's joint block, which includes the post-trip fields ``payment_type`` and
    ``congestion_surcharge`` (see docs/issues/features.md). When their null pattern changes,
    ``missing_block`` may change; every other model input must stay the same.
    """
    month = "2024-03"
    raw = make_raw_batch(month, n=3000, seed=31)
    base = build_training_table(raw, month).frame

    perturbed = raw.copy()
    rng = np.random.default_rng(0)
    for column in (
        "fare_amount",
        "extra",
        "mta_tax",
        "tip_amount",
        "tolls_amount",
        "improvement_surcharge",
        "total_amount",
        "congestion_surcharge",
    ):
        values = perturbed[column]
        perturbed[column] = values + rng.uniform(1, 50, size=len(values))  # NaN stays NaN
    payment = perturbed["payment_type"]
    perturbed["payment_type"] = payment.where(payment.isna(), 5.0)
    # Shift every drop-off by +2 s. Valid synthetic trips last 1.5-59 min and the injected
    # short ones < 0.95 min, so the same rows pass the rules; only the target changes.
    perturbed["lpep_dropoff_datetime"] = perturbed["lpep_dropoff_datetime"] + pd.Timedelta(
        seconds=2
    )
    after = build_training_table(perturbed, month).frame

    pd.testing.assert_series_equal(base["pickup_datetime"], after["pickup_datetime"])
    pd.testing.assert_frame_equal(base[list(MODEL_INPUTS_A)], after[list(MODEL_INPUTS_A)])
    pd.testing.assert_frame_equal(base[list(MODEL_INPUTS_B)], after[list(MODEL_INPUTS_B)])
    np.testing.assert_allclose(after[TARGET] - base[TARGET], 2 / 60)

    # A different null pattern of the post-trip block columns: only missing_block may move.
    refilled = raw.copy()
    for column in ("payment_type", "congestion_surcharge"):
        refilled[column] = refilled[column].fillna(1)
    changed = build_training_table(refilled, month).frame
    assert (changed["missing_block"] != base["missing_block"]).any()  # the known dependency
    for inputs in (MODEL_INPUTS_A, MODEL_INPUTS_B):
        others = [c for c in inputs if c != "missing_block"]
        pd.testing.assert_frame_equal(base[others], changed[others])
