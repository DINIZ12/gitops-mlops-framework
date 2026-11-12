"""Category state: fitting, rare and unseen handling, JSON round-trip, determinism."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from mlops_framework.features import CATEGORICAL_FEATURES, MODEL_INPUTS_A
from mlops_framework.model import RARE, CategoryState, as_category_strings
from mlops_framework.model.categories import natural_key


def _frame(pairs: list[str], pu: list[str] | None = None) -> pd.DataFrame:
    n = len(pairs)
    pu = pu or [p.split("_")[0] for p in pairs]
    return pd.DataFrame(
        {
            "PULocationID": pd.Series(pu, dtype="str"),
            "zone_pair": pd.Series(pairs, dtype="str"),
            "trip_distance": np.linspace(1, 5, n),
        }
    )


def test_rare_pairs_and_category_order() -> None:
    pairs = ["7_7"] * 3 + ["10_7"] * 3 + ["2_7"] * 2 + ["41_42"]
    state = CategoryState.fit(_frame(pairs), ["PULocationID", "zone_pair"], rare_pair_min_count=3)
    assert state.categories["zone_pair"] == ["7_7", "10_7", RARE]
    assert state.categories["PULocationID"] == ["2", "7", "10", "41"]  # numeric order
    assert (state.n_pairs_seen, state.n_rare_pairs, state.rare_rows) == (4, 2, 3)


def test_transform_maps_rare_unseen_and_missing() -> None:
    state = CategoryState.fit(
        _frame(["7_7"] * 3 + ["2_7"]), ["PULocationID", "zone_pair"], rare_pair_min_count=3
    )
    new = _frame(["7_7", "2_7", "99_1", "7_7"], pu=["7", "2", "99", None])  # type: ignore[list-item]
    out = state.transform(new, ["zone_pair", "PULocationID", "trip_distance"])
    assert list(out.columns) == ["zone_pair", "PULocationID", "trip_distance"]
    assert out["zone_pair"].tolist() == ["7_7", RARE, RARE, "7_7"]
    # unseen zone id -> missing; null -> "unknown", which was not seen -> missing too
    assert out["PULocationID"].isna().tolist() == [False, False, True, True]
    assert list(out["PULocationID"].cat.categories) == ["2", "7"]
    assert out["trip_distance"].dtype == "float64"


def test_unknown_is_a_regular_category_when_seen(feature_frame: pd.DataFrame) -> None:
    state = CategoryState.fit(feature_frame, CATEGORICAL_FEATURES)
    assert "unknown" in state.categories["RatecodeID"]  # synthetic joint missing block
    out = state.transform(feature_frame, MODEL_INPUTS_A)
    assert out["RatecodeID"].isna().sum() == 0


def test_transform_output_dtypes_and_fixed_categories(feature_frame: pd.DataFrame) -> None:
    state = CategoryState.fit(feature_frame, CATEGORICAL_FEATURES)
    out = state.transform(feature_frame.head(5), MODEL_INPUTS_A)
    for name in MODEL_INPUTS_A:
        if name in CATEGORICAL_FEATURES:
            assert isinstance(out[name].dtype, pd.CategoricalDtype)
            # categories are the fitted list even if only a few occur in the rows
            assert list(out[name].cat.categories) == state.categories[name]
        else:
            assert out[name].dtype == "float64"


def test_missing_column_raises(feature_frame: pd.DataFrame) -> None:
    state = CategoryState.fit(feature_frame, CATEGORICAL_FEATURES)
    with pytest.raises(ValueError, match="lacks columns"):
        state.transform(feature_frame.drop(columns=["zone_pair"]), MODEL_INPUTS_A)


def test_non_numeric_numeric_column_raises(feature_frame: pd.DataFrame) -> None:
    state = CategoryState.fit(feature_frame, CATEGORICAL_FEATURES)
    bad = feature_frame.head(3).assign(trip_distance=["a", "b", "c"])
    with pytest.raises(ValueError, match="non-numeric"):
        state.transform(bad, MODEL_INPUTS_A)


def test_json_round_trip_and_determinism(feature_frame: pd.DataFrame) -> None:
    a = CategoryState.fit(feature_frame, CATEGORICAL_FEATURES)
    b = CategoryState.fit(feature_frame.sample(frac=1.0, random_state=5), CATEGORICAL_FEATURES)
    assert json.dumps(a.to_dict()) == json.dumps(b.to_dict())  # row order does not matter
    restored = CategoryState.from_dict(json.loads(json.dumps(a.to_dict())))
    assert restored == a
    pd.testing.assert_frame_equal(
        restored.transform(feature_frame, MODEL_INPUTS_A),
        a.transform(feature_frame, MODEL_INPUTS_A),
    )


def test_from_dict_rejects_unknown_format() -> None:
    with pytest.raises(ValueError, match="format"):
        CategoryState.from_dict({"format_version": 99})


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (pd.Series([132, 7], dtype="int64"), ["132", "7"]),
        (pd.Series([132.0, np.nan]), ["132", "unknown"]),
        (pd.Series(["1", None], dtype=object), ["1", "unknown"]),
        (pd.Series(["a", "b"], dtype="category"), ["a", "b"]),
        (pd.Series([1, None], dtype="Int64"), ["1", "unknown"]),
    ],
)
def test_as_category_strings_accepts_round_trip_dtypes(
    values: pd.Series, expected: list[str]
) -> None:
    assert as_category_strings(values).tolist() == expected


def test_as_category_strings_rejects_fractional_codes() -> None:
    with pytest.raises(ValueError, match="non-integral"):
        as_category_strings(pd.Series([1.5]))


def test_natural_key_orders_numbers_before_text() -> None:
    assert sorted(["10", "rare", "2", "unknown", "1"], key=natural_key) == [
        "1",
        "2",
        "10",
        "rare",
        "unknown",
    ]
