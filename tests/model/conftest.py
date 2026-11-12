"""Fixtures for the model-wrapper tests: a synthetic feature table and a tiny predictor."""

from __future__ import annotations

import lightgbm as lgb
import pandas as pd
import pytest

from mlops_framework.features import TARGET, build_training_table
from mlops_framework.model import CategoryState, DurationPredictor, FeatureSpec
from synth import make_raw_batch


@pytest.fixture(scope="session")
def feature_frame() -> pd.DataFrame:
    """Feature table of a synthetic month (about 2,700 valid trips)."""
    return build_training_table(make_raw_batch("2024-03", n=3000, seed=11), "2024-03").frame


@pytest.fixture(scope="session")
def predictor(feature_frame: pd.DataFrame) -> DurationPredictor:
    """A small LightGBM model (variant a) with its fitted category state."""
    spec = FeatureSpec.for_variant("a")
    state = CategoryState.fit(feature_frame, spec.categorical, rare_pair_min_count=10)
    x = state.transform(feature_frame, spec.inputs)
    params = {
        "objective": "l1",
        "verbosity": -1,
        "num_threads": 1,
        "deterministic": True,
        "force_row_wise": True,
        "seed": 3,
        "min_data_in_leaf": 20,
    }
    booster = lgb.train(params, lgb.Dataset(x, feature_frame[TARGET]), num_boost_round=30)
    return DurationPredictor(booster=booster, state=state, spec=spec)
