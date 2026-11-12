"""Predictor and pyfunc wrapper: raw outputs, dtype/order tolerance, save/load round-trips."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import mlflow.pyfunc
import numpy as np
import pandas as pd
import pytest

from mlops_framework.features import build_serving_frame
from mlops_framework.model import (
    ARTIFACT_FILES,
    DurationModel,
    DurationPredictor,
    FeatureSpec,
    input_example,
    model_signature,
)


def test_predict_returns_raw_float_minutes(
    predictor: DurationPredictor, feature_frame: pd.DataFrame
) -> None:
    pred = predictor.predict(feature_frame)
    assert pred.dtype == np.float64
    assert pred.shape == (len(feature_frame),)
    assert np.all(np.isfinite(pred))
    assert predictor.predict(feature_frame.head(0)).shape == (0,)


def test_order_and_extra_columns_do_not_matter(
    predictor: DurationPredictor, feature_frame: pd.DataFrame
) -> None:
    reference = predictor.predict(feature_frame)
    shuffled = feature_frame[list(reversed(feature_frame.columns))]
    np.testing.assert_array_equal(predictor.predict(shuffled), reference)


def test_json_round_trip_dtypes_give_identical_predictions(
    predictor: DurationPredictor, feature_frame: pd.DataFrame
) -> None:
    inputs = feature_frame[list(predictor.spec.inputs)].head(200)
    text = inputs.to_json(orient="records")
    # dtype=False keeps strings as strings; ints/floats come back as int64/float64/object
    restored = pd.read_json(io.StringIO(text), orient="records", dtype=False)
    as_objects = inputs.astype(object)
    reference = predictor.predict(inputs)
    np.testing.assert_array_equal(predictor.predict(restored), reference)
    np.testing.assert_array_equal(predictor.predict(as_objects), reference)


def test_numeric_codes_are_accepted(
    predictor: DurationPredictor, feature_frame: pd.DataFrame
) -> None:
    inputs = feature_frame[list(predictor.spec.inputs)].head(100)
    as_ints = inputs.assign(
        PULocationID=inputs["PULocationID"].astype("int64"),
        DOLocationID=inputs["DOLocationID"].astype("int64"),
    )
    np.testing.assert_array_equal(predictor.predict(as_ints), predictor.predict(inputs))


def test_save_and_load_directory(
    predictor: DurationPredictor, feature_frame: pd.DataFrame, tmp_path: Path
) -> None:
    paths = predictor.save(tmp_path)
    assert set(paths) == set(ARTIFACT_FILES)
    loaded = DurationPredictor.load(tmp_path)
    np.testing.assert_allclose(loaded.predict(feature_frame), predictor.predict(feature_frame))
    assert json.loads(paths["feature_spec"].read_text("utf-8"))["variant"] == "a"


def test_load_rejects_mismatched_spec(predictor: DurationPredictor, tmp_path: Path) -> None:
    paths = predictor.save(tmp_path)
    paths["feature_spec"].write_text(
        json.dumps(FeatureSpec.for_variant("b").to_dict()), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="do not match"):
        DurationPredictor.load(tmp_path)


def test_signature_has_14_inputs_and_one_double() -> None:
    signature = model_signature(FeatureSpec.for_variant("a"))
    assert len(signature.inputs.input_names()) == 14
    types = {c.name: c.type.name for c in signature.inputs.inputs}
    assert types["zone_pair"] == "string"
    assert types["trip_distance"] == "double"
    assert types["pickup_hour"] == "long"
    assert [c.type.name for c in signature.outputs.inputs] == ["double"]
    b = model_signature(FeatureSpec.for_variant("b"))
    assert "centroid_distance" in b.inputs.input_names()
    assert "trip_distance" not in b.inputs.input_names()


def test_pyfunc_save_load_round_trip(
    predictor: DurationPredictor, feature_frame: pd.DataFrame, tmp_path: Path
) -> None:
    files = predictor.save(tmp_path / "files")
    model_dir = tmp_path / "pyfunc"
    mlflow.pyfunc.save_model(
        str(model_dir),
        python_model=DurationModel(),
        artifacts={k: str(v) for k, v in files.items()},
        signature=model_signature(predictor.spec),
        input_example=input_example(feature_frame, predictor.spec),
        pip_requirements=["lightgbm"],
    )
    loaded = mlflow.pyfunc.load_model(str(model_dir))
    reference = predictor.predict(feature_frame)
    inputs = feature_frame[list(predictor.spec.inputs)]
    # through MLflow's signature enforcement: feature-library dtypes, shuffled order,
    # and the JSON-friendly dtypes of the input example
    np.testing.assert_allclose(loaded.predict(inputs), reference)
    np.testing.assert_allclose(loaded.predict(inputs[list(reversed(inputs.columns))]), reference)
    example = input_example(feature_frame, predictor.spec, n=50)
    np.testing.assert_allclose(loaded.predict(example), reference[:50])
    out = loaded.predict(inputs.head(3))
    assert isinstance(out, np.ndarray)
    assert out.dtype == np.float64


def test_pyfunc_serving_frame_path(
    predictor: DurationPredictor, feature_frame: pd.DataFrame, tmp_path: Path
) -> None:
    """Requests -> shared feature library -> pyfunc gives finite raw minutes."""
    files = predictor.save(tmp_path / "files")
    model_dir = tmp_path / "pyfunc"
    mlflow.pyfunc.save_model(
        str(model_dir),
        python_model=DurationModel(),
        artifacts={k: str(v) for k, v in files.items()},
        signature=model_signature(predictor.spec),
        input_example=input_example(feature_frame, predictor.spec),
        pip_requirements=["lightgbm"],
    )
    requests = [
        {"pickup_datetime": "2024-03-05T08:15:00", "PULocationID": 7, "DOLocationID": 41,
         "trip_distance": 2.4, "VendorID": 2},
        {"pickup_datetime": "2024-03-05T23:15:00", "PULocationID": 263, "DOLocationID": 1,
         "trip_distance": 15.0, "VendorID": 1, "passenger_count": 1, "RatecodeID": 1},
    ]  # fmt: skip
    frame = build_serving_frame(requests)
    out = mlflow.pyfunc.load_model(str(model_dir)).predict(frame)
    assert out.shape == (2,)
    assert np.all(np.isfinite(out))


def test_model_package_imports_without_mlflow_or_lightgbm() -> None:
    """``mlops_framework.model`` itself needs only pandas/numpy (mlflow/lightgbm are lazy)."""
    code = "; ".join(
        [
            "import sys",
            "sys.modules['mlflow'] = None",
            "sys.modules['lightgbm'] = None",
            "import mlops_framework.model as m",
            "assert m.CategoryState and m.DurationPredictor",
            "print('imported')",
            "m.DurationModel",
        ]
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
    )
    assert "imported" in result.stdout, result.stderr
    # only the access to DurationModel needs mlflow
    assert result.returncode != 0
    assert "ModuleNotFoundError" in result.stderr or "ImportError" in result.stderr


def test_unloaded_model_raises() -> None:
    with pytest.raises(RuntimeError, match="load_context"):
        DurationModel().predictor  # noqa: B018
