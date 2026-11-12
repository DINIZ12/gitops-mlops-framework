"""Feature specification of a model variant and the MLflow signature/input-example helpers.

Every logged model of a variant has the same schema: the 14 model-input columns of the
feature library (categoricals as ``string``, ``trip_distance`` / ``centroid_distance`` /
``passenger_count`` as ``double``, the integer features as ``long``) mapped to one
``double`` output (raw predicted minutes). MLflow is imported lazily.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import pandas as pd

from mlops_framework.features.columns import (
    CATEGORICAL_FEATURES,
    FEATURE_SET_VERSION,
    FLOAT_FEATURES,
    INT_FEATURES,
    MODEL_INPUTS_A,
    MODEL_INPUTS_B,
    TARGET,
)

if TYPE_CHECKING:
    from mlflow.models.signature import ModelSignature

Variant = Literal["a", "b"]
SPEC_FORMAT_VERSION = 1


def model_inputs(variant: Variant) -> tuple[str, ...]:
    """Model-input columns of a variant, in order."""
    if variant == "a":
        return MODEL_INPUTS_A
    if variant == "b":
        return MODEL_INPUTS_B
    raise ValueError(f"unknown variant {variant!r}; expected 'a' or 'b'")


@dataclass(frozen=True)
class FeatureSpec:
    """Which columns a model consumes and how they are typed."""

    variant: Variant
    inputs: tuple[str, ...]
    categorical: tuple[str, ...]
    target: str = TARGET
    feature_set_version: str = FEATURE_SET_VERSION

    @classmethod
    def for_variant(cls, variant: Variant) -> FeatureSpec:
        """The spec of variant (a) or (b) of the shared feature library."""
        inputs = model_inputs(variant)
        return cls(
            variant=variant,
            inputs=inputs,
            categorical=tuple(c for c in inputs if c in CATEGORICAL_FEATURES),
        )

    @property
    def numeric(self) -> tuple[str, ...]:
        """Non-categorical inputs."""
        return tuple(c for c in self.inputs if c not in self.categorical)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        return {
            "format_version": SPEC_FORMAT_VERSION,
            "variant": self.variant,
            "inputs": list(self.inputs),
            "categorical": list(self.categorical),
            "target": self.target,
            "feature_set_version": self.feature_set_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FeatureSpec:
        """Inverse of :meth:`to_dict`."""
        if data.get("format_version") != SPEC_FORMAT_VERSION:
            raise ValueError(f"unsupported feature-spec format {data.get('format_version')!r}")
        variant = data["variant"]
        if variant not in ("a", "b"):
            raise ValueError(f"unknown variant {variant!r}")
        return cls(
            variant=variant,
            inputs=tuple(data["inputs"]),
            categorical=tuple(data["categorical"]),
            target=str(data["target"]),
            feature_set_version=str(data["feature_set_version"]),
        )


def column_type(name: str) -> str:
    """MLflow column type of a model-input column."""
    if name in CATEGORICAL_FEATURES:
        return "string"
    if name in FLOAT_FEATURES:
        return "double"
    if name in INT_FEATURES:
        return "long"
    raise ValueError(f"unknown model-input column {name!r}")


def model_signature(spec: FeatureSpec) -> ModelSignature:
    """MLflow signature: the spec's inputs -> one ``double`` column (raw minutes)."""
    from mlflow.models.signature import ModelSignature
    from mlflow.types.schema import ColSpec, Schema

    inputs = Schema([ColSpec(column_type(c), c) for c in spec.inputs])
    outputs = Schema([ColSpec("double")])
    return ModelSignature(inputs=inputs, outputs=outputs)


def input_example(frame: pd.DataFrame, spec: FeatureSpec, n: int = 5) -> pd.DataFrame:
    """First ``n`` rows of ``frame``'s model inputs with plain JSON-friendly dtypes.

    Categoricals become ``object`` strings, integer features ``int64`` and floats
    ``float64``, which is what a JSON round-trip produces.
    """
    head = frame.loc[:, list(spec.inputs)].head(n).reset_index(drop=True)
    out: dict[str, pd.Series] = {}
    for name in spec.inputs:
        kind = column_type(name)
        if kind == "string":
            out[name] = pd.Series([str(v) for v in head[name].tolist()], dtype=object)
        elif kind == "long":
            out[name] = head[name].astype("int64")
        else:
            out[name] = head[name].astype("float64")
    return pd.DataFrame(out)
