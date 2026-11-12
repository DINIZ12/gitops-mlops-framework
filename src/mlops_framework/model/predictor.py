"""Booster + category state + feature spec: the in-process predictor behind the pyfunc model.

The model directory holds three files (also the MLflow artefact keys of
:class:`~mlops_framework.model.pyfunc.DurationModel`):

* ``booster.txt`` -- the LightGBM model in its text format;
* ``category_state.json`` -- :class:`~mlops_framework.model.categories.CategoryState`;
* ``feature_spec.json`` -- :class:`~mlops_framework.model.spec.FeatureSpec`.

LightGBM is imported lazily, so this module imports with pandas and numpy only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from mlops_framework.model.categories import CategoryState
from mlops_framework.model.spec import FeatureSpec

if TYPE_CHECKING:
    import lightgbm as lgb

BOOSTER_FILE = "booster.txt"
CATEGORY_STATE_FILE = "category_state.json"
FEATURE_SPEC_FILE = "feature_spec.json"
#: Artefact keys of the pyfunc model -> file names in a model directory.
ARTIFACT_FILES: dict[str, str] = {
    "booster": BOOSTER_FILE,
    "category_state": CATEGORY_STATE_FILE,
    "feature_spec": FEATURE_SPEC_FILE,
}


def write_json(obj: Any, path: str | Path) -> Path:
    """Write ``obj`` as sorted-key-free, indented UTF-8 JSON with a trailing newline."""
    target = Path(path)
    target.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


@dataclass
class DurationPredictor:
    """Applies the category mapping, then LightGBM; returns raw minutes (no clipping)."""

    booster: lgb.Booster
    state: CategoryState
    spec: FeatureSpec
    num_threads: int = 1

    def model_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """The LightGBM input frame of ``frame`` (columns reordered, categories mapped)."""
        return self.state.transform(frame, self.spec.inputs)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Raw predicted minutes as a ``float64`` array, one per row of ``frame``."""
        if len(frame) == 0:
            return np.empty(0, dtype="float64")
        x = self.model_frame(frame)
        raw = self.booster.predict(x, num_threads=self.num_threads)
        return np.asarray(raw, dtype="float64")

    # ------------------------------------------------------------------ persistence
    def save(self, directory: str | Path) -> dict[str, Path]:
        """Write the three model files into ``directory``; return artefact key -> path."""
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        paths = {key: target / name for key, name in ARTIFACT_FILES.items()}
        self.booster.save_model(str(paths["booster"]))
        write_json(self.state.to_dict(), paths["category_state"])
        write_json(self.spec.to_dict(), paths["feature_spec"])
        return paths

    @classmethod
    def from_files(
        cls,
        booster: str | Path,
        category_state: str | Path,
        feature_spec: str | Path,
        *,
        num_threads: int = 1,
    ) -> DurationPredictor:
        """Load from the three model files."""
        import lightgbm as lgb

        state = CategoryState.from_dict(json.loads(Path(category_state).read_text("utf-8")))
        spec = FeatureSpec.from_dict(json.loads(Path(feature_spec).read_text("utf-8")))
        model = lgb.Booster(model_file=str(booster))
        names = list(model.feature_name())
        if names != list(spec.inputs):
            raise ValueError(f"booster features {names} do not match the spec {spec.inputs}")
        return cls(booster=model, state=state, spec=spec, num_threads=num_threads)

    @classmethod
    def load(cls, directory: str | Path, *, num_threads: int = 1) -> DurationPredictor:
        """Load from a model directory written by :meth:`save`."""
        base = Path(directory)
        return cls.from_files(
            base / BOOSTER_FILE,
            base / CATEGORY_STATE_FILE,
            base / FEATURE_SPEC_FILE,
            num_threads=num_threads,
        )
