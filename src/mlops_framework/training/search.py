"""Seeded random search, early stopping and the refit of Eq. (7) (report Sections 5.5, 5.6).

Each of the N sampled configurations ``theta`` is fitted on the inner-fit months
(t-3, t-2) with early stopping on the inner-validation month (t-1); the pair
(theta*, K*) with the lowest inner-validation MAE is refitted on the whole window with
exactly K* trees.

Category state, leakage-free: the search fits its category lists and rare-pair mapping on
the inner-fit months only, so the inner-validation month is mapped like unseen data (its
new or rare pairs become ``"rare"``, unseen zone ids missing), exactly as month ``t`` will
be for the final model. The final model refits the state on the whole window.

Determinism: every LightGBM random source has a fixed seed, ``deterministic`` and
``force_row_wise`` are on, and the thread count is fixed by the configuration.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from mlops_framework.common.config import SearchDim, TrainingConfig
from mlops_framework.features.columns import TARGET
from mlops_framework.model.categories import CategoryState
from mlops_framework.model.predictor import DurationPredictor
from mlops_framework.model.spec import FeatureSpec

#: LightGBM seed parameters; all are set to the run seed.
SEED_PARAMS: tuple[str, ...] = (
    "seed",
    "bagging_seed",
    "feature_fraction_seed",
    "data_random_seed",
    "extra_seed",
    "drop_seed",
    "objective_seed",
)


def sample_configs(space: Mapping[str, SearchDim], n: int, seed: int) -> list[dict[str, Any]]:
    """``n`` configurations drawn from ``space`` with a fixed seed.

    Dimensions are sampled in sorted name order, so the result depends only on the space,
    ``n`` and ``seed`` (not on the order of the YAML keys). ``int`` dimensions are rounded
    (in log space when ``log``), ``float`` ones are uniform (log-uniform when ``log``),
    ``choice`` picks one of ``values`` uniformly.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    rng = np.random.default_rng(seed)
    configs = []
    for _ in range(n):
        theta: dict[str, Any] = {}
        for name in sorted(space):
            dim = space[name]
            if dim.kind == "choice":
                values = list(dim.values or [])
                theta[name] = values[int(rng.integers(len(values)))]
                continue
            low, high = float(dim.low), float(dim.high)  # type: ignore[arg-type]
            if dim.log:
                value = math.exp(rng.uniform(math.log(low), math.log(high)))
            else:
                value = float(rng.uniform(low, high))
            if dim.kind == "int":
                theta[name] = int(min(max(round(value), math.ceil(low)), math.floor(high)))
            else:
                theta[name] = float(min(max(value, low), high))
        configs.append(theta)
    return configs


def lightgbm_params(config: TrainingConfig, theta: Mapping[str, Any], seed: int) -> dict[str, Any]:
    """Full LightGBM parameter set: fixed params, ``theta``, seeds and thread count."""
    params: dict[str, Any] = dict(config.lightgbm.fixed_params)
    params.update(theta)
    params["num_threads"] = config.num_threads
    for name in SEED_PARAMS:
        params[name] = seed
    return params


def _dataset(x: pd.DataFrame, y: pd.Series, spec: FeatureSpec, reference: Any = None) -> Any:
    import lightgbm as lgb

    return lgb.Dataset(
        x,
        label=y.to_numpy(dtype="float64"),
        categorical_feature=list(spec.categorical),
        reference=reference,
        free_raw_data=True,
    )


@dataclass(frozen=True)
class SearchTrial:
    """One configuration of the search and its inner-validation result."""

    index: int
    theta: dict[str, Any]
    best_iteration: int
    inner_mae: float
    stopped_early: bool
    """Early stopping fired; false means the tree cap (``max_trees``) ended the fit."""
    fit_seconds: float

    def to_row(self) -> dict[str, Any]:
        """Flat row for the search table."""
        row = {k: v for k, v in asdict(self).items() if k != "theta"}
        row.update({f"theta_{k}": v for k, v in self.theta.items()})
        return row


@dataclass(frozen=True)
class SearchResult:
    """All trials, the selected one and the inner category state."""

    trials: list[SearchTrial]
    best: SearchTrial
    inner_state: CategoryState
    inner_fit_rows: int
    inner_stop_rows: int

    def table(self) -> pd.DataFrame:
        """Search table (one row per trial, ``selected`` marks the best)."""
        table = pd.DataFrame([t.to_row() for t in self.trials])
        table["selected"] = table["index"] == self.best.index
        return table


def run_search(
    fit_frame: pd.DataFrame,
    stop_frame: pd.DataFrame,
    spec: FeatureSpec,
    config: TrainingConfig,
    seed: int,
) -> SearchResult:
    """Random search on the inner split; returns every trial and (theta*, K*)."""
    import lightgbm as lgb

    state = CategoryState.fit(
        fit_frame, spec.categorical, rare_pair_min_count=config.features.rare_pair_min_count
    )
    x_fit = state.transform(fit_frame, spec.inputs)
    x_stop = state.transform(stop_frame, spec.inputs)
    search = config.search
    trials = []
    for index, theta in enumerate(sample_configs(search.space, search.n_configs, seed)):
        params = lightgbm_params(config, theta, seed)
        train_set = _dataset(x_fit, fit_frame[TARGET], spec)
        valid_set = _dataset(x_stop, stop_frame[TARGET], spec, reference=train_set)
        started = time.perf_counter()
        booster = lgb.train(
            params,
            train_set,
            num_boost_round=search.max_trees,
            valid_sets=[valid_set],
            valid_names=["inner"],
            callbacks=[
                lgb.early_stopping(
                    search.early_stopping_rounds, first_metric_only=True, verbose=False
                )
            ],
        )
        best_iteration = int(booster.best_iteration)
        trials.append(
            SearchTrial(
                index=index,
                theta=dict(theta),
                best_iteration=best_iteration,
                inner_mae=float(booster.best_score["inner"]["l1"]),
                # lgb.train truncates the returned booster to best_iteration, so
                # current_iteration() cannot tell; the callback fires once the best
                # iteration is `early_stopping_rounds` behind the current one.
                stopped_early=best_iteration + search.early_stopping_rounds <= search.max_trees,
                fit_seconds=time.perf_counter() - started,
            )
        )
    best = min(trials, key=lambda t: (t.inner_mae, t.index))
    return SearchResult(
        trials=trials,
        best=best,
        inner_state=state,
        inner_fit_rows=len(fit_frame),
        inner_stop_rows=len(stop_frame),
    )


def refit(
    window_frame: pd.DataFrame,
    spec: FeatureSpec,
    config: TrainingConfig,
    theta: Mapping[str, Any],
    n_trees: int,
    seed: int,
) -> DurationPredictor:
    """Fit the final model on the whole window with ``theta`` and exactly ``n_trees`` trees."""
    import lightgbm as lgb

    if n_trees < 1:
        raise ValueError("n_trees must be >= 1")
    state = CategoryState.fit(
        window_frame, spec.categorical, rare_pair_min_count=config.features.rare_pair_min_count
    )
    x = state.transform(window_frame, spec.inputs)
    booster = lgb.train(
        lightgbm_params(config, theta, seed),
        _dataset(x, window_frame[TARGET], spec),
        num_boost_round=n_trees,
    )
    if booster.current_iteration() != n_trees:
        raise RuntimeError(f"refit built {booster.current_iteration()} trees, expected {n_trees}")
    return DurationPredictor(
        booster=booster, state=state, spec=spec, num_threads=config.num_threads
    )
