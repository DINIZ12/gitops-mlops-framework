"""Typed configuration: Pydantic models and loaders for ``configs/*.yaml``.

The config directory is ``$MLOPS_CONFIG_DIR`` if set, else ``<repo>/configs``, else
``./configs``. Storage and MLflow settings can be overridden from ``MLOPS_*`` environment
variables (:class:`EnvOverrides`); credentials only ever come from the environment.
"""

from __future__ import annotations

import os
from functools import cached_property
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    SecretStr,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from mlops_framework.common.months import Month, month_range

CONFIG_DIR_ENV = "MLOPS_CONFIG_DIR"
_REPO_ROOT = Path(__file__).resolve().parents[3]

MonthField = Annotated[Month, BeforeValidator(Month.parse), PlainSerializer(str, return_type=str)]
Stage = Literal[
    "raw", "validated", "quarantine", "features", "reference", "predictions", "monitoring"
]
STAGES: tuple[Stage, ...] = (
    "raw",
    "validated",
    "quarantine",
    "features",
    "reference",
    "predictions",
    "monitoring",
)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------- base.yaml
class S3Buckets(_Model):
    """Bucket name per storage stage."""

    raw: str = "raw"
    validated: str = "validated"
    quarantine: str = "quarantine"
    features: str = "features"
    reference: str = "reference"
    predictions: str = "predictions"
    monitoring: str = "monitoring"

    def for_stage(self, stage: Stage) -> str:
        """Bucket that holds ``stage``."""
        return getattr(self, stage)


class S3Settings(_Model):
    """S3-compatible object store (SeaweedFS in Compose/kind)."""

    endpoint_url: str | None = None
    region: str = "us-east-1"
    buckets: S3Buckets = S3Buckets()
    access_key_id: SecretStr | None = None
    secret_access_key: SecretStr | None = None


class StorageSettings(_Model):
    """Where pipeline data lives."""

    kind: Literal["local", "s3"] = "local"
    root: str = "data"
    s3: S3Settings = S3Settings()


class MonthSpan(_Model):
    """An inclusive range of months."""

    start: MonthField
    end: MonthField

    @model_validator(mode="after")
    def _ordered(self) -> MonthSpan:
        if self.end < self.start:
            raise ValueError(f"end {self.end} is before start {self.start}")
        return self

    def months(self) -> list[Month]:
        """All months of the span, oldest first."""
        return month_range(self.start, self.end)


class SourceSettings(_Model):
    """Public TLC source (or a mirror with the same relative paths)."""

    dataset: str = "green"
    base_url: str
    trip_data_path: str
    zone_lookup_path: str
    zone_shapes_path: str
    reference_months: MonthSpan
    stream_months: MonthSpan
    request_timeout_s: float = 120.0

    def trip_data_url(self, month: str | Month, base_url: str | None = None) -> str:
        """URL of the monthly trip file (``base_url`` overrides the configured one)."""
        base = (base_url or self.base_url).rstrip("/")
        return f"{base}/{self.trip_data_path.format(month=Month.parse(month))}"

    def misc_url(self, path: str, base_url: str | None = None) -> str:
        """URL of a misc reference file such as the zone lookup."""
        return f"{(base_url or self.base_url).rstrip('/')}/{path}"


class MlflowSettings(_Model):
    """Tracking server and registry names."""

    tracking_uri: str = "http://localhost:5000"
    experiment_name: str = "nyc-green-duration"
    registered_model_name: str = "nyc-green-duration"
    champion_alias: str = "champion"
    challenger_alias: str = "challenger"


class ZoneSettings(_Model):
    """TLC taxi-zone id range and special ids."""

    min_id: int = 1
    max_id: int = 265
    unknown_id: int = 264
    outside_nyc_id: int = 265
    boroughs: list[str]


class BaseConfig(_Model):
    """``configs/base.yaml``."""

    project: str
    storage: StorageSettings
    source: SourceSettings
    mlflow: MlflowSettings
    zones: ZoneSettings


# --------------------------------------------------------------------------- data contract
class Tolerance(_Model):
    """Warn/fail limits on a share (fraction of batch rows); ``None`` = no limit."""

    warn: float | None = Field(default=None, ge=0, le=1)
    fail: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def _consistent(self) -> Tolerance:
        if self.warn is not None and self.fail is not None and self.warn > self.fail:
            raise ValueError(f"warn limit {self.warn} is above fail limit {self.fail}")
        return self

    def status(self, share: float) -> Literal["pass", "warn", "fail"]:
        """Status of an observed share: above a limit means strictly greater."""
        if self.fail is not None and share > self.fail:
            return "fail"
        if self.warn is not None and share > self.warn:
            return "warn"
        return "pass"


CHECK_NAMES: tuple[str, ...] = (
    "joint_missing",
    "trip_type_missing",
    "outside_month",
    "non_positive_duration",
    "duration_under_1min",
    "duration_over_60min",
    "zero_distance",
    "distance_over_100",
    "negative_distance_or_null_timestamp",
    "negative_fare",
    "passenger_count_zero",
    "passenger_count_7_9",
    "unknown_zone",
    "duplicates",
)
"""Share checks of the contract; each is a field of ``stats.BatchStats``."""


class ContractColumns(_Model):
    """Column groups of the contract."""

    required: list[str]
    optional: list[str]
    new_optional: list[str]
    joint_missing_block: list[str]
    duplicate_key: list[str]

    @model_validator(mode="after")
    def _consistent(self) -> ContractColumns:
        overlap = set(self.required) & set(self.optional)
        if overlap:
            raise ValueError(f"columns both required and optional: {sorted(overlap)}")
        if not set(self.new_optional) <= set(self.optional):
            raise ValueError("new_optional must be a subset of optional")
        for group in ("joint_missing_block", "duplicate_key"):
            if not set(getattr(self, group)) <= set(self.required):
                raise ValueError(f"{group} must only list required columns")
        return self

    @property
    def known(self) -> list[str]:
        """Required then optional columns."""
        return [*self.required, *self.optional]


class RecordRules(_Model):
    """Thresholds of the record rules (report Section 5.1 of the brief / Table 16)."""

    min_duration_min: float = 1.0
    max_duration_min: float = 60.0
    min_distance_miles: float = 0.0
    max_distance_miles: float = 100.0
    unknown_zone_ids: list[int] = [264, 265]
    passenger_count_high_min: int = 7
    passenger_count_high_max: int = 9


class SchemaChecks(_Model):
    """Severity of schema-level findings."""

    missing_required_column: Literal["warn", "fail"] = "fail"
    incompatible_type: Literal["warn", "fail"] = "fail"
    optional_or_unknown_column: Literal["warn", "fail"] = "warn"


class DataContract(_Model):
    """``configs/data_contract.yaml``."""

    contract_version: str
    columns: ContractColumns
    record_rules: RecordRules
    schema_checks: SchemaChecks
    min_rows: int = Field(ge=0)
    checks: dict[str, Tolerance]

    @model_validator(mode="after")
    def _known_checks(self) -> DataContract:
        unknown = set(self.checks) - set(CHECK_NAMES)
        missing = set(CHECK_NAMES) - set(self.checks)
        if unknown or missing:
            raise ValueError(
                f"contract checks mismatch: unknown={sorted(unknown)} missing={sorted(missing)}"
            )
        return self


# --------------------------------------------------------------------------- training.yaml
class WindowSettings(_Model):
    length_months: int = Field(ge=2)
    initial_validation_month: MonthField


class InnerSplit(_Model):
    early_stopping_months: int = Field(ge=1)


class LightGBMSettings(_Model):
    fixed_params: dict[str, Any]


class SearchDim(_Model):
    """One dimension of the random-search space."""

    kind: Literal["int", "float", "choice"]
    low: float | None = None
    high: float | None = None
    log: bool = False
    values: list[Any] | None = None

    @model_validator(mode="after")
    def _shape(self) -> SearchDim:
        if self.kind == "choice":
            if not self.values:
                raise ValueError("a 'choice' dimension needs non-empty 'values'")
        else:
            if self.low is None or self.high is None or self.low > self.high:
                raise ValueError(f"a '{self.kind}' dimension needs low <= high")
            if self.log and self.low <= 0:
                raise ValueError("a log-scaled dimension needs low > 0")
        return self


class SearchSettings(_Model):
    n_configs: int = Field(ge=1)
    early_stopping_rounds: int = Field(ge=1)
    max_trees: int = Field(ge=1)
    space: dict[str, SearchDim]


class FeatureSettings(_Model):
    rare_pair_min_count: int = Field(ge=1)


class EvaluationSettings(_Model):
    slices: list[str]
    min_slice_size: int = Field(ge=1)


class BehaviourSettings(_Model):
    max_non_positive_share: float = Field(ge=0, lt=1)
    min_prediction: float
    max_prediction: float
    min_within_range_share: float = Field(ge=0, le=1)
    distance_deciles: int = Field(ge=2)


class GateSettings(_Model):
    champion_margin: float = Field(ge=0, lt=1)
    slice_tolerance: float = Field(ge=0)
    behaviour: BehaviourSettings


class CostSettings(_Model):
    """Compute-cost tracking; the country sets CodeCarbon's carbon intensity."""

    country_iso_code: str = Field(default="TUR", pattern=r"^[A-Z]{3}$")


class TrainingConfig(_Model):
    """``configs/training.yaml``."""

    window: WindowSettings
    inner_split: InnerSplit
    seed: int
    num_threads: int = Field(ge=1)
    lightgbm: LightGBMSettings
    search: SearchSettings
    features: FeatureSettings
    evaluation: EvaluationSettings
    gate: GateSettings
    cost: CostSettings = CostSettings()

    @model_validator(mode="after")
    def _split_fits_window(self) -> TrainingConfig:
        if self.inner_split.early_stopping_months >= self.window.length_months:
            raise ValueError("inner early-stopping months must leave at least one fit month")
        return self


# --------------------------------------------------------------------------- serving.yaml
class ServingModel(_Model):
    name: str


class RequestLimits(_Model):
    min_batch_size: int = Field(ge=1)
    max_batch_size: int = Field(ge=1)
    zone_id_min: int
    zone_id_max: int
    max_trip_distance: float = Field(gt=0)


class ClipRange(_Model):
    min_minutes: float
    max_minutes: float

    @model_validator(mode="after")
    def _ordered(self) -> ClipRange:
        if self.min_minutes >= self.max_minutes:
            raise ValueError("clip range must have min < max")
        return self


class PredictionLogS3(_Model):
    """Settings of the ``s3`` prediction-log sink (bucket, key prefix, flush limits)."""

    bucket: str
    prefix: str
    flush_seconds: float = Field(gt=0)
    flush_records: int = Field(ge=1)


class PredictionLog(_Model):
    sink: Literal["stdout", "file", "s3"] = "stdout"
    path: str = "logs/predictions.jsonl"
    s3: PredictionLogS3


class ServingConfig(_Model):
    """``configs/serving.yaml``."""

    model: ServingModel
    request: RequestLimits
    clip: ClipRange
    prediction_log: PredictionLog


# --------------------------------------------------------------------------- monitoring.yaml
class MonitoredFeature(_Model):
    """One monitored model input and the kind that selects its drift statistic."""

    name: str
    kind: Literal["categorical", "numerical"]


class DriftSettings(_Model):
    """Daily drift check (report Section 5, Eqs. 9-10)."""

    window_days: int = Field(ge=1)
    threshold: float = Field(gt=0)
    persistence_days: int = Field(ge=1)
    min_window_rows: int = Field(ge=1)
    features: list[MonitoredFeature] = Field(min_length=1)

    @model_validator(mode="after")
    def _features_are_model_inputs(self) -> DriftSettings:
        # Imported here: the feature package imports this module.
        from mlops_framework.features.columns import CATEGORICAL_FEATURES, MODEL_INPUTS_A

        names = [f.name for f in self.features]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"monitored features listed twice: {duplicates}")
        for feature in self.features:
            if feature.name not in MODEL_INPUTS_A:
                raise ValueError(f"{feature.name!r} is not a model input of variant (a)")
            expected = "categorical" if feature.name in CATEGORICAL_FEATURES else "numerical"
            if feature.kind != expected:
                raise ValueError(
                    f"{feature.name!r} is {expected} in features/columns.py, not {feature.kind}"
                )
        return self


class PerformanceSettings(_Model):
    """Performance condition of the retraining rule (report Eq. 12)."""

    margin: float = Field(ge=0)


class PredictionLogSource(_Model):
    """Where the API writes its prediction log inside the ``predictions`` stage."""

    prefix: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_.-]+$")


class MonitoringTracking(_Model):
    experiment_name: str = Field(min_length=1)


class PushgatewaySettings(_Model):
    """Prometheus Pushgateway; ``None`` = do not push (``MLOPS_PUSHGATEWAY_URL`` overrides)."""

    url: str | None = None


class HealthSettings(_Model):
    """``mlops monitoring health``: where the model API answers (``MLOPS_MODEL_API_URL``
    overrides ``model_api_url``) and the time-out of each request."""

    model_api_url: str = Field(pattern=r"^https?://[^\s]+$")
    timeout_seconds: float = Field(gt=0, le=60)


class MonitoringConfig(_Model):
    """``configs/monitoring.yaml``."""

    drift: DriftSettings
    performance: PerformanceSettings
    prediction_log: PredictionLogSource
    tracking: MonitoringTracking
    pushgateway: PushgatewaySettings = PushgatewaySettings()
    health: HealthSettings


# --------------------------------------------------------------------------- promotion.yaml
class MergeTimeouts(_Model):
    """How long ``wait-merge`` waits for a pull request, per merge mode (seconds)."""

    auto: float = Field(gt=0)
    manual: float = Field(gt=0)


class RolloutWatch(_Model):
    """The Argo Rollouts ``Rollout`` of the model API and how long to watch it."""

    namespace: str
    name: str
    timeout_seconds: float = Field(gt=0)
    poll_seconds: float = Field(gt=0)


class PromotionConfig(_Model):
    """``configs/promotion.yaml``: Git changes made by the GitHub App and release watching."""

    repository: str = Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
    base_branch: str
    required_check: str
    values_file: str
    values_key: str
    promotion_branch_prefix: str
    revert_branch_prefix: str
    pointer_branch_prefix: str
    mode: Literal["auto", "manual"] = "auto"
    merge_timeout_seconds: MergeTimeouts
    poll_seconds: float = Field(gt=0)
    rollout: RolloutWatch


# --------------------------------------------------------------------------- environment
class EnvOverrides(BaseSettings):
    """``MLOPS_*`` environment overrides for storage, MLflow and the Pushgateway.

    Unset means keep the YAML value.
    """

    model_config = SettingsConfigDict(env_prefix="MLOPS_", extra="ignore")

    storage_kind: Literal["local", "s3"] | None = None
    storage_root: str | None = None
    s3_endpoint_url: str | None = None
    s3_region: str | None = None
    s3_access_key_id: SecretStr | None = None
    s3_secret_access_key: SecretStr | None = None
    mlflow_tracking_uri: str | None = None
    pushgateway_url: str | None = None
    model_api_url: str | None = None


# --------------------------------------------------------------------------- loaders
def config_dir() -> Path:
    """Directory holding the YAML configs."""
    env = os.environ.get(CONFIG_DIR_ENV)
    if env:
        return Path(env)
    repo_configs = _REPO_ROOT / "configs"
    if repo_configs.is_dir():
        return repo_configs
    return Path.cwd() / "configs"


def _read_yaml(name: str, directory: Path | None) -> dict[str, Any]:
    path = (directory or config_dir()) / name
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def load_base_config(directory: Path | None = None, *, apply_env: bool = True) -> BaseConfig:
    """Load ``base.yaml`` and apply ``MLOPS_*`` environment overrides."""
    cfg = BaseConfig.model_validate(_read_yaml("base.yaml", directory))
    return apply_env_overrides(cfg, EnvOverrides()) if apply_env else cfg


def apply_env_overrides(cfg: BaseConfig, env: EnvOverrides) -> BaseConfig:
    """Return ``cfg`` with every non-empty override applied."""
    s3_updates = {
        key: value
        for key, value in {
            "endpoint_url": env.s3_endpoint_url,
            "region": env.s3_region,
            "access_key_id": env.s3_access_key_id,
            "secret_access_key": env.s3_secret_access_key,
        }.items()
        if value is not None
    }
    storage_updates: dict[str, Any] = {"s3": cfg.storage.s3.model_copy(update=s3_updates)}
    if env.storage_kind is not None:
        storage_updates["kind"] = env.storage_kind
    if env.storage_root is not None:
        storage_updates["root"] = env.storage_root
    updates: dict[str, Any] = {"storage": cfg.storage.model_copy(update=storage_updates)}
    if env.mlflow_tracking_uri is not None:
        updates["mlflow"] = cfg.mlflow.model_copy(update={"tracking_uri": env.mlflow_tracking_uri})
    return cfg.model_copy(update=updates)


def load_data_contract(directory: Path | None = None) -> DataContract:
    """Load ``data_contract.yaml``."""
    return DataContract.model_validate(_read_yaml("data_contract.yaml", directory))


def load_training_config(directory: Path | None = None) -> TrainingConfig:
    """Load ``training.yaml``."""
    return TrainingConfig.model_validate(_read_yaml("training.yaml", directory))


def load_serving_config(directory: Path | None = None) -> ServingConfig:
    """Load ``serving.yaml``."""
    return ServingConfig.model_validate(_read_yaml("serving.yaml", directory))


def load_monitoring_config(
    directory: Path | None = None, *, apply_env: bool = True
) -> MonitoringConfig:
    """Load ``monitoring.yaml``; ``MLOPS_PUSHGATEWAY_URL`` overrides the Pushgateway URL and
    ``MLOPS_MODEL_API_URL`` the address of the model API."""
    cfg = MonitoringConfig.model_validate(_read_yaml("monitoring.yaml", directory))
    env = EnvOverrides() if apply_env else None
    if env is not None and env.pushgateway_url:
        cfg = cfg.model_copy(update={"pushgateway": PushgatewaySettings(url=env.pushgateway_url)})
    if env is not None and env.model_api_url:
        health = HealthSettings.model_validate(
            {**cfg.health.model_dump(), "model_api_url": env.model_api_url}
        )
        cfg = cfg.model_copy(update={"health": health})
    return cfg


def load_promotion_config(directory: Path | None = None) -> PromotionConfig:
    """Load ``promotion.yaml``."""
    return PromotionConfig.model_validate(_read_yaml("promotion.yaml", directory))


class Settings:
    """Lazy bundle of all configs from one directory."""

    def __init__(self, directory: Path | None = None) -> None:
        self.directory = directory or config_dir()

    @cached_property
    def base(self) -> BaseConfig:
        return load_base_config(self.directory)

    @cached_property
    def contract(self) -> DataContract:
        return load_data_contract(self.directory)

    @cached_property
    def training(self) -> TrainingConfig:
        return load_training_config(self.directory)

    @cached_property
    def serving(self) -> ServingConfig:
        return load_serving_config(self.directory)

    @cached_property
    def monitoring(self) -> MonitoringConfig:
        return load_monitoring_config(self.directory)

    @cached_property
    def promotion(self) -> PromotionConfig:
        return load_promotion_config(self.directory)
