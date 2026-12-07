"""Request and response models (Pydantic v2).

The request limits (batch size, zone-id range, maximum distance) come from
``configs/serving.yaml``, so the request models are built per app by
:func:`build_request_models`. Unknown fields are rejected and numbers are strict (a JSON
string such as ``"132"`` is not accepted as a zone id), which gives clear 422 errors.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Annotated, Any
from zoneinfo import ZoneInfo

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field

from mlops_framework.common.config import RequestLimits
from mlops_framework.common.schema import SOURCE_TIMEZONE

_NY = ZoneInfo(SOURCE_TIMEZONE)
#: Sanity range of pick-up times (the green-taxi programme started in 2013).
MIN_PICKUP = datetime(2013, 1, 1)
MAX_PICKUP = datetime(2100, 1, 1)
INT32_MAX = 2**31 - 1


def _to_naive_new_york(value: datetime) -> datetime:
    """Aware timestamps are converted to New York local time; naive ones are taken as such."""
    if value.tzinfo is not None:
        try:
            value = value.astimezone(_NY).replace(tzinfo=None)
        except OverflowError:  # offset-aware value at the edge of the datetime range
            raise ValueError(
                f"pickup_datetime must be between {MIN_PICKUP:%Y-%m-%d} and 2099-12-31"
            ) from None
    if not MIN_PICKUP <= value < MAX_PICKUP:
        raise ValueError(f"pickup_datetime must be between {MIN_PICKUP:%Y-%m-%d} and 2099-12-31")
    return value


#: ISO 8601 date-time with a time part: ``T`` or space, optional seconds, fraction and offset.
_ISO_DATETIME_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}(:?\d{2})?)?",
    re.IGNORECASE,
)


def _require_iso_datetime(value: Any) -> Any:
    """Accept only an ISO 8601 date-time string (no epoch numbers, digit strings, bare dates)."""
    if isinstance(value, str) and _ISO_DATETIME_RE.fullmatch(value):
        return value
    raise ValueError(
        "pickup_datetime must be an ISO 8601 date-time string with a time part, "
        "e.g. 2026-08-14T08:30:00"
    )


PickupTime = Annotated[
    datetime, BeforeValidator(_require_iso_datetime), AfterValidator(_to_naive_new_york)
]


def build_request_models(limits: RequestLimits) -> tuple[type[BaseModel], type[BaseModel]]:
    """``(Trip, PredictRequest)`` for the configured limits."""
    zone = {"ge": limits.zone_id_min, "le": limits.zone_id_max}

    class Trip(BaseModel):
        """One trip at its start (naive timestamps are New York local time)."""

        model_config = ConfigDict(
            extra="forbid",
            json_schema_extra={
                "examples": [
                    {
                        "pickup_datetime": "2026-08-14T08:30:00",
                        "PULocationID": 74,
                        "DOLocationID": 236,
                        "trip_distance": 2.1,
                        "VendorID": 2,
                        "passenger_count": 1,
                        "RatecodeID": 1,
                        "trip_type": 1,
                    }
                ]
            },
        )

        pickup_datetime: PickupTime = Field(
            description="Pick-up time, ISO 8601. Naive = New York local time; an offset is "
            "converted to New York time."
        )
        PULocationID: int = Field(strict=True, description="TLC pick-up zone id.", **zone)
        DOLocationID: int = Field(strict=True, description="TLC drop-off zone id.", **zone)
        trip_distance: float = Field(
            strict=True,
            gt=0,
            le=limits.max_trip_distance,
            allow_inf_nan=False,
            description="Planned trip distance in miles.",
        )
        VendorID: int = Field(strict=True, ge=1, le=INT32_MAX, description="TPEP/LPEP vendor.")
        passenger_count: int | None = Field(
            default=None, strict=True, ge=0, le=9, description="Passengers, if known."
        )
        RatecodeID: int | None = Field(
            default=None, strict=True, ge=1, le=99, description="Rate code, if known."
        )
        trip_type: int | None = Field(
            default=None, strict=True, ge=1, le=2, description="1 street-hail, 2 dispatch."
        )

    class PredictRequest(BaseModel):
        """A batch of trips."""

        model_config = ConfigDict(extra="forbid")

        trips: list[Trip] = Field(
            min_length=limits.min_batch_size,
            max_length=limits.max_batch_size,
            description=(f"{limits.min_batch_size} to {limits.max_batch_size} trips per request."),
        )

    return Trip, PredictRequest


class Prediction(BaseModel):
    """Prediction for one trip, in request order."""

    duration_min: float = Field(description="Predicted duration in minutes, clipped.")
    clipped: bool = Field(description="True when the raw prediction was outside the range.")


class ModelRef(BaseModel):
    """The model that produced the predictions."""

    name: str
    version: str


class PredictResponse(BaseModel):
    """Response of ``POST /v1/predict``."""

    predictions: list[Prediction]
    model: ModelRef
    request_id: str


class ErrorResponse(BaseModel):
    """Error body of 500/503 responses."""

    detail: str
    request_id: str | None = None


class HealthResponse(BaseModel):
    """Liveness."""

    status: str = "ok"


class ReadyResponse(BaseModel):
    """Readiness: ``ready`` (200) or ``loading`` / ``retrying`` / ``failed`` (503)."""

    status: str
    model: ModelRef | None = None
    detail: str | None = None
    attempts: int | None = Field(
        default=None, description="Load attempts so far; present only while not ready."
    )


class ModelInfo(BaseModel):
    """Details of the served model."""

    name: str | None
    version: str | None
    source: str
    uri: str | None = None
    run_id: str | None = None
    loaded_at: str | None = None
    state: str


class BuildInfo(BaseModel):
    """Build information from the image environment."""

    git_commit: str
    build_date: str
    image_tag: str


class VersionResponse(BaseModel):
    """Response of ``GET /version``."""

    service: str
    service_version: str
    api_version: str
    feature_set_version: str
    model: ModelInfo
    build: BuildInfo
    clip: dict[str, float]


def trip_record(trip: BaseModel) -> dict[str, Any]:
    """Request fields of a validated trip as a plain dict (timestamps in ISO format)."""
    data = trip.model_dump()
    data["pickup_datetime"] = data["pickup_datetime"].isoformat()
    return data
