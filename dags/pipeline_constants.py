"""Constants of the pipeline DAGs (docs/dags.md). Standard library only.

Values marked "mirrors" repeat a value of the framework or its configuration, because the
framework is never installed in Airflow (brief D1). ``tests/dags/test_pipeline_constants.py``
compares each of them with the framework's own value, so a change on one side fails the tests.
"""

from __future__ import annotations

import re

# --------------------------------------------------------------------------- names
DAG_INGESTION = "ingestion"
DAG_TRAINING = "training"
DAG_MONITORING = "monitoring"
DAG_PROMOTION = "promotion"

#: Asset of a validated batch with a feature table (brief 3.8); event extra {month, as_of}.
ASSET_NAME = "validated-batch"

OWNER = "mlops"

# --------------------------------------------------------------------------- formats
#: Mirrors ``common/months.py::Month.parse`` (YYYY-MM, month 01-12).
MONTH_PATTERN = r"^[0-9]{4}-(0[1-9]|1[0-2])$"
MONTH_RE = re.compile(MONTH_PATTERN)
#: A calendar day; parsed with ``date.fromisoformat`` after the pattern matches.
DATE_PATTERN = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"
DATE_RE = re.compile(DATE_PATTERN)
#: MLflow run id (32 lower-case hex characters).
RUN_ID_RE = re.compile(r"^[0-9a-f]{32}$")

# --------------------------------------------------------------------------- data source
#: Mirrors ``source.base_url`` of configs/base.yaml (the TLC portal, default of ``source``).
TLC_BASE_URL = "https://d37ci6vzurychx.cloudfront.net"
#: Mirrors ``source.trip_data_path`` of configs/base.yaml (relative path of a monthly file).
TRIP_DATA_PATH = "trip-data/green_tripdata_{month}.parquet"
#: The in-cluster mirror of brief D15 (bucket tlc-mirror of SeaweedFS, anonymous GET/HEAD).
CLUSTER_MIRROR_URL = "http://seaweedfs.mlops-core.svc.cluster.local:8333/tlc-mirror"
#: Scheduled ingestion: ask the source every 6 h for up to 75 days (brief D29).
SOURCE_POKE_INTERVAL_S = 6 * 3600
SOURCE_WAIT_TIMEOUT_S = 75 * 86400
SOURCE_REQUEST_TIMEOUT_S = 30
POINTER_MODES = ("publish", "skip")

# --------------------------------------------------------------------------- training
#: Mirrors ``seed`` of configs/training.yaml (``mlops training split`` without ``--seed``).
DEFAULT_SEED = 42
#: Mirrors the decisions of ``training/decide.py``.
DECISIONS = ("retrain", "skip")

# --------------------------------------------------------------------------- promotion
#: Mirrors ``mode`` of configs/promotion.yaml (an empty ``mode`` parameter means this).
DEFAULT_PROMOTION_MODE = "auto"
PROMOTION_MODES = ("auto", "manual")
#: Mirror ``merge_timeout_seconds`` and ``rollout.timeout_seconds`` of configs/promotion.yaml;
#: the task time limits of ``wait_merge`` and ``wait_rollout`` are these plus a margin.
MERGE_TIMEOUT_S = {"auto": 3600, "manual": 86400}
ROLLOUT_TIMEOUT_S = 2400
WAIT_MARGIN_S = 900

# --------------------------------------------------------------------------- monitoring
#: Daily monitoring run at 02:00 UTC (brief D30 point 3).
MONITORING_CRON = "0 2 * * *"
#: Monthly ingestion: the run at 00:00 UTC on the 1st covers the previous calendar month.
INGESTION_CRON = "0 0 1 * *"
#: Owner decision D44: environment variable read when a DAG file is parsed. Unset or "on": the
#: time schedules of ``ingestion`` and ``monitoring`` as designed; "off": no time schedule (the
#: asset schedules and manual runs stay). The test cluster sets "off" in its Airflow values.
TIME_SCHEDULES_ENV = "MLOPS_DAG_TIME_SCHEDULES"
TIME_SCHEDULES_VALUES = ("on", "off")
