"""``python -m harness replay collect``: read-only copy of what the cluster holds about a run.

After a replay (or at any time) every part below is read from the running kind cluster and
written into a new folder ``<run>/collected-<UTC stamp>/``, so that the cluster can be destroyed
and every number of the report can still be traced:

``monitoring``   every object of the bucket ``monitoring`` as stored, ``index.csv``
``reference``    every ``reference_meta.json`` of the bucket ``reference``, index of all keys
``predictions``  index of the bucket ``predictions`` and ``counts.csv`` (records per pick-up
                 date, model version and traffic class); objects only with ``--keep-predictions``
``stores``       indexes of the buckets ``raw``, ``validated``, ``quarantine``, ``features``,
                 ``tlc-mirror``
``mlflow``       every run of every experiment and every version of every registered model
``models``       per registered version the stage record ``stages/fit.json`` and an index of
                 the model files of variant (a), variant (b) and B0 (names, sizes, hashes);
                 the files themselves only with ``--keep-models``
``airflow``      the runs of the pipeline DAGs since ``--since`` with task instances and XComs
``mail``         every Mailpit message since ``--since`` (text body up to 4,000 characters)
``alerts``       Prometheus ``query_range`` of ``ALERTS`` since ``--since`` and a firing table
``github``       promotion, revert, pointer, reset and deploy pull requests (``gh``, read only)
``cluster``      ``kubectl`` snapshots of the Rollout, analysis, replica sets, autoscaler,
                 Applications, pods and events

Every part is independent: a part that fails is recorded with its (redacted) error in
``manifest.json`` and the others still run. Only GET requests, list/get object calls, MLflow
search and artefact download calls, ``gh pr list`` and ``kubectl get`` are used. Every text
written goes through the driver's :class:`~harness.replay.clients.Redactor`.
"""

from __future__ import annotations

import csv
import email
import email.policy
import gzip
import hashlib
import io
import json
import logging
import re
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from harness.replay.clients import AirflowClient, Redactor, read_env_file
from mlops_framework.promotion.http import (
    HttpResponse,
    RetryPolicy,
    Transport,
    TransportError,
    send,
)

log = logging.getLogger("harness.replay")

PARTS = (
    "monitoring",
    "reference",
    "predictions",
    "stores",
    "mlflow",
    "models",
    "airflow",
    "mail",
    "alerts",
    "github",
    "cluster",
)
STORE_BUCKETS = ("raw", "validated", "quarantine", "features", "tlc-mirror")
PIPELINE_DAGS = ("ingestion", "training", "monitoring", "promotion")
PR_BRANCH_PREFIXES = ("promote/", "revert/", "data/pointer-", "reset/")
PR_TITLE_PREFIX = "Deploy model-api"
MAIL_TEXT_LIMIT = 4000
ALERT_STEP_S = 30
#: Prometheus refuses a range query with more than 11,000 points per series.
ALERT_CHUNK_POINTS = 10_000
KUBE_CONTEXT = "kind-mlops"
DEFAULT_REPO = "DINIZ12/gitops-mlops-framework"
DEFAULTS = {
    "object_store": "http://127.0.0.1:18333",
    "mlflow": "http://127.0.0.1:15000",
    "airflow": "http://127.0.0.1:18081",
    "mailpit": "http://127.0.0.1:18025",
    "prometheus": "http://127.0.0.1:19090",
}
#: Keys of ``deploy/.env`` whose values are secrets (removed from every written text).
_SECRET_KEY = re.compile(r"PASSWORD|SECRET|KEY|TOKEN|JWT|FERNET", re.IGNORECASE)
REPO_ROOT = Path(__file__).resolve().parents[2]
_UNSAFE = re.compile(r'[<>:"|?*\\\x00-\x1f]')


class CollectError(RuntimeError):
    """A part (or the whole collection) cannot go on."""


# --------------------------------------------------------------------------- options
@dataclass
class CollectOptions:
    """Options of ``replay collect`` (no secret is ever stored here)."""

    run: Path
    since: datetime
    env_file: Path
    object_store: str = DEFAULTS["object_store"]
    mlflow: str = DEFAULTS["mlflow"]
    airflow: str = DEFAULTS["airflow"]
    mailpit: str = DEFAULTS["mailpit"]
    prometheus: str = DEFAULTS["prometheus"]
    repo: str = DEFAULT_REPO
    skip: tuple[str, ...] = ()
    keep_predictions: bool = False
    keep_models: bool = False
    since_source: str = "option"

    def public(self) -> dict[str, Any]:
        return {
            "run": self.run.as_posix(),
            "since": iso(self.since),
            "since_source": self.since_source,
            "env_file": self.env_file.as_posix(),
            "object_store": self.object_store,
            "mlflow": self.mlflow,
            "airflow": self.airflow,
            "mailpit": self.mailpit,
            "prometheus": self.prometheus,
            "repo": self.repo,
            "skip": list(self.skip),
            "keep_predictions": self.keep_predictions,
            "keep_models": self.keep_models,
            "kube_context": KUBE_CONTEXT,
        }


def iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="seconds")


def parse_time(text: str) -> datetime:
    """An ISO time; a time without zone is taken as UTC."""
    moment = datetime.fromisoformat(str(text).strip().replace("Z", "+00:00"))
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def _maybe_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        return parse_time(str(value))
    except ValueError:
        return None


def since_of_run(run: Path) -> datetime | None:
    """``started_utc`` of the run's ``state.json`` or ``summary.json`` (``None`` if absent)."""
    for name in ("state.json", "summary.json"):
        path = run / name
        if path.is_file():
            try:
                started = json.loads(path.read_text(encoding="utf-8")).get("started_utc")
            except (ValueError, AttributeError):
                continue
            moment = _maybe_time(started)
            if moment is not None:
                return moment
    return None


def secret_values(env: Mapping[str, str]) -> list[str]:
    """Values of the secret keys of an env file."""
    return [v for k, v in env.items() if v and _SECRET_KEY.search(k)]


# --------------------------------------------------------------------------- services
class S3Reader(Protocol):
    """The part of a boto3 S3 client the collector uses (list and get only)."""

    def list_objects_v2(self, **kwargs: Any) -> dict[str, Any]: ...

    def get_object(self, **kwargs: Any) -> dict[str, Any]: ...


class MlflowReader(Protocol):
    def runs(self) -> list[dict[str, Any]]: ...

    def versions(self) -> list[dict[str, Any]]: ...

    def run_file(self, run_id: str, path: str, dst: Path) -> Path | None:
        """Download one artefact file of a run into ``dst``; ``None`` when it is absent."""
        ...

    def model_files(self, model_uri: str, dst: Path) -> Path:
        """Download the predictor files of a logged model; the folder that holds them."""
        ...


#: ``(argv) -> (exit code, stdout, stderr)``; the tool name is ``argv[0]``.
ToolRunner = Callable[[Sequence[str]], tuple[int, str, str]]


def _ms(value: Any) -> str | None:
    """MLflow epoch milliseconds as UTC ISO text."""
    if value is None:
        return None
    return datetime.fromtimestamp(int(value) / 1000, UTC).isoformat(timespec="milliseconds")


class MlflowClientReader:
    """Search calls of ``MlflowClient`` against the tracking server (no artefact download)."""

    def __init__(self, tracking_uri: str, client: Any = None) -> None:
        self.tracking_uri = tracking_uri
        self._client = client

    def client(self) -> Any:
        if self._client is None:
            from mlops_framework.common.mlflow_env import prepare_mlflow_client_env

            prepare_mlflow_client_env()
            from mlflow.tracking import MlflowClient

            self._client = MlflowClient(
                tracking_uri=self.tracking_uri, registry_uri=self.tracking_uri
            )
        return self._client

    def runs(self) -> list[dict[str, Any]]:
        from mlflow.entities import ViewType

        client = self.client()
        out: list[dict[str, Any]] = []
        for exp in client.search_experiments(view_type=ViewType.ALL):
            token = None
            while True:
                page = client.search_runs(
                    experiment_ids=[exp.experiment_id],
                    run_view_type=ViewType.ALL,
                    max_results=1000,
                    order_by=["attributes.start_time ASC"],
                    page_token=token,
                )
                for run in page:
                    info, data = run.info, run.data
                    out.append(
                        {
                            "run_id": info.run_id,
                            "run_name": info.run_name,
                            "experiment_id": exp.experiment_id,
                            "experiment_name": exp.name,
                            "status": info.status,
                            "lifecycle_stage": info.lifecycle_stage,
                            "start_time": _ms(info.start_time),
                            "end_time": _ms(info.end_time),
                            "params": dict(data.params),
                            "metrics": dict(data.metrics),
                            "tags": dict(data.tags),
                        }
                    )
                token = getattr(page, "token", None)
                if not token:
                    break
        return out

    def versions(self) -> list[dict[str, Any]]:
        client = self.client()
        out: list[dict[str, Any]] = []
        for model in client.search_registered_models(max_results=1000):
            # ``search_model_versions`` leaves ``aliases`` empty; the registered model has them.
            by_version: dict[str, set[str]] = {}
            for alias, version in (getattr(model, "aliases", None) or {}).items():
                by_version.setdefault(str(version), set()).add(alias)
            escaped = model.name.replace("'", "\\'")
            for mv in client.search_model_versions(f"name = '{escaped}'", max_results=10000):
                aliases = set(mv.aliases or []) | by_version.get(str(mv.version), set())
                out.append(
                    {
                        "name": mv.name,
                        "version": str(mv.version),
                        "run_id": mv.run_id,
                        "creation_time": _ms(mv.creation_timestamp),
                        "last_updated_time": _ms(mv.last_updated_timestamp),
                        "status": mv.status,
                        "source": getattr(mv, "source", None),
                        "tags": dict(mv.tags or {}),
                        "aliases": sorted(aliases),
                    }
                )
        out.sort(key=lambda v: (v["name"], int(v["version"])))
        return out

    def run_file(self, run_id: str, path: str, dst: Path) -> Path | None:
        client = self.client()
        parent = path.rsplit("/", 1)[0] if "/" in path else None
        names = {a.path for a in client.list_artifacts(run_id, parent)}
        if path not in names:
            return None
        return Path(client.download_artifacts(run_id, path, str(dst)))

    def model_files(self, model_uri: str, dst: Path) -> Path:
        """The pyfunc's ``artifacts/`` folder of a logged model (``models:/m-<id>``)."""
        import mlflow.artifacts

        if not model_uri.startswith("models:/m-"):
            raise CollectError(f"not a logged-model URI: {model_uri}")
        model = self.client().get_logged_model(model_uri.removeprefix("models:/"))
        location = str(model.artifact_location).rstrip("/")
        return Path(
            mlflow.artifacts.download_artifacts(
                artifact_uri=f"{location}/artifacts",
                dst_path=str(dst),
                tracking_uri=self.tracking_uri,
            )
        )


def find_tool(name: str) -> str:
    """PATH first, then ``~/.local/bin`` and the GitHub CLI folder (Windows)."""
    found = shutil.which(name)
    if found:
        return found
    for candidate in (
        Path.home() / ".local" / "bin" / f"{name}.exe",
        Path("C:/Program Files/GitHub CLI") / f"{name}.exe",
    ):
        if candidate.is_file():
            return str(candidate)
    raise CollectError(f"{name} not found on PATH")


def run_tool(argv: Sequence[str], timeout: float = 300.0) -> tuple[int, str, str]:
    """Run a read-only command without a shell."""
    proc = subprocess.run(
        [find_tool(argv[0]), *argv[1:]],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


@dataclass
class Services:
    """Everything the collector reads from; fakes in the tests."""

    s3: Callable[[], S3Reader]
    mlflow: Callable[[], MlflowReader]
    airflow: Callable[[], AirflowClient]
    http: Transport
    tool: ToolRunner = run_tool
    policy: RetryPolicy = field(
        default_factory=lambda: RetryPolicy(attempts=3, backoff_s=1.0, max_wait_s=10.0)
    )
    sleep: Callable[[float], None] = time.sleep


# --------------------------------------------------------------------------- writing
def local_path(root: Path, key: str) -> Path:
    """``root/key`` with characters that Windows refuses replaced; ``..`` is refused."""
    parts = PurePosixPath(key).parts
    if not parts or any(p in ("..", "") for p in parts) or key.startswith("/"):
        raise CollectError(f"unsafe object key {key!r}")
    return root.joinpath(*(_UNSAFE.sub("_", p) for p in parts))


class PartWriter:
    """Writes the files of one part; every text goes through the redactor first."""

    def __init__(self, out: Path, part: str, redact: Redactor) -> None:
        self.root = out / part
        self.out = out
        self.redact = redact
        self.files: list[str] = []
        self.counts: dict[str, Any] = {}
        self.redacted = 0

    def _target(self, rel: str | Path) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise CollectError(f"refusing to overwrite {path}")
        self.files.append(path.relative_to(self.out).as_posix())
        return path

    def text(self, rel: str | Path, text: str) -> Path:
        path = self._target(rel)
        path.write_bytes(self.redact(text).encode("utf-8"))
        return path

    def json(self, rel: str | Path, obj: Any) -> Path:
        return self.text(rel, json.dumps(obj, indent=2, default=str, ensure_ascii=False) + "\n")

    def csv(
        self, rel: str | Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]
    ) -> Path:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    c: json.dumps(row.get(c), sort_keys=True, default=str)
                    if isinstance(row.get(c), dict | list)
                    else row.get(c)
                    for c in columns
                }
            )
        return self.text(rel, buf.getvalue())

    def object(self, rel: Path, data: bytes, key: str) -> bool:
        """Store an object as it is; a text (or gzip text) holding a secret is redacted."""
        clean, changed = redact_bytes(data, key, self.redact)
        self._target(rel).write_bytes(clean)
        self.redacted += changed
        return changed


def redact_bytes(data: bytes, key: str, redact: Redactor) -> tuple[bytes, bool]:
    """``data`` unchanged unless it is (gzip) UTF-8 text that holds a known secret."""
    zipped = key.endswith(".gz")
    try:
        raw = gzip.decompress(data) if zipped else data
        text = raw.decode("utf-8")
    except (OSError, UnicodeDecodeError, EOFError):
        return data, False
    clean = redact(text)
    if clean == text:
        return data, False
    encoded = clean.encode("utf-8")
    return (gzip.compress(encoded, mtime=0) if zipped else encoded), True


# --------------------------------------------------------------------------- object store
def list_bucket(s3: S3Reader, bucket: str) -> list[dict[str, Any]]:
    """Every object of ``bucket``: key, size, last modified (UTC), ETag."""
    out: list[dict[str, Any]] = []
    kwargs: dict[str, Any] = {"Bucket": bucket, "MaxKeys": 1000}
    while True:
        page = s3.list_objects_v2(**kwargs)
        for obj in page.get("Contents") or []:
            modified = obj.get("LastModified")
            out.append(
                {
                    "key": obj["Key"],
                    "size": obj.get("Size"),
                    "last_modified": iso(modified) if isinstance(modified, datetime) else modified,
                    "etag": str(obj.get("ETag") or "").strip('"'),
                }
            )
        token = page.get("NextContinuationToken")
        if not page.get("IsTruncated") or not token:
            break
        kwargs["ContinuationToken"] = token
    out.sort(key=lambda o: o["key"])
    return out


def get_bytes(s3: S3Reader, bucket: str, key: str) -> bytes:
    body = s3.get_object(Bucket=bucket, Key=key)["Body"]
    try:
        return body.read()
    finally:
        close = getattr(body, "close", None)
        if close:
            close()


INDEX_COLUMNS = ("key", "size", "last_modified", "etag")


def part_monitoring(c: Collector, w: PartWriter) -> None:
    s3 = c.services.s3()
    objects = list_bucket(s3, "monitoring")
    rows = []
    for obj in objects:
        data = get_bytes(s3, "monitoring", obj["key"])
        redacted = w.object(local_path(Path("objects"), obj["key"]), data, obj["key"])
        rows.append(
            {
                "key": obj["key"],
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "last_modified": obj["last_modified"],
                "redacted": redacted,
            }
        )
    w.csv("index.csv", rows, ("key", "size", "sha256", "last_modified", "redacted"))
    kinds = Counter(r["key"].split("/", 1)[0] for r in rows)
    w.counts.update({"objects": len(rows), "bytes": sum(r["size"] for r in rows), **kinds})


def part_reference(c: Collector, w: PartWriter) -> None:
    s3 = c.services.s3()
    objects = list_bucket(s3, "reference")
    metas = [o for o in objects if o["key"].endswith("reference_meta.json")]
    for obj in metas:
        data = get_bytes(s3, "reference", obj["key"])
        w.object(local_path(Path("objects"), obj["key"]), data, obj["key"])
    w.csv("index.csv", objects, INDEX_COLUMNS)
    w.counts.update(
        {
            "objects": len(objects),
            "bytes": sum(o["size"] or 0 for o in objects),
            "meta_files": len(metas),
        }
    )


_DT = re.compile(r"(?:^|/)dt=(\d{4}-\d{2}-\d{2})/")


def part_predictions(c: Collector, w: PartWriter) -> None:
    s3 = c.services.s3()
    objects = list_bucket(s3, "predictions")
    w.csv("index.csv", objects, INDEX_COLUMNS)
    counts: Counter[tuple[str, str, str]] = Counter()
    bad_lines = unreadable = 0
    for obj in objects:
        key = obj["key"]
        data = get_bytes(s3, "predictions", key)
        if c.options.keep_predictions:
            w.object(local_path(Path("objects"), key), data, key)
        try:
            text = (gzip.decompress(data) if key.endswith(".gz") else data).decode("utf-8")
        except (OSError, UnicodeDecodeError, EOFError):
            unreadable += 1
            continue
        key_date = _DT.search(key)
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                bad_lines += 1
                continue
            if not isinstance(rec, Mapping):
                bad_lines += 1
                continue
            inputs = rec.get("inputs") if isinstance(rec.get("inputs"), Mapping) else {}
            pickup = str(inputs.get("pickup_datetime") or "")[:10] or (
                key_date.group(1) if key_date else ""
            )
            counts[(pickup, str(rec.get("model_version")), str(rec.get("traffic_class")))] += 1
    rows = [
        {"pickup_date": d, "model_version": v, "traffic_class": t, "records": n}
        for (d, v, t), n in sorted(counts.items())
    ]
    w.csv("counts.csv", rows, ("pickup_date", "model_version", "traffic_class", "records"))
    by_class = Counter()
    for (_, _, t), n in counts.items():
        by_class[t] += n
    w.counts.update(
        {
            "objects": len(objects),
            "bytes": sum(o["size"] or 0 for o in objects),
            "records": sum(counts.values()),
            "records_by_class": dict(by_class),
            "pickup_dates": len({d for d, _, _ in counts}),
            "bad_lines": bad_lines,
            "unreadable_objects": unreadable,
            "objects_kept": len(objects) if c.options.keep_predictions else 0,
        }
    )


def part_stores(c: Collector, w: PartWriter) -> None:
    s3 = c.services.s3()
    errors = []
    for bucket in STORE_BUCKETS:
        try:
            objects = list_bucket(s3, bucket)
        except Exception as exc:
            errors.append(f"{bucket}: {type(exc).__name__}: {exc}")
            w.counts[bucket] = None
            continue
        w.csv(f"{bucket}.csv", objects, INDEX_COLUMNS)
        w.counts[bucket] = len(objects)
    if errors:
        raise CollectError("; ".join(errors))


# --------------------------------------------------------------------------- MLflow
def part_mlflow(c: Collector, w: PartWriter) -> None:
    reader = c.services.mlflow()
    runs = reader.runs()
    w.json("runs.json", {"tracking_uri": c.options.mlflow, "runs": runs})
    versions = reader.versions()
    w.json("versions.json", {"tracking_uri": c.options.mlflow, "versions": versions})
    w.counts.update(
        {
            "runs": len(runs),
            "experiments": len({r["experiment_id"] for r in runs}),
            "runs_by_status": dict(Counter(str(r["status"]) for r in runs)),
            "versions": len(versions),
            "aliases": {a: v["version"] for v in versions for a in v["aliases"]},
        }
    )


MODEL_INDEX_COLUMNS = (
    "version",
    "run_id",
    "variant",
    "file",
    "size",
    "sha256",
    "model_text_sha256",
    "logged_booster_sha256",
    "model_uri",
    "kept",
    "note",
)
STAGE_FIT = "stages/fit.json"
B0_ARTIFACT = "b0/b0_table.parquet"


def part_models(c: Collector, w: PartWriter) -> None:
    """Model files of every registered version: variant (a), variant (b), the B0 table.

    The training run's stage record ``stages/fit.json`` names the logged models of both
    variants and their ``booster_sha256``; it is always stored. The files themselves are
    stored only with ``--keep-models`` (about 33 MB per booster); the index always lists
    names, sizes and sha256 (and the LF-normalised model text hash of a booster).
    """
    from mlops_framework.common.lineage import model_text_sha256

    reader = c.services.mlflow()
    keep = c.options.keep_models
    w.root = w.out / "mlflow" / "models"
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    versions = reader.versions()
    for v in versions:
        version, run_id = str(v["version"]), v.get("run_id")
        base = Path(f"v{version}")
        if not run_id:
            rows.append(
                {
                    "version": version,
                    "run_id": None,
                    "variant": None,
                    "file": None,
                    "size": 0,
                    "sha256": None,
                    "model_text_sha256": None,
                    "logged_booster_sha256": None,
                    "model_uri": v.get("source"),
                    "kept": False,
                    "note": "the version has no run id: no stage record and no files",
                }
            )
            continue
        with tempfile.TemporaryDirectory(prefix="collect-models-") as tmp:
            try:
                record_path = reader.run_file(run_id, STAGE_FIT, Path(tmp) / "record")
                record: dict[str, Any] = {}
                if record_path is not None:
                    raw = record_path.read_bytes()
                    w.object(base / "stage_fit.json", raw, "stage_fit.json")
                    record = json.loads(raw)
                variants = (record.get("outputs") or record).get("variants") or {}
                uris = {"a": (variants.get("a") or {}).get("model_uri") or v.get("source")}
                if (variants.get("b") or {}).get("model_uri"):
                    uris["b"] = variants["b"]["model_uri"]
                files: list[tuple[str, Path, str | None, str | None]] = []
                for variant, uri in uris.items():
                    if not uri:
                        continue
                    folder = reader.model_files(uri, Path(tmp) / variant)
                    logged = (variants.get(variant) or {}).get("booster_sha256")
                    for f in sorted(p for p in folder.rglob("*") if p.is_file()):
                        files.append((variant, f, uri, logged))
                b0 = reader.run_file(run_id, B0_ARTIFACT, Path(tmp) / "b0")
                if b0 is not None:
                    files.append(("b0", b0, None, None))
                for variant, f, uri, logged in files:
                    data = f.read_bytes()
                    if keep:
                        w.object(base / variant / f.name, data, f.name)
                    rows.append(
                        {
                            "version": version,
                            "run_id": run_id,
                            "variant": variant,
                            "file": f.name,
                            "size": len(data),
                            "sha256": hashlib.sha256(data).hexdigest(),
                            "model_text_sha256": model_text_sha256(data)
                            if f.name == "booster.txt"
                            else None,
                            "logged_booster_sha256": logged if f.name == "booster.txt" else None,
                            "model_uri": uri,
                            "kept": keep,
                            "note": None,
                        }
                    )
            except Exception as exc:  # one version failing does not stop the others
                errors.append(f"version {version}: {type(exc).__name__}: {exc}")
    w.csv("index.csv", rows, MODEL_INDEX_COLUMNS)
    w.counts.update(
        {
            "versions": len(versions),
            "files": len(rows),
            "bytes": sum(r["size"] for r in rows),
            "kept": keep,
            "boosters_matching_logged_sha256": sum(
                1
                for r in rows
                if r["model_text_sha256"] and r["model_text_sha256"] == r["logged_booster_sha256"]
            ),
        }
    )
    if errors:
        raise CollectError("; ".join(errors))


# --------------------------------------------------------------------------- Airflow
RUN_FIELDS = (
    "dag_run_id",
    "run_type",
    "state",
    "logical_date",
    "run_after",
    "queued_at",
    "start_date",
    "end_date",
    "conf",
    "triggered_by",
    "note",
)
TASK_FIELDS = (
    "task_id",
    "map_index",
    "state",
    "start_date",
    "end_date",
    "duration",
    "try_number",
    "operator",
)


def dag_runs_since(airflow: AirflowClient, dag_id: str, since: datetime) -> list[dict[str, Any]]:
    """Every run of ``dag_id`` whose ``run_after`` is not before ``since`` (paged)."""
    out: list[dict[str, Any]] = []
    offset = 0
    while True:
        params = {
            "limit": 100,
            "offset": offset,
            "order_by": "run_after",
            "run_after_gte": iso(since),
        }
        body = airflow.call("GET", f"/api/v2/dags/{dag_id}/dagRuns", params=params).body or {}
        page = [dict(r) for r in body.get("dag_runs", [])]
        out += page
        offset += len(page)
        total = body.get("total_entries")
        if not page or (isinstance(total, int) and offset >= total):
            break
    keep = []
    for run in out:
        moment = _maybe_time(run.get("run_after") or run.get("logical_date"))
        if moment is None or moment >= since:
            keep.append(run)
    return keep


def part_airflow(c: Collector, w: PartWriter) -> None:
    airflow = c.services.airflow()
    runs_out: list[dict[str, Any]] = []
    tasks_out: list[dict[str, Any]] = []
    xcoms = 0
    for dag_id in PIPELINE_DAGS:
        for run in dag_runs_since(airflow, dag_id, c.options.since):
            run_id = str(run.get("dag_run_id"))
            record = {"dag_id": dag_id, "run_id": run_id}
            record.update({k: run.get(k) for k in RUN_FIELDS if k != "dag_run_id"})
            if run.get("run_type") == "asset_triggered":
                path = f"/api/v2/dags/{dag_id}/dagRuns/{run_id}/upstreamAssetEvents"
                resp = airflow.call("GET", path, ok=(200, 404))
                body = resp.body if isinstance(resp.body, Mapping) else {}
                record["asset_events"] = body.get("asset_events") if resp.status == 200 else None
            runs_out.append(record)
            tasks = []
            for ti in airflow.task_instances(dag_id, run_id):
                row = {k: ti.get(k) for k in TASK_FIELDS}
                row["return_value"] = None
                if ti.get("state") == "success":
                    row["return_value"] = airflow.result(dag_id, run_id, str(ti.get("task_id")))
                    xcoms += row["return_value"] is not None
                tasks.append(row)
            tasks_out.append({"dag_id": dag_id, "run_id": run_id, "tasks": tasks})
    head = {"since": iso(c.options.since), "airflow": c.options.airflow, "dags": PIPELINE_DAGS}
    w.json("dag_runs.json", {**head, "dag_runs": runs_out})
    w.json("task_instances.json", {**head, "runs": tasks_out})
    w.counts.update(
        {
            "dag_runs": len(runs_out),
            "by_dag_state": dict(Counter(f"{r['dag_id']}:{r['state']}" for r in runs_out)),
            "task_instances": sum(len(t["tasks"]) for t in tasks_out),
            "return_values": xcoms,
        }
    )


# --------------------------------------------------------------------------- HTTP helpers
def get_json(c: Collector, base: str, path: str, params: Mapping[str, Any] | None = None) -> Any:
    resp = _get(c, base, path, params)
    if resp.body is None:
        raise CollectError(f"GET {path}: no JSON body")
    return resp.body


def _get(c: Collector, base: str, path: str, params: Mapping[str, Any] | None = None) -> Any:
    try:
        resp = send(
            c.services.http,
            "GET",
            f"{base.rstrip('/')}{path}",
            headers={"Accept": "application/json"},
            params=params,
            policy=c.services.policy,
            sleep=c.services.sleep,
            label=f"GET {path}",
        )
    except TransportError as exc:
        raise CollectError(f"GET {path}: no answer ({exc})") from None
    if resp.status != 200:
        raise CollectError(f"GET {path}: HTTP {resp.status}")
    return resp


class TextTransport:
    """:class:`Transport` on ``requests`` whose body is the parsed JSON, else the text.

    Mailpit serves a raw message as ``text/plain``; :class:`RequestsTransport` would drop it.
    """

    def __init__(self) -> None:
        import requests

        self._requests = requests
        self.session = requests.Session()

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str],
        json_body: Any = None,
        params: Mapping[str, Any] | None = None,
        timeout: float,
    ) -> HttpResponse:
        try:
            resp = self.session.request(
                method, url, headers=dict(headers), json=json_body, params=params, timeout=timeout
            )
        except self._requests.RequestException as exc:
            raise TransportError(f"{type(exc).__name__}: {exc}") from None
        body: Any
        if "json" in resp.headers.get("content-type", ""):
            try:
                body = resp.json()
            except ValueError:
                body = resp.text
        else:
            body = resp.text if resp.content else None
        return HttpResponse(resp.status_code, {k.lower(): v for k, v in resp.headers.items()}, body)


def message_text(raw: str) -> str:
    """The text/plain part of a raw message (else the first text part)."""
    msg = email.message_from_string(raw, policy=email.policy.default)
    part = msg.get_body(preferencelist=("plain", "html"))
    if part is None:
        return ""
    try:
        return str(part.get_content())
    except (LookupError, ValueError):
        return ""


def part_mail(c: Collector, w: PartWriter) -> None:
    base, since = c.options.mailpit, c.options.since
    summaries: list[dict[str, Any]] = []
    start = 0
    while True:  # newest first; stop at the first message before ``since``
        body = get_json(c, base, "/api/v1/messages", {"start": start, "limit": 200})
        page = list(body.get("messages") or [])
        older = False
        for m in page:
            created = _maybe_time(m.get("Created"))
            if created is not None and created < since:
                older = True
                continue
            summaries.append(m)
        start += len(page)
        total = body.get("messages_count", body.get("total"))
        if not page or older or (isinstance(total, int) and start >= total):
            break
    messages = []
    for m in sorted(summaries, key=lambda m: str(m.get("Created"))):
        # ``/raw`` does not mark the message as read (``GET /api/v1/message/{id}`` would).
        raw = _get(c, base, f"/api/v1/message/{m['ID']}/raw").body
        text = message_text(raw if isinstance(raw, str) else "")
        sender = m.get("From") or {}
        messages.append(
            {
                "id": m.get("ID"),
                "time": m.get("Created"),
                "from": sender.get("Address") if isinstance(sender, Mapping) else sender,
                "to": [t.get("Address") for t in m.get("To") or [] if isinstance(t, Mapping)],
                "subject": m.get("Subject"),
                "text": text[:MAIL_TEXT_LIMIT],
                "text_truncated": len(text) > MAIL_TEXT_LIMIT,
            }
        )
    w.json("messages.json", {"since": iso(since), "mailpit": base, "messages": messages})
    w.counts.update(
        {
            "messages": len(messages),
            "firing": sum(str(m["subject"]).startswith("[FIRING") for m in messages),
            "resolved": sum(str(m["subject"]).startswith("[RESOLVED") for m in messages),
        }
    )


# --------------------------------------------------------------------------- Prometheus
def alert_table(results: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One row per firing series: name, first and last firing sample, labels."""
    series: dict[str, dict[str, Any]] = {}
    for item in results:
        metric = dict(item.get("metric") or {})
        if metric.get("alertstate") != "firing":
            continue
        labels = {k: v for k, v in metric.items() if k not in ("__name__", "alertstate")}
        times = [float(v[0]) for v in item.get("values") or [] if str(v[1]) != "0"]
        if not times:
            continue
        key = json.dumps(labels, sort_keys=True)
        row = series.setdefault(
            key,
            {"alertname": labels.get("alertname"), "first": min(times), "last": max(times)},
        )
        row["first"], row["last"] = min(row["first"], *times), max(row["last"], *times)
        row["labels"] = labels
        row["samples"] = row.get("samples", 0) + len(times)
    rows = []
    for row in series.values():
        rows.append(
            {
                "alertname": row["alertname"],
                "first_firing": iso(datetime.fromtimestamp(row["first"], UTC)),
                "last_firing": iso(datetime.fromtimestamp(row["last"], UTC)),
                "samples": row["samples"],
                "labels": row["labels"],
            }
        )
    rows.sort(key=lambda r: (r["first_firing"], str(r["alertname"])))
    return rows


def part_alerts(c: Collector, w: PartWriter) -> None:
    start, end = c.options.since, c.now()
    chunk = timedelta(seconds=ALERT_STEP_S * ALERT_CHUNK_POINTS)
    responses = []
    results: list[Mapping[str, Any]] = []
    t = start
    while t < end:
        t_end = min(t + chunk, end)
        params = {
            "query": "ALERTS",
            "start": f"{t.timestamp():.3f}",
            "end": f"{t_end.timestamp():.3f}",
            "step": f"{ALERT_STEP_S}s",
        }
        body = get_json(c, c.options.prometheus, "/api/v1/query_range", params)
        if body.get("status") != "success":
            raise CollectError(f"query_range: status {body.get('status')}: {body.get('error')}")
        responses.append({"start": iso(t), "end": iso(t_end), "response": body})
        results += list((body.get("data") or {}).get("result") or [])
        t = t_end
    w.json(
        "query_range.json",
        {"query": "ALERTS", "step_s": ALERT_STEP_S, "since": iso(start), "chunks": responses},
    )
    table = alert_table(results)
    w.csv("alerts.csv", table, ("alertname", "first_firing", "last_firing", "samples", "labels"))
    w.counts.update(
        {
            "series": len(results),
            "firing_series": len(table),
            "alertnames": sorted({str(r["alertname"]) for r in table}),
            "chunks": len(responses),
        }
    )


# --------------------------------------------------------------------------- GitHub
PR_FIELDS = "number,title,headRefName,author,createdAt,mergedAt,closedAt,state,mergeCommit,files"


def part_github(c: Collector, w: PartWriter) -> None:
    argv = ["gh", "pr", "list", "--repo", c.options.repo, "--state", "all", "--limit", "1000"]
    code, out, err = c.services.tool([*argv, "--json", PR_FIELDS])
    if code != 0:
        raise CollectError(f"gh pr list exited {code}: {err.strip()[-500:]}")
    prs = json.loads(out or "[]")
    since = c.options.since
    keep = []
    for pr in prs:
        created = _maybe_time(pr.get("createdAt"))
        branch, title = str(pr.get("headRefName") or ""), str(pr.get("title") or "")
        by_branch = (
            branch.startswith(PR_BRANCH_PREFIXES) and created is not None and created >= since
        )
        by_title = title.startswith(PR_TITLE_PREFIX)
        if not (by_branch or by_title):
            continue
        author = pr.get("author") or {}
        merge = pr.get("mergeCommit") or {}
        keep.append(
            {
                "number": pr.get("number"),
                "title": title,
                "head_branch": branch,
                "author": author.get("login") if isinstance(author, Mapping) else author,
                "created": pr.get("createdAt"),
                "merged": pr.get("mergedAt"),
                "closed": pr.get("closedAt"),
                "state": pr.get("state"),
                "merge_commit": merge.get("oid") if isinstance(merge, Mapping) else merge,
                "files": [f.get("path") for f in pr.get("files") or [] if isinstance(f, Mapping)],
                "since_match": created is not None and created >= since,
            }
        )
    keep.sort(key=lambda p: int(p["number"] or 0))
    w.json(
        "pull_requests.json",
        {"repo": c.options.repo, "since": iso(since), "pull_requests": keep},
    )
    kinds: Counter[str] = Counter()
    for p in keep:
        prefix = next((x for x in PR_BRANCH_PREFIXES if p["head_branch"].startswith(x)), None)
        kinds[(prefix or "deploy").rstrip("/-")] += 1
    w.counts.update(
        {"pull_requests_listed": len(prs), "pull_requests": len(keep), "by_kind": dict(kinds)}
    )


# --------------------------------------------------------------------------- kubectl
#: Name, kubectl arguments and projection of every snapshot. Only the fields listed in the
#: projections are kept: annotations, env values, volumes, args and Helm values carry
#: configuration and (as checksums or values) secret-like text, so they are never stored.
KUBE_SNAPSHOTS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("rollout-model-api", ("-n", "serving", "get", "rollout", "model-api"), "rollout"),
    ("analysisruns-serving", ("-n", "serving", "get", "analysisruns"), "generic"),
    ("replicasets-serving", ("-n", "serving", "get", "replicasets"), "generic"),
    ("hpa-serving", ("-n", "serving", "get", "hpa"), "generic"),
    ("applications-argocd", ("-n", "argocd", "get", "applications"), "application"),
    ("pods-all", ("get", "pods", "--all-namespaces"), "pod"),
    ("events-serving", ("-n", "serving", "get", "events"), "event"),
    ("events-mlops-core", ("-n", "mlops-core", "get", "events"), "event"),
)
#: Env variables of the Rollout's pod template whose values are kept.
ROLLOUT_ENV_VALUES = ("MODEL_NAME", "MODEL_VERSION")


def _d(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _owners(meta: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {"kind": o.get("kind"), "name": o.get("name")}
        for o in meta.get("ownerReferences") or []
        if isinstance(o, Mapping)
    ]


def _meta(obj: Mapping[str, Any]) -> dict[str, Any]:
    meta = _d(obj.get("metadata"))
    return {
        "name": meta.get("name"),
        "namespace": meta.get("namespace"),
        "labels": meta.get("labels") or {},
        "creationTimestamp": meta.get("creationTimestamp"),
        "owners": _owners(meta),
    }


def _strip(value: Any) -> Any:
    """``value`` without any ``annotations`` and with env variables reduced to their names."""
    if isinstance(value, list):
        return [_strip(v) for v in value]
    if not isinstance(value, dict):
        return value
    out: dict[str, Any] = {}
    for key, item in value.items():
        if key == "annotations":
            continue
        if key == "env" and isinstance(item, list):
            out[key] = [{"name": e.get("name")} for e in item if isinstance(e, Mapping)]
        else:
            out[key] = _strip(item)
    return out


def project_pod(obj: Mapping[str, Any]) -> dict[str, Any]:
    meta, spec, status = _d(obj.get("metadata")), _d(obj.get("spec")), _d(obj.get("status"))
    statuses = {
        s.get("name"): s for s in status.get("containerStatuses") or [] if isinstance(s, Mapping)
    }
    containers = []
    for ctr in spec.get("containers") or []:
        st = _d(statuses.get(ctr.get("name")))
        res = _d(ctr.get("resources"))
        containers.append(
            {
                "name": ctr.get("name"),
                "image": ctr.get("image"),
                "imageID": st.get("imageID"),
                "ready": st.get("ready"),
                "restartCount": st.get("restartCount"),
                "state": st.get("state"),
                "requests": res.get("requests"),
                "limits": res.get("limits"),
            }
        )
    return {
        "namespace": meta.get("namespace"),
        "name": meta.get("name"),
        "phase": status.get("phase"),
        "node": spec.get("nodeName"),
        "creationTimestamp": meta.get("creationTimestamp"),
        "startTime": status.get("startTime"),
        "owners": _owners(meta),
        "labels": meta.get("labels") or {},
        "containers": containers,
    }


def project_rollout(obj: Mapping[str, Any]) -> dict[str, Any]:
    meta, spec = _d(obj.get("metadata")), _d(obj.get("spec"))
    pod_spec = _d(_d(spec.get("template")).get("spec"))
    containers = []
    for ctr in pod_spec.get("containers") or []:
        env = [e for e in ctr.get("env") or [] if isinstance(e, Mapping)]
        containers.append(
            {
                "name": ctr.get("name"),
                "image": ctr.get("image"),
                "env_names": [e.get("name") for e in env],
                "env": {
                    e["name"]: e.get("value") for e in env if e.get("name") in ROLLOUT_ENV_VALUES
                },
            }
        )
    canary = _d(_d(spec.get("strategy")).get("canary"))
    return {
        "metadata": {
            "name": meta.get("name"),
            "labels": meta.get("labels") or {},
            "generation": meta.get("generation"),
        },
        "spec": {
            "replicas": spec.get("replicas"),
            "selector": spec.get("selector"),
            "strategy_steps": _strip(canary.get("steps")),
            "containers": containers,
        },
        "status": obj.get("status"),
    }


def project_generic(obj: Mapping[str, Any]) -> dict[str, Any]:
    """ReplicaSet, AnalysisRun, HorizontalPodAutoscaler (AnalysisRun measurements kept).

    The spec loses every ``annotations`` and every env value; a pod template also loses its
    volumes and the containers' args, command and volume mounts.
    """
    spec = _strip(obj.get("spec"))
    pod_spec = _d(_d(_d(spec).get("template")).get("spec"))
    pod_spec.pop("volumes", None)
    for key in ("containers", "initContainers"):
        for ctr in pod_spec.get(key) or []:
            for drop in ("args", "command", "volumeMounts"):
                if isinstance(ctr, dict):
                    ctr.pop(drop, None)
    return {
        "kind": obj.get("kind"),
        "metadata": _meta(obj),
        "spec": spec,
        "status": _strip(obj.get("status")),
    }


def project_application(obj: Mapping[str, Any]) -> dict[str, Any]:
    spec, status = _d(obj.get("spec")), _d(obj.get("status"))
    sources = [spec["source"]] if isinstance(spec.get("source"), Mapping) else []
    sources += [s for s in spec.get("sources") or [] if isinstance(s, Mapping)]
    return {
        "name": _d(obj.get("metadata")).get("name"),
        "sources": [
            {
                "repoURL": s.get("repoURL"),
                "path": s.get("path"),
                "chart": s.get("chart"),
                "targetRevision": s.get("targetRevision"),
                "helm_parameters": [
                    {"name": p.get("name"), "value": p.get("value")}
                    for p in _d(s.get("helm")).get("parameters") or []
                    if isinstance(p, Mapping)
                ],
            }
            for s in sources
        ],
        "sync": status.get("sync"),
        "health": status.get("health"),
        "operationState": status.get("operationState"),
        "history": status.get("history"),
    }


def project_event(obj: Mapping[str, Any]) -> dict[str, Any]:
    keep = ("type", "reason", "message", "count", "firstTimestamp", "lastTimestamp", "eventTime")
    involved = _d(obj.get("involvedObject"))
    return {
        **{k: obj.get(k) for k in keep},
        "object": {k: involved.get(k) for k in ("kind", "namespace", "name")},
        "source": obj.get("source") or obj.get("reportingComponent"),
    }


PROJECTIONS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "pod": project_pod,
    "rollout": project_rollout,
    "generic": project_generic,
    "application": project_application,
    "event": project_event,
}


def part_cluster(c: Collector, w: PartWriter) -> None:
    errors = []
    for name, args, kind in KUBE_SNAPSHOTS:
        code, out, err = c.services.tool(
            ["kubectl", "--context", KUBE_CONTEXT, *args, "-o", "json"]
        )
        if code != 0:
            errors.append(f"{name}: exit {code}: {err.strip()[-300:]}")
            w.counts[name] = None
            continue
        doc = json.loads(out)
        project = PROJECTIONS[kind]
        if "items" in doc:
            items = [project(i) for i in doc.get("items") or [] if isinstance(i, Mapping)]
            w.json(f"{name}.json", {"kind": doc.get("kind"), "projection": kind, "items": items})
            w.counts[name] = len(items)
        else:
            w.json(f"{name}.json", {"projection": kind, "item": project(doc)})
            w.counts[name] = 1
    if errors:
        raise CollectError("; ".join(errors))


PART_FUNCS: dict[str, Callable[[Collector, PartWriter], None]] = {
    "monitoring": part_monitoring,
    "reference": part_reference,
    "predictions": part_predictions,
    "stores": part_stores,
    "mlflow": part_mlflow,
    "models": part_models,
    "airflow": part_airflow,
    "mail": part_mail,
    "alerts": part_alerts,
    "github": part_github,
    "cluster": part_cluster,
}


# --------------------------------------------------------------------------- collector
class Collector:
    """Runs every part that is not skipped into a new folder ``<run>/collected-<stamp>``."""

    def __init__(
        self,
        options: CollectOptions,
        services: Services,
        *,
        redact: Redactor | None = None,
        lineage: Mapping[str, Any] | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.options = options
        self.services = services
        self.redact = redact or Redactor()
        self.lineage = dict(lineage or {})
        self.now = now
        self.clock = clock

    def out_dir(self) -> Path:
        return self.options.run / f"collected-{self.now().strftime('%Y%m%dT%H%M%SZ')}"

    def run(self) -> tuple[int, dict[str, Any]]:
        """Collect; ``(exit code, manifest)``. Exit code 0 only when no part failed."""
        out = self.out_dir()
        out.mkdir(parents=False, exist_ok=False)  # never write into an existing folder
        started = self.now()
        t0 = self.clock()
        parts: dict[str, Any] = {}
        for name in PARTS:
            if name in self.options.skip:
                parts[name] = {"state": "skipped"}
                continue
            log.info("collect %s", name)
            writer = PartWriter(out, name, self.redact)
            p0 = self.clock()
            entry: dict[str, Any] = {"state": "ok"}
            try:
                PART_FUNCS[name](self, writer)
            except Exception as exc:  # every part is independent
                entry = {
                    "state": "failed",
                    "error": self.redact(f"{type(exc).__name__}: {exc}")[:2000],
                }
                log.error("part %s failed: %s", name, entry["error"])
            entry.update(
                {
                    "seconds": round(self.clock() - p0, 2),
                    "counts": writer.counts,
                    "files": writer.files,
                    "redacted_objects": writer.redacted,
                }
            )
            parts[name] = entry
        # A secret learnt during a later part (the Airflow token) is removed from earlier files.
        swept = 0
        for path in sorted(p for p in out.rglob("*") if p.is_file()):
            clean, changed = redact_bytes(path.read_bytes(), path.name, self.redact)
            if changed:
                path.write_bytes(clean)
                swept += 1
        failed = [n for n, p in parts.items() if p["state"] == "failed"]
        manifest = {
            "format": 1,
            "folder": out.name,
            "started_utc": iso(started),
            "finished_utc": iso(self.now()),
            "seconds": round(self.clock() - t0, 2),
            **self.lineage,
            "options": self.options.public(),
            "read_only": True,
            "parts": parts,
            "failed_parts": failed,
            "files_redacted_after_parts": swept,
            "exit_code": 1 if failed else 0,
        }
        (out / "manifest.json").write_text(
            self.redact(json.dumps(manifest, indent=2, default=str)) + "\n", encoding="utf-8"
        )
        return manifest["exit_code"], manifest


# --------------------------------------------------------------------------- command line
def add_collect_parser(rsub: Any) -> None:
    """The ``replay collect`` sub-command."""
    p = rsub.add_parser("collect", help="save, read-only, what the cluster holds about a run")
    p.add_argument("--run", type=Path, required=True, help="replay output folder")
    p.add_argument(
        "--env-file",
        type=Path,
        default=REPO_ROOT / "deploy" / ".env",
        help="Airflow admin login and object-store keys (deploy/.env)",
    )
    p.add_argument("--object-store", default=DEFAULTS["object_store"])
    p.add_argument("--mlflow", default=DEFAULTS["mlflow"])
    p.add_argument("--airflow", default=DEFAULTS["airflow"])
    p.add_argument("--mailpit", default=DEFAULTS["mailpit"])
    p.add_argument("--prometheus", default=DEFAULTS["prometheus"])
    p.add_argument("--repo", default=DEFAULT_REPO, help=f"OWNER/NAME (default {DEFAULT_REPO})")
    p.add_argument("--since", default=None, help="UTC time (default: start of the replay)")
    p.add_argument("--skip", nargs="+", default=[], choices=PARTS, metavar="PART")
    p.add_argument(
        "--keep-predictions", action="store_true", help="also store the prediction-log objects"
    )
    p.add_argument(
        "--keep-models",
        action="store_true",
        help="also store the model files of every registered version (local evidence)",
    )


def options_from_args(args: Any) -> CollectOptions:
    run = Path(args.run)
    if not run.is_dir():
        raise CollectError(f"--run is not a folder: {run}")
    if args.since:
        try:
            since, source = parse_time(args.since), "option"
        except ValueError:
            raise CollectError(f"--since is not an ISO time: {args.since!r}") from None
    else:
        found = since_of_run(run)
        if found is None:
            raise CollectError(f"{run} holds no replay state or summary: --since is required")
        since, source = found, "run"
    return CollectOptions(
        run=run,
        since=since,
        since_source=source,
        env_file=Path(args.env_file),
        object_store=args.object_store,
        mlflow=args.mlflow,
        airflow=args.airflow,
        mailpit=args.mailpit,
        prometheus=args.prometheus,
        repo=args.repo,
        skip=tuple(args.skip),
        keep_predictions=args.keep_predictions,
        keep_models=args.keep_models,
    )


def build_services(options: CollectOptions, redact: Redactor) -> Services:
    """The real clients; credentials only from the env file, never stored or printed."""
    from harness.replay.clients import ObjectStoreClient

    env = read_env_file(options.env_file)
    redact.add(*secret_values(env))

    def s3() -> S3Reader:
        missing = [k for k in ("S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY") if not env.get(k)]
        if missing:
            raise CollectError(f"{options.env_file}: missing {', '.join(missing)}")
        store = ObjectStoreClient(
            options.object_store,
            env["S3_ACCESS_KEY_ID"],
            env["S3_SECRET_ACCESS_KEY"],
            env.get("S3_REGION") or "us-east-1",
            redact=redact,
        )
        return store.client()  # type: ignore[return-value]  # boto3 client: list/get only

    cache: dict[str, Any] = {}

    def s3_once() -> S3Reader:
        if "s3" not in cache:
            cache["s3"] = s3()
        return cache["s3"]

    def airflow() -> AirflowClient:
        if "airflow" not in cache:
            missing = [
                k for k in ("AIRFLOW_ADMIN_USER", "AIRFLOW_ADMIN_PASSWORD") if not env.get(k)
            ]
            if missing:
                raise CollectError(f"{options.env_file}: missing {', '.join(missing)}")
            cache["airflow"] = AirflowClient(
                options.airflow,
                env["AIRFLOW_ADMIN_USER"],
                env["AIRFLOW_ADMIN_PASSWORD"],
                redact=redact,
            )
        return cache["airflow"]

    return Services(
        s3=s3_once,
        mlflow=lambda: MlflowClientReader(options.mlflow),
        airflow=airflow,
        http=TextTransport(),
    )


def main(args: Any) -> int:
    """``replay collect``: exit code 0 (every part ok), 1 (a part failed), 2 (bad options)."""
    try:
        options = options_from_args(args)
    except CollectError as exc:
        log.error("%s", exc)
        return 2
    from harness.replay.driver import default_lineage

    redact = Redactor()
    services = build_services(options, redact)
    collector = Collector(options, services, redact=redact, lineage=default_lineage())
    try:
        code, manifest = collector.run()
    except FileExistsError as exc:
        log.error("output folder exists, nothing written: %s", exc.filename)
        return 2
    summary = {
        "folder": (options.run / manifest["folder"]).as_posix(),
        "exit_code": code,
        "seconds": manifest["seconds"],
        "parts": {
            n: {k: p.get(k) for k in ("state", "seconds", "counts", "error") if k in p}
            for n, p in manifest["parts"].items()
        },
    }
    print(redact(json.dumps(summary, indent=2, default=str)))
    return code
