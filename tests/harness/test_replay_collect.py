"""``replay collect`` against fakes of the object store, MLflow, Airflow, Mailpit, Prometheus,
``gh`` and ``kubectl`` (offline)."""

from __future__ import annotations

import csv
import gzip
import io
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import pytest

from harness.__main__ import main as harness_main
from harness.replay import collect as col
from harness.replay.clients import AirflowClient, Redactor
from mlops_framework.promotion.http import HttpResponse, RetryPolicy

PASSWORD = "Air-flow-c0llect-pw"
ACCESS = "collect-access-key-id"
SECRET = "collect-secret-key-value"
TOKEN = "jwt-collect-token-xyz"
SECRETS = (PASSWORD, ACCESS, SECRET, TOKEN)
SINCE = datetime(2026, 12, 8, 0, 0, tzinfo=UTC)
NOW = datetime(2026, 12, 8, 20, 0, 0, tzinfo=UTC)
MODIFIED = datetime(2026, 12, 8, 12, 0, 0, tzinfo=UTC)


# --------------------------------------------------------------------------- fakes
def _pred_object(records: Sequence[Mapping[str, Any]]) -> bytes:
    return gzip.compress("".join(json.dumps(r) + "\n" for r in records).encode())


def _pred(date: str, version: str, cls: str, extra: str = "") -> dict[str, Any]:
    return {
        "ts": f"{date}T10:00:00Z",
        "inputs": {"pickup_datetime": f"{date}T08:00:00", "PULocationID": 1, "note": extra},
        "prediction": 10.0,
        "model_version": version,
        "traffic_class": cls,
    }


def default_buckets() -> dict[str, dict[str, bytes]]:
    return {
        "monitoring": {
            "drift/dt=2024-01-08/report.json": b'{"status": "ok"}',
            "performance/2024-01/report.json": b'{"mae": 2.7}',
        },
        "reference": {
            "nyc-green-duration/v1/reference.parquet": b"PAR1" + b"\x00" * 50,
            "nyc-green-duration/v1/reference_meta.json": b'{"version": 1}',
        },
        "predictions": {
            "green/dt=2024-01-01/model_version=1/w-a-000001.jsonl.gz": _pred_object(
                [_pred("2024-01-01", "1", "live")] * 3 + [_pred("2024-01-01", "1", "warmup")]
            ),
            "green/dt=2024-01-02/model_version=2/w-a-000002.jsonl.gz": _pred_object(
                [_pred("2024-01-02", "2", "live")] * 2
            ),
        },
        "raw": {"green/2024-01/green_tripdata_2024-01.parquet": b"x" * 10},
        "validated": {"green/2024-01/validated.parquet": b"y" * 5},
        "quarantine": {},
        "features": {"green/2024-01/features.parquet": b"z" * 7},
        "tlc-mirror": {"trip-data/green_tripdata_2024-01.parquet": b"x" * 10},
    }


class FakeS3:
    """list_objects_v2 (pages of two keys) and get_object; a missing bucket raises."""

    def __init__(self, buckets: dict[str, dict[str, bytes]]) -> None:
        self.buckets = buckets
        self.calls: list[str] = []

    def list_objects_v2(self, **kw: Any) -> dict[str, Any]:
        self.calls.append("list")
        bucket = self.buckets.get(kw["Bucket"])
        if bucket is None:
            raise RuntimeError(f"NoSuchBucket {kw['Bucket']}")
        keys = sorted(bucket)
        start = int(kw.get("ContinuationToken") or 0)
        page = keys[start : start + 2]
        more = start + 2 < len(keys)
        return {
            "Contents": [
                {"Key": k, "Size": len(bucket[k]), "LastModified": MODIFIED, "ETag": '"e"'}
                for k in page
            ],
            "IsTruncated": more,
            "NextContinuationToken": str(start + 2) if more else None,
        }

    def get_object(self, **kw: Any) -> dict[str, Any]:
        self.calls.append("get")
        return {"Body": io.BytesIO(self.buckets[kw["Bucket"]][kw["Key"]])}


class FakeMlflow:
    def __init__(self, tag: str = "x") -> None:
        self.tag = tag

    def runs(self) -> list[dict[str, Any]]:
        return [
            {
                "run_id": "r1",
                "experiment_id": "1",
                "experiment_name": "nyc-green-duration",
                "status": "FINISHED",
                "params": {"seed": "42"},
                "metrics": {"val_mae": 2.67},
                "tags": {"note": self.tag},
            }
        ]

    def versions(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "nyc-green-duration",
                "version": "1",
                "run_id": "r1",
                "source": "models:/m-a",
                "aliases": ["champion"],
            }
        ]

    def run_file(self, run_id: str, path: str, dst: Path) -> Path | None:
        from mlops_framework.common.lineage import model_text_sha256

        files = {
            "stages/fit.json": json.dumps(
                {
                    "stage": "fit",
                    "variants": {
                        "a": {
                            "model_uri": "models:/m-a",
                            "booster_sha256": model_text_sha256(BOOSTERS["a"]),
                        },
                        "b": {"model_uri": "models:/m-b", "booster_sha256": "other"},
                    },
                    "note": self.tag,
                }
            ).encode(),
            "b0/b0_table.parquet": b"PAR1-b0-table",
        }
        if run_id != "r1" or path not in files:
            return None
        dst.mkdir(parents=True, exist_ok=True)
        target = dst / Path(path).name
        target.write_bytes(files[path])
        return target

    def model_files(self, model_uri: str, dst: Path) -> Path:
        variant = model_uri.removeprefix("models:/m-")
        folder = dst / "artifacts"
        folder.mkdir(parents=True)
        (folder / "booster.txt").write_bytes(BOOSTERS[variant])
        (folder / "category_state.json").write_text('{"x": 1}', encoding="utf-8")
        (folder / "feature_spec.json").write_text(f'{{"v": "{variant}"}}', encoding="utf-8")
        return folder


BOOSTERS = {"a": b"tree\r\nversion=v4\r\n", "b": b"tree\nversion=v4-b\n"}


def _runs(dag: str) -> list[dict[str, Any]]:
    if dag == "training":
        return [
            {
                "dag_run_id": "old",
                "run_type": "manual",
                "state": "success",
                "run_after": "2026-12-07T10:00:00Z",
            },
            {
                "dag_run_id": "t1",
                "run_type": "asset_triggered",
                "state": "success",
                "run_after": "2026-12-08T10:00:00Z",
                "conf": {},
            },
        ]
    if dag == "monitoring":
        return [
            {
                "dag_run_id": f"m{i}",
                "run_type": "manual",
                "state": "success",
                "run_after": f"2026-12-08T1{i}:00:00Z",
                "conf": {"date": "2024-01-0" + str(i + 1)},
            }
            for i in range(3)
        ]
    return []


class FakeAirflow:
    """Transport of the Airflow REST API: login, dag runs (paged by one), tasks, XComs."""

    def __init__(self, conf_extra: str = "") -> None:
        self.conf_extra = conf_extra
        self.requests: list[tuple[str, str, dict[str, Any]]] = []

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
        path = urlsplit(url).path
        self.requests.append((method, path, dict(params or {})))
        if path == "/auth/token":
            assert json_body["password"] == PASSWORD
            return HttpResponse(201, {}, {"access_token": TOKEN})
        assert method == "GET", "the collector only reads"
        assert headers["Authorization"] == f"Bearer {TOKEN}"
        parts = path.strip("/").split("/")
        dag = parts[3]
        if path.endswith("/dagRuns"):
            runs = _runs(dag)
            if self.conf_extra and runs:
                runs[-1]["conf"] = {"note": self.conf_extra}
            off = int(params["offset"])
            return HttpResponse(
                200, {}, {"dag_runs": runs[off : off + 1], "total_entries": len(runs)}
            )
        if path.endswith("/upstreamAssetEvents"):
            return HttpResponse(200, {}, {"asset_events": [{"extra": {"month": "2024-01"}}]})
        if path.endswith("/taskInstances"):
            return HttpResponse(
                200,
                {},
                {
                    "task_instances": [
                        {"task_id": "a", "state": "success", "try_number": 1},
                        {"task_id": "b", "state": "skipped", "try_number": 0},
                        {"task_id": "c", "state": "success", "try_number": 2},
                    ]
                },
            )
        if path.endswith("/xcomEntries/return_value"):
            if parts[7] == "c":
                return HttpResponse(404, {}, {"detail": "no xcom"})
            return HttpResponse(200, {}, {"value": {"run": parts[5], "task": parts[7]}})
        raise AssertionError(path)


class FakeHttp:
    """Mailpit and Prometheus."""

    def __init__(self, mail_text: str = "Firing alert body") -> None:
        self.mail_text = mail_text
        self.queries: list[dict[str, Any]] = []
        self.fail_prometheus = False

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
        assert method == "GET"
        parts = urlsplit(url)
        if parts.port == 18025:
            if parts.path == "/api/v1/messages":
                msgs = [
                    {
                        "ID": f"id{i}",
                        "Created": t,
                        "From": {"Address": "alertmanager@mlops.local"},
                        "To": [{"Address": "operator@mlops.local"}],
                        "Subject": s,
                    }
                    for i, (t, s) in enumerate(
                        [
                            ("2026-12-08T17:30:10.23Z", "[FIRING:1] ModelApiHighLatency"),
                            ("2026-12-08T09:00:00Z", "[RESOLVED] AirflowDagRunFailed"),
                            ("2026-12-07T09:00:00Z", "[FIRING:1] old"),
                        ]
                    )
                ]
                start, limit = int(params["start"]), 2
                return HttpResponse(
                    200, {}, {"messages": msgs[start : start + limit], "messages_count": 3}
                )
            assert parts.path.endswith("/raw"), "only the raw message (does not mark it read)"
            body = self.mail_text * (1 if parts.path.startswith("/api/v1/message/id1") else 400)
            raw = f"From: a@b\nTo: c@d\nSubject: s\nContent-Type: text/plain\n\n{body}\n"
            return HttpResponse(200, {}, raw)
        if parts.port == 19090:
            if self.fail_prometheus:
                return HttpResponse(503, {}, None)
            assert parts.path == "/api/v1/query_range"
            self.queries.append(dict(params or {}))
            start = float(params["start"])
            return HttpResponse(
                200,
                {},
                {
                    "status": "success",
                    "data": {
                        "resultType": "matrix",
                        "result": [
                            {
                                "metric": {
                                    "__name__": "ALERTS",
                                    "alertname": "ModelApiHighLatency",
                                    "alertstate": "firing",
                                    "severity": "warning",
                                },
                                "values": [[start + 60, "1"], [start + 90, "1"]],
                            },
                            {
                                "metric": {"alertname": "Other", "alertstate": "pending"},
                                "values": [[start + 30, "1"]],
                            },
                        ],
                    },
                },
            )
        raise AssertionError(url)


def _prs(title_extra: str = "") -> list[dict[str, Any]]:
    def pr(n: int, branch: str, title: str, created: str) -> dict[str, Any]:
        return {
            "number": n,
            "title": title,
            "headRefName": branch,
            "author": {"login": "app/mlops-bot"},
            "createdAt": created,
            "mergedAt": None,
            "closedAt": None,
            "state": "OPEN",
            "mergeCommit": None,
            "files": [{"path": "deploy/kind/model-api-values.yaml"}],
        }

    return [
        pr(1, "promote/model-v2", "Promote model v2" + title_extra, "2026-12-08T12:00:00Z"),
        pr(2, "promote/model-v1", "Promote model v1", "2026-12-07T12:00:00Z"),
        pr(3, "release/abc", "Deploy model-api abc by digest", "2026-12-01T12:00:00Z"),
        pr(4, "feature/x", "Something else", "2026-12-08T13:00:00Z"),
        pr(5, "data/pointer-2024-01", "Pointer 2024-01", "2026-12-08T14:00:00Z"),
    ]


class FakeTools:
    def __init__(self, secret_text: str = "") -> None:
        self.secret_text = secret_text
        self.calls: list[list[str]] = []
        self.fail: set[str] = set()

    def __call__(self, argv: Sequence[str]) -> tuple[int, str, str]:
        argv = list(argv)
        self.calls.append(argv)
        if argv[0] == "gh":
            assert argv[1:3] == ["pr", "list"], "gh is used read-only"
            return 0, json.dumps(_prs(self.secret_text)), ""
        assert argv[0] == "kubectl"
        assert argv[1:3] == ["--context", "kind-mlops"]
        assert "get" in argv, "kubectl is used read-only"
        name = " ".join(argv[3:])
        if any(f in name for f in self.fail):
            return 1, "", "error: the server doesn't have a resource type"
        if "rollout" in argv:
            return 0, json.dumps({"kind": "Rollout", "status": {"phase": "Healthy"}}), ""
        item = {"metadata": {"name": "p"}, "env": self.secret_text}
        return 0, json.dumps({"kind": "List", "items": [item, item]}), ""


@pytest.fixture
def world() -> SimpleNamespace:
    return SimpleNamespace(
        s3=FakeS3(default_buckets()),
        mlflow=FakeMlflow(),
        airflow=FakeAirflow(),
        http=FakeHttp(),
        tools=FakeTools(),
    )


def make_collector(
    tmp_path: Path, w: SimpleNamespace, *, redact: Redactor | None = None, **opts: Any
) -> col.Collector:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    redact = redact or Redactor()
    options = col.CollectOptions(run=run, since=SINCE, env_file=Path("deploy/.env"), **opts)
    airflow = AirflowClient(
        options.airflow,
        "admin",
        PASSWORD,
        w.airflow,
        policy=RetryPolicy(attempts=1),
        redact=redact,
    )
    services = col.Services(
        s3=lambda: w.s3,
        mlflow=lambda: w.mlflow,
        airflow=lambda: airflow,
        http=w.http,
        tool=w.tools,
        policy=RetryPolicy(attempts=1),
        sleep=lambda s: None,
    )
    return col.Collector(
        options, services, redact=redact, lineage={"git_commit": "abc"}, now=lambda: NOW
    )


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------- tests
def test_every_part_writes_what_is_specified(tmp_path: Path, world: SimpleNamespace) -> None:
    code, manifest = make_collector(tmp_path, world).run()
    out = tmp_path / "run" / "collected-20261208T200000Z"
    assert code == 0
    assert manifest["failed_parts"] == []
    assert {p["state"] for p in manifest["parts"].values()} == {"ok"}
    disk = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert disk["git_commit"] == "abc"
    assert disk["options"]["since"] == "2026-12-08T00:00:00+00:00"

    # monitoring: every object as stored, index with sha256
    stored = out / "monitoring" / "objects" / "drift" / "dt=2024-01-08" / "report.json"
    assert stored.read_bytes() == b'{"status": "ok"}'
    index = _csv(out / "monitoring" / "index.csv")
    assert [r["key"] for r in index] == [
        "drift/dt=2024-01-08/report.json",
        "performance/2024-01/report.json",
    ]
    import hashlib

    assert index[0]["sha256"] == hashlib.sha256(b'{"status": "ok"}').hexdigest()
    assert index[0]["size"] == "16"
    assert index[0]["last_modified"] == "2026-12-08T12:00:00+00:00"

    # reference: only the meta file, index of all keys
    ref = out / "reference" / "objects" / "nyc-green-duration" / "v1"
    assert [p.name for p in ref.iterdir()] == ["reference_meta.json"]
    assert len(_csv(out / "reference" / "index.csv")) == 2

    # predictions: index and counts; objects not kept
    assert not (out / "predictions" / "objects").exists()
    counts = _csv(out / "predictions" / "counts.csv")
    assert counts == [
        {
            "pickup_date": "2024-01-01",
            "model_version": "1",
            "traffic_class": "live",
            "records": "3",
        },
        {
            "pickup_date": "2024-01-01",
            "model_version": "1",
            "traffic_class": "warmup",
            "records": "1",
        },
        {
            "pickup_date": "2024-01-02",
            "model_version": "2",
            "traffic_class": "live",
            "records": "2",
        },
    ]
    assert manifest["parts"]["predictions"]["counts"]["records"] == 6

    # stores: one index per bucket (an empty bucket gives a header only)
    for bucket in col.STORE_BUCKETS:
        assert (out / "stores" / f"{bucket}.csv").is_file()
    assert manifest["parts"]["stores"]["counts"] == {
        "raw": 1,
        "validated": 1,
        "quarantine": 0,
        "features": 1,
        "tlc-mirror": 1,
    }

    # mlflow
    runs = json.loads((out / "mlflow" / "runs.json").read_text(encoding="utf-8"))
    assert runs["runs"][0]["metrics"] == {"val_mae": 2.67}
    assert manifest["parts"]["mlflow"]["counts"]["aliases"] == {"champion": "1"}

    # airflow: runs since --since, asset events, task instances with XComs (success only)
    dag_runs = json.loads((out / "airflow" / "dag_runs.json").read_text(encoding="utf-8"))
    ids = [(r["dag_id"], r["run_id"]) for r in dag_runs["dag_runs"]]
    assert ids == [
        ("training", "t1"),
        ("monitoring", "m0"),
        ("monitoring", "m1"),
        ("monitoring", "m2"),
    ]
    assert dag_runs["dag_runs"][0]["asset_events"] == [{"extra": {"month": "2024-01"}}]
    tis = json.loads((out / "airflow" / "task_instances.json").read_text(encoding="utf-8"))
    first = tis["runs"][0]["tasks"]
    assert [t["return_value"] for t in first] == [{"run": "t1", "task": "a"}, None, None]
    assert first[2]["try_number"] == 2
    xcom_calls = [p for m, p, _ in world.airflow.requests if "xcomEntries" in p]
    assert all("/b/" not in p for p in xcom_calls)  # no XCom call for a skipped task

    # mail: since --since, oldest first, text up to 4,000 characters
    mail = json.loads((out / "mail" / "messages.json").read_text(encoding="utf-8"))
    assert [m["subject"] for m in mail["messages"]] == [
        "[RESOLVED] AirflowDagRunFailed",
        "[FIRING:1] ModelApiHighLatency",
    ]
    assert mail["messages"][0]["text"].strip() == "Firing alert body"
    assert len(mail["messages"][1]["text"]) == col.MAIL_TEXT_LIMIT
    assert mail["messages"][1]["text_truncated"] is True
    assert mail["messages"][0]["to"] == ["operator@mlops.local"]

    # alerts: raw answer and the firing table
    assert world.http.queries[0]["step"] == "30s"
    assert world.http.queries[0]["query"] == "ALERTS"
    table = _csv(out / "alerts" / "alerts.csv")
    assert [r["alertname"] for r in table] == ["ModelApiHighLatency"]
    assert table[0]["first_firing"] == "2026-12-08T00:01:00+00:00"
    assert json.loads(table[0]["labels"]) == {
        "alertname": "ModelApiHighLatency",
        "severity": "warning",
    }
    raw = json.loads((out / "alerts" / "query_range.json").read_text(encoding="utf-8"))
    assert raw["chunks"][0]["response"]["status"] == "success"

    # github: branch prefixes since --since, every "Deploy model-api" pull request
    prs = json.loads((out / "github" / "pull_requests.json").read_text(encoding="utf-8"))
    assert [p["number"] for p in prs["pull_requests"]] == [1, 3, 5]
    assert prs["pull_requests"][0]["author"] == "app/mlops-bot"
    assert prs["pull_requests"][0]["files"] == ["deploy/kind/model-api-values.yaml"]
    assert prs["pull_requests"][1]["since_match"] is False

    # cluster: one JSON per snapshot, only "get" calls
    names = {p.stem for p in (out / "cluster").iterdir()}
    assert names == {n for n, _, _ in col.KUBE_SNAPSHOTS}
    assert manifest["parts"]["cluster"]["counts"]["pods-all"] == 2
    assert all(f.startswith("cluster/") for f in manifest["parts"]["cluster"]["files"])


def test_keep_predictions_stores_the_objects(tmp_path: Path, world: SimpleNamespace) -> None:
    _, manifest = make_collector(tmp_path, world, keep_predictions=True).run()
    out = tmp_path / "run" / "collected-20261208T200000Z" / "predictions" / "objects"
    key = "green/dt=2024-01-01/model_version=1/w-a-000001.jsonl.gz"
    assert (out / key).read_bytes() == world.s3.buckets["predictions"][key]
    assert manifest["parts"]["predictions"]["counts"]["objects_kept"] == 2


def test_failing_part_does_not_stop_the_others(tmp_path: Path, world: SimpleNamespace) -> None:
    del world.s3.buckets["quarantine"]
    world.http.fail_prometheus = True
    world.tools.fail = {"analysisruns"}

    def broken() -> Any:
        raise RuntimeError(f"cannot reach MLflow with key {SECRET}")

    collector = make_collector(tmp_path, world, redact=Redactor([SECRET]))
    collector.services.mlflow = broken
    code, manifest = collector.run()
    parts = manifest["parts"]
    assert code == 1
    assert manifest["failed_parts"] == ["stores", "mlflow", "models", "alerts", "cluster"]
    assert parts["mlflow"]["error"] == "RuntimeError: cannot reach MLflow with key ***"
    assert "HTTP 503" in parts["alerts"]["error"]
    assert "quarantine" in parts["stores"]["error"]
    # the other buckets and snapshots of a failed part are still written
    assert parts["stores"]["counts"]["raw"] == 1
    assert parts["stores"]["counts"]["quarantine"] is None
    assert parts["cluster"]["counts"]["pods-all"] == 2
    for name in ("monitoring", "reference", "predictions", "airflow", "mail", "github"):
        assert parts[name]["state"] == "ok"


def test_existing_output_folder_is_never_written_into(
    tmp_path: Path, world: SimpleNamespace
) -> None:
    collector = make_collector(tmp_path, world)
    existing = tmp_path / "run" / "collected-20261208T200000Z"
    existing.mkdir()
    (existing / "keep.txt").write_text("old", encoding="utf-8")
    with pytest.raises(FileExistsError):
        collector.run()
    assert [p.name for p in existing.iterdir()] == ["keep.txt"]
    assert world.s3.calls == []
    assert world.tools.calls == []


def test_skip(tmp_path: Path, world: SimpleNamespace) -> None:
    code, manifest = make_collector(
        tmp_path, world, skip=("predictions", "github", "cluster")
    ).run()
    out = tmp_path / "run" / "collected-20261208T200000Z"
    assert code == 0
    for name in ("predictions", "github", "cluster"):
        assert manifest["parts"][name] == {"state": "skipped"}
        assert not (out / name).exists()
    assert world.tools.calls == []
    assert manifest["parts"]["monitoring"]["state"] == "ok"


def test_no_secret_in_any_output_file(tmp_path: Path, world: SimpleNamespace) -> None:
    """Secrets given to the clients (and echoed by services) never reach a written file."""
    leak = f" {PASSWORD} {ACCESS} {SECRET} {TOKEN} "
    world.s3.buckets["monitoring"]["drift/dt=2024-01-09/report.json"] = leak.encode()
    world.s3.buckets["reference"]["nyc-green-duration/v2/reference_meta.json"] = leak.encode()
    world.s3.buckets["predictions"]["green/dt=2024-01-03/model_version=1/w.jsonl.gz"] = (
        _pred_object([_pred("2024-01-03", "1", "live", extra=leak)])
    )
    world.mlflow = FakeMlflow(tag=leak)
    world.airflow = FakeAirflow(conf_extra=leak)
    world.http = FakeHttp(mail_text=leak)
    world.tools = FakeTools(secret_text=leak)
    world.tools.fail = {"events"}  # an error text is written too

    env = {
        "AIRFLOW_ADMIN_USER": "admin",
        "AIRFLOW_ADMIN_PASSWORD": PASSWORD,
        "S3_ACCESS_KEY_ID": ACCESS,
        "S3_SECRET_ACCESS_KEY": SECRET,
        "S3_REGION": "us-east-1",
    }
    redact = Redactor(col.secret_values(env))
    collector = make_collector(
        tmp_path, world, redact=redact, keep_predictions=True, keep_models=True
    )
    code, manifest = collector.run()
    assert code == 1
    assert manifest["failed_parts"] == ["cluster"]
    assert any(p == "/auth/token" for _, p, _ in world.airflow.requests)  # token in use
    files = [p for p in (tmp_path / "run").rglob("*") if p.is_file()]
    assert len(files) > 30
    for path in files:
        data = path.read_bytes()
        if path.suffix == ".gz":
            data = gzip.decompress(data)
        for secret in SECRETS:
            assert secret.encode() not in data, (path, secret)
    assert manifest["parts"]["monitoring"]["redacted_objects"] == 1
    assert manifest["parts"]["predictions"]["redacted_objects"] == 1
    # the Airflow token is learnt in a later part than mlflow: removed afterwards
    assert manifest["files_redacted_after_parts"] >= 1


def test_secret_values_of_the_env_file() -> None:
    env = {
        "AIRFLOW_ADMIN_USER": "admin",
        "AIRFLOW_ADMIN_PASSWORD": "pw1",
        "S3_ACCESS_KEY_ID": "ak",
        "S3_REGION": "us-east-1",
        "AIRFLOW_JWT_SECRET": "j",
        "AIRFLOW_FERNET_KEY": "f",
        "MLFLOW_DB_NAME": "mlflow",
    }
    assert sorted(col.secret_values(env)) == ["ak", "f", "j", "pw1"]


def test_long_period_is_queried_in_chunks(tmp_path: Path, world: SimpleNamespace) -> None:
    collector = make_collector(tmp_path, world)
    collector.options.since = NOW - timedelta(days=8)
    _, manifest = collector.run()
    assert manifest["parts"]["alerts"]["counts"]["chunks"] == 3
    step_points = [
        (float(q["end"]) - float(q["start"])) / col.ALERT_STEP_S for q in world.http.queries
    ]
    assert max(step_points) <= col.ALERT_CHUNK_POINTS


def test_mlflow_reader_pages_and_aliases() -> None:
    class Page(list):
        token: str | None = None

    def page(items: list[Any], token: str | None) -> Page:
        p = Page(items)
        p.token = token
        return p

    run = SimpleNamespace(
        info=SimpleNamespace(
            run_id="r",
            run_name="n",
            status="FINISHED",
            lifecycle_stage="active",
            start_time=1_796_000_000_000,
            end_time=None,
        ),
        data=SimpleNamespace(params={"a": "1"}, metrics={"m": 1.0}, tags={"t": "x"}),
    )
    pages = {None: page([run], "next"), "next": page([run], None)}
    client = SimpleNamespace(
        search_experiments=lambda view_type: [SimpleNamespace(experiment_id="1", name="e")],
        search_runs=lambda **kw: pages[kw["page_token"]],
        search_registered_models=lambda max_results: [
            SimpleNamespace(name="m", aliases={"champion": "2", "challenger": 3})
        ],
        search_model_versions=lambda flt, max_results: [
            SimpleNamespace(
                name="m",
                version=v,
                run_id="r",
                creation_timestamp=0,
                last_updated_timestamp=None,
                status="READY",
                tags={},
                aliases=[],
            )
            for v in (3, 2)
        ],
    )
    reader = col.MlflowClientReader("http://x", client=client)
    runs = reader.runs()
    assert len(runs) == 2
    assert runs[0]["start_time"].startswith("2026-")
    assert runs[0]["end_time"] is None
    assert runs[0]["experiment_name"] == "e"
    versions = reader.versions()
    assert [(v["version"], v["aliases"]) for v in versions] == [
        ("2", ["champion"]),
        ("3", ["challenger"]),
    ]


def test_since_from_the_run_folder(tmp_path: Path) -> None:
    run = tmp_path / "r"
    run.mkdir()
    args = SimpleNamespace(
        run=run,
        since=None,
        env_file="deploy/.env",
        object_store="o",
        mlflow="m",
        airflow="a",
        mailpit="p",
        prometheus="q",
        repo="o/n",
        skip=[],
        keep_predictions=False,
        keep_models=False,
    )
    with pytest.raises(col.CollectError, match="--since is required"):
        col.options_from_args(args)
    (run / "summary.json").write_text('{"started_utc": "2026-12-08T21:00:00+00:00"}', "utf-8")
    opts = col.options_from_args(args)
    assert opts.since == datetime(2026, 12, 8, 21, tzinfo=UTC)
    assert opts.since_source == "run"
    (run / "state.json").write_text('{"started_utc": "2026-12-08T20:00:00+00:00"}', "utf-8")
    assert col.options_from_args(args).since.hour == 20
    args.since = "2026-12-01T00:00:00Z"
    assert col.options_from_args(args).since == datetime(2026, 12, 1, tzinfo=UTC)
    args.since = "yesterday"
    with pytest.raises(col.CollectError, match="ISO"):
        col.options_from_args(args)
    args.run = tmp_path / "missing"
    with pytest.raises(col.CollectError, match="not a folder"):
        col.options_from_args(args)


def test_local_path_refuses_unsafe_keys(tmp_path: Path) -> None:
    assert col.local_path(tmp_path, "a/dt=1:2/x.json") == tmp_path / "a" / "dt=1_2" / "x.json"
    for key in ("../x", "/abs", "a/../b", ""):
        with pytest.raises(col.CollectError):
            col.local_path(tmp_path, key)


def test_command_line(
    tmp_path: Path,
    world: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from harness.replay import driver

    run = tmp_path / "run"
    run.mkdir()
    template = make_collector(tmp_path, world)
    monkeypatch.setattr(col, "build_services", lambda options, redact: template.services)
    monkeypatch.setattr(driver, "default_lineage", lambda: {"git_commit": "c"})
    argv = ["replay", "collect", "--run", str(run), "--since", "2026-12-08T00:00:00Z"]
    code = harness_main([*argv, "--skip", "github", "cluster"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0
    assert out["exit_code"] == 0
    assert out["parts"]["github"] == {"state": "skipped"}
    assert harness_main(["replay", "collect", "--run", str(run)]) == 2  # no replay: --since


CHECKSUM = "3f1c2a9be0d4477e9a1d5c6b7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f9012"
ENV_VALUE = "env-value-that-must-not-be-stored"


def _container() -> dict[str, Any]:
    return {
        "name": "api",
        "image": "ghcr.io/x/model-api@sha256:abc",
        "args": ["--token", ENV_VALUE],
        "command": ["run", ENV_VALUE],
        "env": [
            {"name": "MODEL_NAME", "value": "nyc-green-duration"},
            {"name": "MODEL_VERSION", "value": "3"},
            {"name": "DB_URL", "value": ENV_VALUE},
        ],
        "resources": {"requests": {"cpu": "100m"}, "limits": {"memory": "512Mi"}},
        "volumeMounts": [{"name": "secret-vol", "mountPath": f"/{ENV_VALUE}"}],
    }


def _template() -> dict[str, Any]:
    return {
        "metadata": {"annotations": {"checksum/extra-secrets": CHECKSUM}},
        "spec": {"containers": [_container()], "volumes": [{"name": ENV_VALUE}]},
    }


def test_cluster_projection_drops_annotations_and_env_values(
    tmp_path: Path, world: SimpleNamespace
) -> None:
    meta = {
        "name": "airflow-scheduler-0",
        "namespace": "mlops-core",
        "labels": {"app": "airflow"},
        "annotations": {"checksum/metadata-secret": CHECKSUM},
        "ownerReferences": [{"kind": "StatefulSet", "name": "airflow-scheduler"}],
    }
    pod = {
        "metadata": meta,
        "spec": {"nodeName": "n1", **_template()["spec"]},
        "status": {
            "phase": "Running",
            "containerStatuses": [
                {"name": "api", "ready": True, "restartCount": 1, "imageID": "sha256:i"}
            ],
        },
    }
    rollout = {
        "metadata": {"name": "model-api", "generation": 4, "annotations": {"a": CHECKSUM}},
        "spec": {
            "replicas": 2,
            "strategy": {"canary": {"steps": [{"setWeight": 20}]}},
            "template": _template(),
        },
        "status": {"phase": "Healthy"},
    }
    rs = {
        "kind": "ReplicaSet",
        "metadata": meta,
        "spec": {"replicas": 1, "template": _template()},
        "status": {"replicas": 1},
    }
    app = {
        "metadata": {"name": "model-api", "annotations": {"a": CHECKSUM}},
        "spec": {
            "source": {
                "repoURL": "https://github.com/o/r",
                "path": "deploy/charts/model-api",
                "targetRevision": "main",
                "helm": {
                    "valuesObject": {"password": ENV_VALUE},
                    "values": ENV_VALUE,
                    "parameters": [{"name": "model.version", "value": "3"}],
                },
            }
        },
        "status": {"sync": {"status": "Synced"}, "health": {"status": "Healthy"}},
    }
    docs = {
        "rollout": rollout,
        "replicasets": {"kind": "List", "items": [rs]},
        "pods": {"kind": "List", "items": [pod]},
        "applications": {"kind": "List", "items": [app]},
    }

    def tools(argv: Sequence[str]) -> tuple[int, str, str]:
        for key, doc in docs.items():
            if key in argv:
                return 0, json.dumps(doc), ""
        return 0, json.dumps({"kind": "List", "items": []}), ""

    world.tools = tools
    code, _ = make_collector(tmp_path, world, skip=("github",)).run()
    assert code == 0
    out = tmp_path / "run" / "collected-20261208T200000Z" / "cluster"
    for path in out.iterdir():
        text = path.read_text(encoding="utf-8")
        assert CHECKSUM not in text, path.name
        assert ENV_VALUE not in text, path.name
        assert "annotations" not in text, path.name
    pods = json.loads((out / "pods-all.json").read_text(encoding="utf-8"))["items"]
    assert pods[0]["containers"][0]["restartCount"] == 1
    assert pods[0]["containers"][0]["limits"] == {"memory": "512Mi"}
    assert pods[0]["owners"] == [{"kind": "StatefulSet", "name": "airflow-scheduler"}]
    item = json.loads((out / "rollout-model-api.json").read_text(encoding="utf-8"))["item"]
    ctr = item["spec"]["containers"][0]
    assert ctr["env_names"] == ["MODEL_NAME", "MODEL_VERSION", "DB_URL"]
    assert ctr["env"] == {"MODEL_NAME": "nyc-green-duration", "MODEL_VERSION": "3"}
    assert item["spec"]["strategy_steps"] == [{"setWeight": 20}]
    rs_out = json.loads((out / "replicasets-serving.json").read_text(encoding="utf-8"))["items"]
    env = rs_out[0]["spec"]["template"]["spec"]["containers"][0]["env"]
    assert env == [{"name": "MODEL_NAME"}, {"name": "MODEL_VERSION"}, {"name": "DB_URL"}]
    apps = json.loads((out / "applications-argocd.json").read_text(encoding="utf-8"))["items"]
    assert apps[0]["sources"][0]["helm_parameters"] == [{"name": "model.version", "value": "3"}]
    assert apps[0]["health"] == {"status": "Healthy"}


def test_models_index_and_kept_files(tmp_path: Path, world: SimpleNamespace) -> None:
    from mlops_framework.common.lineage import model_text_sha256

    code, manifest = make_collector(tmp_path, world).run()
    out = tmp_path / "run" / "collected-20261208T200000Z" / "mlflow" / "models"
    assert code == 0
    index = _csv(out / "index.csv")
    assert [(r["variant"], r["file"]) for r in index] == [
        ("a", "booster.txt"),
        ("a", "category_state.json"),
        ("a", "feature_spec.json"),
        ("b", "booster.txt"),
        ("b", "category_state.json"),
        ("b", "feature_spec.json"),
        ("b0", "b0_table.parquet"),
    ]
    assert index[0]["model_text_sha256"] == model_text_sha256(BOOSTERS["a"])
    assert index[0]["logged_booster_sha256"] == index[0]["model_text_sha256"]
    assert index[3]["logged_booster_sha256"] == "other"
    assert {r["kept"] for r in index} == {"False"}
    assert (out / "v1" / "stage_fit.json").is_file()
    assert not (out / "v1" / "a").exists()
    counts = manifest["parts"]["models"]["counts"]
    assert counts["boosters_matching_logged_sha256"] == 1
    assert counts["files"] == 7


def test_keep_models_stores_the_files(tmp_path: Path, world: SimpleNamespace) -> None:
    code, _ = make_collector(tmp_path, world, keep_models=True).run()
    out = tmp_path / "run" / "collected-20261208T200000Z" / "mlflow" / "models" / "v1"
    assert code == 0
    assert (out / "a" / "booster.txt").read_bytes() == BOOSTERS["a"]
    assert (out / "b" / "feature_spec.json").read_text(encoding="utf-8") == '{"v": "b"}'
    assert (out / "b0" / "b0_table.parquet").read_bytes() == b"PAR1-b0-table"


class NoRunMlflow(FakeMlflow):
    def versions(self) -> list[dict[str, Any]]:
        return [
            *super().versions(),
            {"name": "nyc-green-duration", "version": "2", "run_id": None, "aliases": []},
        ]


def test_models_version_without_run_id(tmp_path: Path, world: SimpleNamespace) -> None:
    world.mlflow = NoRunMlflow()
    code, manifest = make_collector(tmp_path, world).run()
    out = tmp_path / "run" / "collected-20261208T200000Z" / "mlflow" / "models"
    assert code == 0
    assert manifest["parts"]["models"]["state"] == "ok"
    index = _csv(out / "index.csv")
    assert len(index) == 8
    assert index[-1]["version"] == "2"
    assert index[-1]["note"] == "the version has no run id: no stage record and no files"
