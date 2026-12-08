"""The ``s3`` prediction-log sink, the traffic-class header and the two new record fields."""

from __future__ import annotations

import gzip
import json
import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import ValidationError

from model_api.app import create_app
from model_api.prediction_log import PredictionLogger, S3Batcher, S3Settings, SinkHooks
from model_api.settings import ServiceSettings

URL = "/v1/predict"
CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs"


class FakeS3:
    """Records ``put_object`` calls; can fail a number of times or block on an event."""

    def __init__(self, fail: int | float = 0, block: threading.Event | None = None) -> None:
        self.objects: list[dict[str, Any]] = []
        self.fail = fail
        self.block = block
        self.calls = 0

    def put_object(self, **kwargs: Any) -> None:
        self.calls += 1
        if self.block is not None:
            self.block.wait(30)
        if self.fail:
            self.fail -= 1
            raise OSError("store down")
        self.objects.append(kwargs)

    def lines(self, index: int) -> list[dict[str, Any]]:
        body = gzip.decompress(self.objects[index]["Body"]).decode()
        return [json.loads(line) for line in body.splitlines()]


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def record(i: int, date: str = "2026-08-12", version: str = "1") -> dict[str, Any]:
    return {
        "ts": "2026-12-08T10:00:00+00:00",
        "request_id": "r",
        "trip_index": i,
        "inputs": {"pickup_datetime": f"{date}T11:15:00"},
        "prediction_raw": 1.5,
        "prediction": 1.5,
        "clipped": False,
        "model_name": "m",
        "model_version": version,
        "traffic_class": "live",
        "writer_id": "pod-a",
    }


class Counts:
    def __init__(self) -> None:
        self.written = self.objects = self.failures = self.dropped = 0
        self.pending = -1
        self.flush_ts = 0.0

    def hooks(self) -> SinkHooks:
        return SinkHooks(
            on_drop=lambda n: setattr(self, "dropped", self.dropped + n),
            on_written=lambda n: setattr(self, "written", self.written + n),
            on_object=lambda: setattr(self, "objects", self.objects + 1),
            on_upload_failure=lambda: setattr(self, "failures", self.failures + 1),
            on_pending=lambda n: setattr(self, "pending", n),
            on_flush=lambda ts: setattr(self, "flush_ts", ts),
        )


def make_batcher(
    fake: FakeS3, counts: Counts, clock: Clock, **overrides: Any
) -> tuple[S3Batcher, list[float]]:
    sleeps: list[float] = []
    settings = S3Settings(writer_id="pod-a", flush_seconds=5.0, flush_records=3, **overrides)
    batcher = S3Batcher(
        settings,
        counts.hooks(),
        client_factory=lambda: fake,
        clock=clock,
        now=lambda: datetime(2026, 12, 8, 10, 30, 15, 123456, tzinfo=UTC),
        sleep=sleeps.append,
    )
    return batcher, sleeps


def test_key_format_grouping_and_content() -> None:
    fake, counts, clock = FakeS3(), Counts(), Clock()
    batcher, _ = make_batcher(fake, counts, clock)
    batcher.add(
        [
            record(0, "2026-08-12", "1"),
            record(1, "2026-08-13", "1"),
            record(2, "2026-08-12", "2"),
            record(3, "2026-08-12", "1"),
        ]
    )
    assert batcher.flush() is True
    keys = [o["Key"] for o in fake.objects]
    stamp = "20261208T103015123456Z"
    assert keys == [
        f"green/dt=2026-08-12/model_version=1/pod-a-{stamp}-000000.jsonl.gz",
        f"green/dt=2026-08-13/model_version=1/pod-a-{stamp}-000001.jsonl.gz",
        f"green/dt=2026-08-12/model_version=2/pod-a-{stamp}-000002.jsonl.gz",
    ]
    assert all(o["Bucket"] == "predictions" for o in fake.objects)
    assert [r["trip_index"] for r in fake.lines(0)] == [0, 3]  # arrival order
    assert fake.lines(1)[0]["inputs"]["pickup_datetime"] == "2026-08-13T11:15:00"
    assert set(fake.lines(2)[0]) == set(record(0))
    assert (counts.written, counts.objects, counts.pending) == (4, 3, 0)
    assert counts.flush_ts > 0
    assert batcher.pending == []


def test_pickup_date_is_taken_as_sent_and_prefix_is_normalised() -> None:
    fake, counts, clock = FakeS3(), Counts(), Clock()
    batcher, _ = make_batcher(fake, counts, clock, prefix="/x/y/")
    rec = record(0)
    rec["inputs"]["pickup_datetime"] = "2026-08-12T23:59:59-12:00"
    batcher.add([rec])
    batcher.flush()
    assert fake.objects[0]["Key"].startswith("x/y/dt=2026-08-12/model_version=1/pod-a-")


def test_flush_by_count_and_by_time_with_injected_clock() -> None:
    fake, counts, clock = FakeS3(), Counts(), Clock()
    batcher, _ = make_batcher(fake, counts, clock)
    batcher.add([record(0), record(1)])
    assert not batcher.due()
    assert batcher.wait_seconds() == pytest.approx(5.0)
    clock.t += 4.9
    assert not batcher.due()
    clock.t += 0.2
    assert batcher.due()  # time: 5 s since the oldest record
    batcher.flush()
    assert len(fake.objects) == 1
    assert batcher.wait_seconds() is None
    batcher.add([record(2), record(3)])
    assert not batcher.due()
    batcher.add([record(4)])
    assert batcher.due()  # count: 3 records buffered


def test_retry_pending_and_metrics() -> None:
    fake, counts, clock = FakeS3(fail=3), Counts(), Clock()
    batcher, sleeps = make_batcher(fake, counts, clock)
    batcher.add([record(0), record(1), record(2)])
    assert batcher.flush() is False
    assert fake.calls == 3
    assert sleeps == [0.2, 0.5]
    assert counts.failures == 3
    assert counts.objects == 0
    assert counts.written == 0
    assert len(batcher.pending) == 3
    assert counts.pending == 3
    assert not batcher.due()  # next try only after flush_seconds
    clock.t += 5.1
    assert batcher.due()
    assert batcher.flush() is True
    assert counts.objects == 1
    assert counts.written == 3
    assert counts.pending == 0
    assert batcher.pending == []


def test_second_attempt_succeeds_within_one_flush() -> None:
    fake, counts, clock = FakeS3(fail=1), Counts(), Clock()
    batcher, _ = make_batcher(fake, counts, clock)
    batcher.add([record(0)])
    assert batcher.flush() is True
    assert (counts.failures, counts.objects, fake.calls) == (1, 1, 2)
    assert fake.objects[0]["Key"].endswith("-000000.jsonl.gz")  # the sequence counts objects


def test_failed_flush_stops_at_the_first_failed_group() -> None:
    fake, counts, clock = FakeS3(fail=3), Counts(), Clock()
    batcher, _ = make_batcher(fake, counts, clock)
    batcher.add([record(0, "2026-08-12"), record(1, "2026-08-13")])
    assert batcher.flush() is False
    assert fake.calls == 3  # the second group was not tried
    assert len(batcher.pending) == 2


def test_overflow_drops_the_oldest_and_counts() -> None:
    fake, counts, clock = FakeS3(), Counts(), Clock()
    batcher, _ = make_batcher(fake, counts, clock, max_pending_records=4)
    batcher.add([record(i) for i in range(3)])
    batcher.add([record(i) for i in range(3, 7)])
    assert [r["trip_index"] for r in batcher.pending] == [3, 4, 5, 6]
    assert counts.dropped == 3
    assert counts.pending == 4


def test_client_is_created_lazily_and_only_once() -> None:
    made: list[int] = []
    fake, counts, clock = FakeS3(), Counts(), Clock()
    batcher, _ = make_batcher(fake, counts, clock)
    batcher.client_factory = lambda: (made.append(1), fake)[1]
    batcher.add([record(0)])
    assert made == []
    batcher.flush()
    batcher.add([record(1)])
    batcher.flush()
    assert made == [1]


def test_writer_thread_flushes_by_count_and_at_shutdown() -> None:
    fake, counts = FakeS3(), Counts()
    settings = S3Settings(writer_id="pod-a", flush_seconds=60, flush_records=2)
    batcher = S3Batcher(settings, client_factory=lambda: fake)
    plog = PredictionLogger("s3", hooks=counts.hooks(), s3_batcher=batcher)
    plog.start()
    plog.log([record(0), record(1)])
    deadline = time.monotonic() + 10
    while not fake.objects and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(fake.objects) == 1  # by count
    plog.log([record(2)])
    plog.close(5.0)  # shutdown flush
    assert len(fake.objects) == 2
    assert plog.written == 3
    assert counts.written == 3
    assert plog.writer_id == "pod-a"


def test_shutdown_with_a_failing_store_counts_the_lost_records() -> None:
    fake, counts = FakeS3(fail=10**6), Counts()
    batcher, _ = make_batcher(fake, counts, Clock())
    plog = PredictionLogger("s3", hooks=counts.hooks(), s3_batcher=batcher)
    plog.start()
    plog.log([record(0), record(1)])
    plog.close(5.0)
    assert plog.dropped == 2
    assert counts.dropped == 2
    assert counts.failures == 3


def test_hanging_store_blocks_neither_log_nor_close() -> None:
    gate = threading.Event()
    fake, counts = FakeS3(block=gate), Counts()
    settings = S3Settings(writer_id="pod-a", flush_seconds=60, flush_records=1)
    plog = PredictionLogger(
        "s3", hooks=counts.hooks(), s3_batcher=S3Batcher(settings, client_factory=lambda: fake)
    )
    plog.start()
    plog.log([record(0)])  # the writer now hangs inside put_object
    while fake.calls == 0:
        time.sleep(0.01)
    started = time.monotonic()
    plog.log([record(i) for i in range(1, 50)])
    assert time.monotonic() - started < 0.5
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    logger = logging.getLogger("model_api.prediction_log")
    logger.addHandler(handler)
    try:
        plog.close(0.2)
    finally:
        logger.removeHandler(handler)
    assert time.monotonic() - started < 2
    # M3-05: the records that the writer did not upload in time are counted, not lost silently
    assert counts.dropped == 50  # 1 in the blocked upload + 49 still queued
    assert plog.dropped == 50
    assert plog.written == 0
    lost = [r for r in records if r.getMessage() == "prediction log records lost at shutdown"]
    assert len(lost) == 1
    assert lost[0].records == 50  # type: ignore[attr-defined]
    assert "did not finish" in lost[0].reason  # type: ignore[attr-defined]
    gate.set()


def test_unknown_sink_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown prediction-log sink"):
        PredictionLogger("kafka")


# ------------------------------------------------------------------ through the app
@pytest.fixture
def s3_client_factory(
    make_settings: Callable[..., ServiceSettings],
) -> Callable[..., Any]:
    @contextmanager
    def factory(fake: FakeS3, **overrides: Any) -> Iterator[TestClient]:
        values: dict[str, Any] = {
            "prediction_log_sink": "s3",
            "prediction_log_writer_id": "pod-a",
            "prediction_log_flush_seconds": 60,
            "prediction_log_flush_records": 1000,
        }
        values.update(overrides)
        settings = make_settings(**values)
        app = create_app(settings, config_dir=CONFIG_DIR)
        batcher = app.state.prediction_log.batcher
        batcher.client_factory = lambda: fake
        with TestClient(app) as client:
            assert app.state.holder.wait(10)
            yield client

    return factory


def test_s3_sink_end_to_end_with_headers_and_metrics(
    s3_client_factory: Callable[..., Any], trip: dict[str, Any]
) -> None:
    fake = FakeS3()
    with s3_client_factory(fake) as c:
        assert c.post(URL, json={"trips": [trip, trip]}).status_code == 200
        headers = {"X-Traffic-Class": "WARMUP"}
        assert c.post(URL, json={"trips": [trip]}, headers=headers).status_code == 200
        headers = {"X-Traffic-Class": "Live"}
        assert c.post(URL, json={"trips": [trip]}, headers=headers).status_code == 200
        text = c.get("/metrics").text
        assert 'model_api_prediction_log_written_total{sink="s3"} 0.0' in text
    # shutdown flushed one object (same pick-up date and model version)
    assert len(fake.objects) == 1
    key = fake.objects[0]["Key"]
    assert key.startswith("green/dt=2026-08-12/model_version=1/pod-a-")
    assert key.endswith("-000000.jsonl.gz")
    lines = fake.lines(0)
    assert [r["traffic_class"] for r in lines] == ["live", "live", "warmup", "live"]
    assert {r["writer_id"] for r in lines} == {"pod-a"}


def test_metrics_after_upload(s3_client_factory: Callable[..., Any], trip: dict[str, Any]) -> None:
    fake = FakeS3()
    with s3_client_factory(fake, prediction_log_flush_records=2) as c:
        c.post(URL, json={"trips": [trip, trip]})
        deadline = time.monotonic() + 10
        while not fake.objects and time.monotonic() < deadline:
            time.sleep(0.01)
        text = c.get("/metrics").text
        while 'sink="s3"} 2.0' not in text and time.monotonic() < deadline:
            time.sleep(0.01)
            text = c.get("/metrics").text
    assert 'model_api_prediction_log_written_total{sink="s3"} 2.0' in text
    assert "model_api_prediction_log_objects_total 1.0" in text
    assert "model_api_prediction_log_pending 0.0" in text
    assert "model_api_prediction_log_upload_failures_total 0.0" in text
    assert "model_api_prediction_log_last_flush_timestamp_seconds 1." in text


def test_failing_store_does_not_affect_predict_or_ready(
    s3_client_factory: Callable[..., Any], trip: dict[str, Any]
) -> None:
    fake = FakeS3(fail=10**6)
    with s3_client_factory(fake, prediction_log_flush_records=1) as c:
        started = time.monotonic()
        assert c.post(URL, json={"trips": [trip]}).status_code == 200
        assert time.monotonic() - started < 2
        deadline = time.monotonic() + 10
        while fake.calls < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert c.get("/ready").status_code == 200
        assert c.post(URL, json={"trips": [trip]}).status_code == 200
        text = c.get("/metrics").text
        assert "model_api_prediction_log_upload_failures_total 3.0" in text
        assert "model_api_prediction_log_pending 1.0" in text or "pending 2.0" in text


def test_hanging_store_does_not_slow_down_predict(
    s3_client_factory: Callable[..., Any], trip: dict[str, Any]
) -> None:
    gate = threading.Event()
    fake = FakeS3(block=gate)
    with s3_client_factory(fake, prediction_log_flush_records=1) as c:
        c.post(URL, json={"trips": [trip]})
        while fake.calls == 0:
            time.sleep(0.01)
        started = time.monotonic()
        for _ in range(5):
            assert c.post(URL, json={"trips": [trip]}).status_code == 200
        assert time.monotonic() - started < 3
        assert c.get("/ready").status_code == 200
        gate.set()


def test_traffic_class_header_values(
    client: TestClient,
    trip: dict[str, Any],
    log_path: Path,
    prediction_log_reader: Callable[[Path], list[dict[str, Any]]],
    waiter: Callable[..., bool],
) -> None:
    assert client.post(URL, json={"trips": [trip]}).status_code == 200
    assert (
        client.post(URL, json={"trips": [trip]}, headers={"X-Traffic-Class": "live"}).status_code
        == 200
    )
    assert (
        client.post(URL, json={"trips": [trip]}, headers={"x-traffic-class": "WarmUp"}).status_code
        == 200
    )
    for bad in ("canary", "", "live "):
        r = client.post(URL, json={"trips": [trip]}, headers={"X-Traffic-Class": bad})
        assert r.status_code == 422, bad
        assert r.headers["x-request-id"]
        assert set(r.json()) == {"detail"}
        assert r.json()["detail"][0]["loc"] == ["header", "X-Traffic-Class"]
    assert 'prediction_errors_total{stage="validation"} 3.0' in client.get("/metrics").text
    assert waiter(lambda: log_path.exists() and len(prediction_log_reader(log_path)) == 3)
    classes = [r["traffic_class"] for r in prediction_log_reader(log_path)]
    assert classes == ["live", "live", "warmup"]  # rejected requests are not logged


def test_traffic_class_header_is_in_the_openapi_document(client: TestClient) -> None:
    params = client.get("/openapi.json").json()["paths"][URL]["post"]["parameters"]
    header = next(p for p in params if p["name"] == "X-Traffic-Class")
    assert header["in"] == "header"
    assert header["required"] is False
    assert "warmup" in header["description"]


def test_file_sink_has_the_two_new_fields_and_nothing_else_changed(
    client: TestClient,
    trip: dict[str, Any],
    log_path: Path,
    prediction_log_reader: Callable[[Path], list[dict[str, Any]]],
    waiter: Callable[..., bool],
) -> None:
    client.post(URL, json={"trips": [trip]})
    assert waiter(lambda: log_path.exists() and bool(prediction_log_reader(log_path)))
    rec = prediction_log_reader(log_path)[0]
    assert list(rec) == [
        "ts",
        "request_id",
        "trip_index",
        "inputs",
        "prediction_raw",
        "prediction",
        "clipped",
        "model_name",
        "model_version",
        "traffic_class",
        "writer_id",
    ]
    assert rec["traffic_class"] == "live"
    assert rec["writer_id"]
    assert 'model_api_prediction_log_written_total{sink="file"} 1.0' in client.get("/metrics").text


def test_stdout_sink_lines_have_the_new_fields(
    client_factory: Callable[..., Any],
    trip: dict[str, Any],
    capfd: pytest.CaptureFixture[str],
    waiter: Callable[..., bool],
) -> None:
    with client_factory(prediction_log_sink="stdout", prediction_log_writer_id="w1") as c:
        c.post(URL, json={"trips": [trip]}, headers={"X-Traffic-Class": "warmup"})
        out = ""

        def seen() -> bool:
            nonlocal out
            out += capfd.readouterr().out
            return "traffic_class" in out

        assert waiter(seen)
    rec = json.loads(out.splitlines()[0])
    assert (rec["traffic_class"], rec["writer_id"]) == ("warmup", "w1")


def _config_dir(tmp_path: Path, mutate: Callable[[dict[str, Any]], None]) -> Path:
    data = yaml.safe_load((CONFIG_DIR / "serving.yaml").read_text(encoding="utf-8"))
    mutate(data)
    target = tmp_path / "cfg"
    target.mkdir()
    (target / "serving.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    return target


def test_settings_come_from_the_yaml() -> None:
    settings = ServiceSettings()
    s = settings.s3_settings(settings.serving_config(CONFIG_DIR))
    assert (s.bucket, s.prefix, s.endpoint_url, s.region) == (
        "predictions",
        "green",
        None,
        "us-east-1",
    )
    assert (s.flush_seconds, s.flush_records, s.max_pending_records) == (5.0, 2000, 50_000)
    assert s.writer_id  # the host name


def test_yaml_values_are_used_and_sink_s3_loads(tmp_path: Path) -> None:
    def mutate(d: dict[str, Any]) -> None:
        d["prediction_log"]["sink"] = "s3"
        d["prediction_log"]["s3"] = {
            "bucket": "yb",
            "prefix": "yp",
            "flush_seconds": 1.5,
            "flush_records": 7,
        }

    cfg_dir = _config_dir(tmp_path, mutate)
    settings = ServiceSettings()
    cfg = settings.serving_config(cfg_dir)
    assert cfg.prediction_log.sink == "s3"
    s = settings.s3_settings(cfg)
    assert (s.bucket, s.prefix, s.flush_seconds, s.flush_records) == ("yb", "yp", 1.5, 7)
    app = create_app(ServiceSettings(model_source="dummy"), config_dir=cfg_dir)
    assert app.state.prediction_log.sink == "s3"
    assert app.state.prediction_log.batcher.settings.bucket == "yb"


def test_environment_wins_over_the_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PREDICTION_LOG_SINK", "s3")
    monkeypatch.setenv("PREDICTION_LOG_S3_BUCKET", "b")
    monkeypatch.setenv("PREDICTION_LOG_S3_PREFIX", "")
    monkeypatch.setenv("PREDICTION_LOG_FLUSH_SECONDS", "2.5")
    monkeypatch.setenv("PREDICTION_LOG_FLUSH_RECORDS", "11")
    monkeypatch.setenv("PREDICTION_LOG_S3_ENDPOINT_URL", "http://seaweedfs:8333")
    monkeypatch.setenv("PREDICTION_LOG_WRITER_ID", "pod-7")
    settings = ServiceSettings()
    cfg = settings.serving_config(CONFIG_DIR)
    assert cfg.prediction_log.sink == "s3"
    s = settings.s3_settings(cfg)
    assert (s.bucket, s.prefix, s.flush_seconds, s.flush_records) == ("b", "", 2.5, 11)
    assert (s.endpoint_url, s.writer_id) == ("http://seaweedfs:8333", "pod-7")


def test_invalid_sink_from_the_environment_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PREDICTION_LOG_SINK", "kafka")
    with pytest.raises(ValidationError, match="prediction_log_sink"):
        ServiceSettings()


def test_invalid_sink_in_the_yaml_is_rejected(tmp_path: Path) -> None:
    cfg_dir = _config_dir(tmp_path, lambda d: d["prediction_log"].update(sink="kafka"))
    with pytest.raises(Exception, match="sink"):
        ServiceSettings().serving_config(cfg_dir)
    with pytest.raises(Exception, match="sink"):
        create_app(ServiceSettings(model_source="dummy"), config_dir=cfg_dir)


def test_missing_s3_block_is_rejected(tmp_path: Path) -> None:
    cfg_dir = _config_dir(tmp_path, lambda d: d["prediction_log"].pop("s3"))
    with pytest.raises(Exception, match="s3"):
        ServiceSettings().serving_config(cfg_dir)


@pytest.mark.parametrize(
    "change", [{"flush_seconds": 0}, {"flush_records": 0}, {"unknown": 1}], ids=str
)
def test_invalid_s3_block_is_rejected(tmp_path: Path, change: dict[str, Any]) -> None:
    cfg_dir = _config_dir(tmp_path, lambda d: d["prediction_log"]["s3"].update(change))
    with pytest.raises(Exception, match="s3"):
        ServiceSettings().serving_config(cfg_dir)


def test_make_s3_client_uses_path_style_and_the_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    from model_api.prediction_log import make_s3_client

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "k")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "s")
    client = make_s3_client(S3Settings(endpoint_url="http://seaweedfs:8333"))
    assert client.meta.endpoint_url == "http://seaweedfs:8333"
    assert client.meta.config.s3["addressing_style"] == "path"
    assert client.meta.region_name == "us-east-1"
