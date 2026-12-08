"""``mlops ingestion``: check the source for new months, ingest them, list what is stored."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from mlops_framework.common.config import BaseConfig, load_base_config
from mlops_framework.common.months import Month, month_range
from mlops_framework.common.storage import DataStore

if TYPE_CHECKING:
    from mlops_framework.ingestion.dvc import S3Remote
    from mlops_framework.ingestion.source import TripSource

app = typer.Typer(
    help="Download monthly TLC files unchanged into the raw stage.", no_args_is_help=True
)

SourceOpt = Annotated[
    str | None,
    typer.Option(
        "--source",
        help="Source base: https URL of the TLC CDN or a local mirror directory / file:// URL "
        "(default: source.base_url of base.yaml).",
    ),
]
MonthOpt = Annotated[str | None, typer.Option("--month", help="A single month, YYYY-MM.")]
FromOpt = Annotated[str | None, typer.Option("--from", help="First month, YYYY-MM.")]
ToOpt = Annotated[str | None, typer.Option("--to", help="Last month (inclusive), YYYY-MM.")]
JsonOpt = Annotated[bool, typer.Option("--json", help="Print JSON.")]


def _context(source_base: str | None) -> tuple[BaseConfig, DataStore, TripSource]:
    from mlops_framework.ingestion.source import TripSource

    cfg = load_base_config()
    store = DataStore.from_settings(cfg.storage)
    return cfg, store, TripSource(cfg.source, source_base)


def _months(month: str | None, start: str | None, end: str | None) -> list[Month]:
    if month and (start or end):
        raise typer.BadParameter("use either --month or --from/--to")
    if month:
        return [Month.parse(month)]
    if not (start and end):
        raise typer.BadParameter("give --month, or both --from and --to")
    months = month_range(start, end)
    if not months:
        raise typer.BadParameter(f"--to {end} is before --from {start}")
    return months


@app.command()
def check(
    month: MonthOpt = None,
    start: FromOpt = None,
    end: ToOpt = None,
    source: SourceOpt = None,
    as_json: JsonOpt = False,
) -> None:
    """Availability of a month, or the newest published month and the months not ingested.

    Without --month: probes forward from the newest ingested month (or the configured end
    of the stream) to find the newest published month, then lists the published months in
    [--from (default: reference start), newest] that are not yet ingested.
    """
    from mlops_framework.ingestion.ingest import ingested_months, is_ingested, pending_months

    cfg, store, src = _context(source)
    if month:
        m = Month.parse(month)
        obj = src.head(m)
        report: dict[str, object] = {
            "source": src.base,
            "month": str(m),
            "url": src.url(m),
            "available": obj is not None,
            "ingested": is_ingested(store, m, src.dataset),
        }
        if obj is not None:
            report.update(size=obj.size, etag=obj.etag, last_modified=obj.last_modified)
    else:
        stored = ingested_months(store, src.dataset)
        since = stored[-1] if stored else cfg.source.stream_months.end
        newest = src.latest_available(since)
        first = Month.parse(start) if start else cfg.source.reference_months.start
        last = Month.parse(end) if end else newest
        pending = pending_months(src, store, first, last) if last is not None else []
        report = {
            "source": src.base,
            "newest_ingested": str(stored[-1]) if stored else None,
            "newest_available": str(newest) if newest else None,
            "pending": [str(p) for p in pending],
        }
    if as_json:
        typer.echo(json.dumps(report, indent=2))
    else:
        for key, value in report.items():
            typer.echo(f"{key}: {value}")


def _s3_remote(cfg: BaseConfig) -> S3Remote:
    from mlops_framework.ingestion.dvc import S3Remote

    s3 = cfg.storage.s3
    return S3Remote(
        endpoint_url=s3.endpoint_url,
        region=s3.region,
        access_key_id=s3.access_key_id.get_secret_value() if s3.access_key_id else None,
        secret_access_key=(
            s3.secret_access_key.get_secret_value() if s3.secret_access_key else None
        ),
    )


def _track_object_store(
    cfg: BaseConfig,
    store: DataStore,
    ingested: list[dict[str, object]],
    dataset: str,
    push: bool,
    report: dict[str, object],
) -> bool:
    """DVC flow of an S3 store (decision D17); fills ``report``, returns True on a DVC error."""
    from mlops_framework.ingestion.dvc import pointer_key, track_object_store
    from mlops_framework.ingestion.ingest import read_meta, record_dvc_md5

    todo = [
        r
        for r in ingested
        if r["status"] != "unchanged"
        or (meta := read_meta(store, str(r["month"]), dataset)) is None
        or meta.current.dvc_md5 is None
        or not store.exists("raw", pointer_key(str(r["month"]), dataset))
    ]
    outcome = track_object_store(
        store,
        [str(r["month"]) for r in todo],
        _s3_remote(cfg),
        dataset=dataset,
        push=push,
    )
    for r in todo:
        month = str(r["month"])
        if month in outcome.pointers:
            record_dvc_md5(store, month, outcome.md5[month], dataset)
            r["dvc_md5"] = outcome.md5[month]
            r["dvc_pointer"] = outcome.pointers[month]
    report.update(
        mode="object-store",
        added=len(outcome.md5),
        pointers=len(outcome.pointers),
        pushed=outcome.pushed,
        push_skipped=outcome.push_skipped,
        error=outcome.error,
    )
    return outcome.error is not None


@app.command()
def ingest(
    month: MonthOpt = None,
    start: FromOpt = None,
    end: ToOpt = None,
    source: SourceOpt = None,
    dvc: Annotated[
        bool, typer.Option("--dvc/--no-dvc", help="dvc add new/changed raw files.")
    ] = True,
    push: Annotated[
        bool,
        typer.Option(
            "--push/--no-push",
            help="dvc push the files added in this run when the remote is reachable "
            "(files added earlier: run `dvc push`).",
        ),
    ] = True,
    as_json: JsonOpt = False,
) -> None:
    """Ingest one month or a range; months already stored unchanged are skipped."""
    from mlops_framework.ingestion.dvc import find_dvc_root, track_files
    from mlops_framework.ingestion.ingest import ingest_month, read_meta, record_dvc_md5
    from mlops_framework.ingestion.source import SourceError, SourceNotFound

    cfg, store, src = _context(source)
    months = _months(month, start, end)
    rows: list[dict[str, object]] = []
    failed = False
    for m in months:
        try:
            result = ingest_month(m, src, store)
        except SourceNotFound as exc:
            rows.append({"month": str(m), "status": "missing", "detail": str(exc)})
            failed = True
            continue
        except SourceError as exc:
            rows.append({"month": str(m), "status": "failed", "detail": str(exc)})
            failed = True
            continue
        rows.append(
            {
                "month": result.month,
                "status": result.status,
                "version": result.current.version,
                "rows": result.current.row_count,
                "bytes": result.current.size_bytes,
                "path": result.path,
            }
        )

    dvc_report: dict[str, object] | None = None
    if dvc:
        dvc_report = {}
        ingested = [r for r in rows if r["status"] in {"new", "updated", "repaired", "unchanged"}]
        repo = find_dvc_root(store.path("raw")) if cfg.storage.kind == "local" else None
        if cfg.storage.kind == "s3":
            failed = (
                _track_object_store(cfg, store, ingested, src.dataset, push, dvc_report) or failed
            )
        elif repo is None:
            dvc_report["skipped"] = "store is not a local directory inside a DVC repository"
        else:
            todo = [
                r
                for r in ingested
                if r["status"] != "unchanged"
                or (meta := read_meta(store, str(r["month"]), src.dataset)) is None
                or meta.current.dvc_md5 is None
            ]
            outcome = track_files([Path(str(r["path"])) for r in todo], repo, push=push)
            for r in todo:
                md5 = outcome.md5.get(str(Path(str(r["path"]))))
                if md5:
                    record_dvc_md5(store, str(r["month"]), md5, src.dataset)
                    r["dvc_md5"] = md5
            dvc_report.update(
                added=len(outcome.md5),
                pushed=outcome.pushed,
                push_skipped=outcome.push_skipped,
                error=outcome.error,
            )
            failed = failed or outcome.error is not None

    if as_json:
        typer.echo(json.dumps({"source": src.base, "months": rows, "dvc": dvc_report}, indent=2))
    else:
        for r in rows:
            extra = f" {r['version']} rows={r['rows']}" if "version" in r else f" {r['detail']}"
            typer.echo(f"{r['month']}: {r['status']}{extra}")
        if dvc_report is not None:
            typer.echo(f"dvc: {dvc_report}")
    if failed:
        raise typer.Exit(code=1)


@app.command("list")
def list_months(as_json: JsonOpt = False) -> None:
    """Months stored in the raw stage with their current version."""
    from mlops_framework.ingestion.ingest import ingested_months, read_meta

    cfg = load_base_config()
    store = DataStore.from_settings(cfg.storage)
    rows = []
    for m in ingested_months(store, cfg.source.dataset):
        meta = read_meta(store, m, cfg.source.dataset)
        if meta is None:
            continue
        rows.append(
            {
                "month": meta.month,
                "version": meta.current.version,
                "rows": meta.current.row_count,
                "bytes": meta.current.size_bytes,
                "ingested_at": meta.current.ingested_at,
                "dvc_md5": meta.current.dvc_md5,
                "history": len(meta.history),
            }
        )
    if as_json:
        typer.echo(json.dumps(rows, indent=2))
        return
    for r in rows:
        typer.echo(
            f"{r['month']}  {r['version']}  rows={r['rows']}  bytes={r['bytes']}  "
            f"dvc={r['dvc_md5'] or '-'}  history={r['history']}"
        )
    typer.echo(f"{len(rows)} month(s)")


@app.command("publish-pointer")
def publish_pointer(
    month: Annotated[str, typer.Option("--month", help="Month, YYYY-MM.")],
    timeout: Annotated[
        float | None,
        typer.Option("--timeout", help="Seconds to wait for the merge (default: promotion.yaml)."),
    ] = None,
) -> None:
    """Bring the month's DVC pointer into Git through a pull request of the GitHub App.

    status "unchanged": the base branch already holds this pointer; status "merged": the pull
    request is merged. A failed check, a closed pull request, a time-out or a missing pointer
    end with exit code 1 (decision D17).
    """
    from mlops_framework.ingestion.dvc import DvcError, parse_pointer, pointer_key
    from mlops_framework.promotion.cli import emit, expected_errors, fail, promoter
    from mlops_framework.promotion.service import PromotionError

    errors = (*expected_errors(), DvcError)
    m = str(Month.parse(month))
    cfg = load_base_config()
    store = DataStore.from_settings(cfg.storage)
    key = pointer_key(m, cfg.source.dataset)
    try:
        if not store.exists("raw", key):
            raise PromotionError(
                f"no DVC pointer for {m} in the raw stage ({key}); ingest the month with DVC first"
            )
        pointer = store.read_bytes("raw", key)
        md5, size = parse_pointer(pointer)
        emit(
            promoter().publish_pointer(
                m,
                pointer,
                md5=md5,
                size=size,
                dataset=cfg.source.dataset,
                timeout=timeout,
            )
        )
    except errors as exc:
        fail(exc)
