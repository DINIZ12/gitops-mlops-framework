"""Sample ``docker stats`` for the Compose project's containers and write a footprint report.

Usage (from the repository root)::

    uv run python scripts/measure_footprint.py --duration 180 --interval 5 --label idle
    uv run python scripts/measure_footprint.py --duration 300 --label loaded \
        --extra kind-control-plane

Every ``--interval`` seconds the running containers of ``--project`` (label
``com.docker.compose.project``) plus any ``--extra`` container are sampled with
``docker stats --no-stream`` (called without container names, so a container that stops
between ``docker ps`` and ``docker stats`` cannot fail the whole round; only the wanted names
are kept). Containers that start or stop during the window (one-off jobs) are included for the
samples in which they ran. A memory limit at or above the Docker host's total memory means "no
limit" and is reported as none and left out of the limit sum. The report records how many sample
rounds were attempted and how many succeeded. Writes ``<out-dir>/footprint-<label>-<UTC
timestamp>.json`` and a Markdown table with the same stem.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_UNITS = {
    "b": 1,
    "kb": 1000,
    "mb": 1000**2,
    "gb": 1000**3,
    "tb": 1000**4,
    "kib": 1024,
    "mib": 1024**2,
    "gib": 1024**3,
    "tib": 1024**4,
}
_SIZE_RE = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*([a-zA-Z]+)\s*$")
MIB = 1024**2
# docker stats prints sizes with 4 significant digits, so the limit of a container without one
# (the host's MemTotal) can read up to 0.05 % below MemTotal.
_UNLIMITED_TOLERANCE = 0.001


def parse_size(text: str) -> float:
    """Bytes of a ``docker stats`` size such as ``"123.4MiB"`` or ``"1.5GB"``."""
    match = _SIZE_RE.match(text)
    if not match:
        raise ValueError(f"unrecognised size: {text!r}")
    value, unit = match.groups()
    try:
        return float(value) * _UNITS[unit.lower()]
    except KeyError:
        raise ValueError(f"unrecognised size unit: {text!r}") from None


def parse_percent(text: str) -> float:
    """``"12.34%"`` -> 12.34 (``"--"`` of a stopping container -> 0.0)."""
    text = text.strip().rstrip("%").strip()
    return 0.0 if text in {"", "--"} else float(text)


@dataclass(frozen=True)
class Sample:
    """One ``docker stats`` reading of one container."""

    t: float
    name: str
    mem_bytes: float
    mem_limit_bytes: float
    cpu_pct: float


def parse_stats_line(line: str, t: float) -> Sample:
    """Parse one ``docker stats --format '{{json .}}'`` line."""
    row = json.loads(line)
    used, _, limit = row["MemUsage"].partition("/")
    return Sample(
        t=t,
        name=row["Name"],
        mem_bytes=parse_size(used),
        mem_limit_bytes=parse_size(limit),
        cpu_pct=parse_percent(row["CPUPerc"]),
    )


def has_no_limit(limit_bytes: float, host_mem_total_mib: float | None) -> bool:
    """True when a container's memory limit is the host's total memory (no limit set)."""
    if not host_mem_total_mib:
        return False
    return limit_bytes >= host_mem_total_mib * MIB * (1 - _UNLIMITED_TOLERANCE)


def summarise(
    samples: list[Sample], services: dict[str, str], host_mem_total_mib: float | None = None
) -> dict[str, Any]:
    """Per-container and total mean/peak memory (MiB) and CPU (% of one core).

    A limit at or above ``host_mem_total_mib`` means "no limit": ``mem_limit_mib`` is ``None``
    for that container and it adds nothing to ``mem_limit_sum_mib``.
    """
    per_container: dict[str, dict[str, Any]] = {}
    for name in sorted({s.name for s in samples}):
        rows = [s for s in samples if s.name == name]
        mem = [s.mem_bytes / MIB for s in rows]
        cpu = [s.cpu_pct for s in rows]
        per_container[name] = {
            "service": services.get(name, ""),
            "samples": len(rows),
            "mem_mean_mib": round(statistics.fmean(mem), 1),
            "mem_peak_mib": round(max(mem), 1),
            "mem_limit_mib": _limit_mib(rows, host_mem_total_mib),
            "cpu_mean_pct": round(statistics.fmean(cpu), 2),
            "cpu_peak_pct": round(max(cpu), 2),
        }
    by_time: dict[float, list[Sample]] = {}
    for s in samples:
        by_time.setdefault(s.t, []).append(s)
    mem_tot = [sum(s.mem_bytes for s in group) / MIB for group in by_time.values()]
    cpu_tot = [sum(s.cpu_pct for s in group) for group in by_time.values()]
    # One limit per service: repeated one-off runs of the same service count once.
    limit_by_service: dict[str, float] = {}
    for name, c in per_container.items():
        key = c["service"] or name
        if c["mem_limit_mib"] is not None:
            limit_by_service[key] = max(limit_by_service.get(key, 0.0), c["mem_limit_mib"])
    totals = {
        "sample_rounds": len(by_time),
        "mem_mean_mib": round(statistics.fmean(mem_tot), 1) if mem_tot else 0.0,
        "mem_peak_mib": round(max(mem_tot), 1) if mem_tot else 0.0,
        "mem_limit_sum_mib": round(sum(limit_by_service.values()), 1),
        "containers_without_limit": sum(
            1 for c in per_container.values() if c["mem_limit_mib"] is None
        ),
        "cpu_mean_pct": round(statistics.fmean(cpu_tot), 2) if cpu_tot else 0.0,
        "cpu_peak_pct": round(max(cpu_tot), 2) if cpu_tot else 0.0,
    }
    return {"containers": per_container, "totals": totals}


def _limit_mib(rows: list[Sample], host_mem_total_mib: float | None) -> float | None:
    limit = max(s.mem_limit_bytes for s in rows)
    return None if has_no_limit(limit, host_mem_total_mib) else round(limit / MIB, 1)


def to_markdown(report: dict[str, Any]) -> str:
    """Short Markdown table of a footprint report."""
    lines = [
        f"# Footprint `{report['label']}` ({report['started_at']})",
        "",
        f"Duration {report['settings']['duration_s']} s, interval "
        f"{report['settings']['interval_s']} s, "
        f"{report['settings'].get('rounds_successful', '?')} of "
        f"{report['settings'].get('rounds_attempted', '?')} sample rounds succeeded, "
        f"{report['summary']['totals']['sample_rounds']} with data. CPU in % of one core. "
        f'Limit "none": no memory limit (the host total); it is not in the limit sum.',
        "",
        "| container | service | samples | mem mean MiB | mem peak MiB | limit MiB "
        "| CPU mean % | CPU peak % |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, c in report["summary"]["containers"].items():
        limit = "none" if c["mem_limit_mib"] is None else c["mem_limit_mib"]
        lines.append(
            f"| {name} | {c['service']} | {c['samples']} | {c['mem_mean_mib']} | "
            f"{c['mem_peak_mib']} | {limit} | {c['cpu_mean_pct']} | "
            f"{c['cpu_peak_pct']} |"
        )
    t = report["summary"]["totals"]
    lines.append(
        f"| **total** | | {t['sample_rounds']} | {t['mem_mean_mib']} | {t['mem_peak_mib']} | "
        f"{t['mem_limit_sum_mib']} | {t['cpu_mean_pct']} | {t['cpu_peak_pct']} |"
    )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- docker access
def _docker(*args: str) -> str:
    result = subprocess.run(
        ["docker", *args], capture_output=True, text=True, encoding="utf-8", check=True
    )
    return result.stdout


def running_containers(project: str, extras: list[str]) -> dict[str, str]:
    """Running container name -> Compose service (``""`` for extra containers)."""
    out = _docker(
        "ps",
        "--filter",
        f"label=com.docker.compose.project={project}",
        "--format",
        '{{.Names}}\t{{.Label "com.docker.compose.service"}}',
    )
    found: dict[str, str] = {}
    for line in out.splitlines():
        name, _, service = line.partition("\t")
        if name:
            found[name] = service
    if extras:
        running = set(_docker("ps", "--format", "{{.Names}}").split())
        found.update({e: "" for e in extras if e in running})
    return found


def host_info() -> dict[str, Any]:
    """Host OS and Docker engine resources."""
    info = json.loads(_docker("info", "--format", "{{json .}}"))
    return {
        "host_os": platform.platform(),
        "docker_server_version": info.get("ServerVersion"),
        "docker_os": info.get("OperatingSystem"),
        "docker_ncpu": info.get("NCPU"),
        "docker_mem_total_mib": round(info.get("MemTotal", 0) / MIB, 1),
    }


def sample_round(wanted: set[str] | list[str], t: float) -> tuple[list[Sample], str | None]:
    """One ``docker stats`` round; returns ``(samples of the wanted containers, error)``.

    ``docker stats`` is called without container names: with names it fails for the whole round
    when one container is gone. ``error`` is ``None`` when the command succeeded, otherwise its
    stderr (or the exit code) and the round counts as failed.
    """
    names = set(wanted)
    if not names:
        return [], None
    result = subprocess.run(
        ["docker", "stats", "--no-stream", "--format", "{{json .}}"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if result.returncode != 0:
        return [], result.stderr.strip() or f"docker stats exited with {result.returncode}"
    samples = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        try:
            sample = parse_stats_line(line, t)
        except (ValueError, KeyError):
            continue
        if sample.name in names and sample.mem_limit_bytes > 0:  # 0 / 0 = exited meanwhile
            samples.append(sample)
    return samples, None


def sample_once(names: list[str], t: float) -> list[Sample]:
    """Samples of one round (``sample_round`` without the error; used by e2e_compose.py)."""
    return sample_round(names, t)[0]


def measure(project: str, extras: list[str], duration: float, interval: float) -> dict[str, Any]:
    """Sample for ``duration`` seconds; return samples, services, round counts and timing."""
    services: dict[str, str] = {}
    samples: list[Sample] = []
    attempted = successful = 0
    start = time.monotonic()
    while True:
        t = round(time.monotonic() - start, 2)
        current = running_containers(project, extras)
        services.update(current)
        attempted += 1
        round_samples, error = sample_round(set(current), t)
        if error is None:
            successful += 1
            samples.extend(round_samples)
        else:
            print(f"measure_footprint: round at t={t} s failed: {error}", file=sys.stderr)
        elapsed = time.monotonic() - start
        if elapsed >= duration:
            break
        time.sleep(max(0.0, min(interval - (elapsed - t), duration - elapsed)))
    return {
        "samples": samples,
        "services": services,
        "elapsed_s": time.monotonic() - start,
        "rounds_attempted": attempted,
        "rounds_successful": successful,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--duration", type=float, default=180.0, help="seconds (default 180)")
    parser.add_argument("--interval", type=float, default=5.0, help="seconds (default 5)")
    parser.add_argument("--project", default="mlops", help="Compose project name")
    parser.add_argument("--extra", action="append", default=[], help="extra container name")
    parser.add_argument("--label", default="run", help="label used in the file name")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/footprint"))
    args = parser.parse_args(argv)

    started = datetime.now(UTC)
    result = measure(args.project, args.extra, args.duration, args.interval)
    if not result["samples"]:
        print("measure_footprint: no running containers sampled", file=sys.stderr)
        return 1
    host = host_info()
    report = {
        "label": args.label,
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": host,
        "settings": {
            "project": args.project,
            "extra": args.extra,
            "duration_s": args.duration,
            "interval_s": args.interval,
            "elapsed_s": round(result["elapsed_s"], 1),
            "rounds_attempted": result["rounds_attempted"],
            "rounds_successful": result["rounds_successful"],
            "source": "docker stats --no-stream",
        },
        "summary": summarise(
            result["samples"], result["services"], host["docker_mem_total_mib"] or None
        ),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"footprint-{args.label}-{started.strftime('%Y%m%dT%H%M%SZ')}"
    json_path = args.out_dir / f"{stem}.json"
    md_path = args.out_dir / f"{stem}.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(to_markdown(report), encoding="utf-8")
    print(to_markdown(report))
    print(f"wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
