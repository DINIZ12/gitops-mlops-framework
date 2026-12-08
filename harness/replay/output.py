"""Result files of a replay: timeline, days, DAG runs and summary, as JSON and CSV.

Every file carries the replay's lineage (versions of harness and framework, git commit), the
options used (no secrets) and UTC times. The files are rewritten from ``records.json`` after
every finished step, so they always show the state of the last finished step.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from harness.replay.fileops import replace_file


def _cell(value: Any) -> Any:
    if isinstance(value, dict | list | tuple):
        return json.dumps(value, sort_keys=True, default=str)
    return value


def write_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    """CSV of ``rows`` (union of keys in first-seen order; nested values as JSON)."""
    columns: list[str] = []
    for row in rows:
        columns += [k for k in row if k not in columns]
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns or ["empty"], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _cell(row.get(k)) for k in columns})
    replace_file(tmp, path)


def write_json(obj: Any, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    replace_file(tmp, path)


def _state(record: Mapping[str, Any], task: str) -> str | None:
    return (record.get("tasks") or {}).get(task, {}).get("state")


def registered(record: Mapping[str, Any]) -> bool:
    """True when ``register_challenger`` succeeded and its result holds a registered version.

    The task also succeeds after a gate rejection; its result then has
    ``registered_version: None``.
    """
    if _state(record, "register_challenger") != "success":
        return False
    result = (record.get("results") or {}).get("register_challenger")
    return isinstance(result, Mapping) and result.get("registered_version") is not None


def training_summary(record: Mapping[str, Any]) -> dict[str, Any]:
    """Decision, gate and registration of one ``training`` run (from its task states)."""
    if _state(record, "skip_and_log") == "success":
        decision = "skip"
    elif _state(record, "temporal_split") is not None:
        decision = "retrain"
    else:
        decision = None
    results = record.get("results") or {}
    return {
        "run_id": record["run_id"],
        "state": record["state"],
        "conf": record.get("conf"),
        "decision": decision,
        "decision_result": results.get("decide_retrain"),
        "gate_state": _state(record, "quality_gate"),
        "gate_result": results.get("quality_gate"),
        "registered": registered(record),
        "promotion_triggered": _state(record, "trigger_promotion") == "success",
        "seconds": record.get("seconds"),
    }


def promotion_outcome(record: Mapping[str, Any]) -> str:
    """``promoted``, ``rolled_back``, ``already_deployed``, ``not_merged`` or the run state."""
    for task, outcome in (
        ("finalize", "promoted"),
        ("revert", "rolled_back"),
        ("already_deployed", "already_deployed"),
        ("not_merged", "not_merged"),
    ):
        if _state(record, task) == "success":
            return outcome
    return str(record.get("state"))


def summarise(records: Mapping[str, Any]) -> dict[str, Any]:
    """Counts and lists of the summary."""
    runs = list(records["runs"].values())
    days = [records["days"][k] for k in sorted(records["days"])]
    trainings = [training_summary(r) for r in runs if r["dag_id"] == "training"]
    promotions = [
        {
            "run_id": r["run_id"],
            "state": r["state"],
            "version": (r.get("conf") or {}).get("version"),
            "outcome": promotion_outcome(r),
            "seconds": r.get("seconds"),
        }
        for r in runs
        if r["dag_id"] == "promotion"
    ]
    seconds = sum(e.get("seconds") or 0 for e in records["timeline"])
    return {
        "days_replayed": len([d for d in days if "accepted" in d]),
        "trips_sent": sum(d.get("trips", 0) for d in days),
        "trips_accepted": sum(d.get("accepted", 0) for d in days),
        "trips_refused": sum(d.get("refused", 0) for d in days),
        "requests": sum(d.get("requests", 0) for d in days),
        "dag_runs": dict(Counter(f"{r['dag_id']}:{r['state']}" for r in runs)),
        "monitoring_triggers": dict(Counter(str(d.get("trigger")) for d in days if "trigger" in d)),
        "retraining_decisions": dict(Counter(str(t["decision"]) for t in trainings)),
        "trainings": trainings,
        "gate_verdicts": dict(Counter(str(t["gate_state"]) for t in trainings if t["gate_state"])),
        "promotions": promotions,
        "promotions_done": sum(p["outcome"] == "promoted" for p in promotions),
        "rollbacks": sum(p["outcome"] == "rolled_back" for p in promotions),
        "serving_version_by_day": {d["date"]: d.get("serving_version") for d in days},
        "count_mismatches": [d["date"] for d in days if d.get("counts_warning")],
        "background_load": records.get("background", []),
        "warnings": records.get("warnings", []),
        "seconds_in_steps": round(seconds, 1),
    }


def write_outputs(
    out: Path,
    records: Mapping[str, Any],
    *,
    options: Mapping[str, Any],
    lineage: Mapping[str, Any],
    steps_total: int,
    steps_done: int,
    started_utc: str,
    now_utc: str,
    finished: bool,
    stopped: str | None,
    scenario: Mapping[str, Any] | None,
) -> None:
    """Write ``timeline``, ``days``, ``dag_runs`` (JSON and CSV) and ``summary.json``."""
    head = {
        "written_utc": now_utc,
        "started_utc": started_utc,
        **lineage,
        "options": dict(options),
    }
    timeline = list(records["timeline"])
    days = [records["days"][k] for k in sorted(records["days"])]
    runs = sorted(records["runs"].values(), key=lambda r: str(r.get("run_after") or ""))
    write_json({**head, "timeline": timeline}, out / "timeline.json")
    write_csv(timeline, out / "timeline.csv")
    write_json({**head, "days": days}, out / "days.json")
    write_csv(days, out / "days.csv")
    write_json({**head, "dag_runs": runs}, out / "dag_runs.json")
    write_csv([{k: v for k, v in r.items() if k != "results"} for r in runs], out / "dag_runs.csv")
    write_json(
        {
            **head,
            "finished": finished,
            "stopped": stopped,
            "steps_total": steps_total,
            "steps_done": steps_done,
            "scenario": dict(scenario) if scenario else None,
            "files": records.get("files", {}),
            **summarise(records),
        },
        out / "summary.json",
    )
