"""Watch one GitOps deployment of the model API in the kind cluster "mlops" (measurement only).

Started before a change is merged to ``main``. Every second it reads the Argo CD Application
and the model API pods with kubectl and asks the running service for ``/version``; a client
thread sends one prediction every 100 ms on a new connection (the ``Client`` of
``scripts/cluster_smoke.py``). It records a time line of every change it sees and stops when a
NEW image runs on every pod, all pods are ready, no old pod is left, the Application is
``Synced`` and ``Healthy`` and ``/version`` reports another build commit than at the start.

Usage (repository root; start it before the change is merged)::

    uv run python scripts/gitops_deploy_watch.py --out reports/cluster/gitops-deploy-watch.json

Nothing in the cluster or on GitHub is changed by this script.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

API_URI = "http://127.0.0.1:18000"


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def load_smoke(repo: Path) -> Any:
    path = repo / "scripts" / "cluster_smoke.py"
    spec = importlib.util.spec_from_file_location("_cluster_smoke", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def version_info() -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(f"{API_URI}/version", timeout=2) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return {**body.get("build", {}), "model_version": body.get("model", {}).get("version")}
    except Exception:
        return None


def snapshot(smoke: Any) -> dict[str, Any]:
    app = smoke.app_summary(smoke.get_application())
    pods = smoke.api_pods(include_terminating=True)
    return {
        "sync_status": app["sync_status"],
        "health_status": app["health_status"],
        "synced_revision": app["synced_revision"],
        "operation_phase": app["operation_phase"],
        "operation_started": app["operation_started"],
        "pods": sorted(
            [
                {
                    "name": p["metadata"]["name"],
                    "image": p["spec"]["containers"][0]["image"],
                    "created": p["metadata"]["creationTimestamp"],
                    "ready": smoke.is_ready(p),
                    "terminating": bool(p["metadata"].get("deletionTimestamp")),
                }
                for p in pods
            ],
            key=lambda p: p["created"],
        ),
        "version": version_info(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=2700.0)
    parser.add_argument("--settle", type=float, default=20.0)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args()

    smoke = load_smoke(args.repo)
    first = snapshot(smoke)
    start_images = {p["image"] for p in first["pods"]}
    start_commit = (first["version"] or {}).get("git_commit")
    client = smoke.Client()
    client_started = utc_now()
    client.start()
    started = time.perf_counter()
    timeline: list[dict[str, Any]] = [{"at": utc_now(), "client_s": 0.0, **first}]
    print(
        f"[{utc_now()}] watching; start image {sorted(start_images)}, commit {start_commit}",
        flush=True,
    )

    done_at: float | None = None
    result = "timeout"
    last_snap = first
    while time.perf_counter() - started < args.timeout:
        time.sleep(1.0)
        try:
            snap = snapshot(smoke)
        except Exception as exc:  # a failed kubectl call is recorded, the watch goes on
            timeline.append(
                {"at": utc_now(), "client_s": round(client.now(), 3), "error": str(exc)[:300]}
            )
            continue
        if snap != last_snap:
            last_snap = snap
            timeline.append({"at": utc_now(), "client_s": round(client.now(), 3), **snap})
            pods = [
                (p["name"][-5:], p["image"][-12:], p["ready"], p["terminating"])
                for p in snap["pods"]
            ]
            print(
                f"[{utc_now()}] {snap['sync_status']}/{snap['health_status']} "
                f"rev {str(snap['synced_revision'])[:7]} op {snap['operation_phase']} pods {pods} "
                f"version {(snap['version'] or {}).get('git_commit', 'n/a')[:7]}",
                flush=True,
            )
        images = {p["image"] for p in snap["pods"]}
        rolled = (
            len(images) == 1
            and not (images & start_images)
            and all(p["ready"] and not p["terminating"] for p in snap["pods"])
            and snap["sync_status"] == "Synced"
            and snap["health_status"] == "Healthy"
            and (snap["version"] or {}).get("git_commit") not in (None, start_commit)
        )
        if rolled and done_at is None:
            done_at = time.perf_counter()
            result = "rolled_out"
            timeline.append(
                {"at": utc_now(), "client_s": round(client.now(), 3), "event": "rolled_out"}
            )
            print(f"[{utc_now()}] rolled out; settling {args.settle} s", flush=True)
        if done_at is not None and time.perf_counter() - done_at >= args.settle:
            break

    probes = client.stop()
    new_pod_created = next(
        (
            p["created"]
            for snap in timeline
            for p in snap.get("pods", [])
            if p["image"] not in start_images
        ),
        None,
    )
    out = {
        "what": "one GitOps deployment of the model API watched from the host (measurement only)",
        "method": {
            "poll_interval_s": 1.0,
            "sources": [
                "kubectl get application model-api -n argocd",
                "kubectl get pods -n serving -l app.kubernetes.io/name=model-api",
                "GET /version of the service through 127.0.0.1:18000",
            ],
            "client": "one POST /v1/predict every 100 ms on a new connection, 2 s timeout "
            "(Client of scripts/cluster_smoke.py)",
            "time_resolution": "changes are seen at the next 1 s poll; "
            "Kubernetes timestamps have 1 s resolution",
        },
        "result": result,
        "started_at": timeline[0]["at"],
        "client_started_at": client_started,
        "finished_at": utc_now(),
        "start": {"images": sorted(start_images), "build_git_commit": start_commit},
        "end": last_snap,
        "first_pod_with_new_image_created": new_pod_created,
        "timeline": timeline,
        "client": {
            "interval_s": client.interval,
            "timeout_s": client.timeout,
            **smoke.summarise_probes(probes),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[{utc_now()}] {result}; wrote {args.out}", flush=True)
    return 0 if result == "rolled_out" else 1


if __name__ == "__main__":
    raise SystemExit(main())
