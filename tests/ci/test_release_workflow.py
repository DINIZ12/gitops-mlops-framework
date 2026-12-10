"""Guards of .github/workflows/release.yml: the properties that keep the release safe.

The workflow only runs on GitHub, so these tests read the YAML and check what can be checked
offline: the trigger cannot loop, the digest pull request is written by the GitHub App, and
nothing is proposed for deployment before both images have been scanned.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
RELEASE = REPO / ".github" / "workflows" / "release.yml"
DOCKERFILES = ("docker/training/Dockerfile", "services/model-api/Dockerfile")
WRITE_SCOPES = ("contents", "pull-requests")


@pytest.fixture(scope="module")
def release() -> dict[str, Any]:
    return yaml.safe_load(RELEASE.read_text(encoding="utf-8"))


def _glob_regex(pattern: str) -> re.Pattern[str]:
    """A GitHub Actions path pattern: ``*`` stays inside a folder, ``**`` crosses folders."""
    out = ""
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out += "(?:.*/)?"
            i += 3
        elif pattern.startswith("**", i):
            out += ".*"
            i += 2
        elif pattern[i] == "*":
            out += "[^/]*"
            i += 1
        else:
            out += re.escape(pattern[i])
            i += 1
    return re.compile(out + r"\Z")


def _matches(patterns: list[str], path: str) -> bool:
    return any(_glob_regex(p).match(path) for p in patterns)


def _push_paths(doc: dict[str, Any]) -> list[str]:
    triggers = doc.get("on", doc.get(True))  # YAML 1.1 reads the key `on` as True
    assert "push" in triggers, "the release must start on a push to main"
    push = triggers["push"]
    assert push["branches"] == ["main"]
    assert push.get("paths"), "the push trigger needs a paths filter"
    assert "paths-ignore" not in push
    return list(push["paths"])


def _copy_sources(dockerfile: str) -> list[str]:
    """Build-context paths that a Dockerfile copies (``COPY --from`` copies are not context)."""
    sources: list[str] = []
    text = (REPO / dockerfile).read_text(encoding="utf-8").replace("\\\n", " ")
    for line in text.splitlines():
        parts = line.split()
        if not parts or parts[0].upper() != "COPY":
            continue
        if any(a.startswith("--from") for a in parts[1:]):
            continue
        args = [a for a in parts[1:] if not a.startswith("--")]
        sources += [a.removeprefix("./") for a in args[:-1]]
    return sources


def _steps(job: dict[str, Any]) -> list[dict[str, Any]]:
    return job["steps"]


# --------------------------------------------------------------------------- trigger
def test_push_trigger_has_a_paths_filter_that_cannot_loop(release: dict[str, Any]) -> None:
    paths = _push_paths(release)
    for key in ("VALUES_FILE", "IMAGES_FILE"):
        written = release["env"][key]
        assert not _matches(paths, written), f"the digest pull request ({written}) would loop"
    assert not any(p.startswith("dags") for p in paths), "dags/** must not start a release"
    for other in (
        "deploy/x",
        "dags/x.py",
        "dags/pipeline_images.json",
        "docs/x.md",
        "tests/x.py",
        ".github/workflows/ci.yml",
        "services/model-api/tests/test_predict.py",
        "services/model-api/README.md",
    ):
        assert not _matches(paths, other), other
    for dockerfile in DOCKERFILES:
        assert _matches(paths, dockerfile), dockerfile
    assert _matches(paths, ".github/workflows/release.yml")


@pytest.mark.parametrize("dockerfile", DOCKERFILES)
def test_every_dockerfile_input_starts_a_release(release: dict[str, Any], dockerfile: str) -> None:
    paths = _push_paths(release)
    sources = _copy_sources(dockerfile)
    assert sources, dockerfile
    assert _matches(paths, dockerfile)
    for source in sources:
        # a source is a file or a folder: a folder is covered when its files are
        assert _matches(paths, source) or _matches(paths, source + "/file"), (
            f"{dockerfile} copies {source}, which the paths filter does not cover"
        )
    assert ".dockerignore" in paths
    matrix = release["jobs"]["images"]["strategy"]["matrix"]["include"]
    assert dockerfile in {m["dockerfile"] for m in matrix}


def test_values_file_exists(release: dict[str, Any]) -> None:
    assert (REPO / release["env"]["VALUES_FILE"]).is_file()


# --------------------------------------------------------------------------- permissions
def test_no_job_lets_github_token_write_contents_or_pull_requests(
    release: dict[str, Any],
) -> None:
    assert release["permissions"] == {"contents": "read"}
    for job_id, job in release["jobs"].items():
        permissions = job.get("permissions")
        assert isinstance(permissions, dict), f"{job_id}: permissions must be explicit"
        for scope in WRITE_SCOPES:
            assert permissions.get(scope, "none") != "write", (job_id, scope)
    assert release["jobs"]["images"]["permissions"]["packages"] == "write"


# --------------------------------------------------------------------------- the App token
def _step_with(job: dict[str, Any], needle: str) -> dict[str, Any]:
    (found,) = [s for s in _steps(job) if needle in s.get("uses", "") or needle in s.get("run", "")]
    return found


def test_digest_pull_request_and_auto_merge_use_the_app_token(release: dict[str, Any]) -> None:
    job = release["jobs"]["helm-digest-pr"]
    app = _step_with(job, "actions/create-github-app-token")
    assert app["with"]["client-id"] == "${{ vars.RELEASE_APP_CLIENT_ID }}"
    assert app["with"]["private-key"] == "${{ secrets.RELEASE_APP_PRIVATE_KEY }}"
    token = f"${{{{ steps.{app['id']}.outputs.token }}}}"

    pr = _step_with(job, "peter-evans/create-pull-request")
    assert pr["with"]["token"] == token
    assert "labels" not in pr["with"]
    assert pr["with"]["branch"] == "release/model-api-digest"

    merge = _step_with(job, "gh pr merge")
    assert "--auto" in merge["run"]
    assert merge["env"]["GH_TOKEN"] == token

    steps = _steps(job)
    assert steps.index(app) < steps.index(pr) < steps.index(merge)
    for step in steps:
        if "actions/checkout" in step.get("uses", ""):
            assert step["with"]["persist-credentials"] is False


# --------------------------------------------------------------------------- scan before digest
def test_scan_runs_before_the_digest_job(release: dict[str, Any]) -> None:
    jobs = release["jobs"]
    assert "images" in jobs["helm-digest-pr"]["needs"]
    images = jobs["images"]
    assert images["strategy"].get("fail-fast") is True
    steps = _steps(images)
    scan = next(i for i, s in enumerate(steps) if "$TRIVY_IMAGE" in s.get("run", ""))
    push = next(i for i, s in enumerate(steps) if "build-push-action" in s.get("uses", ""))
    export = next(i for i, s in enumerate(steps) if "upload-artifact" in s.get("uses", ""))
    assert push < scan < export
    gate = steps[scan]["run"]
    for flag in ("--exit-code 1", "--severity CRITICAL,HIGH", "--ignore-unfixed"):
        assert flag in gate
    assert "/repo/.trivyignore" in gate
    assert "${REF}@${DIGEST}" in gate, "the image is scanned by digest, not by tag"
    assert not any(s.get("continue-on-error") for s in steps)
    assert not images.get("continue-on-error")
    assert not jobs["helm-digest-pr"].get("continue-on-error")


def _placeholder_args(dockerfile: str) -> set[str]:
    """Build ARGs whose default says "not set" (``unknown`` or ``dev``)."""
    text = (REPO / dockerfile).read_text(encoding="utf-8")
    return set(re.findall(r"^ARG\s+(\w+)=(?:unknown|dev)\s*$", text, flags=re.MULTILINE))


def _build_args(step: dict[str, Any]) -> dict[str, str]:
    lines = str(step["with"].get("build-args", "")).splitlines()
    return dict(line.strip().split("=", 1) for line in lines if "=" in line)


def test_release_build_sets_every_build_information_argument(release: dict[str, Any]) -> None:
    """A released image must not report ``unknown`` or ``dev`` as its commit, date or tag."""
    job = release["jobs"]["images"]
    (build,) = [s for s in _steps(job) if "docker/build-push-action" in s.get("uses", "")]
    args = _build_args(build)
    dockerfiles = [entry["dockerfile"] for entry in job["strategy"]["matrix"]["include"]]
    assert sorted(dockerfiles) == sorted(DOCKERFILES)
    for dockerfile in dockerfiles:
        missing = _placeholder_args(dockerfile) - set(args)
        assert not missing, f"{dockerfile}: release build does not set {sorted(missing)}"
    assert _placeholder_args("services/model-api/Dockerfile") >= {
        "GIT_COMMIT",
        "BUILD_DATE",
        "IMAGE_TAG",
    }
    assert args["GIT_COMMIT"] == "${{ github.sha }}"
    assert args["IMAGE_TAG"] == "${{ github.sha }}", "the tag that is pushed is the commit SHA"
    # the commit time, not the wall clock: a rebuild of the same commit gives the same value
    assert args["BUILD_DATE"] == "${{ steps.commit.outputs.time }}"
    (commit,) = [s for s in _steps(job) if s.get("id") == "commit"]
    assert "git log -1 --format=%cI" in commit["run"]
    assert _steps(job).index(commit) < _steps(job).index(build)
    labels = str(build["with"]["labels"])
    assert "org.opencontainers.image.created=${{ steps.commit.outputs.time }}" in labels


def test_release_build_reads_no_layer_cache(release: dict[str, Any]) -> None:
    """A cached ``apt-get upgrade`` layer never takes new Debian fixes (incident 2026-12-09)."""
    (build,) = [
        s
        for s in _steps(release["jobs"]["images"])
        if "docker/build-push-action" in s.get("uses", "")
    ]
    assert build["with"]["no-cache"] is True
    assert "cache-from" not in build["with"]


# --------------------------------------------------------------------------- pipeline images file
IMAGE_REF = re.compile(r"^ghcr\.io/[a-z0-9._/-]+@sha256:[0-9a-f]{64}\Z")


def test_pipeline_images_file_is_well_formed(release: dict[str, Any]) -> None:
    path = REPO / release["env"]["IMAGES_FILE"]
    assert release["env"]["IMAGES_FILE"] == "dags/pipeline_images.json"
    text = path.read_text(encoding="utf-8")
    assert text.endswith("}\n")
    assert "\r" not in text
    data = json.loads(text)
    assert list(data) == ["training"]
    assert IMAGE_REF.match(data["training"]), data["training"]
    assert text == json.dumps(data, indent=2) + "\n"


def test_digest_pull_request_writes_both_files_in_one_commit(release: dict[str, Any]) -> None:
    job = release["jobs"]["helm-digest-pr"]
    step = next(s for s in _steps(job) if s.get("id") == "training")
    run = step["run"]
    assert "digests/training.txt" in run
    assert "sha256:[0-9a-f]{64}" in run
    assert "ghcr.io/*" in run
    assert '> "$IMAGES_FILE"' in run
    pr = _step_with(job, "peter-evans/create-pull-request")
    add_paths = pr["with"]["add-paths"].splitlines()
    assert [p for p in add_paths if p] == ["${{ env.VALUES_FILE }}", "${{ env.IMAGES_FILE }}"]
    assert "steps.training.outputs.digest" in pr["with"]["body"]
    assert "steps.values.outputs.digest" in pr["with"]["body"]
    steps = _steps(job)
    assert steps.index(step) < steps.index(pr)
    assert pr["with"]["title"] == "Deploy model-api ${{ steps.values.outputs.short }} by digest"
