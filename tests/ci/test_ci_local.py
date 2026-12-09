"""Unit tests of scripts/ci_local.py (pure functions only: no Docker, no network)."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO / ".github" / "workflows"


def _load() -> ModuleType:
    path = REPO / "scripts" / "ci_local.py"
    spec = importlib.util.spec_from_file_location("_ci_local", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ci = _load()


# --------------------------------------------------------------------------- stage selection
def test_all_stages_in_order_by_default() -> None:
    assert ci.expand_stages(None) == list(ci.STAGES)
    assert ci.STAGES[0] == "lint"
    assert ci.STAGES[-1] == "scan:mlflow"


def test_aliases_and_skip() -> None:
    assert ci.expand_stages("scan,lint") == [
        "lint",
        "scan:training",
        "scan:model-api",
        "scan:mlflow",
    ]
    unit = ci.expand_stages("unit")
    assert unit[-1] == "coverage"
    assert "unit:data-contract" in unit
    assert "build:training" not in ci.expand_stages(None, "build,scan")


def test_unknown_stage_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown stage"):
        ci.expand_stages("lint,nope")


def test_every_stage_has_a_function() -> None:
    assert set(ci.STAGE_FUNCS) == set(ci.STAGES)


# --------------------------------------------------------------------------- parsing
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("....\n525 passed, 11 deselected, 72 warnings in 89.81s", (525, 0, 0, 11)),
        ("FAILED x\n3 failed, 40 passed, 1 error in 2.0s", (40, 3, 1, 0)),
        ("2 errors in 0.5s", (0, 0, 2, 0)),
        ("no tests ran in 0.01s", (0, 0, 0, 0)),
    ],
)
def test_parse_pytest_summary(text: str, expected: tuple[int, int, int, int]) -> None:
    c = ci.parse_pytest_summary(text)
    assert (c["passed"], c["failed"], c["errors"], c["deselected"]) == expected


def test_unit_paths_other_group_ignores_named_groups(tmp_path: Path) -> None:
    for folder in ("tests/validation", "tests/ingestion", "services/model-api/tests"):
        (tmp_path / folder).mkdir(parents=True)
    assert ci.unit_paths(tmp_path, "data-contract") == (["tests/validation"], [])
    assert ci.unit_paths(tmp_path, "model-behaviour") == ([], [])
    roots, ignores = ci.unit_paths(tmp_path, "other")
    assert roots == ["tests"]
    assert ignores == ["services/model-api/tests", "tests/validation"]


def test_summarise_trivy_counts_and_blocking() -> None:
    report = {
        "Results": [
            {
                "Class": "os-pkgs",
                "Type": "debian",
                "Vulnerabilities": [
                    {"VulnerabilityID": "CVE-1", "PkgName": "libx", "InstalledVersion": "1",
                     "FixedVersion": "2", "Severity": "HIGH"},
                    {"VulnerabilityID": "CVE-2", "PkgName": "liby", "InstalledVersion": "1",
                     "Severity": "CRITICAL"},
                ],
            },
            {
                "Class": "lang-pkgs",
                "Type": "python-pkg",
                "Vulnerabilities": [
                    {"VulnerabilityID": "CVE-3", "PkgName": "urllib3", "InstalledVersion": "1.0",
                     "FixedVersion": "1.1", "Severity": "MEDIUM",
                     "PkgPath": "app/.venv/lib/python3.13/site-packages/urllib3/METADATA"},
                ],
            },
            {"Class": "lang-pkgs", "Type": "python-pkg"},
        ]
    }  # fmt: skip
    s = ci.summarise_trivy(report)
    assert s["with_fix"]["HIGH"] == 1
    assert s["with_fix"]["MEDIUM"] == 1
    assert s["without_fix"]["CRITICAL"] == 1
    assert s["total"] == 3
    assert [b["id"] for b in s["blocking"]] == ["CVE-1"]
    assert s["blocking"][0]["origin"] == "base image (Debian package)"
    assert s["rows"][2]["origin"] == "Python dependency (uv.lock)"
    assert s["rows"][0]["layer"] == ""


def test_layer_commands_skip_empty_history_entries() -> None:
    report = {
        "Metadata": {
            "DiffIDs": ["sha256:a", "sha256:b"],
            "ImageConfig": {
                "history": [
                    {"created_by": "# debian.sh trixie"},
                    {"created_by": "ENV LANG=C.UTF-8", "empty_layer": True},
                    {"created_by": "RUN  apt-get   install pip"},
                ]
            },
        }
    }
    assert ci.layer_commands(report) == {
        "sha256:a": "# debian.sh trixie",
        "sha256:b": "RUN apt-get install pip",
    }


@pytest.mark.parametrize(
    ("cls", "typ", "path", "needle"),
    [
        ("os-pkgs", "debian", "", "base image"),
        ("lang-pkgs", "python-pkg", "opt/venv/lib/x/METADATA", "uv.lock"),
        ("lang-pkgs", "python-pkg", "usr/local/lib/python3.13/site-packages/pip", "python:"),
        ("lang-pkgs", "gobinary", "usr/local/bin/uv", "Go binary"),
    ],
)
def test_vuln_origin(cls: str, typ: str, path: str, needle: str) -> None:
    assert needle in ci.vuln_origin(cls, typ, path)


def test_summarise_hadolint_and_misconfig() -> None:
    h = ci.summarise_hadolint(
        [
            {"code": "DL3008", "level": "warning", "line": 3, "message": "pin"},
            {"code": "DL3066", "level": "info", "line": 9, "message": "uid"},
        ]
    )
    assert h["by_level"] == {"info": 1, "warning": 1}
    m = ci.summarise_misconfig(
        {"Results": [{"Misconfigurations": [
            {"ID": "DS002", "Severity": "HIGH", "Title": "root", "Status": "FAIL"},
            {"ID": "DS026", "Severity": "LOW", "Title": "hc", "Status": "PASS"},
        ]}]}
    )  # fmt: skip
    assert m["failures_by_severity"] == {"HIGH": 1}


def test_failed_test_ids() -> None:
    text = "x\nFAILED tests/a.py::t1 - boom\nERROR tests/b.py::t2\nFAILED tests/a.py::t1 - again\n"
    assert ci.failed_test_ids(text) == ["tests/a.py::t1", "tests/b.py::t2"]


def test_last_json_line_and_overall() -> None:
    assert ci.last_json_line('log\n{"a": 1}\n') == {"a": 1}
    assert ci.last_json_line("no json") is None
    fail = ci.StageResult("x", "fail")
    optional_fail = ci.StageResult("y", "fail", required=False)
    assert ci.overall([ci.StageResult("a", "pass"), fail]) == "fail"
    assert ci.overall([ci.StageResult("a", "skip", required=False), optional_fail]) == "pass"


def test_utc_stamp_format() -> None:
    from datetime import UTC, datetime

    assert ci.utc_stamp(datetime(2026, 11, 12, 17, 3, 4, tzinfo=UTC)) == "20261112T170304Z"


# --------------------------------------------------------------------------- self-test faults
def test_fault_apply_and_revert(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    target.write_text("x = 1\ny = 2\n", encoding="utf-8")
    fault = ci.Fault("t", "t", "a.txt", "y = 2\n", "y = 3\n", "lint", ("lint",))
    original = ci.apply_fault(tmp_path, fault)
    assert target.read_text(encoding="utf-8") == "x = 1\ny = 3\n"
    ci.revert_fault(tmp_path, fault, original)
    assert target.read_text(encoding="utf-8") == "x = 1\ny = 2\n"
    created = ci.Fault("c", "c", "new.py", None, "z\n", "lint", ("lint",))
    assert ci.apply_fault(tmp_path, created) is None
    ci.revert_fault(tmp_path, created, None)
    assert not (tmp_path / "new.py").exists()


def test_fault_must_match_exactly_once(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("k\nk\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected 1 occurrence"):
        ci.apply_fault(tmp_path, ci.Fault("t", "t", "a.txt", "k\n", "j\n", "lint", ("lint",)))


@pytest.mark.parametrize("fault", ci.FAULTS, ids=lambda f: f.id)
def test_planted_faults_still_apply_to_the_tree(fault) -> None:
    """A fault whose anchor text has disappeared would silently test nothing."""
    if os.environ.get(ci.SELFTEST_ENV):
        pytest.skip("inside the faulty-change self-test the fault is planted on purpose")
    if fault.old is None:
        assert not (REPO / fault.path).exists()
        return
    assert (REPO / fault.path).read_text(encoding="utf-8").count(fault.old) == 1
    assert fault.expected in ci.STAGES
    assert set(fault.stages) <= set(ci.STAGES)


def test_vulnerable_package_fault_is_planted_where_an_installer_exists() -> None:
    """The runtime stage removes pip: ``RUN pip install`` there fails the build, not the scan."""
    fault = next(f for f in ci.FAULTS if f.expected == "scan:model-api")
    dockerfile = (REPO / fault.path).read_text(encoding="utf-8")
    runtime = dockerfile[dockerfile.index(" AS runtime") :]
    assert "pip uninstall" in runtime
    assert fault.old not in runtime
    assert "RUN uv pip install" in fault.new.replace(fault.old, "")
    assert "build:model-api" in fault.stages


def test_failing_checks_of_a_failed_build_names_the_error_line() -> None:
    output = "#16 [builder 6/9] RUN uv sync\n#16 CACHED\n#19 pip: not found\nERROR: failed\n"
    stage = {"name": "build:model-api", "status": "fail", "details": {"output": output}}
    assert ci.failing_checks(stage) == ["ERROR: failed"]
    stage["details"]["output"] = "no marker here\nsecond line\n"
    assert ci.failing_checks(stage) == ["no marker here"]


def test_judge() -> None:
    fault = ci.FAULTS[0]
    stages = [{"name": "lint", "status": "fail"}, {"name": "unit:api", "status": "pass"}]
    row = ci.judge(fault, stages)
    assert row["caught"]
    assert row["caught_by_expected_stage"]
    assert row["failed_stages"] == ["lint"]


def _scan(status: str, *ids: str) -> dict:
    blocking = [{"id": i, "package": "p"} for i in ids]
    return {"name": "scan:model-api", "status": status, "details": {"blocking": blocking}}


def test_judge_compares_with_the_control_run() -> None:
    fault = next(f for f in ci.FAULTS if f.expected == "scan:model-api")
    control = [_scan("fail", "CVE-A"), {"name": "lint", "status": "fail"}]
    same = ci.judge(fault, [_scan("fail", "CVE-A"), {"name": "lint", "status": "fail"}], control)
    assert not same["caught"]
    assert same["failed_stages"] == ["scan:model-api", "lint"]
    more = ci.judge(fault, [_scan("fail", "CVE-A", "CVE-B")], control)
    assert more["caught_by_expected_stage"]
    assert more["new_blocking_vulnerabilities"] == {"scan:model-api": ["CVE-B p"]}


# --------------------------------------------------------------------------- workflow files
def _workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _uses(doc: dict) -> list[str]:
    return [
        step["uses"]
        for job in doc["jobs"].values()
        for step in job.get("steps", [])
        if "uses" in step
    ]


@pytest.mark.parametrize("name", ["ci.yml", "release.yml"])
def test_actions_are_pinned_to_full_commit_shas(name: str) -> None:
    uses = _uses(_workflow(name))
    assert uses
    for ref in uses:
        _, _, sha = ref.partition("@")
        assert len(sha) == 40, ref
        assert all(c in "0123456789abcdef" for c in sha), ref


@pytest.mark.parametrize("name", ["ci.yml", "release.yml"])
def test_workflows_have_permissions_and_timeouts(name: str) -> None:
    doc = _workflow(name)
    assert doc["permissions"] == {"contents": "read"}
    assert "concurrency" in doc
    for job_id, job in doc["jobs"].items():
        assert job.get("timeout-minutes"), job_id


def test_ci_workflow_has_one_job_per_fr6_stage() -> None:
    jobs = set(_workflow("ci.yml")["jobs"])
    assert jobs >= {
        "lint",
        "secrets",
        "unit",
        "coverage",
        "drift-reference",
        "dag-integrity",
        "workflow-lint",
        "dockerfile-lint",
        "helm-lint",
        "build",
        "scan",
    }


def _check_count(job: dict) -> int:
    """Checks a job reports on GitHub: one per matrix leg, else one."""
    matrix = job.get("strategy", {}).get("matrix", {})
    if "include" in matrix:
        return len(matrix["include"])
    lists = [v for v in matrix.values() if isinstance(v, list)]
    return len(lists[0]) if lists else 1


def test_number_of_checks_and_local_stages() -> None:
    """22 reported checks on GitHub (docs/ci.md) and 19 local stages."""
    jobs = _workflow("ci.yml")["jobs"]
    assert sum(_check_count(job) for job in jobs.values()) == 22
    assert len(ci.STAGES) == 19


def test_drift_reference_job_runs_the_same_command_as_the_local_stage() -> None:
    job = _workflow("ci.yml")["jobs"]["drift-reference"]
    command = " ".join(step.get("run", "") for step in job["steps"]).split()
    assert command == ci.drift_reference_command()
    assert (REPO / ci.DRIFT_REQUIREMENTS).is_file()
    assert (REPO / ci.DRIFT_SCRIPT).is_file()
    assert "drift-reference" in ci.STAGES
    assert ci.STAGES.index("drift-reference") == ci.STAGES.index("coverage") + 1
    requirements = (REPO / ci.DRIFT_REQUIREMENTS).read_text(encoding="utf-8")
    for pin in ("evidently==0.7.23", "pandas==3.0.6", "numpy==2.5.4"):
        assert pin in requirements
    assert "--hash=sha256:" in requirements


def test_ci_ok_aggregates_every_other_job() -> None:
    """`ci-ok` is the one required status check: it must wait for every other job."""
    jobs = _workflow("ci.yml")["jobs"]
    gate = jobs["ci-ok"]
    assert gate["name"] == "CI result"
    assert gate["if"] == "always()"
    assert gate["runs-on"] == "ubuntu-24.04"
    assert gate["timeout-minutes"]
    others = set(jobs) - {"ci-ok"}
    missing = others - set(gate["needs"])
    assert not missing, f"jobs missing from ci-ok.needs: {sorted(missing)}"
    assert set(gate["needs"]) <= others
    assert all(job.get("needs") != "ci-ok" for job in jobs.values())
    steps = gate["steps"]
    assert not any("uses" in step for step in steps)  # no checkout, no third-party action
    script = " ".join(step.get("run", "") for step in steps)
    assert "toJSON(needs)" in "".join(str(step.get("env", "")) for step in steps)
    assert '.result == "success"' in script  # skipped and cancelled fail too


def test_ci_image_matrices_match_the_local_images() -> None:
    """Every image of ci_local.IMAGES is linted, built and scanned on GitHub the same way."""
    jobs = _workflow("ci.yml")["jobs"]
    local = {
        name: (dockerfile, repo, context) for name, (dockerfile, repo, context) in ci.IMAGES.items()
    }
    for job_id in ("build", "scan"):
        matrix = jobs[job_id]["strategy"]["matrix"]["include"]
        github = {m["image"]: (m["dockerfile"], m["repository"], m["context"]) for m in matrix}
        assert github == local, job_id
    assert set(jobs["dockerfile-lint"]["strategy"]["matrix"]["dockerfile"]) == {
        dockerfile for dockerfile, _, _ in local.values()
    }
    for stage in ("build", "scan"):
        assert {f"{stage}:{name}" for name in local} <= set(ci.STAGES)
    # ci-ok needs the build and scan jobs, so every matrix leg gates the result
    assert {"build", "scan", "dockerfile-lint"} <= set(jobs["ci-ok"]["needs"])


def _build_step(job: dict) -> dict:
    (step,) = [s for s in job["steps"] if "docker/build-push-action" in s.get("uses", "")]
    return step["with"]


def test_ci_build_job_never_reads_the_layer_cache() -> None:
    """A cached ``apt-get upgrade`` layer never takes new Debian fixes (incident 2026-12-09).

    The build writes its cache for the scan job of the same run, and the scan job reads it.
    """
    jobs = _workflow("ci.yml")["jobs"]
    build = _build_step(jobs["build"])
    assert build["no-cache"] is True
    assert "cache-from" not in build
    assert build["cache-to"] == "type=gha,scope=${{ matrix.image }},mode=max"
    scan = _build_step(jobs["scan"])
    assert scan["cache-from"] == "type=gha,scope=${{ matrix.image }}"
    assert not scan.get("no-cache")


def test_local_build_stage_passes_no_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "docker" / "mlflow").mkdir(parents=True)
    (tmp_path / ci.IMAGES["mlflow"][0]).write_text("FROM scratch\n", encoding="utf-8")
    calls: list[list[str]] = []

    def fake_run(args, cwd, **kwargs):
        calls.append(list(args))
        return ci.CmdResult(tuple(args), 1, "", "")

    monkeypatch.setattr(ci, "run", fake_run)
    ctx = ci.Context(repo=tmp_path, work=tmp_path, trivy_cache=tmp_path, helm=None)
    ci.stage_build(ctx, "mlflow")
    build = calls[0]
    assert build[:2] == ["docker", "build"]
    assert "--no-cache" in build


def test_ci_unit_matrix_matches_the_local_groups() -> None:
    matrix = _workflow("ci.yml")["jobs"]["unit"]["strategy"]["matrix"]["include"]
    groups = {m["group"]: m["paths"].split() for m in matrix}
    assert set(groups) == {*ci.UNIT_GROUPS, "other"}
    for group, paths in ci.UNIT_GROUPS.items():
        assert groups[group] == list(paths)
    ignored = {p.removeprefix("--ignore=") for p in groups["other"] if p.startswith("--")}
    named = {p for paths in ci.UNIT_GROUPS.values() for p in paths if p.startswith("tests/")}
    assert ignored == named


def test_ci_workflow_uses_the_same_tool_images_as_the_script() -> None:
    env = _workflow("ci.yml")["env"]
    assert env["TRIVY_IMAGE"] == ci.TRIVY_IMAGE
    assert _workflow("release.yml")["env"]["TRIVY_IMAGE"] == ci.TRIVY_IMAGE
    assert env["ACTIONLINT_IMAGE"] == ci.ACTIONLINT_IMAGE
    assert env["GITLEAKS_IMAGE"] == ci.GITLEAKS_IMAGE
    assert env["HADOLINT_IMAGE"] == ci.HADOLINT_IMAGE
    assert env["AIRFLOW_IMAGE"] == ci.AIRFLOW_IMAGE
    assert float(env["COVERAGE_MIN"]) == ci.COVERAGE_MIN


def test_trivyignore_entries_have_reason_and_review_date() -> None:
    path = REPO / ".trivyignore"
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if line.strip() and not line.startswith("#"):
            comments = " ".join(lines[max(0, i - 4) : i])
            assert "review" in comments.lower(), f"{line}: no review date above it"


def test_remove_tree_deletes_read_only_files(tmp_path: Path) -> None:
    folder = tmp_path / "copy" / ".git" / "objects"
    folder.mkdir(parents=True)
    locked = folder / "pack.idx"
    locked.write_text("x", encoding="utf-8")
    locked.chmod(0o444)
    ci.remove_tree(tmp_path / "copy")
    assert not (tmp_path / "copy").exists()


def test_failing_checks_prefers_the_most_specific_list() -> None:
    assert ci.failing_checks({"details": {"failed_tests": ["t::a"], "output": "x"}}) == ["t::a"]
    assert ci.failing_checks({"details": {"problems": ["import error"]}}) == ["import error"]
    blocking = {"blocking": [{"id": "CVE-1", "package": "p", "installed": "1"}]}
    assert ci.failing_checks({"details": blocking}) == ["CVE-1 p 1"]
    misconfig = {"model-api": {"trivy_config": {"failures": ["DS-0002 HIGH: root"]}}}
    assert ci.failing_checks({"details": misconfig}) == ["DS-0002 HIGH: root"]
    assert ci.failing_checks({"details": {"output": "F401 unused\nmore"}}) == ["F401 unused"]
