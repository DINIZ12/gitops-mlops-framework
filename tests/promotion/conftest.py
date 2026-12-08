"""Fixtures for the promotion tests: a fake clock, a test App key and a fake GitHub API.

Keys are generated at test time; no key file is ever committed. The fake GitHub API keeps
branches, commits (full file snapshots), pull requests and check runs in memory and answers
the REST calls of :mod:`mlops_framework.promotion.github` through the injected transport.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from mlops_framework.common.config import PromotionConfig, load_promotion_config
from mlops_framework.promotion.github import AppTokenProvider, GitHubClient
from mlops_framework.promotion.http import HttpResponse, RetryPolicy, TransportError
from mlops_framework.promotion.service import Clock, Promoter
from mlops_framework.promotion.values import replace_int

REPO = "DINIZ12/gitops-mlops-framework"
API = "https://api.github.test"
VALUES_PATH = "deploy/kind/model-api-values.yaml"
ROOT = Path(__file__).resolve().parents[2]


class FakeClock(Clock):
    """Monotonic and wall time that only move when ``sleep`` is called."""

    def __init__(self, start: float | None = None) -> None:
        self.t = 0.0
        self.base = time.time() if start is None else start
        self.sleeps: list[float] = []
        super().__init__(monotonic=self._mono, sleep=self._sleep, wall=self._wall)

    def _mono(self) -> float:
        return self.t

    def _wall(self) -> float:
        return self.base + self.t

    def _sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds


@dataclass
class AppKey:
    """A test RSA key pair; ``path`` is the PEM file the code under test reads."""

    path: Path
    pem: bytes
    public_pem: bytes


@pytest.fixture(scope="session")
def _rsa_key() -> tuple[bytes, bytes]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    public = key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return pem, public


@pytest.fixture
def app_key(tmp_path: Path, _rsa_key: tuple[bytes, bytes]) -> AppKey:
    path = tmp_path / "app key" / "app.pem"
    path.parent.mkdir()
    path.write_bytes(_rsa_key[0])
    return AppKey(path=path, pem=_rsa_key[0], public_pem=_rsa_key[1])


@pytest.fixture
def fake_clock() -> FakeClock:
    return FakeClock()


def git_blob_sha(content: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


@dataclass
class FakeGitHub:
    """In-memory GitHub REST API for one repository (implements ``Transport``)."""

    public_pem: bytes
    clock: FakeClock
    client_id: str = "Iv23test"
    repository: str = REPO
    bot: str = "mlops-promotion[bot]"
    enforce_checks: bool = True
    commits: dict[str, dict[str, bytes]] = field(default_factory=dict)
    parents: dict[str, str | None] = field(default_factory=dict)
    messages: dict[str, str] = field(default_factory=dict)
    branches: dict[str, str] = field(default_factory=dict)
    pulls: dict[int, dict[str, Any]] = field(default_factory=dict)
    checks: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    tokens: dict[str, float] = field(default_factory=dict)
    requests: list[tuple[str, str, Any]] = field(default_factory=list)
    headers_seen: list[dict[str, str]] = field(default_factory=list)
    injected: list[dict[str, Any]] = field(default_factory=list)
    events: list[tuple[float, Callable[[FakeGitHub], None]]] = field(default_factory=list)
    jwt_claims: list[dict[str, Any]] = field(default_factory=list)
    hooks: list[tuple[Callable[[FakeGitHub], bool], Callable[[FakeGitHub], None]]] = field(
        default_factory=list
    )
    _n: int = 0

    # ---------------------------------------------------------------- set-up helpers
    def seed(self, files: dict[str, bytes], branch: str = "main") -> str:
        sha = self._commit(files, None, "initial")
        self.branches[branch] = sha
        return sha

    def _commit(self, files: dict[str, bytes], parent: str | None, message: str) -> str:
        self._n += 1
        sha = hashlib.sha1(f"commit-{self._n}".encode()).hexdigest()
        self.commits[sha] = dict(files)
        self.parents[sha] = parent
        self.messages[sha] = message
        return sha

    def push(self, branch: str, path: str, content: bytes, message: str = "direct") -> str:
        head = self.branches[branch]
        files = {**self.commits[head], path: content}
        self.branches[branch] = self._commit(files, head, message)
        return self.branches[branch]

    def set_check(self, sha: str, status: str, conclusion: str | None = None) -> None:
        self.checks.setdefault(sha, []).append(
            {
                "id": len(self.checks.get(sha, [])) + 1,
                "name": "CI result",
                "status": status,
                "conclusion": conclusion,
                "started_at": f"2026-12-08T10:00:{len(self.checks.get(sha, [])):02d}Z",
                "html_url": f"https://github.test/checks/{sha[:7]}",
            }
        )

    def at(self, t: float, action: Callable[[FakeGitHub], None]) -> None:
        """Run ``action`` once the fake clock has reached ``t``."""
        self.events.append((t, action))

    def when(
        self, condition: Callable[[FakeGitHub], bool], action: Callable[[FakeGitHub], None]
    ) -> None:
        """Run ``action`` once, at the first request where ``condition`` holds."""
        self.hooks.append((condition, action))

    def check_on_branch(self, branch: str, conclusion: str) -> None:
        """Complete the check of ``branch``'s head once an open pull request has that head."""
        self.when(
            lambda g: any(
                p["head_ref"] == branch and p["state"] == "open" for p in g.pulls.values()
            ),
            lambda g: g.set_check(g.branches[branch], "completed", conclusion),
        )

    def inject(
        self,
        method: str,
        pattern: str,
        *,
        status: int | None = None,
        times: int = 1,
        headers: dict[str, str] | None = None,
        body: Any = None,
        error: str | None = None,
    ) -> None:
        """Answer the next ``times`` matching calls with ``status`` (or raise ``error``)."""
        self.injected.append(
            {
                "method": method,
                "pattern": re.compile(pattern),
                "status": status,
                "times": times,
                "headers": headers or {},
                "body": body,
                "error": error,
            }
        )

    def pull(self, number: int) -> dict[str, Any]:
        return self.pulls[number]

    def head_of(self, number: int) -> str:
        return self.branches.get(self.pulls[number]["head_ref"]) or self.pulls[number]["head_sha"]

    def file_at(self, ref: str, path: str) -> bytes | None:
        sha = self.branches.get(ref, ref)
        return self.commits.get(sha, {}).get(path)

    def close_pull(self, number: int) -> None:
        self.pulls[number]["state"] = "closed"

    def merge_by_person(self, number: int, login: str = "DINIZ12") -> None:
        self._merge(number, f"{self.pulls[number]['title']} (#{number})", login)

    # ---------------------------------------------------------------- transport
    def request(
        self,
        method: str,
        url: str,
        *,
        headers: Any,
        json_body: Any = None,
        params: Any = None,
        timeout: float,
    ) -> HttpResponse:
        assert timeout > 0
        while self.events and self.events[0][0] <= self.clock.t:
            _, action = self.events.pop(0)
            action(self)
        for hook in list(self.hooks):
            if hook[0](self):
                self.hooks.remove(hook)
                hook[1](self)
        parsed = urlparse(url)
        assert url.startswith(API)
        path = unquote(parsed.path)
        self.requests.append((method, path, json_body))
        self.headers_seen.append(dict(headers))
        for rule in self.injected:
            if rule["times"] > 0 and rule["method"] == method and rule["pattern"].search(path):
                rule["times"] -= 1
                if rule["error"]:
                    raise TransportError(rule["error"])
                return HttpResponse(rule["status"], rule["headers"], rule["body"])
        return self._route(method, path, headers, json_body, dict(params or {}))

    # ---------------------------------------------------------------- routing
    def _auth_app(self, headers: dict[str, str]) -> HttpResponse | None:
        token = headers.get("Authorization", "").removeprefix("Bearer ")
        try:
            claims = jwt.decode(
                token,
                self.public_pem,
                algorithms=["RS256"],
                options={"verify_exp": False, "verify_iat": False},
            )
        except jwt.PyJWTError:
            return HttpResponse(401, {}, {"message": "A JSON web token could not be decoded"})
        now = self.clock.base + self.clock.t
        if claims["iss"] != self.client_id or claims["exp"] <= now or claims["iat"] > now:
            return HttpResponse(401, {}, {"message": "bad JWT claims"})
        self.jwt_claims.append(claims)
        return None

    def _auth_token(self, headers: dict[str, str]) -> HttpResponse | None:
        token = headers.get("Authorization", "").removeprefix("Bearer ")
        expiry = self.tokens.get(token)
        if expiry is None or expiry <= self.clock.base + self.clock.t:
            return HttpResponse(401, {}, {"message": "Bad credentials"})
        return None

    def _route(
        self, method: str, path: str, headers: dict[str, str], body: Any, params: dict[str, Any]
    ) -> HttpResponse:
        repo = f"/repos/{self.repository}"
        if path == f"{repo}/installation" and method == "GET":
            return self._auth_app(headers) or HttpResponse(200, {}, {"id": 4242})
        if path == "/app/installations/4242/access_tokens" and method == "POST":
            denied = self._auth_app(headers)
            if denied:
                return denied
            token = f"ghs_faketoken{len(self.tokens) + 1:04d}"
            expires = self.clock.base + self.clock.t + 3600
            self.tokens[token] = expires
            stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(expires))
            return HttpResponse(201, {}, {"token": token, "expires_at": stamp})
        if not path.startswith(repo):
            return HttpResponse(404, {}, {"message": "Not Found"})
        denied = self._auth_token(headers)
        if denied:
            return denied
        rest = path[len(repo) :]
        if rest.startswith("/contents/"):
            file_path = rest[len("/contents/") :]
            if method == "GET":
                return self._get_contents(file_path, params["ref"])
            if method == "PUT":
                return self._put_contents(file_path, body)
        if rest.startswith("/git/ref/heads/") and method == "GET":
            sha = self.branches.get(rest[len("/git/ref/heads/") :])
            if sha is None:
                return HttpResponse(404, {}, {"message": "Not Found"})
            return HttpResponse(200, {}, {"object": {"sha": sha, "type": "commit"}})
        if rest == "/git/refs" and method == "POST":
            name = body["ref"].removeprefix("refs/heads/")
            if name in self.branches:
                return HttpResponse(422, {}, {"message": "Reference already exists"})
            if body["sha"] not in self.commits:
                return HttpResponse(422, {}, {"message": "Object does not exist"})
            self.branches[name] = body["sha"]
            return HttpResponse(201, {}, {"ref": body["ref"], "object": {"sha": body["sha"]}})
        if rest.startswith("/git/refs/heads/") and method == "DELETE":
            name = rest[len("/git/refs/heads/") :]
            if self.branches.pop(name, None) is None:
                return HttpResponse(422, {}, {"message": "Reference does not exist"})
            return HttpResponse(204, {}, None)
        if rest == "/pulls" and method == "POST":
            return self._create_pull(body)
        if rest == "/pulls" and method == "GET":
            owner, _, branch = params["head"].partition(":")
            found = [
                self._pull_json(n)
                for n, p in sorted(self.pulls.items())
                if p["state"] == "open"
                and p["head_ref"] == branch
                and p["base_ref"] == params.get("base", p["base_ref"])
                and owner == "DINIZ12"
            ]
            return HttpResponse(200, {}, found)
        m = re.fullmatch(r"/pulls/(\d+)", rest)
        if m and method == "GET":
            number = int(m.group(1))
            if number not in self.pulls:
                return HttpResponse(404, {}, {"message": "Not Found"})
            return HttpResponse(200, {}, self._pull_json(number))
        m = re.fullmatch(r"/pulls/(\d+)/files", rest)
        if m and method == "GET":
            return self._pull_files(int(m.group(1)), params)
        m = re.fullmatch(r"/pulls/(\d+)", rest)
        if m and method == "PATCH":
            number = int(m.group(1))
            for key in ("title", "body"):
                if key in body:
                    self.pulls[number][key] = body[key]
            return HttpResponse(200, {}, self._pull_json(number))
        m = re.fullmatch(r"/pulls/(\d+)/merge", rest)
        if m and method == "PUT":
            return self._merge_api(int(m.group(1)), body)
        m = re.fullmatch(r"/commits/([0-9a-f]+)/check-runs", rest)
        if m and method == "GET":
            runs = [
                r
                for r in self.checks.get(m.group(1), [])
                if r["name"] == params.get("check_name", r["name"])
            ]
            return HttpResponse(200, {}, {"total_count": len(runs), "check_runs": runs})
        return HttpResponse(404, {}, {"message": f"no fake route for {method} {rest}"})

    def _get_contents(self, file_path: str, ref: str) -> HttpResponse:
        content = self.file_at(ref, file_path)
        if content is None:
            return HttpResponse(404, {}, {"message": "Not Found"})
        encoded = base64.b64encode(content).decode()
        wrapped = "\n".join(encoded[i : i + 60] for i in range(0, len(encoded), 60)) + "\n"
        return HttpResponse(
            200,
            {},
            {
                "type": "file",
                "encoding": "base64",
                "path": file_path,
                "content": wrapped,
                "sha": git_blob_sha(content),
            },
        )

    def _put_contents(self, file_path: str, body: dict[str, Any]) -> HttpResponse:
        branch = body["branch"]
        head = self.branches.get(branch)
        if head is None:
            return HttpResponse(404, {}, {"message": "Branch not found"})
        current = self.commits[head].get(file_path)
        if current is not None and body.get("sha") != git_blob_sha(current):
            return HttpResponse(409, {}, {"message": "sha does not match"})
        content = base64.b64decode(body["content"])
        files = {**self.commits[head], file_path: content}
        sha = self._commit(files, head, body["message"])
        self.branches[branch] = sha
        return HttpResponse(
            201 if current is None else 200,
            {},
            {"commit": {"sha": sha}, "content": {"sha": git_blob_sha(content)}},
        )

    def _create_pull(self, body: dict[str, Any]) -> HttpResponse:
        head = body["head"]
        if head not in self.branches:
            return HttpResponse(422, {}, {"message": "Validation Failed"})
        if any(p["state"] == "open" and p["head_ref"] == head for p in self.pulls.values()):
            return HttpResponse(422, {}, {"message": "A pull request already exists"})
        number = max(self.pulls, default=10) + 1
        self.pulls[number] = {
            "number": number,
            "state": "open",
            "merged": False,
            "merge_commit_sha": None,
            "merged_by": None,
            "head_ref": head,
            "head_sha": self.branches[head],
            "base_ref": body["base"],
            "title": body["title"],
            "body": body["body"],
            "fork_point": self.branches[body["base"]],
        }
        return HttpResponse(201, {}, self._pull_json(number))

    def changed_files(self, number: int) -> list[str]:
        """Files changed between the fork point and the head (what GitHub lists for a PR)."""
        p = self.pulls[number]
        fork = self.commits[p["fork_point"]]
        head = self.commits[self.head_of(number)]
        return sorted(k for k in {*fork, *head} if fork.get(k) != head.get(k))

    def _pull_files(self, number: int, params: dict[str, Any]) -> HttpResponse:
        if number not in self.pulls:
            return HttpResponse(404, {}, {"message": "Not Found"})
        per_page = int(params.get("per_page", 30))
        page = int(params.get("page", 1))
        names = self.changed_files(number)[(page - 1) * per_page : page * per_page]
        return HttpResponse(200, {}, [{"filename": n, "status": "modified"} for n in names])

    def _pull_json(self, number: int) -> dict[str, Any]:
        p = self.pulls[number]
        if p["state"] == "open" and p["head_ref"] in self.branches:
            p["head_sha"] = self.branches[p["head_ref"]]
        return {
            "number": number,
            "state": p["state"],
            "merged": p["merged"],
            "merged_at": "2026-12-08T10:00:00Z" if p["merged"] else None,
            "merge_commit_sha": p["merge_commit_sha"],
            "merged_by": {"login": p["merged_by"]} if p["merged_by"] else None,
            "head": {
                "ref": p["head_ref"],
                "sha": p["head_sha"],
                "repo": {"full_name": p.get("head_repo", self.repository)},
            },
            "base": {"ref": p["base_ref"]},
            "title": p["title"],
            "body": p["body"],
            "html_url": f"https://github.test/{self.repository}/pull/{number}",
        }

    def _check_ok(self, sha: str) -> bool:
        runs = self.checks.get(sha, [])
        return (
            bool(runs) and runs[-1]["status"] == "completed" and runs[-1]["conclusion"] == "success"
        )

    def _merge_api(self, number: int, body: dict[str, Any]) -> HttpResponse:
        p = self.pulls[number]
        head = self.head_of(number)
        if p["state"] != "open":
            return HttpResponse(405, {}, {"message": "Pull Request is not mergeable"})
        if body.get("sha") != head:
            return HttpResponse(409, {}, {"message": "Head branch was modified"})
        if self.enforce_checks and not self._check_ok(head):
            return HttpResponse(405, {}, {"message": "Required status check is expected"})
        assert body["merge_method"] == "squash"
        sha = self._merge(number, body["commit_title"], self.bot)
        return HttpResponse(200, {}, {"sha": sha, "merged": True, "message": "merged"})

    def _merge(self, number: int, title: str, login: str) -> str:
        p = self.pulls[number]
        head = self.head_of(number)
        fork = self.commits[p["fork_point"]]
        changed = {k: v for k, v in self.commits[head].items() if fork.get(k) != v}
        base_head = self.branches[p["base_ref"]]
        sha = self._commit({**self.commits[base_head], **changed}, base_head, title)
        self.branches[p["base_ref"]] = sha
        p.update(state="closed", merged=True, merge_commit_sha=sha, merged_by=login, head_sha=head)
        return sha


@pytest.fixture
def values_bytes() -> bytes:
    """The committed values file of the model API (LF line endings in Git)."""
    return (ROOT / VALUES_PATH).read_bytes().replace(b"\r\n", b"\n")


@pytest.fixture
def promotion_config() -> PromotionConfig:
    return load_promotion_config()


@pytest.fixture
def fake_github(app_key: AppKey, fake_clock: FakeClock, values_bytes: bytes) -> FakeGitHub:
    # main of the fake starts at model.version 1, whatever version is deployed on disk.
    start = replace_int(values_bytes.decode("utf-8"), "model.version", 1).encode("utf-8")
    gh = FakeGitHub(public_pem=app_key.public_pem, clock=fake_clock)
    gh.seed({VALUES_PATH: start, "README.md": b"readme\n"})
    return gh


@pytest.fixture
def make_promoter(
    fake_github: FakeGitHub,
    app_key: AppKey,
    fake_clock: FakeClock,
    promotion_config: PromotionConfig,
) -> Callable[..., Promoter]:
    def _make(**overrides: Any) -> Promoter:
        cfg = promotion_config.model_copy(update=overrides) if overrides else promotion_config
        policy = RetryPolicy(attempts=3, backoff_s=1.0, max_wait_s=10.0, timeout_s=5.0)
        tokens = AppTokenProvider(
            client_id=fake_github.client_id,
            key_file=app_key.path,
            repository=REPO,
            api_url=API,
            transport=fake_github,
            policy=policy,
            clock=fake_clock.wall,
            sleep=fake_clock.sleep,
        )
        gh = GitHubClient(
            REPO,
            tokens,
            api_url=API,
            transport=fake_github,
            policy=policy,
            sleep=fake_clock.sleep,
            clock=fake_clock.wall,
        )
        return Promoter(gh, cfg, model_name="nyc-green-duration", clock=fake_clock)

    return _make


class RegistryCalls:
    """Stands in for the MLflow side of ``finalize`` and ``revert``; records the calls."""

    def __init__(self) -> None:
        self.promoted: list[tuple[int, str, int]] = []
        self.reverted: list[tuple[int, int]] = []
        self.error: Exception | None = None

    def promote(self, settings: Any, version: int, approver: str, pr: int) -> dict[str, Any]:
        if self.error is not None:
            raise self.error
        self.promoted.append((version, approver, pr))
        return {
            "status": "promoted",
            "name": "nyc-green-duration",
            "version": str(version),
            "previous_champion_version": "1",
            "approver": approver,
            "tags_written": {"approver": approver, "promotion_pr": str(pr)},
            "reference_key": f"nyc-green-duration/v{version}/reference.parquet",
        }

    def mark_reverted(self, settings: Any, version: int, revert_pr: int) -> dict[str, str]:
        if self.error is not None:
            raise self.error
        self.reverted.append((version, revert_pr))
        return {"release_result": "reverted", "revert_pr": str(revert_pr), "reverted_at": "t"}


@pytest.fixture
def registry_calls() -> RegistryCalls:
    return RegistryCalls()


class FakePushgateway:
    """Pushgateway with ``pushadd`` semantics: a push replaces only the metrics it carries."""

    def __init__(self) -> None:
        self.pushes: list[tuple[str, str]] = []
        self.groups: dict[str, dict[str, dict[tuple[tuple[str, str], ...], float]]] = {}
        self.fail = False

    def __call__(self, url: str, *, job: str, registry: Any) -> None:
        if self.fail:
            raise OSError("connection refused")
        self.pushes.append((url, job))
        group = self.groups.setdefault(job, {})
        for family in registry.collect():
            group[family.name] = {
                tuple(sorted(sample.labels.items())): sample.value for sample in family.samples
            }

    def value(self, metric: str, job: str = "mlops_promotion", **labels: str) -> float | None:
        return self.groups.get(job, {}).get(metric, {}).get(tuple(sorted(labels.items())))


@pytest.fixture
def pushgateway(monkeypatch: pytest.MonkeyPatch) -> FakePushgateway:
    """A configured Pushgateway URL and the fake gateway behind the push function."""
    gateway = FakePushgateway()
    monkeypatch.setenv("MLOPS_PUSHGATEWAY_URL", "http://pushgateway.test:9091")
    monkeypatch.setattr("mlops_framework.promotion.metrics.push_function", lambda: gateway)
    return gateway


@pytest.fixture
def github_env(
    monkeypatch: pytest.MonkeyPatch,
    fake_github: FakeGitHub,
    app_key: AppKey,
    fake_clock: FakeClock,
    registry_calls: RegistryCalls,
) -> Iterator[FakeGitHub]:
    """CLI wiring: App settings in the environment, the fake API as transport, fake clock,
    and the MLflow calls of ``finalize``/``revert`` replaced by :class:`RegistryCalls`."""
    from mlops_framework.promotion import cli as promotion_cli

    monkeypatch.setattr(promotion_cli, "registry_promote", registry_calls.promote)
    monkeypatch.setattr(promotion_cli, "registry_mark_reverted", registry_calls.mark_reverted)

    monkeypatch.setenv("MLOPS_GITHUB_APP_CLIENT_ID", fake_github.client_id)
    monkeypatch.setenv("MLOPS_GITHUB_APP_PRIVATE_KEY_FILE", str(app_key.path))
    monkeypatch.setenv("MLOPS_GITHUB_API_URL", API)
    monkeypatch.setattr(promotion_cli, "_transport", lambda: fake_github)
    monkeypatch.setattr(promotion_cli, "_clock", lambda: fake_clock)
    return fake_github


@pytest.fixture
def parse_stdout() -> Callable[[str], dict[str, Any]]:
    return lambda text: json.loads(text)
