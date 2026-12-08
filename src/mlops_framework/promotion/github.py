"""GitHub App authentication and the REST calls that promotion needs.

Authentication (GitHub docs, "Generating a JSON Web Token (JWT) for a GitHub App" and
"Generating an installation access token"):

1. a JWT signed with RS256 by the App's private key, issuer = the App's client ID, issued 60 s
   in the past, expiring at most 9 minutes ahead;
2. ``GET /repos/{owner}/{repo}/installation`` with the JWT gives the installation id;
3. ``POST /app/installations/{id}/access_tokens`` with the JWT gives an installation token
   (valid for one hour). The token is cached and renewed :data:`TOKEN_RENEW_MARGIN_S` before
   it expires.

The private key is read from the mounted key file only when a JWT is signed. It is never
logged, never put into an exception message and never returned; the same holds for the JWT
and the installation token.
"""

from __future__ import annotations

import base64
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from pydantic_settings import BaseSettings, SettingsConfigDict

from mlops_framework.common.logging import get_logger
from mlops_framework.promotion.http import (
    HttpResponse,
    RequestsTransport,
    RetryPolicy,
    Transport,
    send,
)

log = get_logger(__name__)

DEFAULT_API_URL = "https://api.github.com"
API_VERSION = "2026-03-10"
JWT_BACKDATE_S = 60
JWT_LIFETIME_S = 9 * 60
TOKEN_RENEW_MARGIN_S = 5 * 60


class GitHubError(RuntimeError):
    """A GitHub API call failed (status and GitHub's message, never a header or a key)."""

    def __init__(self, label: str, status: int | None, message: str = "") -> None:
        self.label = label
        self.status = status
        self.api_message = message
        detail = f"HTTP {status}" if status is not None else "no answer"
        super().__init__(f"GitHub {label}: {detail}{f' ({message})' if message else ''}")


class GitHubAuthError(RuntimeError):
    """The App could not authenticate (missing settings, unreadable or unusable key)."""


class GitHubAppEnv(BaseSettings):
    """``MLOPS_GITHUB_*`` settings; the key itself is only ever read from the key file."""

    model_config = SettingsConfigDict(env_prefix="MLOPS_", extra="ignore")

    github_app_client_id: str | None = None
    github_app_private_key_file: Path | None = None
    github_api_url: str = DEFAULT_API_URL


def make_app_jwt(client_id: str, private_key: bytes, now: float) -> str:
    """RS256 JWT for the App: ``iat`` = now - 60 s, ``exp`` = now + 9 min, ``iss`` = client ID."""
    import jwt

    issued = int(now)
    payload = {"iat": issued - JWT_BACKDATE_S, "exp": issued + JWT_LIFETIME_S, "iss": client_id}
    return jwt.encode(payload, private_key, algorithm="RS256")


def _parse_time(value: str) -> float:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


class AppTokenProvider:
    """Installation token of the App for one repository, cached until shortly before expiry."""

    def __init__(
        self,
        *,
        client_id: str,
        key_file: Path,
        repository: str,
        api_url: str = DEFAULT_API_URL,
        transport: Transport | None = None,
        policy: RetryPolicy | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not client_id:
            raise GitHubAuthError("the GitHub App client ID is not set")
        self.client_id = client_id
        self.key_file = Path(key_file)
        self.repository = repository
        self.api_url = api_url.rstrip("/")
        self.transport = transport or RequestsTransport()
        self.policy = policy or RetryPolicy()
        self.clock = clock
        self.sleep = sleep
        self.installation_id: int | None = None
        self._token: str | None = None
        self._expires_at: float = 0.0
        self.renewals = 0

    def __repr__(self) -> str:
        return f"AppTokenProvider(client_id={self.client_id!r}, repository={self.repository!r})"

    def _jwt(self) -> str:
        try:
            key = self.key_file.read_bytes()
        except OSError as exc:
            raise GitHubAuthError(
                f"cannot read the GitHub App key file {self.key_file} ({type(exc).__name__})"
            ) from None
        try:
            return make_app_jwt(self.client_id, key, self.clock())
        except Exception as exc:  # PyJWT/cryptography raise several types for a bad key
            # Only the type: the message of a parser error could quote part of the input.
            raise GitHubAuthError(
                f"the GitHub App key file {self.key_file} cannot sign an RS256 JWT "
                f"({type(exc).__name__})"
            ) from None
        finally:
            del key

    def _app_call(self, method: str, path: str, token: str, body: Any = None) -> HttpResponse:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": API_VERSION,
            "Authorization": f"Bearer {token}",
            "User-Agent": "mlops-framework-promotion",
        }
        label = f"{method} {path}"
        resp = send(
            self.transport,
            method,
            self.api_url + path,
            headers=headers,
            json_body=body,
            policy=self.policy,
            sleep=self.sleep,
            wall_clock=self.clock,
            label=label,
        )
        if resp.status >= 400:
            raise GitHubError(label, resp.status, resp.message)
        return resp

    def invalidate(self) -> None:
        """Forget the cached token (after a 401 answer)."""
        self._token = None
        self._expires_at = 0.0

    def token(self) -> str:
        """A valid installation token (cached; renewed when it expires within 5 minutes)."""
        now = self.clock()
        if self._token is not None and now < self._expires_at - TOKEN_RENEW_MARGIN_S:
            return self._token
        app_jwt = self._jwt()
        if self.installation_id is None:
            resp = self._app_call("GET", f"/repos/{self.repository}/installation", app_jwt)
            self.installation_id = int(resp.body["id"])
        repo_name = self.repository.split("/", 1)[1]
        resp = self._app_call(
            "POST",
            f"/app/installations/{self.installation_id}/access_tokens",
            app_jwt,
            {"repositories": [repo_name]},
        )
        self._token = str(resp.body["token"])
        self._expires_at = _parse_time(str(resp.body["expires_at"]))
        self.renewals += 1
        log.info(
            "GitHub App installation token obtained (installation %s, valid until %s)",
            self.installation_id,
            resp.body["expires_at"],
        )
        return self._token


# --------------------------------------------------------------------------- REST client
@dataclass(frozen=True)
class FileAtRef:
    """Content and blob SHA of a file at a ref."""

    path: str
    content: bytes
    sha: str


@dataclass(frozen=True)
class PullRequest:
    """The fields of a pull request that promotion reads."""

    number: int
    state: str
    merged: bool
    merge_commit_sha: str | None
    merged_by: str | None
    head_sha: str
    head_ref: str
    base_ref: str
    title: str
    body: str
    url: str
    merged_at: str | None = None
    head_repo: str | None = None

    @classmethod
    def from_api(cls, data: Mapping[str, Any]) -> PullRequest:
        merged_by = data.get("merged_by") or {}
        return cls(
            number=int(data["number"]),
            state=str(data.get("state") or ""),
            merged=bool(data.get("merged") or data.get("merged_at")),
            merge_commit_sha=data.get("merge_commit_sha"),
            merged_by=merged_by.get("login") if isinstance(merged_by, Mapping) else None,
            head_sha=str((data.get("head") or {}).get("sha") or ""),
            head_ref=str((data.get("head") or {}).get("ref") or ""),
            base_ref=str((data.get("base") or {}).get("ref") or ""),
            title=str(data.get("title") or ""),
            body=str(data.get("body") or ""),
            url=str(data.get("html_url") or ""),
            merged_at=data.get("merged_at"),
            head_repo=((data.get("head") or {}).get("repo") or {}).get("full_name"),
        )


@dataclass(frozen=True)
class CheckState:
    """State of the required check on a commit: ``pending``, ``success`` or ``failure``."""

    state: str
    conclusion: str | None = None
    url: str | None = None


class GitHubClient:
    """REST calls on one repository with an installation token.

    ``tokens`` is any object with ``token()`` (and optionally ``invalidate()``), normally an
    :class:`AppTokenProvider`.
    """

    def __init__(
        self,
        repository: str,
        tokens: Any,
        *,
        api_url: str = DEFAULT_API_URL,
        transport: Transport | None = None,
        policy: RetryPolicy | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.repository = repository
        self.owner = repository.split("/", 1)[0]
        self.tokens = tokens
        self.api_url = api_url.rstrip("/")
        self.transport = transport or RequestsTransport()
        self.policy = policy or RetryPolicy()
        self.sleep = sleep
        self.clock = clock

    def __repr__(self) -> str:
        return f"GitHubClient(repository={self.repository!r})"

    # ---------------------------------------------------------------- plumbing
    def _call(
        self,
        method: str,
        path: str,
        *,
        body: Any = None,
        params: Mapping[str, Any] | None = None,
        allow: tuple[int, ...] = (),
    ) -> HttpResponse:
        """Call ``/repos/{repository}{path}``; statuses in ``allow`` are returned, not raised."""
        full = f"/repos/{self.repository}{path}"
        label = f"{method} {full}"
        resp: HttpResponse | None = None
        for _ in range(2):  # a second try only after a 401 with a renewed token
            headers = {
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": API_VERSION,
                "Authorization": f"Bearer {self.tokens.token()}",
                "User-Agent": "mlops-framework-promotion",
            }
            resp = send(
                self.transport,
                method,
                self.api_url + full,
                headers=headers,
                json_body=body,
                params=params,
                policy=self.policy,
                sleep=self.sleep,
                wall_clock=self.clock,
                label=label,
            )
            if resp.status == 401 and hasattr(self.tokens, "invalidate"):
                log.warning("%s: HTTP 401; renewing the installation token", label)
                self.tokens.invalidate()
                continue
            break
        assert resp is not None
        if resp.status >= 400 and resp.status not in allow:
            raise GitHubError(label, resp.status, resp.message)
        return resp

    @staticmethod
    def _quote_path(path: str) -> str:
        return quote(path.strip("/"), safe="/")

    # ---------------------------------------------------------------- files and branches
    def get_file(self, path: str, ref: str) -> FileAtRef | None:
        """Content and blob SHA of ``path`` at ``ref``; ``None`` if the file does not exist."""
        resp = self._call(
            "GET", f"/contents/{self._quote_path(path)}", params={"ref": ref}, allow=(404,)
        )
        if resp.status == 404:
            return None
        data = resp.body
        if not isinstance(data, Mapping) or data.get("type") != "file":
            raise GitHubError(f"GET contents {path}", resp.status, "not a file")
        if data.get("encoding") != "base64":
            raise GitHubError(f"GET contents {path}", resp.status, "content not base64-encoded")
        content = base64.b64decode(str(data.get("content") or ""))
        return FileAtRef(path=path, content=content, sha=str(data["sha"]))

    def branch_sha(self, branch: str) -> str | None:
        """Head commit SHA of ``branch``; ``None`` if the branch does not exist."""
        resp = self._call("GET", f"/git/ref/heads/{quote(branch, safe='/')}", allow=(404,))
        if resp.status == 404:
            return None
        return str(resp.body["object"]["sha"])

    def create_branch(self, branch: str, sha: str) -> None:
        """Create ``refs/heads/<branch>`` at ``sha``."""
        self._call("POST", "/git/refs", body={"ref": f"refs/heads/{branch}", "sha": sha})

    def put_file(
        self, path: str, *, branch: str, content: bytes, message: str, blob_sha: str | None
    ) -> str:
        """Create or update one file on ``branch`` in one commit; return the commit SHA."""
        body: dict[str, Any] = {
            "message": message,
            "content": base64.b64encode(content).decode("ascii"),
            "branch": branch,
        }
        if blob_sha is not None:
            body["sha"] = blob_sha
        resp = self._call("PUT", f"/contents/{self._quote_path(path)}", body=body)
        return str(resp.body["commit"]["sha"])

    def delete_branch(self, branch: str) -> bool:
        """Delete ``refs/heads/<branch>``; ``False`` if it was already gone."""
        resp = self._call("DELETE", f"/git/refs/heads/{quote(branch, safe='/')}", allow=(404, 422))
        return resp.status < 300

    # ---------------------------------------------------------------- pull requests
    def create_pull(self, *, title: str, head: str, base: str, body: str) -> PullRequest:
        """Open a pull request from ``head`` into ``base``."""
        resp = self._call(
            "POST", "/pulls", body={"title": title, "head": head, "base": base, "body": body}
        )
        return PullRequest.from_api(resp.body)

    def get_pull(self, number: int) -> PullRequest:
        """A pull request by number."""
        return PullRequest.from_api(self._call("GET", f"/pulls/{int(number)}").body)

    def update_pull(self, number: int, *, title: str, body: str) -> PullRequest:
        """Set the title and body of a pull request."""
        resp = self._call("PATCH", f"/pulls/{int(number)}", body={"title": title, "body": body})
        return PullRequest.from_api(resp.body)

    def find_open_pull(self, head_branch: str, base: str) -> PullRequest | None:
        """The open pull request from ``head_branch`` into ``base``, if there is one."""
        resp = self._call(
            "GET",
            "/pulls",
            params={"state": "open", "head": f"{self.owner}:{head_branch}", "base": base},
        )
        pulls = [PullRequest.from_api(p) for p in resp.body or []]
        pulls = [p for p in pulls if p.head_ref == head_branch]
        return pulls[0] if pulls else None

    def pull_files(self, number: int) -> list[str]:
        """Paths changed by a pull request, every page (a rename counts both paths)."""
        names: list[str] = []
        page = 1
        while True:
            resp = self._call(
                "GET", f"/pulls/{int(number)}/files", params={"per_page": 100, "page": page}
            )
            items = resp.body or []
            for item in items:
                names.append(str(item["filename"]))
                if item.get("previous_filename"):
                    names.append(str(item["previous_filename"]))
            if len(items) < 100:
                return sorted(set(names))
            page += 1

    def merge_pull(self, number: int, *, title: str, sha: str) -> HttpResponse:
        """Squash-merge with ``title``, only if the head is still ``sha``.

        Returns the answer for 200 (merged), 405 (not mergeable yet) and 409 (head changed);
        other errors raise.
        """
        return self._call(
            "PUT",
            f"/pulls/{int(number)}/merge",
            body={"merge_method": "squash", "commit_title": title, "sha": sha},
            allow=(405, 409),
        )

    # ---------------------------------------------------------------- checks
    def required_check(self, sha: str, name: str) -> CheckState:
        """State of the newest check run called ``name`` on commit ``sha``."""
        resp = self._call(
            "GET",
            f"/commits/{sha}/check-runs",
            params={"check_name": name, "filter": "latest", "per_page": 100},
        )
        runs = [r for r in (resp.body or {}).get("check_runs", []) if r.get("name") == name]
        if not runs:
            return CheckState("pending")
        run = max(runs, key=lambda r: (str(r.get("started_at") or ""), int(r.get("id") or 0)))
        if run.get("status") != "completed":
            return CheckState("pending", url=run.get("html_url"))
        conclusion = run.get("conclusion")
        state = "success" if conclusion == "success" else "failure"
        return CheckState(state, conclusion=conclusion, url=run.get("html_url"))


def client_from_env(
    repository: str,
    *,
    env: GitHubAppEnv | None = None,
    transport: Transport | None = None,
) -> GitHubClient:
    """GitHub client authenticated as the App from ``MLOPS_GITHUB_*`` settings."""
    env = env or GitHubAppEnv()
    if not env.github_app_client_id:
        raise GitHubAuthError("MLOPS_GITHUB_APP_CLIENT_ID is not set")
    if env.github_app_private_key_file is None:
        raise GitHubAuthError("MLOPS_GITHUB_APP_PRIVATE_KEY_FILE is not set")
    transport = transport or RequestsTransport()
    tokens = AppTokenProvider(
        client_id=env.github_app_client_id,
        key_file=env.github_app_private_key_file,
        repository=repository,
        api_url=env.github_api_url,
        transport=transport,
    )
    return GitHubClient(repository, tokens, api_url=env.github_api_url, transport=transport)
