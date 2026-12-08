"""GitHub App authentication, token cache and the REST client against the fake API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jwt
import pytest

from mlops_framework.promotion.github import (
    JWT_LIFETIME_S,
    AppTokenProvider,
    GitHubAppEnv,
    GitHubAuthError,
    GitHubClient,
    GitHubError,
    PullRequest,
    client_from_env,
    make_app_jwt,
)
from mlops_framework.promotion.http import (
    HttpResponse,
    RetryPolicy,
    TransportError,
    is_rate_limited,
    retry_wait,
    send,
)

REPO = "DINIZ12/gitops-mlops-framework"
API = "https://api.github.test"
POLICY = RetryPolicy(attempts=3, backoff_s=1.0, max_wait_s=10.0, timeout_s=5.0)


def provider(fake: Any, key_path: Path, clock: Any) -> AppTokenProvider:
    return AppTokenProvider(
        client_id=fake.client_id,
        key_file=key_path,
        repository=REPO,
        api_url=API,
        transport=fake,
        policy=POLICY,
        clock=clock.wall,
        sleep=clock.sleep,
    )


def client(fake: Any, key_path: Path, clock: Any) -> GitHubClient:
    return GitHubClient(
        REPO,
        provider(fake, key_path, clock),
        api_url=API,
        transport=fake,
        policy=POLICY,
        sleep=clock.sleep,
        clock=clock.wall,
    )


def test_jwt_claims_and_signature(app_key: Any) -> None:
    now = 1_800_000_000.7
    token = make_app_jwt("Iv23client", app_key.pem, now)
    claims = jwt.decode(
        token,
        app_key.public_pem,
        algorithms=["RS256"],
        options={"verify_exp": False, "verify_iat": False},
    )
    assert jwt.get_unverified_header(token)["alg"] == "RS256"
    assert claims == {"iat": 1_800_000_000 - 60, "exp": 1_800_000_000 + 540, "iss": "Iv23client"}
    assert claims["exp"] - 1_800_000_000 <= 9 * 60 == JWT_LIFETIME_S
    tampered = token[:-4] + ("AAAA" if not token.endswith("AAAA") else "BBBB")
    with pytest.raises(jwt.InvalidSignatureError):
        jwt.decode(
            tampered, app_key.public_pem, algorithms=["RS256"], options={"verify_exp": False}
        )


def test_token_is_cached_and_renewed_before_expiry(
    fake_github: Any, app_key: Any, fake_clock: Any
) -> None:
    tokens = provider(fake_github, app_key.path, fake_clock)
    first = tokens.token()
    assert tokens.installation_id == 4242
    assert tokens.token() == first  # cached
    fake_clock.sleep(3600 - 301)  # 5 min + 1 s before expiry: still cached
    assert tokens.token() == first
    fake_clock.sleep(2)  # inside the 5-minute margin: renewed
    second = tokens.token()
    assert second != first
    assert tokens.renewals == 2
    # the installation is looked up once; one JWT per token request
    calls = [(m, p) for m, p, _ in fake_github.requests]
    assert calls.count(("GET", f"/repos/{REPO}/installation")) == 1
    assert calls.count(("POST", "/app/installations/4242/access_tokens")) == 2
    assert all(c["iss"] == fake_github.client_id for c in fake_github.jwt_claims)
    # the token request is limited to the repository
    body = next(b for m, p, b in fake_github.requests if p.endswith("/access_tokens"))
    assert body == {"repositories": ["gitops-mlops-framework"]}


def test_401_renews_the_token_once(fake_github: Any, app_key: Any, fake_clock: Any) -> None:
    gh = client(fake_github, app_key.path, fake_clock)
    assert gh.branch_sha("main") is not None
    fake_github.tokens.clear()  # revoked on the server
    assert gh.branch_sha("main") == fake_github.branches["main"]
    assert gh.tokens.renewals == 2


def test_missing_and_unusable_key(tmp_path: Path, fake_github: Any, fake_clock: Any) -> None:
    missing = provider(fake_github, tmp_path / "nope.pem", fake_clock)
    with pytest.raises(GitHubAuthError, match="cannot read the GitHub App key file"):
        missing.token()
    bad = tmp_path / "bad.pem"
    secret_text = "-----BEGIN PRIVATE KEY-----\nTOPSECRETMATERIAL\n-----END PRIVATE KEY-----\n"
    bad.write_text(secret_text, encoding="utf-8")
    with pytest.raises(GitHubAuthError) as info:
        provider(fake_github, bad, fake_clock).token()
    assert "TOPSECRETMATERIAL" not in str(info.value)
    assert "cannot sign" in str(info.value)
    with pytest.raises(GitHubAuthError, match="client ID"):
        AppTokenProvider(client_id="", key_file=bad, repository=REPO)


def test_client_from_env_needs_both_settings(app_key: Any) -> None:
    with pytest.raises(GitHubAuthError, match="CLIENT_ID"):
        client_from_env(REPO, env=GitHubAppEnv())
    with pytest.raises(GitHubAuthError, match="PRIVATE_KEY_FILE"):
        client_from_env(REPO, env=GitHubAppEnv(github_app_client_id="x"))
    gh = client_from_env(
        REPO,
        env=GitHubAppEnv(github_app_client_id="x", github_app_private_key_file=app_key.path),
    )
    assert gh.api_url == "https://api.github.com"
    assert repr(gh) == f"GitHubClient(repository={REPO!r})"


def test_env_settings_are_read(monkeypatch: pytest.MonkeyPatch, app_key: Any) -> None:
    monkeypatch.setenv("MLOPS_GITHUB_APP_CLIENT_ID", "Iv23env")
    monkeypatch.setenv("MLOPS_GITHUB_APP_PRIVATE_KEY_FILE", str(app_key.path))
    monkeypatch.setenv("MLOPS_GITHUB_API_URL", API)
    env = GitHubAppEnv()
    assert env.github_app_client_id == "Iv23env"
    assert env.github_app_private_key_file == app_key.path
    assert env.github_api_url == API


def test_retries_transient_errors_then_succeeds(
    fake_github: Any, app_key: Any, fake_clock: Any
) -> None:
    gh = client(fake_github, app_key.path, fake_clock)
    fake_github.inject("GET", r"/git/ref/heads/main$", status=502)
    fake_github.inject("GET", r"/git/ref/heads/main$", error="connection reset")
    assert gh.branch_sha("main") == fake_github.branches["main"]
    assert fake_clock.sleeps == [1.0, 2.0]


def test_rate_limit_waits_for_reset_and_gives_up_after_bounded_tries(
    fake_github: Any, app_key: Any, fake_clock: Any
) -> None:
    gh = client(fake_github, app_key.path, fake_clock)
    reset = str(int(fake_clock.wall()) + 5)
    fake_github.inject(
        "GET",
        r"/pulls/99$",
        status=403,
        times=3,
        headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": reset},
        body={"message": "API rate limit exceeded"},
    )
    with pytest.raises(GitHubError, match="HTTP 403") as info:
        gh.get_pull(99)
    assert "rate limit" in str(info.value)
    assert len(fake_clock.sleeps) == 2  # 3 tries in all
    assert 5.0 <= fake_clock.sleeps[0] <= 6.0  # until the reset time
    assert fake_clock.sleeps[1] == 0.0  # the reset time has passed


def test_transport_error_after_last_try_raises(
    fake_github: Any, app_key: Any, fake_clock: Any
) -> None:
    gh = client(fake_github, app_key.path, fake_clock)
    gh.tokens.token()
    fake_github.inject("GET", r"/git/ref/heads/main$", error="timed out", times=3)
    with pytest.raises(TransportError, match="after 3 tries"):
        gh.branch_sha("main")


def test_retry_wait_hints() -> None:
    policy = RetryPolicy(backoff_s=2.0, max_wait_s=30.0)
    assert retry_wait(None, 1, policy, 0.0) == 2.0
    assert retry_wait(None, 3, policy, 0.0) == 8.0
    assert retry_wait(HttpResponse(429, {"retry-after": "7"}), 1, policy, 0.0) == 7.0
    assert retry_wait(HttpResponse(429, {"retry-after": "999"}), 1, policy, 0.0) == 30.0
    date = "Wed, 21 Oct 2015 07:28:10 GMT"
    assert retry_wait(HttpResponse(503, {"retry-after": date}), 1, policy, 1445412480.0) == 10.0
    assert retry_wait(HttpResponse(503, {"retry-after": "soon"}), 1, policy, 0.0) == 2.0
    limited = HttpResponse(403, {"x-ratelimit-remaining": "0", "x-ratelimit-reset": "100"})
    assert retry_wait(limited, 1, policy, 90.0) == 11.0
    assert is_rate_limited(limited)
    assert is_rate_limited(HttpResponse(403, {}, {"message": "secondary rate limit"}))
    assert not is_rate_limited(HttpResponse(403, {}, {"message": "Resource not accessible"}))


def test_send_returns_non_transient_answer_at_once() -> None:
    class One:
        calls = 0

        def request(self, *args: Any, **kwargs: Any) -> HttpResponse:
            One.calls += 1
            return HttpResponse(404, {}, {"message": "Not Found"})

    resp = send(One(), "GET", "u", headers={}, policy=POLICY, sleep=lambda s: None, label="x")
    assert resp.status == 404
    assert resp.message == "Not Found"
    assert One.calls == 1


def test_file_branch_and_pull_operations(fake_github: Any, app_key: Any, fake_clock: Any) -> None:
    gh = client(fake_github, app_key.path, fake_clock)
    main = gh.branch_sha("main")
    assert main is not None
    assert gh.branch_sha("nope") is None
    f = gh.get_file("deploy/kind/model-api-values.yaml", main)
    assert f is not None
    assert f.content == fake_github.file_at("main", f.path)
    assert gh.get_file("missing.txt", "main") is None
    gh.create_branch("feature/x", main)
    commit = gh.put_file(
        "README.md",
        branch="feature/x",
        content=b"new\n",
        message="m",
        blob_sha=gh.get_file("README.md", "feature/x").sha,
    )  # type: ignore[union-attr]
    assert fake_github.branches["feature/x"] == commit
    pr = gh.create_pull(title="t", head="feature/x", base="main", body="b")
    assert isinstance(pr, PullRequest)
    assert pr.state == "open"
    assert pr.head_sha == commit
    assert gh.find_open_pull("feature/x", "main").number == pr.number  # type: ignore[union-attr]
    assert gh.find_open_pull("other", "main") is None
    assert gh.required_check(commit, "CI result").state == "pending"
    fake_github.set_check(commit, "in_progress")
    assert gh.required_check(commit, "CI result").state == "pending"
    fake_github.set_check(commit, "completed", "success")
    assert gh.required_check(commit, "CI result").state == "success"
    resp = gh.merge_pull(pr.number, title="t (#11)", sha="0" * 40)
    assert resp.status == 409
    resp = gh.merge_pull(pr.number, title="t (#11)", sha=commit)
    assert resp.status == 200
    merged = gh.get_pull(pr.number)
    assert merged.merged
    assert merged.merged_by == fake_github.bot
    assert gh.delete_branch("feature/x") is True
    assert gh.delete_branch("feature/x") is False
    with pytest.raises(GitHubError, match="HTTP 404"):
        gh.get_pull(999)
    with pytest.raises(GitHubError, match="HTTP 422"):
        gh.create_branch("main", main)


def test_contents_that_are_not_a_file_are_refused(
    fake_github: Any, app_key: Any, fake_clock: Any
) -> None:
    gh = client(fake_github, app_key.path, fake_clock)
    fake_github.inject("GET", r"/contents/dir$", status=200, body=[{"type": "file"}])
    with pytest.raises(GitHubError, match="not a file"):
        gh.get_file("dir", "main")
    fake_github.inject(
        "GET",
        r"/contents/big$",
        status=200,
        body={"type": "file", "encoding": "none", "sha": "x", "content": ""},
    )
    with pytest.raises(GitHubError, match="base64"):
        gh.get_file("big", "main")


def test_failed_check_conclusions(fake_github: Any, app_key: Any, fake_clock: Any) -> None:
    gh = client(fake_github, app_key.path, fake_clock)
    sha = fake_github.branches["main"]
    for conclusion in ("failure", "cancelled", "timed_out"):
        fake_github.set_check(sha, "completed", conclusion)
        state = gh.required_check(sha, "CI result")
        assert state.state == "failure"
        assert state.conclusion == conclusion
