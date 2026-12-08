"""Offline checks of the MLflow login pieces: image start script, user init job, env reader."""

from __future__ import annotations

import configparser
import importlib.util
import stat
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from urllib.parse import unquote

import pytest

REPO = Path(__file__).resolve().parents[2]
#: Every character the brief names (D25 verification), plus '%' and '=' around them.
HOSTILE = "p@ss:w/o%rd#1?x$y&z'q\"w\\ v=%41"


def _load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def start() -> ModuleType:
    return _load(REPO / "docker" / "mlflow" / "start_mlflow.py", "_start_mlflow")


@pytest.fixture(scope="module")
def init_users() -> ModuleType:
    return _load(REPO / "docker" / "mlflow" / "init_mlflow_users.py", "_init_mlflow_users")


@pytest.fixture(scope="module")
def cenv() -> ModuleType:
    return _load(REPO / "scripts" / "compose_env.py", "_compose_env_test")


def _db_env(**extra: str) -> dict[str, str]:
    return {
        "MLFLOW_DB_USER": "ml flow@x",
        "MLFLOW_DB_PASSWORD": HOSTILE,
        "MLFLOW_DB_NAME": "mlflow",
        **extra,
    }


# --------------------------------------------------------------------------- start_mlflow.py
def test_backend_store_uri_round_trips_a_hostile_password(start: ModuleType) -> None:
    from sqlalchemy.engine import make_url

    uri = start.backend_store_uri(_db_env())
    assert uri.startswith("postgresql+psycopg2://")
    assert "@postgres:5432/mlflow" in uri
    url = make_url(uri)
    assert url.password == HOSTILE
    assert url.username == "ml flow@x"
    assert (url.host, url.port, url.database) == ("postgres", 5432, "mlflow")
    # nothing of the raw password survives unencoded
    netloc = uri.split("://", 1)[1].rsplit("@", 1)[0]
    assert unquote(netloc.split(":", 1)[1]) == HOSTILE
    assert not set(netloc) & set("@/?#$&'\"\\ ")


def test_backend_store_uri_host_and_port(start: ModuleType) -> None:
    uri = start.backend_store_uri(_db_env(MLFLOW_DB_HOST="db.local", MLFLOW_DB_PORT="6543"))
    assert uri.endswith("@db.local:6543/mlflow")
    with pytest.raises(start.SettingsError, match="MLFLOW_DB_PORT"):
        start.backend_store_uri(_db_env(MLFLOW_DB_PORT="5432/x"))
    with pytest.raises(start.SettingsError, match="MLFLOW_DB_HOST"):
        start.backend_store_uri(_db_env(MLFLOW_DB_HOST="a@b"))
    with pytest.raises(start.SettingsError, match="MLFLOW_DB_PASSWORD is not set"):
        start.backend_store_uri({"MLFLOW_DB_USER": "u", "MLFLOW_DB_NAME": "d"})


def test_auth_config_survives_configparser_interpolation(start: ModuleType) -> None:
    uri = start.backend_store_uri(_db_env())
    assert "%" in uri
    parser = configparser.ConfigParser()  # what mlflow.server.auth.config uses
    parser.read_string(start.auth_config_text(uri, "admin"))
    section = parser["mlflow"]
    assert section["database_uri"] == uri
    assert section["admin_username"] == "admin"
    assert section["default_permission"] == "READ"
    assert "admin_password" not in section  # the admin password stays in the environment
    with pytest.raises(start.SettingsError, match="line break"):
        start.ini_value("a\nb")


def test_check_lengths_names_keys_never_values(start: ModuleType) -> None:
    env = {"A": "x" * 12, "B": "short-value", "MLOPS_MIN_LENGTH_KEYS": "A, B,C"}
    keys = start.length_keys(env)
    assert keys == ["A", "B", "C"]
    problems = start.check_lengths(env, keys)
    assert problems == ["B has fewer than 12 characters", "C is not set"]
    assert all("short-value" not in p for p in problems)


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["server", "--app-name=basic-auth"], True),
        (["server", "--app-name", "basic-auth"], True),
        (["server", "--app-name"], False),
        (["server", "--host=0.0.0.0"], False),
    ],
)
def test_uses_auth(start: ModuleType, args: list[str], expected: bool) -> None:
    assert start.uses_auth(args) is expected


def test_server_environment_with_auth(start: ModuleType, tmp_path: Path) -> None:
    env = _db_env(MLFLOW_FLASK_SERVER_SECRET_KEY="k" * 20, OTHER="1")
    out = start.server_environment(env, ["server", "--app-name=basic-auth"], tmp_path)
    assert "MLFLOW_DB_PASSWORD" not in out
    assert out["OTHER"] == "1"
    assert out["MLFLOW_BACKEND_STORE_URI"] == start.backend_store_uri(env)
    path = Path(out["MLFLOW_AUTH_CONFIG_PATH"])
    assert path.parent == tmp_path
    parser = configparser.ConfigParser()
    parser.read(path, encoding="utf-8")
    assert parser["mlflow"]["database_uri"] == out["MLFLOW_BACKEND_STORE_URI"]
    if sys.platform != "win32":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_server_environment_refusals(start: ModuleType, tmp_path: Path) -> None:
    env = _db_env()
    with pytest.raises(start.SettingsError, match="command line"):
        start.server_environment(env, ["server", "--backend-store-uri=x"], None)
    with pytest.raises(start.SettingsError, match="MLFLOW_FLASK_SERVER_SECRET_KEY"):
        start.server_environment(env, ["server", "--app-name=basic-auth"], tmp_path)
    with pytest.raises(start.SettingsError, match="no folder"):
        start.server_environment(env, ["server", "--app-name=basic-auth"], None)
    plain = start.server_environment(env, ["server"], None)
    assert "MLFLOW_AUTH_CONFIG_PATH" not in plain


def test_main_check_and_errors(
    start: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv("MLOPS_MIN_LENGTH_KEYS", "MY_PW")
    monkeypatch.setenv("MY_PW", "tiny")
    assert start.main(["--check"]) == 2
    err = capsys.readouterr().err
    assert "MY_PW has fewer than 12 characters" in err
    assert "tiny" not in err
    monkeypatch.setenv("MY_PW", "long enough password")
    assert start.main(["--check"]) == 0
    assert start.main(["ui"]) == 2
    for key in ("MLFLOW_DB_USER", "MLFLOW_DB_PASSWORD", "MLFLOW_DB_NAME"):
        monkeypatch.delenv(key, raising=False)
    assert start.main(["server"]) == 2
    assert "MLFLOW_DB_USER is not set" in capsys.readouterr().err


def test_main_execs_mlflow_without_secret_arguments(
    start: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = {}

    def fake_exec(file: str, argv: list[str], env: dict[str, str]) -> None:
        seen.update(file=file, argv=argv, env=env)

    monkeypatch.setattr(start.os, "execvpe", fake_exec)
    monkeypatch.delenv("MLOPS_MIN_LENGTH_KEYS", raising=False)
    for key, value in _db_env(MLFLOW_FLASK_SERVER_SECRET_KEY="k" * 20).items():
        monkeypatch.setenv(key, value)
    assert start.main(["server", "--app-name=basic-auth", "--port=5000"]) == 0
    assert seen["file"] == "mlflow"
    assert seen["argv"] == ["mlflow", "server", "--app-name=basic-auth", "--port=5000"]
    assert all(HOSTILE not in a for a in seen["argv"])
    assert "MLFLOW_AUTH_CONFIG_PATH" in seen["env"]
    Path(seen["env"]["MLFLOW_AUTH_CONFIG_PATH"]).unlink()


# --------------------------------------------------------------------------- init_mlflow_users.py
class FakeAuth:
    def __init__(self, permissions: dict[tuple[str, str], str]) -> None:
        self.permissions = permissions
        self.granted: list[tuple[str, str, str, str]] = []

    def get_user_permission(self, user: str, rtype: str, rid: str) -> NS:
        return NS(permission=self.permissions.get((rtype, rid), "READ"))

    def grant_user_permission(self, user: str, rtype: str, rid: str, perm: str) -> None:
        self.granted.append((user, rtype, rid, perm))
        self.permissions[(rtype, rid)] = perm


def test_ensure_rights_is_idempotent(init_users: ModuleType) -> None:
    resources = [("experiment", "0"), ("experiment", "1"), ("registered_model", "m")]
    auth = FakeAuth({("experiment", "1"): "MANAGE"})
    first = init_users.ensure_rights(auth, "svc", resources)
    assert first == {
        "experiment_seen": 2,
        "experiment_granted": 1,
        "registered_model_seen": 1,
        "registered_model_granted": 1,
    }
    assert auth.granted == [
        ("svc", "experiment", "0", "MANAGE"),
        ("svc", "registered_model", "m", "MANAGE"),
    ]
    second = init_users.ensure_rights(auth, "svc", resources)
    assert second["experiment_granted"] == second["registered_model_granted"] == 0


def test_service_login_ok(init_users: ModuleType) -> None:
    calls = []

    def get(url: str, **kw: object) -> NS:
        calls.append((url, kw))
        return NS(status_code={"good": 200, "bad": 401}.get(kw["auth"][1], 500))  # type: ignore[index]

    assert init_users.service_login_ok("http://m", "svc", "good", get) is True
    assert init_users.service_login_ok("http://m", "svc", "bad", get) is False
    with pytest.raises(RuntimeError, match="HTTP 500"):
        init_users.service_login_ok("http://m", "svc", "other", get)
    assert calls[0][0] == "http://m/api/2.0/mlflow/users/current"
    assert "good" not in calls[0][0]  # the password is never part of the URL


def test_wait_for_health(init_users: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(init_users.time, "sleep", lambda _: None)
    answers = iter([ConnectionError("down"), NS(status_code=503), NS(status_code=200)])

    def get(url: str, **_: object) -> NS:
        a = next(answers)
        if isinstance(a, Exception):
            raise a
        return a

    init_users.wait_for_health("http://m", 60, get)
    with pytest.raises(RuntimeError, match="not healthy"):
        init_users.wait_for_health("http://m", -1, lambda *_a, **_k: NS(status_code=503))


def test_existing_resources_pages_through(init_users: ModuleType) -> None:
    class Page(list):
        def __init__(self, items: list, token: str | None) -> None:
            super().__init__(items)
            self.token = token

    class Client:
        def search_experiments(self, **kw: object) -> Page:
            if kw["page_token"] is None:
                return Page([NS(experiment_id="0")], "t")
            return Page([NS(experiment_id=1)], None)

        def search_registered_models(self, **kw: object) -> Page:
            return Page([NS(name="nyc-green-duration")], None)

    assert init_users.existing_resources(Client()) == [
        ("experiment", "0"),
        ("experiment", "1"),
        ("registered_model", "nyc-green-duration"),
    ]


# --------------------------------------------------------------------------- compose_env.py
def test_env_reader_matches_compose_quoting(cenv: ModuleType) -> None:
    text = (
        "# comment\n"
        "export A=plain-value # trailing comment\n"
        "B='p@ss:w/o%rd#1?x$y&z\\'q\"w\\ v=%41'\n"
        'C="double quoted"\n'
        "D=\n"
        "E='with # hash'   # comment\n"
    )
    values = cenv.parse_env_text(text)
    assert values == {
        "A": "plain-value",
        "B": HOSTILE,
        "C": "double quoted",
        "D": "",
        "E": "with # hash",
    }


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("K=a$b", "single quotes"),
        ("K=it's", "single quotes"),
        ('K="a$b"', "single quotes"),
        ("K='open", "no closing single quote"),
        ('K="open', "no closing double quote"),
        ("K='a' b", "after the closing quote"),
        ('K="a" b', "after the closing quote"),
    ],
)
def test_env_reader_refuses_ambiguous_values(cenv: ModuleType, line: str, message: str) -> None:
    with pytest.raises(cenv.EnvFileError, match=message) as info:
        cenv.parse_env_text(line)
    assert str(info.value).startswith("K:")


def test_env_reader_file_and_login(cenv: ModuleType, tmp_path: Path) -> None:
    assert cenv.read_env_file(tmp_path / "missing") == {}
    path = tmp_path / ".env"
    path.write_text("MLFLOW_SERVICE_PASSWORD='a b$c'\n", encoding="utf-8")
    values = cenv.read_env_file(path)
    assert cenv.mlflow_login_env(values) == {
        "MLFLOW_TRACKING_USERNAME": "mlops-service",
        "MLFLOW_TRACKING_PASSWORD": "a b$c",
    }
    assert cenv.mlflow_login_env({}) == {}


def test_env_example_is_readable_by_the_host_reader(cenv: ModuleType) -> None:
    values = cenv.read_env_file(REPO / "compose" / ".env.example")
    assert values["MLFLOW_SERVICE_USER"] == "mlops-service"
    assert len(values["MLFLOW_SERVICE_PASSWORD"]) >= 12
    assert len(values["MLFLOW_ADMIN_PASSWORD"]) >= 12
    assert len(values["MLFLOW_FLASK_SECRET_KEY"]) >= 12


@pytest.mark.integration
def test_env_reader_agrees_with_docker_compose(cenv: ModuleType, tmp_path: Path) -> None:
    """The host reader and Compose see the same value (needs Docker)."""
    (tmp_path / "compose.yaml").write_text(
        "services:\n  t:\n    image: busybox\n    environment:\n      V: ${V}\n", encoding="utf-8"
    )
    line = "V='p@ss:w/o%rd#1?x$y&z\\'q\"w\\ v=%41'\n"
    (tmp_path / ".env").write_text(line, encoding="utf-8")
    out = subprocess.run(
        ["docker", "compose", "config", "--format", "json"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    import json

    seen = json.loads(out.stdout)["services"]["t"]["environment"]["V"].replace("$$", "$")
    assert seen == cenv.parse_env_text(line)["V"] == HOSTILE


def test_check_reproducibility_reads_the_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repro = _load(REPO / "scripts" / "check_reproducibility.py", "_repro_login")
    for key in ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"):
        monkeypatch.setenv(key, "x")  # records the original state, so teardown restores it
        monkeypatch.delenv(key)
    assert repro.apply_mlflow_login(tmp_path / "missing") == []
    env = tmp_path / ".env"
    env.write_text("MLFLOW_SERVICE_PASSWORD='p w$x'\n", encoding="utf-8")
    assert repro.apply_mlflow_login(env) == ["MLFLOW_TRACKING_PASSWORD", "MLFLOW_TRACKING_USERNAME"]
    assert repro.os.environ["MLFLOW_TRACKING_PASSWORD"] == "p w$x"
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "someone")
    assert repro.apply_mlflow_login(env) == []  # an existing login wins
