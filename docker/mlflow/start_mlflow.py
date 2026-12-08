"""Start the MLflow tracking server without a secret on any command line.

Usage inside the image (the arguments are those of ``mlflow server`` without
``--backend-store-uri``)::

    python /opt/mlops/start_mlflow.py server --host=0.0.0.0 --port=5000 [--app-name=basic-auth] ...
    python /opt/mlops/start_mlflow.py --check     # only check the settings, then exit

The backend store address is built from separate environment values (``MLFLOW_DB_HOST``,
default ``postgres``; ``MLFLOW_DB_PORT``, default ``5432``; ``MLFLOW_DB_NAME``,
``MLFLOW_DB_USER``, ``MLFLOW_DB_PASSWORD``) with every part percent-encoded, and handed to the
server in ``MLFLOW_BACKEND_STORE_URI`` (read by ``mlflow server``; the server passes it to its
uvicorn worker in the environment as well). With ``--app-name=basic-auth`` the script also
writes the authentication configuration file (same database; ``%`` doubled for the
interpolation of Python's ``configparser``) to a private temporary folder and names it in
``MLFLOW_AUTH_CONFIG_PATH``. The admin user is created by MLflow from
``MLFLOW_AUTH_ADMIN_USERNAME`` / ``MLFLOW_AUTH_ADMIN_PASSWORD`` on the first start.

Passwords named in ``MLOPS_MIN_LENGTH_KEYS`` (comma-separated environment names) must have at
least 12 characters; a short or missing one stops the start with a message that names the key,
never the value. Only the standard library is used.
"""

from __future__ import annotations

import os
import stat
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from urllib.parse import quote

MIN_PASSWORD_LENGTH = 12
AUTH_APP_FLAGS = ("--app-name=basic-auth",)
DEFAULT_PERMISSION = "READ"


class SettingsError(ValueError):
    """A required setting is missing or invalid (the message names the key, not the value)."""


def _required(env: Mapping[str, str], key: str) -> str:
    value = env.get(key, "")
    if not value:
        raise SettingsError(f"{key} is not set")
    return value


def backend_store_uri(env: Mapping[str, str]) -> str:
    """``postgresql+psycopg2://user:password@host:port/database`` with every part encoded."""
    user = _required(env, "MLFLOW_DB_USER")
    password = _required(env, "MLFLOW_DB_PASSWORD")
    name = _required(env, "MLFLOW_DB_NAME")
    host = env.get("MLFLOW_DB_HOST") or "postgres"
    port = env.get("MLFLOW_DB_PORT") or "5432"
    if not port.isdigit():
        raise SettingsError("MLFLOW_DB_PORT is not a port number")
    if any(c in host for c in "/@:?#[] "):
        raise SettingsError("MLFLOW_DB_HOST is not a host name")
    return (
        f"postgresql+psycopg2://{quote(user, safe='')}:{quote(password, safe='')}"
        f"@{host}:{port}/{quote(name, safe='')}"
    )


def ini_value(value: str) -> str:
    """``value`` as it must be written into a file read by ``configparser.ConfigParser()``.

    Basic interpolation treats ``%`` specially (``%%`` is a literal percent sign). A line break
    would end the value, so it is refused; the encoded URI never contains one.
    """
    if "\n" in value or "\r" in value:
        raise SettingsError("a value of the authentication configuration contains a line break")
    return value.replace("%", "%%")


def auth_config_text(database_uri: str, admin_username: str) -> str:
    """Content of the authentication configuration file (MLflow 3.18 ``basic_auth.ini`` keys)."""
    return (
        "[mlflow]\n"
        f"default_permission = {DEFAULT_PERMISSION}\n"
        f"database_uri = {ini_value(database_uri)}\n"
        f"admin_username = {ini_value(admin_username)}\n"
        "authorization_function = mlflow.server.auth:authenticate_request_basic_auth\n"
        "grant_default_workspace_access = false\n"
    )


def check_lengths(env: Mapping[str, str], keys: Sequence[str]) -> list[str]:
    """Messages for every key that is missing or shorter than the minimum (names only)."""
    problems = []
    for key in keys:
        value = env.get(key, "")
        if len(value) < MIN_PASSWORD_LENGTH:
            short = f"has fewer than {MIN_PASSWORD_LENGTH} characters"
            problems.append(f"{key} {'is not set' if not value else short}")
    return problems


def length_keys(env: Mapping[str, str]) -> list[str]:
    return [k.strip() for k in env.get("MLOPS_MIN_LENGTH_KEYS", "").split(",") if k.strip()]


def uses_auth(args: Sequence[str]) -> bool:
    """True when the server arguments select the basic-auth app."""
    for i, arg in enumerate(args):
        if arg in AUTH_APP_FLAGS:
            return True
        if arg == "--app-name" and i + 1 < len(args) and args[i + 1] == "basic-auth":
            return True
    return False


def server_environment(
    env: Mapping[str, str], args: Sequence[str], config_dir: Path | None
) -> dict[str, str]:
    """Environment for ``mlflow server``: store address set, separate DB password removed."""
    if any(a == "--backend-store-uri" or a.startswith("--backend-store-uri=") for a in args):
        raise SettingsError("--backend-store-uri must not be given on the command line")
    uri = backend_store_uri(env)
    out = {k: v for k, v in env.items() if k != "MLFLOW_DB_PASSWORD"}
    out["MLFLOW_BACKEND_STORE_URI"] = uri
    if uses_auth(args):
        if config_dir is None:
            raise SettingsError("no folder for the authentication configuration")
        _required(env, "MLFLOW_FLASK_SERVER_SECRET_KEY")
        admin = env.get("MLFLOW_AUTH_ADMIN_USERNAME") or "admin"
        path = config_dir / "basic_auth.ini"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, stat.S_IRUSR | stat.S_IWUSR)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(auth_config_text(uri, admin))
        out["MLFLOW_AUTH_CONFIG_PATH"] = str(path)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    env = dict(os.environ)
    problems = check_lengths(env, length_keys(env))
    if problems:
        for p in problems:
            print(f"start_mlflow: {p} (minimum {MIN_PASSWORD_LENGTH} characters)", file=sys.stderr)
        return 2
    if args == ["--check"]:
        print("start_mlflow: settings ok", file=sys.stderr)
        return 0
    if not args or args[0] != "server":
        print("start_mlflow: the first argument must be 'server' (or --check)", file=sys.stderr)
        return 2
    try:
        config_dir = Path(tempfile.mkdtemp(prefix="mlflow-auth-")) if uses_auth(args) else None
        server_env = server_environment(env, args, config_dir)
    except SettingsError as exc:
        print(f"start_mlflow: {exc}", file=sys.stderr)
        return 2
    sys.stdout.flush()
    sys.stderr.flush()
    os.execvpe("mlflow", ["mlflow", *args], server_env)
    return 0  # not reached


if __name__ == "__main__":
    sys.exit(main())
