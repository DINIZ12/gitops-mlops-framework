"""Read ``compose/.env`` the way Docker Compose reads it, for the host scripts.

Supported forms (the subset of Compose's dotenv rules that ``compose/.env.example`` documents):

* ``KEY=value``: unquoted; surrounding blanks and an inline comment (`` #...``) are dropped. A
  ``$``, a quote or a backslash is refused here, because Compose would interpolate or keep it
  differently: put such a value in single quotes.
* ``KEY='value'``: literal; a single quote inside is written ``\\'``.
* ``KEY="value"``: accepted only without ``$`` and ``\\``.
* Blank lines, ``#`` comments and an ``export`` prefix are ignored.

The scripts hand the MLflow login to the processes they start through MLflow's own variables
(:func:`mlflow_login_env`), never on a command line or in a URL. Values are never printed; error
messages name the key only.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

SERVICE_USER_KEY = "MLFLOW_SERVICE_USER"
SERVICE_PASSWORD_KEY = "MLFLOW_SERVICE_PASSWORD"
DEFAULT_SERVICE_USER = "mlops-service"


class EnvFileError(ValueError):
    """A line of the env file cannot be read safely (the message names the key, not the value)."""


def _single_quoted(key: str, rest: str) -> str:
    i = 1
    while i < len(rest):
        if rest[i] == "'" and rest[i - 1] != "\\":
            tail = rest[i + 1 :].strip()
            if tail and not tail.startswith("#"):
                raise EnvFileError(f"{key}: text after the closing quote")
            return rest[1:i].replace("\\'", "'")
        i += 1
    raise EnvFileError(f"{key}: no closing single quote")


def _double_quoted(key: str, rest: str) -> str:
    end = rest.find('"', 1)
    if end < 0:
        raise EnvFileError(f"{key}: no closing double quote")
    inner = rest[1:end]
    tail = rest[end + 1 :].strip()
    if tail and not tail.startswith("#"):
        raise EnvFileError(f"{key}: text after the closing quote")
    if "$" in inner or "\\" in inner:
        raise EnvFileError(f"{key}: use single quotes for a value with '$' or a backslash")
    return inner


def _unquoted(key: str, rest: str) -> str:
    value = rest
    for marker in (" #", "\t#"):
        if marker in value:
            value = value[: value.index(marker)]
    value = value.strip()
    if any(c in value for c in "$'\"\\"):
        raise EnvFileError(
            f"{key}: a value with '$', a quote or a backslash must be in single quotes"
        )
    return value


def parse_env_text(text: str) -> dict[str, str]:
    """``KEY -> value`` of a Compose env file (see the module docstring for the rules)."""
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, rest = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export ") :].strip()
        rest = rest.strip()
        if rest.startswith("'"):
            values[key] = _single_quoted(key, rest)
        elif rest.startswith('"'):
            values[key] = _double_quoted(key, rest)
        else:
            values[key] = _unquoted(key, rest)
    return values


def read_env_file(path: Path) -> dict[str, str]:
    """Values of ``path``; an empty mapping when the file does not exist."""
    if not path.is_file():
        return {}
    return parse_env_text(path.read_text(encoding="utf-8"))


def mlflow_login_env(values: Mapping[str, str]) -> dict[str, str]:
    """``MLFLOW_TRACKING_USERNAME`` / ``MLFLOW_TRACKING_PASSWORD`` of the service user.

    Empty when the file has no service password (a stack without login).
    """
    password = values.get(SERVICE_PASSWORD_KEY, "")
    if not password:
        return {}
    return {
        "MLFLOW_TRACKING_USERNAME": values.get(SERVICE_USER_KEY) or DEFAULT_SERVICE_USER,
        "MLFLOW_TRACKING_PASSWORD": password,
    }
