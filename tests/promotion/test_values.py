"""Edit of ``model.version`` in the values file: only the value changes, every other byte stays."""

from __future__ import annotations

import pytest
import yaml

from mlops_framework.promotion.values import ValuesFileError, read_int, replace_int


def test_real_values_file_keeps_every_other_byte(values_bytes: bytes) -> None:
    text = values_bytes.decode("utf-8")
    current = read_int(text, "model.version")  # the deployed version: any integer >= 1
    assert current >= 1
    target = current + 17  # always differs from the deployed version
    new = replace_int(text, "model.version", target)
    old_lines, new_lines = text.splitlines(keepends=True), new.splitlines(keepends=True)
    assert len(old_lines) == len(new_lines)
    changed = [(a, b) for a, b in zip(old_lines, new_lines, strict=True) if a != b]
    assert changed == [(f"  version: {current}\n", f"  version: {target}\n")]
    parsed = yaml.safe_load(new)
    assert parsed["model"]["version"] == target
    assert isinstance(parsed["model"]["version"], int)
    original = yaml.safe_load(text)
    original["model"]["version"] = target
    assert parsed == original
    assert replace_int(new, "model.version", current) == text  # round trip


def test_comment_crlf_and_spacing_are_kept() -> None:
    text = (
        "# head\r\nmodel:\r\n  # the served version\r\n  name: x\r\n  version:   3   # pinned\r\n"
        "other:\r\n  version: 9\r\n"
    )
    new = replace_int(text, "model.version", 4)
    assert new == text.replace("version:   3   # pinned", "version:   4   # pinned")
    assert read_int(new, "other.version") == 9


def test_nested_key_and_same_name_elsewhere() -> None:
    text = "a:\n  version: 1\nmodel:\n  inner:\n    version: 2\n  version: 3\nz: 0\n"
    assert replace_int(text, "model.version", 5).splitlines()[5] == "  version: 5"
    assert replace_int(text, "model.inner.version", 6).splitlines()[4] == "    version: 6"
    assert replace_int(text, "a.version", 7).startswith("a:\n  version: 7\n")


def test_no_trailing_newline() -> None:
    assert replace_int("model:\n  version: 1", "model.version", 2) == "model:\n  version: 2"


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("model:\n  version: latest\n", "not an integer"),
        ("model:\n  version: true\n", "not an integer"),
        ("model: {version: 1}\n", "block key"),
        ("model:\n  name: x\n", "not found"),
        ("other: 1\n", "not found"),
        ("model:\n  version: 0x1F\n", "not a plain integer"),
    ],
)
def test_refused_documents(text: str, match: str) -> None:
    with pytest.raises(ValuesFileError, match=match):
        replace_int(text, "model.version", 2)


def test_refused_new_values() -> None:
    with pytest.raises(ValuesFileError, match="not an integer"):
        replace_int("model:\n  version: 1\n", "model.version", True)
    with pytest.raises(ValuesFileError, match="not an integer"):
        replace_int("model:\n  version: 1\n", "model.version", "2")  # type: ignore[arg-type]
