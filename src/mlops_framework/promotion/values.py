"""Change one integer scalar of a block-style YAML file and keep every other byte.

A promotion changes only ``model.version`` of the Helm values file. A YAML dump would
reformat the file and drop its comments, so the value is replaced in its line: the key path
is followed by indentation, the value token is swapped, and the line's indentation, spacing,
trailing comment and line ending stay as they were. The result is parsed again and must equal
the original document with only that one value changed.
"""

from __future__ import annotations

import re
from typing import Any

import yaml

_KEY_LINE = re.compile(
    r"^(?P<indent>[ ]*)(?P<key>[A-Za-z0-9_.-]+):(?P<sep>[ \t]*)(?P<value>[^\s#][^#\r\n]*?)?"
    r"(?P<trail>[ \t]*(?:#[^\r\n]*)?)(?P<eol>\r?\n)?$"
)


class ValuesFileError(ValueError):
    """The values file does not hold the key as a plain integer scalar."""


def _lookup(document: Any, path: list[str]) -> Any:
    node = document
    for part in path:
        if not isinstance(node, dict) or part not in node:
            raise ValuesFileError(f"key {'.'.join(path)} not found")
        node = node[part]
    return node


def read_int(text: str, dotted_key: str) -> int:
    """Integer value at ``dotted_key`` (e.g. ``model.version``)."""
    value = _lookup(yaml.safe_load(text), dotted_key.split("."))
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValuesFileError(f"{dotted_key} is {value!r}, not an integer")
    return value


def _is_content(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and not stripped.startswith("#")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def replace_int(text: str, dotted_key: str, new_value: int) -> str:
    """``text`` with the integer at ``dotted_key`` set to ``new_value``; nothing else changes."""
    if isinstance(new_value, bool) or not isinstance(new_value, int):
        raise ValuesFileError(f"new value {new_value!r} is not an integer")
    read_int(text, dotted_key)  # the key exists and holds an integer
    path = dotted_key.split(".")
    lines = text.splitlines(keepends=True)
    start, end, parent_indent = 0, len(lines), -1
    target: int | None = None
    for depth, part in enumerate(path):
        # The direct children of the current block are its content lines with the smallest
        # indentation greater than the parent's.
        child_indent: int | None = None
        found: int | None = None
        for i in range(start, end):
            line = lines[i]
            if not _is_content(line):
                continue
            indent = _indent(line)
            if indent <= parent_indent:
                break
            if child_indent is None:
                child_indent = indent
            if indent != child_indent:
                continue
            match = _KEY_LINE.match(line)
            if match and match.group("key") == part:
                found = i
                break
        if found is None or child_indent is None:
            raise ValuesFileError(f"key {'.'.join(path[: depth + 1])} not found as a block key")
        if depth == len(path) - 1:
            target = found
            break
        # The block of this key ends at the next content line indented no deeper than it.
        block_end = end
        for j in range(found + 1, end):
            if _is_content(lines[j]) and _indent(lines[j]) <= child_indent:
                block_end = j
                break
        start, end, parent_indent = found + 1, block_end, child_indent
    assert target is not None
    match = _KEY_LINE.match(lines[target])
    if match is None or not match.group("value") or not match.group("sep"):
        raise ValuesFileError(f"{dotted_key} is not a plain scalar on its key line")
    value_text = match.group("value").strip()
    if not re.fullmatch(r"[+-]?[0-9]+", value_text):
        raise ValuesFileError(f"{dotted_key} is written as {value_text!r}, not a plain integer")
    lines[target] = (
        f"{match.group('indent')}{match.group('key')}:{match.group('sep')}{new_value}"
        f"{match.group('trail')}{match.group('eol') or ''}"
    )
    result = "".join(lines)
    expected = yaml.safe_load(text)
    _lookup(expected, path[:-1])[path[-1]] = new_value
    reparsed = yaml.safe_load(result)
    if reparsed != expected:
        raise ValuesFileError(f"editing {dotted_key} changed more than this value")
    return result
