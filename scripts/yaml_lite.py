#!/usr/bin/env python3
"""Minimal YAML reader/writer for submission.yaml and pointer.yaml (no PyYAML required).

Uses PyYAML if installed, and falls back to a clean stdlib-only parser/serializer
supporting the flat + 2-level nested mapping structure used by submission.yaml
and pointer.yaml.
"""

from __future__ import annotations

import json
import re
from typing import Any

try:
    import yaml as _pyyaml  # type: ignore
except ImportError:
    _pyyaml = None


def _parse_scalar(raw: str) -> Any:
    s = raw.strip()
    if not s or s in ("null", "~"):
        return None
    if s in ("true", "True"):
        return True
    if s in ("false", "False"):
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        if s.startswith('"'):
            try:
                return json.loads(s)
            except Exception:
                return s[1:-1]
        return s[1:-1]
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?\d+\.\d+", s):
        return float(s)
    return s


def _strip_inline_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def load_yaml(text: str) -> dict[str, Any]:
    if _pyyaml is not None:
        data = _pyyaml.safe_load(text)
        return data if isinstance(data, dict) else {}

    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]

    for raw_line in text.splitlines():
        cleaned = _strip_inline_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        content = cleaned.lstrip(" ")
        if ":" not in content:
            continue
        key, val_part = content.split(":", 1)
        key = key.strip()
        val_str = val_part.strip()

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if not val_str:
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(val_str)

    return root


def _fmt_scalar(val: Any) -> str:
    if val is None:
        return '""'
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    return json.dumps(str(val), ensure_ascii=False)


def dump_yaml(data: dict[str, Any], header_comments: list[str] | None = None) -> str:
    lines: list[str] = []
    if header_comments:
        for c in header_comments:
            lines.append(f"# {c}" if c else "#")

    def emit(obj: dict[str, Any], indent: int = 0) -> None:
        pad = " " * indent
        for k, v in obj.items():
            if isinstance(v, dict):
                lines.append(f"{pad}{k}:")
                emit(v, indent + 2)
            else:
                lines.append(f"{pad}{k}: {_fmt_scalar(v)}")

    emit(data)
    return "\n".join(lines) + "\n"
