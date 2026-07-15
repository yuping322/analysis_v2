"""Shim register markdown parser (test fixture).

Parses ``docs/refactor/strategy_shell_shim_register.md`` into structured
``ShimEntry`` records. Used by ``tests/strategies/test_strategy_shell_rules.py``
to enforce the four bidirectional consistency rules from improvement I6.

This file is a test fixture — not part of production runtime. The leading
underscore signals pytest should treat it as a fixture module.

Format (machine-readable section wrapped in HTML comments):

    <!-- BEGIN SHIM TABLE -->
    | file | class | status | version | commit | note |
    |---|---|---|---|---|---|
    | analysis_v2/strategies/fscore_quality.py | FScoreQualityStrategy | PENDING | - | - | P0-c1 candidate |
    ...
    <!-- END SHIM TABLE -->

Refs section:

    - v0.5: abc1234
    - v0.6: def5678

Status values: PENDING / IN_PROGRESS / DONE / REJECTED (state machine in
``docs/refactor/improvements_06_shim_register_reconcile.md``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SHIM_TABLE_RE = re.compile(
    r"<!-- BEGIN SHIM TABLE -->\n(?P<body>.*?)<!-- END SHIM TABLE -->",
    re.DOTALL,
)

# Each table row: | file | class | status | version | commit | note |
# `[^|]+?` allows spaces inside fields; row anchored at start/end of line.
ROW_RE = re.compile(
    r"^\|\s*(?P<file>[^|]+?)\s*"
    r"\|\s*(?P<cls>[^|]+?)\s*"
    r"\|\s*(?P<status>\w+)\s*"
    r"\|\s*(?P<version>[^|]+?)\s*"
    r"\|\s*(?P<commit>[^|]+?)\s*"
    r"\|\s*(?P<note>.*?)\s*\|$"
)

# Refs section: lines like `- v0.5: abc1234` (7-40 hex sha)
REF_RE = re.compile(
    r"^-\s*v(?P<v>\d+\.\d+):\s*`?(?P<sha>[0-9a-f]{7,40})`?\s*$",
    re.MULTILINE,
)

VALID_STATUSES = frozenset({"PENDING", "IN_PROGRESS", "DONE", "REJECTED"})

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ShimEntry:
    """One row of the shim register table."""

    file: str  # relative path under PROJECT_ROOT
    class_name: str
    status: str  # PENDING | IN_PROGRESS | DONE | REJECTED
    version: str
    commit: str
    note: str


@dataclass(frozen=True)
class ShimRegister:
    """Parsed shim register document."""

    entries: tuple[ShimEntry, ...]
    refs: dict[str, str]  # version ("0.5") -> sha


def parse_shim_register(path: Path) -> ShimRegister:
    """Parse shim register markdown at ``path``.

    Returns an empty ShimRegister if the file does not exist or has no
    BEGIN/END markers. Raises ValueError on malformed table.
    """
    if not path.exists():
        return ShimRegister(entries=(), refs={})

    text = path.read_text(encoding="utf-8")
    m = SHIM_TABLE_RE.search(text)
    if not m:
        # Missing BEGIN/END markers: only fatal if one of the markers is
        # present (otherwise treat as empty placeholder).
        if "BEGIN SHIM TABLE" in text or "END SHIM TABLE" in text:
            raise ValueError(
                f"shim register: BEGIN/END markers malformed in {path}"
            )
        return ShimRegister(entries=(), refs={})

    body = m.group("body")
    rows = [line for line in body.splitlines() if line.startswith("|")]
    if len(rows) < 2:
        raise ValueError(
            f"shim register: table has header but no rows in {path}"
        )

    entries: list[ShimEntry] = []
    seen: set[tuple[str, str]] = set()
    for row in rows[2:]:
        rm = ROW_RE.match(row.strip())
        if not rm:
            raise ValueError(f"shim register row malformed: {row!r}")
        status = rm.group("status").upper()
        if status not in VALID_STATUSES:
            raise ValueError(
                f"shim register: invalid status {status!r} in row {row!r}"
            )
        key = (rm.group("file"), rm.group("cls"))
        if key in seen:
            raise ValueError(
                f"shim register: duplicate entry for {key[0]}::{key[1]}"
            )
        seen.add(key)
        entries.append(
            ShimEntry(
                file=rm.group("file"),
                class_name=rm.group("cls"),
                status=status,
                version=rm.group("version").strip(),
                commit=rm.group("commit").strip(),
                note=rm.group("note").strip(),
            )
        )

    refs = {m["v"]: m["sha"] for m in REF_RE.finditer(text)}
    return ShimRegister(entries=tuple(entries), refs=refs)


def validate_refs(register: ShimRegister) -> list[str]:
    """Check Refs section: DONE/IN_PROGRESS rows must reference a known version."""
    errors: list[str] = []
    for entry in register.entries:
        if entry.status in ("DONE", "IN_PROGRESS"):
            v = entry.version.lstrip("v")
            if not v or v == "-":
                errors.append(
                    f"{entry.file}::{entry.class_name} status={entry.status} "
                    f"but version is empty"
                )
                continue
            if v not in register.refs:
                errors.append(
                    f"{entry.file}::{entry.class_name} version v{v} "
                    f"not declared in Refs section"
                )
    return errors


def resolve_register_path() -> Path:
    """Resolve shim register markdown path relative to PROJECT_ROOT."""
    return PROJECT_ROOT / "docs" / "refactor" / "strategy_shell_shim_register.md"


def resolve_whitelist_path() -> Path:
    """Resolve whitelist markdown path relative to PROJECT_ROOT."""
    return PROJECT_ROOT / "docs" / "refactor" / "strategy_shell_whitelist.md"
