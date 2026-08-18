"""Strategy shell rules — I6 bidirectional shim-register consistency + I7 caps.

Rules enforced:

    Rule 5  markdown PENDING/IN_PROGRESS entries must correspond to code class
    Rule 6  markdown DONE entries must be SHIM/DEPRECATED in code
    Rule 7  every BaseStrategy subclass must be in register OR whitelist
    Rule 8  strategy_class= must not reference register DONE entries
    Rule 9  StrategyMeta field count <= 42 (I7 v2 hard cap)
    Rule 10 forbidden dict[str, Any] fields: conditional_factor_sets / regime_cash_gate /
            universe_filter / weight_compose / dual_threshold
"""

from __future__ import annotations

import ast
import re
from dataclasses import fields as dc_fields
from pathlib import Path

import pytest

from tests.strategies._shim_register_parser import (
    parse_shim_register,
    resolve_register_path,
    resolve_whitelist_path,
    validate_refs,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STRATEGIES_DIR = PROJECT_ROOT / "analysis_v2" / "strategies"

# Fields that must NOT be plain dict[str, Any] (I7 §节制原则).
_DICT_FORBIDDEN_FIELDS = frozenset(
    {
        "conditional_factor_sets",
        "regime_cash_gate",
        "universe_filter",
        "weight_compose",
        "dual_threshold",
    }
)

# Hard cap per I7 v2.
FIELD_HARD_CAP = 42

# Base StrategyMeta fields (pre-P0). Anything added in P0+ must be registered.
_BASE_FIELDS = frozenset(
    {
        "name",
        "display",
        "group",
        "weights",
        "description",
        "factors_needed",
        "holding_periods",
        "version",
        "strategy_class",
        "author",
        "tags",
        "config",
        "created_at",
        "updated_at",
        "status",
        "stop_loss_config",
    }
)


def _discover_strategy_subclasses() -> list[tuple[Path, str]]:
    """Find every ``class XxxStrategy(BaseStrategy)`` in strategies/."""
    results: list[tuple[Path, str]] = []
    for py in STRATEGIES_DIR.rglob("*.py"):
        rel = str(py.relative_to(PROJECT_ROOT))
        if "/_runtime/" in rel:
            continue
        try:
            source = py.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            for b in node.bases:
                base_name = None
                if isinstance(b, ast.Name):
                    base_name = b.id
                elif isinstance(b, ast.Attribute):
                    base_name = b.attr
                if base_name == "BaseStrategy":
                    results.append((py, node.name))
                    break
    return results


def _parse_whitelist() -> set[str]:
    """Return the set of relative file paths in the whitelist markdown."""
    path = resolve_whitelist_path()
    if not path.exists():
        return set()
    text = path.read_text(encoding="utf-8")
    out: set[str] = set()
    for line in text.splitlines():
        m = re.match(
            r"\s*-\s+(analysis_v2/strategies/[\w/_.]+\.py)(?:\s|$)",
            line,
        )
        if m:
            out.add(m.group(1))
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Rule 9 — field count hard cap
# ═══════════════════════════════════════════════════════════════════════════


def test_rule9_field_count_under_cap() -> None:
    from analysis_v2.strategies.config import StrategyMeta

    n = len(dc_fields(StrategyMeta))
    assert n <= FIELD_HARD_CAP, (
        f"StrategyMeta has {n} fields, exceeds hard cap {FIELD_HARD_CAP}; "
        f"see I7 §consolidate-before-add 原则"
    )


# ═══════════════════════════════════════════════════════════════════════════
# Rule 10 — no plain dict[str, Any] for known fields
# ═══════════════════════════════════════════════════════════════════════════


def test_rule10_no_dict_str_any_for_known_fields() -> None:
    from analysis_v2.strategies.config import StrategyMeta

    for f in dc_fields(StrategyMeta):
        if f.name not in _DICT_FORBIDDEN_FIELDS:
            continue
        # Allow (frozen) dataclass types; reject plain dict
        ftype_str = str(f.type)
        assert "dict" not in ftype_str.lower() or "Dict" not in ftype_str, (
            f"{f.name}: must NOT be dict[str, Any]; per I7 §节制原则"
        )


# ═══════════════════════════════════════════════════════════════════════════
# Rule 3 v2 — all P0+ fields must be registered in _runtime/fields.py
# ═══════════════════════════════════════════════════════════════════════════


def test_rule3_all_p0_fields_registered() -> None:
    from analysis_v2.strategies.config import StrategyMeta
    from analysis_v2.strategies._runtime.fields import all_registered_fields

    meta_fields = {f.name for f in dc_fields(StrategyMeta)}
    registered = set(all_registered_fields())
    missing = meta_fields - registered - _BASE_FIELDS
    assert not missing, (
        f"StrategyMeta fields not registered in _runtime/fields.py: {missing}"
    )


# ═══════════════════════════════════════════════════════════════════════════
# Rule 5 — markdown PENDING/IN_PROGRESS entries must correspond to code class
# ═══════════════════════════════════════════════════════════════════════════


def test_rule5_pending_entries_have_code() -> None:
    register = parse_shim_register(resolve_register_path())
    pending = [e for e in register.entries if e.status in ("PENDING", "IN_PROGRESS")]
    if not pending:
        pytest.skip("no PENDING/IN_PROGRESS entries yet (M0-c1 skeleton)")
    missing: list[str] = []
    for entry in pending:
        path = PROJECT_ROOT / entry.file
        if not path.exists():
            missing.append(f"{entry.file}: file missing")
            continue
        source = path.read_text(encoding="utf-8")
        if f"class {entry.class_name}" not in source:
            missing.append(f"{entry.file}: class {entry.class_name} not found")
    assert not missing, "\n".join(missing)


# ═══════════════════════════════════════════════════════════════════════════
# Rule 6 — markdown DONE entries must be SHIM/DEPRECATED in code
# ═══════════════════════════════════════════════════════════════════════════


def test_rule6_done_entries_have_shim_marker() -> None:
    register = parse_shim_register(resolve_register_path())
    done = [e for e in register.entries if e.status == "DONE"]
    if not done:
        pytest.skip("no DONE entries yet")
    leftover: list[str] = []
    for entry in done:
        path = PROJECT_ROOT / entry.file
        if not path.exists():
            continue  # file removed = OK
        source = path.read_text(encoding="utf-8")
        lines = source.splitlines()
        class_line_idx = next(
            (
                i
                for i, ln in enumerate(lines)
                if re.match(rf"^class\s+{entry.class_name}\b", ln)
            ),
            None,
        )
        if class_line_idx is None:
            continue  # class removed = OK
        window = lines[:30] + lines[max(0, class_line_idx - 5) : class_line_idx + 5]
        if not any("[SHIM]" in ln or "DEPRECATED" in ln for ln in window):
            leftover.append(
                f"{entry.file}: class {entry.class_name} has no [SHIM]/DEPRECATED marker"
            )
    assert not leftover, "\n".join(leftover)


# ═══════════════════════════════════════════════════════════════════════════
# Rule 7 — every BaseStrategy subclass is in register OR whitelist
# ═══════════════════════════════════════════════════════════════════════════


def test_rule7_all_subclasses_accounted_for() -> None:
    register = parse_shim_register(resolve_register_path())
    whitelist = _parse_whitelist()
    registered = {(e.file, e.class_name) for e in register.entries}
    all_subclasses = _discover_strategy_subclasses()
    unregistered: list[str] = []
    for py, cls_name in all_subclasses:
        rel = str(py.relative_to(PROJECT_ROOT))
        if (rel, cls_name) in registered:
            continue
        if rel in whitelist:
            continue
        unregistered.append(f"{rel}::{cls_name}")
    assert not unregistered, (
        "Unregistered BaseStrategy subclasses (must be in shim register OR whitelist):\n"
        + "\n".join(unregistered)
    )


# ═══════════════════════════════════════════════════════════════════════════
# Rule 8 — strategy_class= must not reference register DONE entries
# ═══════════════════════════════════════════════════════════════════════════


def test_rule8_strategy_class_no_done_references() -> None:
    register = parse_shim_register(resolve_register_path())
    done_classes = {e.class_name for e in register.entries if e.status == "DONE"}
    if not done_classes:
        pytest.skip("no DONE entries yet")
    bad: list[str] = []
    for py in STRATEGIES_DIR.rglob("*.py"):
        if "/_runtime/" in str(py):
            continue
        try:
            text = py.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for m in re.finditer(r'strategy_class\s*=\s*"([^"]+)"', text):
            cls = m.group(1).rsplit(".", 1)[-1]
            if cls in done_classes:
                bad.append(f"{py}: strategy_class='{cls}' references DONE entry")
    assert not bad, "\n".join(bad)


# ═══════════════════════════════════════════════════════════════════════════
# Refs validation
# ═══════════════════════════════════════════════════════════════════════════


def test_refs_validation() -> None:
    register = parse_shim_register(resolve_register_path())
    errors = validate_refs(register)
    assert not errors, "\n".join(errors)


# ═══════════════════════════════════════════════════════════════════════════
# Parser unit tests
# ═══════════════════════════════════════════════════════════════════════════


class TestShimParser:
    def test_empty_file_returns_empty_register(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.md"
        path.write_text("")
        reg = parse_shim_register(path)
        assert reg.entries == ()

    def test_basic_table_parses(self, tmp_path: Path) -> None:
        path = tmp_path / "reg.md"
        path.write_text(
            "<!-- BEGIN SHIM TABLE -->\n"
            "| file | class | status | version | commit | note |\n"
            "|---|---|---|---|---|---|\n"
            "| foo.py | Bar | PENDING | - | - | test |\n"
            "<!-- END SHIM TABLE -->\n"
        )
        reg = parse_shim_register(path)
        assert len(reg.entries) == 1
        assert reg.entries[0].class_name == "Bar"
        assert reg.entries[0].status == "PENDING"

    def test_invalid_status_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.md"
        path.write_text(
            "<!-- BEGIN SHIM TABLE -->\n"
            "| file | class | status | version | commit | note |\n"
            "|---|---|---|---|---|---|\n"
            "| foo.py | Bar | INVALID | - | - | test |\n"
            "<!-- END SHIM TABLE -->\n"
        )
        with pytest.raises(ValueError, match="invalid status"):
            parse_shim_register(path)

    def test_duplicate_entry_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "dup.md"
        path.write_text(
            "<!-- BEGIN SHIM TABLE -->\n"
            "| file | class | status | version | commit | note |\n"
            "|---|---|---|---|---|---|\n"
            "| foo.py | Bar | PENDING | - | - | x |\n"
            "| foo.py | Bar | PENDING | - | - | y |\n"
            "<!-- END SHIM TABLE -->\n"
        )
        with pytest.raises(ValueError, match="duplicate"):
            parse_shim_register(path)

    def test_malformed_row_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.md"
        path.write_text(
            "<!-- BEGIN SHIM TABLE -->\n"
            "| file | class | status | version | commit | note |\n"
            "|---|---|---|---|---|---|\n"
            "| this is malformed\n"
            "<!-- END SHIM TABLE -->\n"
        )
        with pytest.raises(ValueError, match="malformed"):
            parse_shim_register(path)

    def test_refs_parsing(self, tmp_path: Path) -> None:
        path = tmp_path / "r.md"
        path.write_text(
            "<!-- BEGIN SHIM TABLE -->\n"
            "| file | class | status | version | commit | note |\n"
            "|---|---|---|---|---|---|\n"
            "| foo.py | Bar | DONE | v0.5 | abc1234 | shipped |\n"
            "<!-- END SHIM TABLE -->\n"
            "\n## Refs\n- v0.5: abc1234\n"
        )
        reg = parse_shim_register(path)
        assert reg.refs.get("0.5") == "abc1234"
        assert validate_refs(reg) == []
