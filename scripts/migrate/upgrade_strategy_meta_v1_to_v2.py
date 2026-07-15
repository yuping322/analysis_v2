"""Upgrade legacy ``StrategyMeta`` declarations to the v2 declarative form.

Per improvement I7 §兼容性:

    - ``weight_compose="rolling_ic:60d"`` (string) is no longer accepted as
      a StrategyMeta field. Callers must use
      ``weight_compose=WeightComposeSpec.parse("rolling_ic:60d")``.
    - ``conditional_factor_sets={"condition_key": "regime", ...}`` (dict)
      must be promoted to a ``ConditionalFactorSets`` dataclass.
    - 107 existing ``StrategyMeta(weights={...})`` call sites are NOT
      modified; new fields have defaults so the legacy form keeps working.

This script provides:

    - ``migrate_python_file(path)``: rewrites a single Python file's
      ``StrategyMeta(...)`` calls to the v2 form. Conservative — only
      adds new kwargs if the call doesn't already use them.
    - ``migrate_repo(root)``: walks the repo, calls migrate on each file.

The script never deletes existing kwargs; it only adds new defaults or
normalizes string forms to dataclass forms where unambiguous.
"""

from __future__ import annotations

import argparse
import ast
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# AST-based migration (preferred over regex)
# ═══════════════════════════════════════════════════════════════════════════


def _is_strategy_meta_call(node: ast.Call) -> bool:
    """True if ``node`` is ``StrategyMeta(...)`` or
    ``analysis_v2.strategies.config.StrategyMeta(...)``."""
    f = node.func
    if isinstance(f, ast.Name) and f.id == "StrategyMeta":
        return True
    if isinstance(f, ast.Attribute) and f.attr == "StrategyMeta":
        return True
    return False


def _has_kw(call: ast.Call, name: str) -> bool:
    return any(kw.arg == name for kw in call.keywords)


def _string_value(node: ast.AST | None) -> str | None:
    """Return the literal string value of a node, or None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def migrate_call(call: ast.Call) -> bool:
    """Migrate one ``StrategyMeta(...)`` call in place. Returns True if changed."""
    changed = False
    # Rewrite ``weight_compose="rolling_ic:60d"`` -> WeightComposeSpec.parse(...)
    for kw in call.keywords:
        if kw.arg == "weight_compose":
            sv = _string_value(kw.value)
            if sv and ":" in sv:
                kw.value = ast.Call(
                    func=ast.Attribute(
                        value=ast.Name(id="WeightComposeSpec", ctx=ast.Load()),
                        attr="parse",
                        ctx=ast.Load(),
                    ),
                    args=[kw.value],
                    keywords=[],
                )
                changed = True
    # Rewrite ``conditional_factor_sets={...}`` -> ConditionalFactorSets(...)
    for kw in call.keywords:
        if kw.arg == "conditional_factor_sets" and isinstance(kw.value, ast.Dict):
            kw.value = ast.Call(
                func=ast.Name(id="ConditionalFactorSets", ctx=ast.Load()),
                args=[kw.value],
                keywords=[],
            )
            changed = True
    return changed


def migrate_python_file(path: Path) -> bool:
    """Migrate one Python file. Returns True if any call was rewritten."""
    src = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        logger.warning("skip %s: SyntaxError %s", path, e)
        return False
    changed = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _is_strategy_meta_call(node):
            if migrate_call(node):
                changed = True
    if not changed:
        return False
    # Round-trip through ast.unparse — preserves nothing of formatting
    new_src = ast.unparse(tree)
    path.write_text(new_src + "\n", encoding="utf-8")
    logger.info("migrated %s", path)
    return True


def migrate_repo(root: Path) -> int:
    """Walk ``root`` and migrate every Python file. Returns the count changed."""
    count = 0
    for path in root.rglob("*.py"):
        if "/_runtime/" in str(path) or "/tests/" in str(path):
            continue
        if migrate_python_file(path):
            count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Upgrade StrategyMeta v1 -> v2 (I7 migration)"
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("analysis_v2"),
        help="repo root to walk (default: analysis_v2)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="report changes without writing"
    )
    args = parser.parse_args()

    if args.dry_run:
        # walk only — don't rewrite
        n = 0
        for path in args.root.rglob("*.py"):
            if "/_runtime/" in str(path) or "/tests/" in str(path):
                continue
            try:
                src = path.read_text(encoding="utf-8")
                tree = ast.parse(src)
            except (SyntaxError, UnicodeDecodeError):
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and _is_strategy_meta_call(node):
                    if _has_kw(node, "weight_compose") or _has_kw(
                        node, "conditional_factor_sets"
                    ):
                        n += 1
                        break
        print(f"DRY RUN: {n} files would be migrated")
        return 0

    n = migrate_repo(args.root)
    print(f"Migrated {n} files")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
