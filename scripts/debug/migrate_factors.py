"""批量安全迁移 financials.py 因子。

恢复文件: git checkout -- analysis_v2/factors/financials.py
运行本脚本: python3 scripts/debug/migrate_factors.py
验证: python3 -c "import ast; ast.parse(open('analysis_v2/factors/financials.py').read()); print('Syntax OK')"
"""
from __future__ import annotations

import copy
import re
import sys
from pathlib import Path

FACTORS_PATH = Path("analysis_v2/factors/financials.py")


def read_file() -> str:
    return FACTORS_PATH.read_text()


def write_file(source: str):
    FACTORS_PATH.write_text(source)


# ── Migration rules ─────────────────────────────────────────

# Each rule: (registration_name, new_class_definition)
# The script finds the old class by:
# 1. Find `@FactorRegistry.register("registration_name", ...)`
# 2. Find the class definition that follows
# 3. Find the full extent of the class (including compute method)
# 4. Replace with new definition

MIGRATIONS: list[tuple[str, str]] = []


def register(reg_name: str, new_def: str):
    MIGRATIONS.append((reg_name, new_def))


# ---- imports (add these first) ----
IMPORT_ADDITIONS = """
from .base import DataContext, Factor, FactorBase, FactorRegistry
from .financial_cube_bases import (
    FinancialCubePassthroughPerShareDualFallbackFactor,
    FinancialCubeTTMPerShareDualFallbackFactor,
)
from .financial_panel_utils import cum_over_avg_to_panel
""".strip().replace("from .base import DataContext, Factor, FactorBase, FactorRegistry\n", "")

IMPORT_REPLACE = {
    "from .base import FactorBase, FactorRegistry": "from .base import DataContext, Factor, FactorBase, FactorRegistry\nfrom .financial_cube_bases import (\n    FinancialCubePassthroughPerShareDualFallbackFactor,\n    FinancialCubeTTMPerShareDualFallbackFactor,\n)\nfrom .financial_panel_utils import cum_over_avg_to_panel",
    "from typing import ClassVar\n": "from typing import ClassVar\n",
}


def apply_imports(source: str) -> str:
    for old, new in IMPORT_REPLACE.items():
        if old in source:
            source = source.replace(old, new, 1)
    if "ClassVar" not in source:
        source = source.replace("from __future__ import annotations\n", "from __future__ import annotations\nfrom typing import ClassVar\n")
    return source


def find_factor_block(source: str, reg_name: str) -> tuple[int, int] | None:
    """Find the start and end of a factor class given its registration name."""
    # Find registration
    patterns = [
        f'@FactorRegistry.register("{reg_name}"',
        f"@FactorRegistry.register('{reg_name}'",
    ]
    reg_idx = -1
    for p in patterns:
        idx = source.find(p)
        if idx >= 0:
            reg_idx = idx
            break

    if reg_idx < 0:
        return None

    reg_end = source.find('\n', reg_idx)
    reg_end = source.find('\n', reg_end + 1) if source[reg_end:reg_end+1] == '\n' else reg_end

    # Find the class definition
    cls_match = re.search(r'\nclass (\w+)\(', source[reg_end:])
    if not cls_match:
        return None
    cls_start = reg_end + cls_match.start()

    # Find the END of this class by looking for the next @FactorRegistry.register
    # or end of file
    next_reg = source.find('@FactorRegistry.register("', cls_start + 1)
    if next_reg < 0:
        next_reg = source.find("@FactorRegistry.register('", cls_start + 1)
    if next_reg < 0:
        next_reg = len(source)

    # The class might have a `compute_batch =` line or `evaluate = _eval_fallback`
    # that's NOT inside a method. We need to include everything up to next_reg.
    block = source[reg_idx:next_reg].rstrip()
    return reg_idx, reg_idx + len(block)


def replace_factor(source: str, reg_name: str, new_class: str) -> str:
    span = find_factor_block(source, reg_name)
    if span is None:
        print(f"  NOT FOUND: {reg_name}")
        return source
    start, end = span
    # Include the preceding blank lines in the replacement
    while start > 0 and source[start-1] in '\n\r':
        start -= 1
    new_text = '\n\n' + new_class.strip() + '\n\n'
    print(f"  REPLACE [{reg_name}] lines {source[:start].count(chr(10))+1}-{source[:end].count(chr(10))+1}")
    return source[:start] + new_text + source[end:]


def main():
    source = read_file()
    original = source

    # 1. Apply imports
    source = apply_imports(source)

    # 2. Apply all migrations
    for reg_name, new_def in MIGRATIONS:
        source = replace_factor(source, reg_name, new_def)

    if source == original:
        print("No changes made.")
        return

    # Write
    write_file(source)

    # Verify syntax
    try:
        import ast
        ast.parse(source)
        print("\n✓ Syntax OK")
    except SyntaxError as e:
        print(f"\n✗ Syntax Error: {e}")
        write_file(original)
        print("Restored original.")
        sys.exit(1)

    print(f"\nDone. Lines: {len(source.splitlines())}")


if __name__ == "__main__":
    main()
