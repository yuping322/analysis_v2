"""Check Layer dependency violations (no external deps required).

Layer mapping:
  L0: core, data, data_download
  L1: factors, evaluation, indicators, factor_batch
  L2: signals, backtesting, timing_engine
  L3: cli_commands, ml, mining, visualization

Rule: Layer N may only import from Layer ≤N.
Lazy imports (inside function bodies) are exempt — they don't create
structural dependencies at import time.
"""

import ast
import sys
from pathlib import Path

LAYER_MAP = {
    "core": 0,
    "data": 0,
    "data_download": 0,
    "factors": 1,
    "evaluation": 1,
    "indicators": 1,
    "factor_batch": 1,
    "signals": 2,
    "backtesting": 2,
    "timing_engine": 2,
    "cli_commands": 3,
    "ml": 3,
    "mining": 3,
    "visualization": 3,
}

PREFIX = "analysis_v2."

def get_layer(module_path: str) -> int | None:
    if not module_path.startswith(PREFIX):
        return None
    parts = module_path[len(PREFIX):].split(".")
    top = parts[0]
    return LAYER_MAP.get(top)


def extract_top_level_imports(filepath: Path) -> list[str]:
    """Extract imports at module level only (not inside function/class bodies)."""
    try:
        tree = ast.parse(filepath.read_text())
    except SyntaxError:
        return []
    imports = []
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(PREFIX):
                    imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.startswith(PREFIX):
                imports.append(node.module)
    return imports


def check_file(filepath: Path) -> list[str]:
    rel = filepath.relative_to(Path("analysis_v2"))
    module_path = PREFIX + str(rel).replace("/", ".").replace(".py", "")
    src_layer = get_layer(module_path)
    if src_layer is None:
        return []

    violations = []
    for imp in extract_top_level_imports(filepath):
        dep_layer = get_layer(imp)
        if dep_layer is None:
            continue
        if dep_layer > src_layer:
            violations.append(
                f"L{src_layer}→L{dep_layer}: {module_path} imports {imp}"
            )
    return violations


def main():
    root = Path("analysis_v2")
    py_files = list(root.rglob("*.py"))
    all_violations = []
    for f in py_files:
        if "__pycache__" in str(f):
            continue
        all_violations.extend(check_file(f))

    if all_violations:
        print(f"Found {len(all_violations)} layer violations:")
        for v in sorted(all_violations):
            print(f"  {v}")
        sys.exit(1)
    else:
        print("No layer violations found ✓")
        sys.exit(0)


if __name__ == "__main__":
    main()