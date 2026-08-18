#!/usr/bin/env python3
"""Pre-commit hook: check for direct data source imports.

Prevents scripts from importing akshare/tushare/baostock directly
instead of using the framework's data layer (DataSourceContext, StoreManager).
"""

import re
import sys
from pathlib import Path

FORBIDDEN_IMPORTS = [
    r"^\s*import\s+akshare\b",
    r"^\s*from\s+akshare\b",
    r"^\s*import\s+tushare\b",
    r"^\s*from\s+tushare\b",
    r"^\s*import\s+baostock\b",
    r"^\s*from\s+baostock\b",
    r"tushare\.set_token",
    r"ts\.set_token",
    r"ts\.pro_api",
]

# Allow sources that legitimately use these imports
ALLOWED_PATTERNS = [
    r"analysis_v2/data/",  # framework's own data layer
    r"analysis_v2/data_download/",  # download module
    r"tests/",  # test fixtures
]


def check_file(path: Path) -> list[str]:
    errors: list[str] = []
    try:
        text = path.read_text()
    except Exception:
        return errors

    for i, line in enumerate(text.splitlines(), 1):
        for pattern in FORBIDDEN_IMPORTS:
            if re.search(pattern, line):
                # Check if this file is allowed
                allowed = any(re.search(ap, str(path)) for ap in ALLOWED_PATTERNS)
                if not allowed:
                    errors.append(f"{path}:{i}: {line.strip()}")
    return errors


def main() -> int:
    root = Path(sys.argv[0]).parent.parent if len(sys.argv) < 2 else Path(sys.argv[1])

    errors: list[str] = []
    for pyfile in sorted(root.rglob("*.py")):
        # Skip .venv
        if ".venv" in str(pyfile):
            continue
        errors.extend(check_file(pyfile))

    if errors:
        print(
            "ERROR: Forbidden direct imports found. Use DataSourceContext/StoreManager instead."
        )
        print("See analysis_v2/data/ directory for available data sources.")
        print()
        for err in sorted(errors):
            print(f"  {err}")
        print()
        print(
            "Fix: replace with `from analysis_v2.data.context import DataSourceContext`"
        )
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
