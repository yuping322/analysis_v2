"""因子迁移长期验收入口（脚手架，不执行全量迁移）。

按 ``docs/design/factor-unified-design.md`` §13 逐文件推进；本文件仅标记验收命令供 CI 可选运行。
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.skip(
    reason="Long-running migration track; run manually: "
    "uv run python scripts/verify_migration.py --scope implemented --input-tier ohlcv"
)


def test_migration_track_manual_entrypoint() -> None:
    """占位：正式验收请运行 verify_migration 与 test_migration_equivalence。"""
    raise AssertionError("unreachable when skip marker active")
