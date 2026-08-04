"""data_download_v2 的存在意义：加表/加源不改这个包。

见 docs/design/data_v2_and_data_download_v2_20260803.md §6.2、
docs/plans/data_v2_migration_plan_20260803.md P1.2。
"""

from __future__ import annotations

from pathlib import Path

from analysis_v2 import schemas

_ENGINE_DIR = Path(__file__).resolve().parents[2] / "analysis_v2" / "data_download_v2"


def _engine_source() -> str:
    return "\n".join(
        f.read_text(encoding="utf-8") for f in sorted(_ENGINE_DIR.glob("*.py"))
    )


def test_engine_contains_no_table_names():
    """引擎源码里不出现任何真实表名——这是唯一的不变量，不是风格建议。"""
    src = _engine_source()
    offenders = [name for name in schemas.list_tables() if name in src]
    assert not offenders, (
        f"data_download_v2/ 引擎源码里出现了表名（应改用 TableDef 驱动）：{offenders}"
    )


def test_engine_dir_has_no_per_table_dispatch():
    """没有 register_handler/@table 之类的按表注册装饰器——引擎不维护表清单。"""
    src = _engine_source()
    assert "register_handler" not in src
    assert "@register_table" not in src
