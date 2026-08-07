"""下载引擎（原 data_download_v2，P6-B3 并入 data_download）的存在意义：
加表/加源不改这几个文件。

见 docs/design/data_v2_and_data_download_v2_20260803.md §6.2、
docs/plans/data_v2_migration_plan_20260803.md P1.2、P6-B3。
"""

from __future__ import annotations

from pathlib import Path

from analysis_v2 import schemas

_ENGINE_DIR = Path(__file__).resolve().parents[2] / "analysis_v2" / "data_download"
# 只扫引擎本体（原 data_download_v2/ 的 8 个文件）——data_download/ 下
# compute_derived_columns.py/compute_index_valuation.py 等派生计算文件
# 本来就会合法出现字段/表名，不受这条不变量约束。
_ENGINE_FILES = (
    "context.py",
    "engine.py",
    "incremental.py",
    "plan.py",
    "production.py",
    "retry.py",
    "source.py",
    "writer.py",
)


def _engine_source() -> str:
    return "\n".join(
        (_ENGINE_DIR / name).read_text(encoding="utf-8") for name in _ENGINE_FILES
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
