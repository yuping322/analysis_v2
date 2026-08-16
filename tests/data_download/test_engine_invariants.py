"""下载引擎（原 data_download_v2，P6-B3 并入 data_download）的存在意义：
加表/加源不改这几个文件。

见 docs/design/data_v2_and_data_download_v2_20260803.md §6.2、
docs/plans/data_v2_migration_plan_20260803.md P1.2、P6-B3。
"""

from __future__ import annotations

from pathlib import Path

from analysis_v2 import schemas

_ROOT = Path(__file__).resolve().parents[2] / "analysis_v2"
_ENGINE_DIR = _ROOT / "data_download"
# 只扫引擎本体（原 data_download_v2/ 的 8 个文件）——data_download/ 下
# consensus_snapshot.py 等派生计算文件本来就会合法出现字段/表名，
# 不受这条不变量约束。
#
# writer.py 2026-08-15 下沉到 core/store/（它只碰 StoreManager+TableDef，
# 留在 data_download 会逼 data/ 的 live_cached 写穿路径反向依赖）。
# 它仍是同一条写入链的一部分，这条不变量继续覆盖它，所以按**路径**列而
# 不是按目录+文件名列。
_ENGINE_FILES = (
    _ENGINE_DIR / "context.py",
    _ENGINE_DIR / "engine.py",
    _ENGINE_DIR / "incremental.py",
    _ENGINE_DIR / "plan.py",
    _ENGINE_DIR / "production.py",
    _ENGINE_DIR / "retry.py",
    _ENGINE_DIR / "source.py",
    _ROOT / "core" / "store" / "writer.py",
)


def _engine_source() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in _ENGINE_FILES)


def test_engine_contains_no_table_names():
    """引擎源码里不出现任何真实表名——这是唯一的不变量，不是风格建议。"""
    src = _engine_source()
    offenders = [name for name in schemas.list_tables() if name in src]
    assert not offenders, (
        f"data_download/ 引擎源码里出现了表名（应改用 TableDef 驱动）：{offenders}"
    )


def test_engine_dir_has_no_per_table_dispatch():
    """没有 register_handler/@table 之类的按表注册装饰器——引擎不维护表清单。"""
    src = _engine_source()
    assert "register_handler" not in src
    assert "@register_table" not in src
