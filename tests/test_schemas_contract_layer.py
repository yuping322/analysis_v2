"""契约层（analysis_v2.schemas）的结构性约束。

``analysis_v2.schemas`` 是磁盘表契约的唯一事实源——每张 parquet 表的列名、
类型、分区键、主键。2026-07-29 从 ``core/schemas`` 迁出，独立成一个位于所有
层之下的零依赖包。

这个位置能成立，**完全依赖于"它不 import 任何 analysis_v2 模块"这一性质**：
正因为零依赖，``core`` 自己才能依赖它（``core.cache.store`` 要 FACTOR_BASE_SCHEMA、
``core.store.duckdb`` 要 get_table_schema）。一旦有人在 schemas 里 import 了
``core`` 或 ``data``，就会立刻产生循环依赖，而"表契约属于哪一层"这个问题又会
变回迁移前那种谁也说不清的状态。

本文件把这条性质钉成可执行的断言，而不是留在 tach.toml 的注释里。
"""

from __future__ import annotations

import ast
import pathlib

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_SCHEMAS_DIR = _REPO_ROOT / "analysis_v2" / "schemas"


def _iter_schema_modules():
    for path in sorted(_SCHEMAS_DIR.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        yield path


def _imported_modules(path: pathlib.Path) -> list[str]:
    """返回该文件真实 import 的模块名（不含 docstring 里的示例）。"""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # 相对 import：包内部，允许
                continue
            if node.module:
                mods.append(node.module)
    return mods


class TestSchemasIsZeroDependency:
    def test_no_analysis_v2_imports(self):
        """schemas 不得 import 任何 analysis_v2 模块（包内相对 import 除外）。

        这是它能位于 core 之下的唯一前提。破坏它 = 制造循环依赖。
        """
        offenders: list[str] = []
        for path in _iter_schema_modules():
            for mod in _imported_modules(path):
                if mod.startswith("analysis_v2"):
                    rel = path.relative_to(_REPO_ROOT).as_posix()
                    offenders.append(f"{rel}: import {mod}")

        assert not offenders, (
            "analysis_v2.schemas 是零依赖契约层，不能 import 任何 analysis_v2 "
            "模块——core 依赖它，反向依赖会造成循环：\n  " + "\n  ".join(offenders)
        )

    def test_only_stdlib_third_party_at_most(self):
        """记录 schemas 当前的外部依赖面，防止悄悄变重。

        契约层应当只用 stdlib（当前仅 dataclasses / __future__）。若将来确有
        必要引入第三方库，应当是一次显式决策——改这里的白名单，而不是顺手 import。
        """
        allowed = {"__future__", "dataclasses", "typing"}
        unexpected: list[str] = []
        for path in _iter_schema_modules():
            for mod in _imported_modules(path):
                top = mod.split(".")[0]
                if top not in allowed:
                    rel = path.relative_to(_REPO_ROOT).as_posix()
                    unexpected.append(f"{rel}: import {mod}")

        assert not unexpected, (
            f"schemas 出现了预期之外的依赖（当前允许: {sorted(allowed)}）：\n  "
            + "\n  ".join(unexpected)
        )


class TestSchemasStaysOutOfCore:
    def test_no_core_schemas_path_remains(self):
        """迁移后不应再有 analysis_v2/core/schemas 目录。"""
        legacy = _REPO_ROOT / "analysis_v2" / "core" / "schemas"
        assert not legacy.exists(), (
            f"{legacy} 仍然存在——迁移未完成，或有人把 schemas 放回了 core"
        )

    def test_no_stale_core_schemas_imports(self):
        """全库不应再有 analysis_v2.core.schemas 的引用。"""
        stale: list[str] = []
        for scan_root in ("analysis_v2", "tests", "scripts"):
            root = _REPO_ROOT / scan_root
            if not root.is_dir():
                continue
            for path in root.rglob("*.py"):
                if "__pycache__" in path.parts:
                    continue
                if path.resolve() == pathlib.Path(__file__).resolve():
                    continue  # 本文件正文里就写着要检测的字符串
                try:
                    text = path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                if "core.schemas" in text or "core/schemas" in text:
                    stale.append(path.relative_to(_REPO_ROOT).as_posix())

        assert not stale, (
            "以下文件仍引用旧路径 core.schemas / core/schemas，"
            "应改为 analysis_v2.schemas：\n  " + "\n  ".join(sorted(stale))
        )


class TestTableRegistryUsable:
    def test_registry_populated_and_queryable(self):
        """迁移后注册表仍完整可用（回归基线：109 张表）。"""
        from analysis_v2.schemas import TABLES, get_table_schema

        tables = TABLES.list_all()
        assert len(tables) > 100, f"表数量异常偏少: {len(tables)}"

        # 核心链路最常用的三张表必须在，且主键/分区键完好
        daily = TABLES.get("stock_daily")
        assert daily.partition_by == "date"
        assert daily.primary_key == ["symbol", "date", "adjust"]
        assert {"symbol", "date", "close", "change_pct"} <= set(daily.schema)

        assert get_table_schema("stock_valuation") is not None
        assert get_table_schema("money_flow") is not None
