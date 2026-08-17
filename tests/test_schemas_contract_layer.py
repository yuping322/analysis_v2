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


def _type_checking_nodes(tree: ast.AST) -> set[int]:
    """`if TYPE_CHECKING:` 块里所有节点的 id。

    这类 import 运行时不执行，不构成真实依赖——`contracts/*.py` 用它给
    transform 回调的签名标注 `pd.DataFrame`。零依赖说的是运行时依赖面，
    把类型标注也算进来只会逼人把标注删掉，纯属损失。
    """
    guarded: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        is_tc = (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
            isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
        )
        if is_tc:
            for child in node.body:
                for sub in ast.walk(child):
                    guarded.add(id(sub))
    return guarded


def _imported_modules(path: pathlib.Path) -> list[str]:
    """返回该文件运行时真实 import 的模块名。

    不含 docstring 里的示例（走 AST，天然排除），也不含 `if TYPE_CHECKING:`
    块里的 import（运行时不执行）。函数体内的延迟 import **算**——静态依赖
    关系照样成立，那正是 2026-08-15 漏掉 core 依赖的原因。
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    guarded = _type_checking_nodes(tree)
    mods: list[str] = []
    for node in ast.walk(tree):
        if id(node) in guarded:
            continue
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
        """schemas 不得 import **本包之外**的任何 analysis_v2 模块。

        这是它能位于 core 之下的唯一前提。破坏它 = 制造循环依赖。

        2026-08-17：豁免范围从"包内相对 import"放宽到"包内 import"（相对写法
        和 `analysis_v2.schemas.*` 绝对写法一视同仁）。

        原来只认相对写法。schemas 从扁平模块重构成 `contracts/` 子包后，
        16 个 contracts 文件写的是 `from analysis_v2.schemas.base import ...`
        （绝对），这条门禁于是全红。而把它们改成相对写法会撞上 ruff 的
        `TID252 Prefer absolute imports over relative imports from parent
        modules`——仓库自己的 lint 规则要求绝对写法，这条门禁要求相对写法，
        两边互相打架，代码怎么写都有一处报错。

        真正要守的性质是"不依赖本包之外的 analysis_v2"，跟 import 写成绝对
        还是相对无关。同一次重构新加的 `tests/test_schemas_zero_dependency.py`
        用的就是这个判据（`not target.startswith("analysis_v2.schemas")`），
        这里对齐它，两条门禁不再给出相反的结论。
        """
        offenders: list[str] = []
        for path in _iter_schema_modules():
            for mod in _imported_modules(path):
                if mod.startswith("analysis_v2") and not mod.startswith(
                    "analysis_v2.schemas"
                ):
                    rel = path.relative_to(_REPO_ROOT).as_posix()
                    offenders.append(f"{rel}: import {mod}")

        assert not offenders, (
            "analysis_v2.schemas 是零依赖契约层，不能 import 任何 analysis_v2 "
            "模块——core 依赖它，反向依赖会造成循环：\n  " + "\n  ".join(offenders)
        )

    def test_only_stdlib_third_party_at_most(self):
        """记录 schemas 当前的外部依赖面，防止悄悄变重。

        契约层应当只用 stdlib。若将来确有必要引入第三方库，应当是一次显式
        决策——改这里的白名单，而不是顺手 import。

        2026-08-17：白名单从 {__future__, dataclasses, typing} 补到下面这一组。
        schemas 从扁平模块重构成 `contracts/` 子包后，实际用到的 stdlib 比原
        名单多（`datetime` 算分区默认日期、`__init__.py` 用 importlib/pkgutil
        发现子模块），白名单一直没跟上，这条门禁因此常红。补的全是 stdlib，
        第三方库仍然一个都不许——`pandas` 只在 `if TYPE_CHECKING:` 里出现，
        由 `_imported_modules` 排除，运行时依赖面依然是零。
        """
        allowed = {
            "__future__",
            "dataclasses",
            "typing",
            "datetime",
            "importlib",
            "pkgutil",
        }
        unexpected: list[str] = []
        for path in _iter_schema_modules():
            for mod in _imported_modules(path):
                if mod.startswith("analysis_v2.schemas"):
                    continue  # 包内自引用，由上面那条断言负责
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
