"""`analysis_v2.schemas` 必须是零依赖契约层。

`tach.toml` 对这一层写了一条不容商量的约束：

> 约束：本模块的 depends_on 必须永远为空。**一旦它开始依赖别的模块，
> "零依赖契约"这个性质就没了，core 也就无法再依赖它。**

这条性质是整个分层的地基：`schemas` 位于所有层之下（连 `core` 都依赖它），
所以它一旦反向依赖任何人，依赖图就不再是 DAG。

2026-08-15 实测破过一次：`schemas/contracts/market_data.py` 里有个
`transform=` 回调，内部 `from analysis_v2.core.store.normalize import
compute_missing_derived_fields`。当时用**延迟 import** 绕开了运行时的环，
所以跑起来没事、测试也全绿——但**静态依赖关系仍然成立**，tach 照报违规，
契约层的性质实际上已经没了。

修法是反转控制：`schemas` 改成只声明 `fill_missing_ohlc_derived=True`
（「这张表需要补 OHLC 派生列」这个**契约事实**），实际计算由写入方
`core/store/writer.py` 负责（2026-08-15 从 data_download 下沉）。

本文件用 AST 静态检查，**不受延迟 import 影响**——这正是上次漏掉的原因。
"""

from __future__ import annotations

import ast
import pathlib

_SCHEMAS = pathlib.Path(__file__).resolve().parent.parent / "analysis_v2" / "schemas"


def _internal_imports(path: pathlib.Path) -> list[tuple[int, str]]:
    """文件里所有指向 analysis_v2.* 但不是 analysis_v2.schemas.* 的 import。

    函数体内的延迟 import 一样会被 ast.walk 扫到——这是关键。
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            # 相对 import（level>0）在 schemas 内部就是同包，跳过
            if node.level:
                continue
            target = mod
        elif isinstance(node, ast.Import):
            target = node.names[0].name
        else:
            continue
        if target.startswith("analysis_v2") and not target.startswith(
            "analysis_v2.schemas"
        ):
            hits.append((node.lineno, target))
    return hits


def test_schemas_imports_nothing_from_analysis_v2():
    offenders: list[str] = []
    for path in sorted(_SCHEMAS.rglob("*.py")):
        for lineno, target in _internal_imports(path):
            rel = path.relative_to(_SCHEMAS.parent.parent)
            offenders.append(f"{rel}:{lineno} → {target}")

    assert not offenders, (
        "analysis_v2.schemas 必须零依赖（tach.toml 明令 depends_on 永远为空）。"
        "以下 import 破坏了这条性质——注意**延迟 import 不算绕过**，"
        "静态依赖关系照样成立：\n  " + "\n  ".join(offenders)
    )


def test_stock_daily_declares_derived_fields_without_computing_them():
    """契约只声明，不实现——这是上面那条性质的具体落地。"""
    from analysis_v2.schemas.contracts.market_data import TABLES

    td = next(t for t in TABLES if t.name == "stock_daily")

    assert td.fill_missing_ohlc_derived is True, "stock_daily 应声明需要补派生列"
    assert td.transform is None, (
        "派生列的计算不该再挂在 schemas 侧的 transform 上——"
        "那正是把 core 依赖带进契约层的原路"
    )


def test_writer_actually_applies_the_declaration():
    """声明得有人执行，否则就是把一个 bug 换成另一个（声明了但没人算）。"""
    import inspect

    from analysis_v2.core.store import writer

    src = inspect.getsource(writer.write_table)
    assert "fill_missing_ohlc_derived" in src, (
        "writer.write_table 没有读这个声明——schemas 声明了要补派生列，"
        "但没有任何地方真的去补"
    )
    assert "compute_missing_derived_fields" in src
