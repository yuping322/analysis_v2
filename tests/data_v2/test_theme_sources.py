"""theme 域（theme_meta / theme_stock）——本轮不实现，记录原因。

`docs/reference/table_inventory.csv` 把这两张表的 `provider_method` 标成
`get_theme_list` / `get_theme_basket`，`sources_implementing=tushare`，看起来
像是"tushare 支持"。读 `analysis_v2/data/tushare_adapter.py` 的真实实现后
发现不是这么回事：

    def get_theme_list(self) -> pd.DataFrame:
        from .theme_provider import ThemeLocalProvider
        provider = ThemeLocalProvider()
        themes = provider.get_themes()
        ...

`ThemeLocalProvider`（`analysis_v2/data/theme_provider.py`）从
`data_cache/themes/themes.parquet` + 一份 JSON 定义文件读取，是纯本地文件
读取，从未发起任何网络请求——挂在 "tushare adapter" 的类体下面，但跟 Tushare
API 没有任何关系。

这与 `data_v2` 的 Source 契约直接冲突（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）：

    Source 禁止：读写 data_cache/、跨源 fallback、增量判断、派生列计算。

把它包装成一个"Source"意味着要么违反"不读写 data_cache"这条硬约束，要么
要重新实现一份不读本地文件的等价数据（那是编造）。两条路都不对，本轮不
实现，不新建 `_tushare_theme.py` / `_akshare_theme.py`。

这两张表更像是"本地静态参考数据"，形态上接近 `TableDef.source="<上游表>"`
的本地计算表，但它们的"上游"是一份 JSON 文件而不是另一张已落盘的表——现有
`source`/`transform` 机制（见 `schemas/base.py`）没有覆盖"本地文件"这第三种
输入形态。是否要为这种情况扩展 `TableDef.source` 的语义（比如
`source="local_file:<path>"`），这是需要主会话/架构层面决定的问题，不是
单张表迁移能单方面决定的，如实记录在这里，不擅自扩展设计。

见 docs/plans/data_v2_migration_plan_20260803.md P4 执行记录。
"""

from __future__ import annotations

from analysis_v2.schemas.contracts.theme import TABLES


def test_theme_tabledefs_still_declare_tushare_provider_method():
    """确认这条记录仍然存在，不是已经被谁改掉了——上面这段分析的前提没有过时。
    这不是"验证实现"，是"验证跳过的理由还成立"。"""
    by_name = {t.name: t for t in TABLES}
    assert by_name["theme_meta"].provider_method == "get_theme_list"
    assert by_name["theme_stock"].provider_method == "get_theme_basket"


def test_no_theme_source_module_created():
    """本轮不新建 theme 的 Source 文件——用 import 失败反向确认，避免有人
    以为文件存在但忘了写测试。"""
    import importlib

    for mod in (
        "analysis_v2.data_v2.sources._tushare_theme",
        "analysis_v2.data_v2.sources._akshare_theme",
    ):
        try:
            importlib.import_module(mod)
        except ModuleNotFoundError:
            continue
        else:
            msg = f"{mod} 存在但本轮设计上不应该创建，请检查是否有人绕开了本文件记录的架构冲突"
            raise AssertionError(msg)
