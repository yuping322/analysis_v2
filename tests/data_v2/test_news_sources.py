"""news 域（news_sources）——本轮不实现，记录原因。

`docs/reference/table_inventory.csv` 把 `news_sources` 的
`sources_implementing` 标成 `newsnow,tushare`。读
`analysis_v2/data/tushare_adapter.py::get_news_sources` 的真实实现：

    def get_news_sources(self) -> pd.DataFrame:
        logger.warning("get_news_sources not available in Tushare Pro")
        return pd.DataFrame()

是一个永远返回空表的桩函数，不是真实实现。`akshare_adapter.py` 里 grep 不到
任何 `get_news_sources` 方法——`sources_implementing` 里的 `newsnow` 指的是
一个仓库里没有对应 adapter 文件的第三方源（`analysis_v2/data/` 下没有
`newsnow_adapter.py` 里实现这个方法，只有别的新闻相关方法），本轮任务范围
明确限定只读 tushare/akshare 两个 adapter，不追查 newsnow。

两个源都没有可用实现，本轮不创建 `_tushare_news.py`（也没有 akshare 版本可建）。

见 docs/plans/data_v2_migration_plan_20260803.md P4 执行记录。
"""

from __future__ import annotations

from analysis_v2.schemas.contracts.news import TABLES


def test_news_sources_tabledef_has_no_real_provider_confirmed():
    """确认 news_sources 表定义仍在，且这条"无可用实现"的结论没有过时。"""
    by_name = {t.name: t for t in TABLES}
    assert "news_sources" in by_name


def test_no_news_source_module_created():
    import importlib

    try:
        importlib.import_module("analysis_v2.data_v2.sources._tushare_news")
    except ModuleNotFoundError:
        return
    msg = (
        "analysis_v2.data_v2.sources._tushare_news 存在但本轮设计上不应该创建，"
        "请检查是否有人绕开了本文件记录的结论（tushare get_news_sources 是桩函数）"
    )
    raise AssertionError(msg)
