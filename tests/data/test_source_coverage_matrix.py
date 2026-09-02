"""每张有 `sync` 下载计划的表，必须至少有一条真实取数路径——tushare
fetcher、akshare fetcher，或 CLI 层的本地聚合（`_LOCAL_AGGREGATE_TABLES`）。

见 docs/design/table_contract_dispatch_consolidation_20260902.md Step 5。
2026-09-02 最初核实时只查了 tushare/akshare 两个 `DownloadSource`，误判
`industry_news_sentiment`/`concept_sentiment` 是"有 sync 计划但无任何
fetcher"的缺口（B4）——复核发现这两张表其实由
`cli_commands/data.py::_LOCAL_AGGREGATE_TABLES` 路由到
`data/news/sector_aggregator.py`/`concept_extractor.py` 的本地聚合计算，
不经过 `tushare.py`/`akshare.py` 的 `_DOMAIN_FETCHERS` 分发，但确实是一条
真实的、在跑的取数路径，不是缺口。本文件把"覆盖"定义修正为这三条路径的
并集，避免同样的误判再次发生。

修正后剩下的 2 张真实缺口（`call_auction`/`stk_limit_price`）都是已知、
有据可依的不支持（见 `_KNOWN_UNSUPPORTED` 的引用），不是本文件要报的
问题——本测试只防止"新增一张表声明了 sync 计划，却忘了接任何取数实现"
这种以后会静默写 0 行的情况再次发生。
"""

from __future__ import annotations

from analysis_v2.cli_commands.data import _LOCAL_AGGREGATE_TABLES
from analysis_v2.data.sources.akshare import supported_tables as _akshare_supported
from analysis_v2.data.sources.tushare import supported_tables as _tushare_supported
from analysis_v2.schemas import _load_all_table_defs

# 已知无任何真实取数路径、且有据可依的表：名字 → 出处。加白名单必须给依据，
# 不能只是"暂时没空实现"。
_KNOWN_UNSUPPORTED: dict[str, str] = {
    "call_auction": (
        "Tushare token 无 stk_auction 接口访问权限（真实调用验证过，见 "
        "sources/tushare.py 文件头），AKShare 无对应实现；'按需实时拉，不进 "
        "daily sync' 是既定决策，见 docs/adr/0010-call-auction-routing.md。"
    ),
    "stk_limit_price": (
        "现有任何 adapter（含 tushare/akshare）都未实现，见 "
        "sources/tushare.py 文件头 supported_tables() 附近的说明。"
    ),
}


def _covered_table_names() -> frozenset[str]:
    return (
        _tushare_supported() | _akshare_supported() | frozenset(_LOCAL_AGGREGATE_TABLES)
    )


def test_every_syncable_table_has_a_real_fetch_path():
    covered = _covered_table_names()
    table_defs = _load_all_table_defs()

    gaps = {
        td.name
        for td in table_defs
        if td.sync and td.source == "remote" and td.name not in covered
    } - set(_KNOWN_UNSUPPORTED)

    assert not gaps, (
        "这些表声明了 sync 下载计划，但既不在 tushare/akshare 的 "
        "_DOMAIN_FETCHERS 里，也不在 cli_commands/data.py::"
        "_LOCAL_AGGREGATE_TABLES 里——同步跑起来会静默写 0 行："
        f"{sorted(gaps)}"
    )


def test_known_unsupported_whitelist_has_no_stale_entries():
    """白名单本身也要跟着代码走——如果某张"已知不支持"的表哪天真的接上了
    实现，这条测试会先红，提醒删掉对应的白名单条目（而不是让它继续静默
    掩盖"这张表其实已经支持了"这件事）。"""
    covered = _covered_table_names()
    table_defs = {td.name: td for td in _load_all_table_defs()}

    stale = [
        name
        for name in _KNOWN_UNSUPPORTED
        if name in covered
        or name not in table_defs
        or not table_defs[name].sync
        or table_defs[name].source != "remote"
    ]
    assert not stale, (
        f"白名单条目已经过时（表已被支持/删除/不再是 remote+sync）：{stale}"
    )
