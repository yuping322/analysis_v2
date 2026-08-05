"""news_event 域新增 Source fetcher 的离线字段映射测试——不碰真实网络。

实现的 6 张表：analyst_report / eco_calendar / news_flash（tushare + akshare
两个源）/ stock_announcement / insider_trade（akshare）。

跳过的 6 张表（见 `_tushare_news_event.py` 头部注释，逐一列出原因）：
concept_sentiment / industry_news_sentiment / news_raw（无任何真实实现）、
news_sentiment_daily（两个 adapter 的"实现"都只是转发本地缓存，不是远程
调用）、major_contract / stock_hot_rank / stock_news（tushare 未实现 +
AKShare 唯一实现走的是被沙箱代理拦截的东方财富端点）。这里不为它们写测试，
因为没有对应的 FETCHERS 条目。

见 docs/plans/data_v2_migration_plan_20260803.md P4 执行记录。
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.data_v2.sources._akshare_news_event import (
    FETCHERS as AKSHARE_FETCHERS,
)
from analysis_v2.data_v2.sources._tushare_news_event import (
    FETCHERS as TUSHARE_FETCHERS,
)

SKIPPED_TABLES = {
    "concept_sentiment", "industry_news_sentiment", "news_raw",
    "news_sentiment_daily", "major_contract", "stock_hot_rank", "stock_news",
}


class _FakePro:
    def __init__(self, **methods):
        self._methods = methods

    def __getattr__(self, name):
        if name in self._methods:
            return self._methods[name]
        msg = f"_FakePro has no method {name!r}"
        raise AttributeError(msg)


def test_skipped_tables_have_no_fetchers():
    """文档化断言：确认跳过的表没有被静默漏掉——不是忘了写，是真的跳过。"""
    all_fetcher_tables = set(TUSHARE_FETCHERS) | set(AKSHARE_FETCHERS)
    assert all_fetcher_tables.isdisjoint(SKIPPED_TABLES)


# ---------------------------------------------------------------------------
# tushare: analyst_report
# ---------------------------------------------------------------------------


def test_tushare_analyst_report_maps_columns():
    raw = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "title": ["平安银行深度报告"],
            "inst_csname": ["中金公司"],
            "url": ["http://example.com/r.pdf"],
        }
    )
    pro = _FakePro(research_report=lambda **_kw: raw)
    fetch = TUSHARE_FETCHERS["analyst_report"]

    out = fetch(None, pro, "2026-08-01", "2026-08-01", ["000001.SZ"], None)

    assert list(out.columns) == [
        "symbol", "pub_date", "title", "broker", "rating", "url", "_source",
    ]
    assert out["symbol"].iloc[0] == "000001.SZ"
    assert out["broker"].iloc[0] == "中金公司"
    assert out["_source"].iloc[0] == "tushare"


def test_tushare_analyst_report_no_symbols_calls_once_without_ts_code():
    calls = []

    def fake_research_report(**kw):
        calls.append(kw)
        return pd.DataFrame()

    pro = _FakePro(research_report=fake_research_report)
    fetch = TUSHARE_FETCHERS["analyst_report"]
    fetch(None, pro, "2026-08-01", "2026-08-01", None, None)

    assert len(calls) == 1
    assert "ts_code" not in calls[0]


# ---------------------------------------------------------------------------
# tushare: eco_calendar
# ---------------------------------------------------------------------------


def test_tushare_eco_calendar_single_day():
    raw = pd.DataFrame(
        {
            "date": ["20260801"],
            "country": ["US"],
            "event": ["非农就业人数"],
            "value": ["150"],
            "pre_value": ["140"],
            "fore_value": ["145"],
        }
    )
    pro = _FakePro(eco_cal=lambda **_kw: raw)
    fetch = TUSHARE_FETCHERS["eco_calendar"]

    out = fetch(None, pro, "2026-08-01", "2026-08-01", None, None)

    assert list(out.columns) == [
        "date", "country", "event", "value", "pre_value", "fore_value",
        "importance", "_source",
    ]
    assert out["date"].iloc[0] == "2026-08-01"
    assert out["value"].iloc[0] == 150.0
    assert out["importance"].isna().all()  # 旧 adapter 从未映射这一列


def test_tushare_eco_calendar_multi_day_calls_per_day():
    calls = []

    def fake_eco_cal(**kw):
        calls.append(kw["date"])
        return pd.DataFrame()

    pro = _FakePro(eco_cal=fake_eco_cal)
    fetch = TUSHARE_FETCHERS["eco_calendar"]
    fetch(None, pro, "2026-08-01", "2026-08-03", None, None)

    assert calls == ["20260801", "20260802", "20260803"]


# ---------------------------------------------------------------------------
# tushare: news_flash
# ---------------------------------------------------------------------------


def test_tushare_news_flash_default_sina_and_fills_source():
    raw = pd.DataFrame(
        {
            "datetime": ["2026-08-01 09:30:00"],
            "content": ["A股早盘高开"],
        }
    )
    calls = []

    def fake_news(**kw):
        calls.append(kw)
        return raw

    pro = _FakePro(news=fake_news)
    fetch = TUSHARE_FETCHERS["news_flash"]

    out = fetch(None, pro, "2026-08-01", "2026-08-01", None, None)

    assert calls[0]["src"] == "sina"
    assert out["source_id"].iloc[0] == "sina"
    assert out["source"].iloc[0] == "sina"  # 旧 adapter 从未设置，这里补齐
    assert out["title"].iloc[0] == "A股早盘高开"  # title 缺失时退化为 content 前 80 字
    assert out["pub_date"].iloc[0] == "2026-08-01"


# ---------------------------------------------------------------------------
# tushare: stock_announcement
# ---------------------------------------------------------------------------


def test_tushare_stock_announcement_maps_and_leaves_category_null():
    raw = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "name": ["平安银行"],
            "title": ["2026年半年度报告"],
            "ann_date": ["20260801"],
            "url": ["http://example.com/a.pdf"],
        }
    )
    pro = _FakePro(anns_d=lambda **_kw: raw)
    fetch = TUSHARE_FETCHERS["stock_announcement"]

    out = fetch(None, pro, "2026-08-01", "2026-08-01", ["000001.SZ"], None)

    assert out["symbol"].iloc[0] == "000001.SZ"
    assert out["announce_date"].iloc[0] == "2026-08-01"
    # category 是旧 adapter 里的死代码分支，从未真正填充——原样保留这个缺口
    assert out["category"].isna().all()


# ---------------------------------------------------------------------------
# akshare: insider_trade（雪球，真实调用验证过实际列名，见 _akshare_news_event.py）
# ---------------------------------------------------------------------------


def test_akshare_insider_trade_converts_symbol_and_derives_change_type(monkeypatch):
    raw = pd.DataFrame(
        {
            "股票代码": ["SH688403", "SZ301608", None],
            "股票名称": ["汇成股份", "博实结", "未知"],
            "变动日期": ["2026-08-03", "2026-07-31", "2026-07-30"],
            "变动人": ["陈汉宗", "谭晓勇", "张三"],
            "变动股数": [1000, -180000, 0],
            "成交均价": [18.5, 44.5, 10.0],
            "变动后持股数": [35780.0, 7303400.0, 100.0],
            "与董监高关系": [None, "本人", "本人"],
        }
    )
    monkeypatch.setattr("akshare.stock_inner_trade_xq", lambda: raw)
    fetch = AKSHARE_FETCHERS["insider_trade"]

    out = fetch(None, None, None, None, None)

    # 第三行 symbol 为 None，应被丢弃
    assert out.shape[0] == 2
    assert set(out["symbol"]) == {"688403.SH", "301608.SZ"}
    row_up = out[out["symbol"] == "688403.SH"].iloc[0]
    assert row_up["change_type"] == "增持"
    row_down = out[out["symbol"] == "301608.SZ"].iloc[0]
    assert row_down["change_type"] == "减持"


def test_akshare_insider_trade_filters_by_symbols_and_dates(monkeypatch):
    raw = pd.DataFrame(
        {
            "股票代码": ["SH688403", "SZ301608"],
            "变动日期": ["2026-08-03", "2026-07-01"],
            "变动人": ["陈汉宗", "谭晓勇"],
            "变动股数": [1000, -1000],
            "成交均价": [18.5, 44.5],
            "变动后持股数": [35780.0, 100.0],
            "与董监高关系": [None, "本人"],
        }
    )
    monkeypatch.setattr("akshare.stock_inner_trade_xq", lambda: raw)
    fetch = AKSHARE_FETCHERS["insider_trade"]

    out = fetch(None, "2026-08-01", "2026-08-31", ["688403.SH"], None)

    assert out.shape[0] == 1
    assert out.iloc[0]["symbol"] == "688403.SH"


# ---------------------------------------------------------------------------
# akshare: news_flash（新浪，真实调用验证过，见 _akshare_news_event.py）
# ---------------------------------------------------------------------------


def test_akshare_news_flash_sina_maps_time_and_content(monkeypatch):
    raw = pd.DataFrame(
        {
            "时间": ["2026-08-04 20:53:13"],
            "内容": ["麦当劳受通胀及经营压力影响，调整门店数量目标。"],
        }
    )
    monkeypatch.setattr("akshare.stock_info_global_sina", lambda: raw)
    fetch = AKSHARE_FETCHERS["news_flash"]

    out = fetch(None, None, None, None, None)

    assert out.shape[0] == 1
    row = out.iloc[0]
    assert row["pub_date"] == "2026-08-04"
    assert row["pub_time"] == "20:53:13"
    assert row["title"] == row["content"]
    assert row["source_id"] == "sina"
    assert row["source"] == "新浪财经"
    assert row["_source"] == "akshare"
