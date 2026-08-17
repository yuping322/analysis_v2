"""corporate_event 域新增 Source fetcher 的离线字段映射测试——不碰真实网络。

institutional_research/performance_express/performance_forecast/repurchase 四
张表的 Tushare 端点未做真实验证（IP 配额耗尽，见
`analysis_v2/data/sources/_tushare_corporate_event.py` 头部注释），这里仍
然测试字段映射逻辑本身（给定假设的原始列名，映射结果是否符合预期）——测试
在验证"代码逻辑正确"，不代表"字段名跟 Tushare 真实返回一致"。

akshare 侧只实现了 restricted_release，真实验证过（见
`_akshare_corporate_event.py` 头部注释）。

见 docs/plans/data_v2_migration_plan_20260803.md P4 执行记录。
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.data.sources._akshare_corporate_event import (
    FETCHERS as AKSHARE_FETCHERS,
)
from analysis_v2.data.sources._tushare_corporate_event import (
    FETCHERS as TUSHARE_FETCHERS,
)


class _FakePro:
    def __init__(self, **methods):
        self._methods = methods

    def __getattr__(self, name):
        if name in self._methods:
            return self._methods[name]
        msg = f"_FakePro has no method {name!r}"
        raise AttributeError(msg)


# ---------------------------------------------------------------------------
# tushare: equity_pledge / stock_pledge_detail (share pledge_detail() endpoint)
# ---------------------------------------------------------------------------


def _raw_pledge_detail():
    return pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "ann_date": ["20260101"],
            "holder_name": ["张三"],
            "pledge_amount": [1000.0],
            "pledgor": ["某某证券"],
            "holding_amount": [5000.0],
            "pledged_amount": [2000.0],
            "p_total_ratio": [0.2],
            "h_total_ratio": [0.05],
            "end_date": ["20270101"],
        }
    )


def test_tushare_equity_pledge_reuses_pledge_detail_mapping():
    pro = _FakePro(pledge_detail=lambda **_kw: _raw_pledge_detail())
    fetch = TUSHARE_FETCHERS["equity_pledge"]

    out = fetch(None, pro, "2026-01-01", "2026-01-01", ["000001.SZ"], None)

    assert out.iloc[0]["symbol"] == "000001.SZ"
    assert out.iloc[0]["announce_date"] == "2026-01-01"
    assert out.iloc[0]["pledgor"] == "张三"
    assert out.iloc[0]["pledgee"] == "某某证券"
    assert out.iloc[0]["pledge_shares"] == 1000.0
    assert out.iloc[0]["pledge_ratio"] == 0.2
    assert out.iloc[0]["total_pledge_ratio"] == 0.05
    assert out.iloc[0]["_source"] == "tushare"


def test_tushare_stock_pledge_detail_full_column_set():
    pro = _FakePro(pledge_detail=lambda **_kw: _raw_pledge_detail())
    fetch = TUSHARE_FETCHERS["stock_pledge_detail"]

    out = fetch(None, pro, "2026-01-01", "2026-01-01", ["000001.SZ"], None)

    row = out.iloc[0]
    assert row["pledgor"] == "张三"
    assert row["pledgee"] == "某某证券"
    assert row["total_shares_pledged"] == 2000.0
    assert row["total_shares"] == 5000.0
    assert row["pledge_shares"] == 1000.0
    assert row["pledge_ratio"] == 0.2


def test_tushare_pledge_endpoints_empty_response():
    pro = _FakePro(pledge_detail=lambda **_kw: pd.DataFrame())
    assert TUSHARE_FETCHERS["equity_pledge"](None, pro, None, None, None, None).empty
    assert TUSHARE_FETCHERS["stock_pledge_detail"](
        None, pro, None, None, None, None
    ).empty


# ---------------------------------------------------------------------------
# tushare: goodwill
# ---------------------------------------------------------------------------


def test_tushare_goodwill_filters_notna_and_renames():
    raw = pd.DataFrame(
        {
            "ts_code": ["000001.SZ", "000001.SZ"],
            "end_date": ["20260101", "20251001"],
            "goodwill": [100.0, None],
            "goodwill_impairment": [5.0, None],
            "net_profit": [50.0, None],
        }
    )
    pro = _FakePro(fina_indicator=lambda **_kw: raw)
    fetch = TUSHARE_FETCHERS["goodwill"]

    out = fetch(None, pro, "2026-01-01", "2026-01-01", ["000001.SZ"], None)

    assert out.shape[0] == 1
    assert out.iloc[0]["symbol"] == "000001.SZ"
    assert out.iloc[0]["report_date"] == "2026-01-01"
    assert out.iloc[0]["goodwill"] == 100.0


def test_tushare_goodwill_missing_column_returns_empty():
    """旧 adapter 行为：goodwill 列不存在则返回空——见函数 docstring 里对
    fina_indicator 是否真的有 goodwill 字段的疑虑。"""
    raw = pd.DataFrame({"ts_code": ["000001.SZ"], "end_date": ["20260101"]})
    pro = _FakePro(fina_indicator=lambda **_kw: raw)
    fetch = TUSHARE_FETCHERS["goodwill"]
    out = fetch(None, pro, None, None, ["000001.SZ"], None)
    assert out.empty


# ---------------------------------------------------------------------------
# tushare: performance_forecast / performance_express / repurchase /
# institutional_research / restricted_release — 字段映射逻辑测试
# ---------------------------------------------------------------------------


def test_tushare_performance_forecast_maps_fields():
    raw = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "ann_date": ["20260101"],
            "end_date": ["20251231"],
            "type": ["预增"],
            "net_profit_min": [100.0],
            "net_profit_max": [200.0],
            "p_change_min": [0.1],
            "p_change_max": [0.2],
        }
    )
    pro = _FakePro(forecast=lambda **_kw: raw)
    fetch = TUSHARE_FETCHERS["performance_forecast"]

    out = fetch(None, pro, None, None, ["000001.SZ"], None)

    row = out.iloc[0]
    assert row["announce_date"] == "2026-01-01"
    assert row["period"] == "20251231"
    assert row["forecast_type"] == "预增"
    assert row["net_profit_lower"] == 100.0
    assert row["net_profit_upper"] == 200.0
    assert row["change_ratio_lower"] == 0.1
    assert row["change_ratio_upper"] == 0.2


def test_tushare_performance_express_maps_fields():
    raw = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "ann_date": ["20260101"],
            "end_date": ["20251231"],
            "revenue": [1000.0],
            "n_income": [200.0],
            "diluted_eps": [0.5],
            "diluted_roe": [0.1],
        }
    )
    pro = _FakePro(express=lambda **_kw: raw)
    fetch = TUSHARE_FETCHERS["performance_express"]

    out = fetch(None, pro, None, None, ["000001.SZ"], None)

    row = out.iloc[0]
    assert row["operating_revenue"] == 1000.0
    assert row["net_profit"] == 200.0
    assert row["eps"] == 0.5
    assert row["roe"] == 0.1


def test_tushare_repurchase_maps_fields():
    raw = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "ann_date": ["20260101"],
            "vol": [1000.0],
            "amount": [5000.0],
            "high_limit": [12.0],
            "low_limit": [10.0],
            "proc": ["实施中"],
        }
    )
    pro = _FakePro(repurchase=lambda **_kw: raw)
    fetch = TUSHARE_FETCHERS["repurchase"]

    out = fetch(None, pro, None, None, ["000001.SZ"], None)

    row = out.iloc[0]
    assert row["repurchase_shares"] == 1000.0
    assert row["repurchase_amount"] == 5000.0
    assert row["price_high"] == 12.0
    assert row["price_low"] == 10.0
    assert row["status"] == "实施中"


def test_tushare_institutional_research_maps_fields():
    raw = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "surv_date": ["20260101"],
            "rece_org": ["某基金公司"],
            "fund_visitors": [3],
            "content": ["调研纪要"],
        }
    )
    pro = _FakePro(stk_surv=lambda **_kw: raw)
    fetch = TUSHARE_FETCHERS["institutional_research"]

    out = fetch(None, pro, None, None, ["000001.SZ"], None)

    row = out.iloc[0]
    assert row["survey_date"] == "2026-01-01"
    assert row["institution"] == "某基金公司"
    assert row["num_participants"] == 3
    assert row["summary"] == "调研纪要"


def test_tushare_restricted_release_uses_float_date_not_trade_date():
    """回归测试：旧 adapter 对 trade_date 的 rename 在 share_float 端点上是
    死代码（真实字段是 float_date），本实现直接用 float_date。"""
    raw = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "float_date": ["20260101"],
            "float_share": [1000.0],
            "float_ratio": [0.01],
        }
    )
    pro = _FakePro(share_float=lambda **_kw: raw)
    fetch = TUSHARE_FETCHERS["restricted_release"]

    out = fetch(None, pro, None, None, ["000001.SZ"], None)

    row = out.iloc[0]
    assert row["release_date"] == "2026-01-01"
    assert row["release_shares"] == 1000.0
    assert row["release_ratio"] == 0.01
    assert pd.isna(row["release_market_value"])


def test_shareholder_changes_and_institution_holdings_not_in_tushare_fetchers():
    """回归测试：确认两张确认有问题的表故意没有实现（见
    _tushare_shareholder.py 头部"未实现表"说明），不是遗漏。"""
    from analysis_v2.data.sources._tushare_shareholder import (
        FETCHERS as SHAREHOLDER_FETCHERS,
    )

    assert "shareholder_changes" not in SHAREHOLDER_FETCHERS
    assert "institution_holdings" not in SHAREHOLDER_FETCHERS


# ---------------------------------------------------------------------------
# akshare: restricted_release（新浪，真实签名只有 symbol，没有 start/end_date）
# ---------------------------------------------------------------------------


def test_akshare_restricted_release_parses_and_converts_units(monkeypatch):
    raw = pd.DataFrame(
        {
            "代码": ["1", "1"],
            "名称": ["平安银行", "平安银行"],
            "解禁日期": ["2018-05-21", "2017-01-09"],
            "解禁数量": [25224.80, 228680.93],
            "解禁股流通市值": [27.2932, 209.7004],
            "上市批次": [15, 14],
            "公告日期": ["2015-05-20", "2014-01-08"],
        }
    )
    monkeypatch.setattr(
        "akshare.stock_restricted_release_queue_sina",
        lambda symbol: raw,  # noqa: ARG005
    )
    fetch = AKSHARE_FETCHERS["restricted_release"]

    out = fetch(None, None, None, ["000001.SZ"], None)

    assert (out["symbol"] == "000001.SZ").all()
    assert out.iloc[0]["release_date"] == "2018-05-21"
    assert out.iloc[0]["release_shares"] == 25224.80 * 10000
    assert out.iloc[0]["release_market_value"] == 27.2932 * 10000
    assert out.iloc[0]["_source"] == "akshare_sina"


def test_akshare_restricted_release_no_symbols_returns_empty():
    fetch = AKSHARE_FETCHERS["restricted_release"]
    out = fetch(None, None, None, None, None)
    assert out.empty
