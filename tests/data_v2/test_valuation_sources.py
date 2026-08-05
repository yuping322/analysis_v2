"""valuation 域 Source FETCHERS 的离线测试——不需要真实凭证/网络。

adj_factor 已经在 data_v2/sources/tushare.py 主文件里实现并有自己的测试
覆盖（属于 market_data 域迁移范围），这里不重复。index_daily_basic 没有
任何 adapter 实现（table_inventory.csv: sources_implementing="(none)"），
FETCHERS 里没有它，也不为它写测试。
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.data_v2.sources._tushare_valuation import FETCHERS as TS_FETCHERS


class _FakePro:
    def __init__(self, **method_to_df: pd.DataFrame) -> None:
        self._method_to_df = method_to_df
        self.calls: list[dict] = []

    def daily_basic(self, **kwargs):
        self.calls.append(kwargs)
        return self._method_to_df.get("daily_basic", pd.DataFrame()).copy()

    def index_dailybasic(self, **kwargs):
        self.calls.append(kwargs)
        return self._method_to_df.get("index_dailybasic", pd.DataFrame()).copy()


def test_stock_valuation_converts_market_cap_unit_and_renames():
    raw = pd.DataFrame(
        {
            "ts_code": ["600519.SH"],
            "trade_date": ["20260109"],
            "pe": [25.0],
            "pe_ttm": [20.6],
            "pb": [8.5],
            "ps": [12.0],
            "ps_ttm": [11.0],
            "total_mv": [100.0],
            "circ_mv": [90.0],
            "turnover_rate": [0.2383],
            "dv_ratio": [3.6],
            "dv_ttm": [3.6],
        }
    )
    pro = _FakePro(daily_basic=raw)
    out = TS_FETCHERS["stock_valuation"](None, pro, None, None, ["600519.SH"], None)
    assert out.loc[0, "symbol"] == "600519.SH"
    assert out.loc[0, "date"] == "2026-01-09"
    assert out.loc[0, "pe_ratio"] == 20.6
    assert out.loc[0, "pe_ttm"] == 20.6
    assert out.loc[0, "pb_ratio"] == 8.5
    assert out.loc[0, "market_cap"] == 100.0 * 10000
    assert out.loc[0, "circulating_market_cap"] == 90.0 * 10000
    # 回归测试：旧 adapter 请求了 turnover_rate 但从未 rename 成
    # schema 要求的 turnover_ratio。
    assert out.loc[0, "turnover_ratio"] == 0.2383
    assert "turnover_rate" not in out.columns


def test_daily_basic_converts_percent_fields_and_renames_float_share():
    raw = pd.DataFrame(
        {
            "ts_code": ["600519.SH"],
            "trade_date": ["20260109"],
            "pe_ttm": [20.6],
            "pb": [8.5],
            "ps_ttm": [11.0],
            "total_mv": [100.0],
            "circ_mv": [90.0],
            "turnover_rate": [1.23],
            "turnover_rate_f": [2.46],
            "volume_ratio": [1.1],
            "total_share": [50.0],
            "float_share": [40.0],
            "free_share": [30.0],
            "dv_ratio": [3.6],
            "dv_ttm": [3.6],
        }
    )
    pro = _FakePro(daily_basic=raw)
    out = TS_FETCHERS["daily_basic"](None, pro, None, None, ["600519.SH"], None)
    assert out.loc[0, "circulating_shares"] == 40.0
    assert out.loc[0, "turnover_rate"] == 0.0123
    assert out.loc[0, "turnover_rate_f"] == 0.0246
    # daily_basic schema 用的是 total_mv/circ_mv（原始万元单位，不换算），
    # 不是 stock_valuation 的 market_cap（那边会换算成元）——两张表共用同一个
    # 端点但字段子集和单位约定不同，不应该串列。
    assert "market_cap" not in out.columns
    assert out.loc[0, "total_mv"] == 100.0


def test_index_valuation_renames_index_code_and_leaves_dividend_yield_absent():
    raw = pd.DataFrame(
        {
            "ts_code": ["000300.SH"],
            "trade_date": ["20260109"],
            "pe": [12.5],
            "pb": [1.4],
        }
    )
    pro = _FakePro(index_dailybasic=raw)
    out = TS_FETCHERS["index_valuation"](None, pro, None, None, ["000300.SH"], None)
    assert out.loc[0, "index_code"] == "000300.SH"
    assert out.loc[0, "date"] == "2026-01-09"
    assert out.loc[0, "pe"] == 12.5
    assert out.loc[0, "pb"] == 1.4
    # dividend_yield 该端点不提供，如实缺失，不生造
    assert "dividend_yield" not in out.columns
