"""fund 域新增 Source fetcher 的离线字段映射测试——不碰真实网络。

etf_list/etf_hist/convert_bond_list/convert_bond_hist 的 akshare 实现真实
验证过（见 `_akshare_fund.py` 头部注释）；tushare 侧全部 8 张表未做真实调用
验证（IP 配额耗尽），这里测的是字段映射逻辑本身。

见 docs/plans/data_v2_migration_plan_20260803.md P4 执行记录。
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.data.sources._akshare_fund import FETCHERS as AKSHARE_FETCHERS
from analysis_v2.data.sources._tushare_fund import FETCHERS as TUSHARE_FETCHERS
from analysis_v2.schemas.contracts.fund import TABLES

_FUND_NAV_TABLE = next(t for t in TABLES if t.name == "fund_nav")


class _FakePro:
    def __init__(self, **methods):
        self._methods = methods

    def __getattr__(self, name):
        if name in self._methods:
            return self._methods[name]
        msg = f"_FakePro has no method {name!r}"
        raise AttributeError(msg)


class _FakeManager:
    def __init__(self, tables: dict[str, pd.DataFrame]):
        self._tables = tables

    def read(self, table: str, **_kw):
        return self._tables.get(table, pd.DataFrame())


# ---------------------------------------------------------------------------
# tushare
# ---------------------------------------------------------------------------


def test_tushare_etf_list_maps_and_sets_fetch_date():
    raw = pd.DataFrame(
        {
            "ts_code": ["510300.SH"],
            "name": ["沪深300ETF"],
            "management": ["华泰柏瑞"],
            "custodian": ["中国银行"],
            "fund_type": ["ETF"],
            "list_date": ["20121228"],
        }
    )
    pro = _FakePro(
        fund_basic=lambda **kw: raw if kw.get("market") == "E" else pd.DataFrame()
    )
    fetch = TUSHARE_FETCHERS["etf_list"]

    out = fetch(None, pro, None, None, None, None)

    row = out.iloc[0]
    assert row["etf_code"] == "510300.SH"
    assert row["listing_date"] == "2012-12-28"
    assert row["fetch_date"]
    assert row["_source"] == "tushare"


def test_tushare_etf_hist_converts_units():
    raw = pd.DataFrame(
        {
            "ts_code": ["510300.SH"],
            "trade_date": ["20260101"],
            "open": [4.0],
            "high": [4.1],
            "low": [3.9],
            "close": [4.05],
            "vol": [100.0],
            "amount": [50.0],
        }
    )
    pro = _FakePro(fund_daily=lambda **_kw: raw)
    fetch = TUSHARE_FETCHERS["etf_hist"]

    out = fetch(None, pro, "2026-01-01", "2026-01-01", ["510300.SH"], None)

    row = out.iloc[0]
    assert row["etf_code"] == "510300.SH"
    assert row["date"] == "2026-01-01"
    assert row["volume"] == 100.0 * 100
    assert row["amount"] == 50.0 * 1000


def test_tushare_etf_hist_no_symbols_returns_empty():
    fetch = TUSHARE_FETCHERS["etf_hist"]
    out = fetch(None, _FakePro(), None, None, None, None)
    assert out.empty


def test_tushare_fund_nav_maps_fields_and_leaves_daily_return_for_transform():
    raw = pd.DataFrame(
        {
            "ts_code": ["510300.SH"],
            "nav_date": ["20260101"],
            "unit_nav": [4.05],
            "accum_nav": [4.05],
        }
    )
    pro = _FakePro(fund_nav=lambda **_kw: raw)
    fetch = TUSHARE_FETCHERS["fund_nav"]

    out = fetch(None, pro, "2026-01-01", "2026-01-01", ["510300.SH"], None)

    row = out.iloc[0]
    assert row["fund_code"] == "510300.SH"
    assert row["date"] == "2026-01-01"
    assert row["nav"] == 4.05
    assert row["acc_nav"] == 4.05
    assert pd.isna(row["daily_return"])


def test_fund_nav_transform_fills_daily_return_without_overwriting():
    df = pd.DataFrame(
        {
            "fund_code": ["510300.SH", "510300.SH", "510300.SH"],
            "date": ["2026-01-01", "2026-01-02", "2026-01-03"],
            "nav": [4.0, 4.4, 4.84],
            "daily_return": [None, 0.5, None],  # 中间一行已有值，不应被覆盖
        }
    )
    out = _FUND_NAV_TABLE.transform(df)
    out = out.set_index("date")
    assert pd.isna(out.loc["2026-01-01", "daily_return"])  # 第一行没有前值，仍为空
    assert out.loc["2026-01-02", "daily_return"] == 0.5  # 已有值不覆盖
    assert out.loc["2026-01-03", "daily_return"] == pytest.approx(4.84 / 4.4 - 1)


def test_tushare_fund_portfolio_maps_fields():
    raw = pd.DataFrame(
        {
            "ts_code": ["000001.OF"],
            "ann_date": ["20260101"],
            "symbol": ["000001.SZ"],
            "mkv": [1_000_000.0],
            "amount": [50_000.0],
            "stk_mkv_ratio": [0.05],
        }
    )
    pro = _FakePro(fund_portfolio=lambda **_kw: raw)
    fetch = TUSHARE_FETCHERS["fund_portfolio"]

    out = fetch(None, pro, None, None, ["000001.OF"], None)

    row = out.iloc[0]
    assert row["fund_code"] == "000001.OF"
    assert row["date"] == "2026-01-01"
    assert row["symbol"] == "000001.SZ"
    assert row["market_value"] == 1_000_000.0
    assert row["shares"] == 50_000.0
    assert row["weight"] == 0.05


def test_tushare_fund_list_maps_and_falls_back_type_to_fund_type():
    raw = pd.DataFrame(
        {
            "ts_code": ["000001.OF"],
            "name": ["示例基金"],
            "type": ["混合型"],
            "management": ["示例基金管理公司"],
            "custodian": ["示例银行"],
            "issue_date": ["20200101"],
            "found_date": ["20200201"],
            "invest_type": ["混合型"],
        }
    )
    pro = _FakePro(fund_basic=lambda **kw: raw if not kw else pd.DataFrame())
    fetch = TUSHARE_FETCHERS["fund_list"]

    out = fetch(None, pro, None, None, None, None)

    row = out.iloc[0]
    assert row["fund_code"] == "000001.OF"
    assert row["fund_type"] == "混合型"
    assert row["issue_date"] == "2020-01-01"
    assert row["found_date"] == "2020-02-01"


def test_tushare_convert_bond_list_maps_fields():
    raw = pd.DataFrame(
        {
            "ts_code": ["123456.SZ"],
            "bond_short_name": ["示例转债"],
            "stk_code": ["000001.SZ"],
            "stk_short_name": ["示例股票"],
            "list_date": ["20260101"],
        }
    )
    pro = _FakePro(cb_basic=lambda: raw)
    fetch = TUSHARE_FETCHERS["convert_bond_list"]

    out = fetch(None, pro, None, None, None, None)

    row = out.iloc[0]
    assert row["bond_code"] == "123456.SZ"
    assert row["bond_name"] == "示例转债"
    assert row["stock_code"] == "000001.SZ"
    assert row["listing_date"] == "2026-01-01"


def test_tushare_convert_bond_hist_reads_symbols_from_manager_when_missing():
    listing = pd.DataFrame({"bond_code": ["123456.SZ", "123457.SZ"]})
    manager = _FakeManager({"convert_bond_list": listing})
    captured_codes = []

    def fake_cb_daily(**kw):
        code = kw["ts_code"]
        captured_codes.append(code)
        return pd.DataFrame(
            {
                "ts_code": [code],
                "trade_date": ["20260101"],
                "open": [100.0],
                "high": [101.0],
                "low": [99.0],
                "close": [100.5],
                "vol": [10.0],
                "amount": [5.0],
                "pct_chg": [0.5],
            }
        )

    pro = _FakePro(cb_daily=fake_cb_daily)
    fetch = TUSHARE_FETCHERS["convert_bond_hist"]

    out = fetch(None, pro, "2026-01-01", "2026-01-01", None, None, manager=manager)

    assert captured_codes == ["123456.SZ", "123457.SZ"]
    row = out.iloc[0]
    assert row["symbol"] == "123456.SZ"
    assert row["date"] == "2026-01-01"
    assert row["volume"] == 10.0 * 100
    assert row["amount"] == 5.0 * 1000
    assert row["change_pct"] == 0.5


def test_tushare_convert_bond_hist_no_symbols_no_manager_returns_empty():
    fetch = TUSHARE_FETCHERS["convert_bond_hist"]
    out = fetch(None, _FakePro(), None, None, None, None)
    assert out.empty


# ---------------------------------------------------------------------------
# akshare（真实验证过，见 _akshare_fund.py 头部注释）
# ---------------------------------------------------------------------------


def test_akshare_etf_list_only_has_price_snapshot_fields(monkeypatch):
    raw = pd.DataFrame(
        {"代码": ["sz159998"], "名称": ["计算机ETF天弘"], "最新价": [0.993]}
    )
    monkeypatch.setattr(
        "akshare.fund_etf_category_sina",
        lambda symbol: raw,  # noqa: ARG005
    )
    fetch = AKSHARE_FETCHERS["etf_list"]

    out = fetch(None, None, None, None, None)

    row = out.iloc[0]
    assert row["etf_code"] == "sz159998"
    assert row["name"] == "计算机ETF天弘"
    assert pd.isna(row["fund_type"])  # 该端点是行情快照，元数据字段留空


def test_akshare_etf_hist_via_sina(monkeypatch):
    raw = pd.DataFrame(
        {
            "date": ["2026-08-04"],
            "open": [4.618],
            "high": [4.672],
            "low": [4.615],
            "close": [4.651],
            "volume": [1173042866],
            "amount": [5451256791],
            "postVol": [628900.0],
            "postAmt": [2925014.0],
        }
    )
    monkeypatch.setattr("akshare.fund_etf_hist_sina", lambda symbol: raw)  # noqa: ARG005
    fetch = AKSHARE_FETCHERS["etf_hist"]

    out = fetch(None, None, None, ["510300.SH"], None)

    row = out.iloc[0]
    assert row["etf_code"] == "510300.SH"
    assert row["date"] == "2026-08-04"
    assert row["amount"] == 5451256791
    assert "postVol" not in out.columns


def test_akshare_convert_bond_list_maps_jsl_columns(monkeypatch):
    raw = pd.DataFrame(
        {
            "代码": ["123281"],
            "转债名称": ["中仑转债"],
            "正股代码": ["301565"],
            "正股名称": ["中仑新材"],
        }
    )
    monkeypatch.setattr("akshare.bond_cb_jsl", lambda: raw)
    fetch = AKSHARE_FETCHERS["convert_bond_list"]

    out = fetch(None, None, None, None, None)

    row = out.iloc[0]
    assert row["bond_code"] == "123281"
    assert row["bond_name"] == "中仑转债"
    assert row["stock_code"] == "301565"
    assert pd.isna(row["listing_date"])


def test_akshare_convert_bond_hist_reads_manager_and_picks_exchange_prefix(monkeypatch):
    listing = pd.DataFrame({"bond_code": ["123281"]})
    manager = _FakeManager({"convert_bond_list": listing})
    captured = {}

    def fake_daily(symbol):
        captured["symbol"] = symbol
        return pd.DataFrame(
            {
                "date": ["2026-08-04"],
                "open": [100.0],
                "high": [101.0],
                "low": [99.0],
                "close": [100.5],
                "volume": [1000.0],
            }
        )

    monkeypatch.setattr("akshare.bond_zh_hs_cov_daily", fake_daily)
    fetch = AKSHARE_FETCHERS["convert_bond_hist"]

    out = fetch(None, None, None, None, None, manager=manager)

    assert captured["symbol"] == "sz123281"  # "12" 前缀 -> 深市
    row = out.iloc[0]
    assert row["symbol"] == "123281"
    assert row["close"] == 100.5
    assert pd.isna(row["amount"])  # 该端点不提供，已知缺口
