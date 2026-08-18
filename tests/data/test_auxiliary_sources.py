"""auxiliary 域（trading_calendar / stock_info / share_structure /
margin_trading / ah_premium）新增 Source fetcher 的离线字段映射测试——不碰
真实网络。

`ah_premium`（2026-08-05 补）：tushare 侧 `pro.ah_daily()` 是不存在的接口名
（见 `_tushare_auxiliary.py` 头部注释），akshare 侧
`ak.stock_zh_ah_spot_em()` 真实调用验证过，见 `_akshare_auxiliary.py`。
下面 `ah_premium` 的假数据取自真实调用返回的真实几行。

见 docs/plans/data_v2_migration_plan_20260803.md P4 执行记录。
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.data.sources._akshare_auxiliary import (
    FETCHERS as AKSHARE_FETCHERS,
)
from analysis_v2.data.sources._tushare_auxiliary import (
    FETCHERS as TUSHARE_FETCHERS,
)


class _FakePro:
    """离线假 tushare pro_api：只实现测试用到的方法，其余不实现即报错。"""

    def __init__(self, **methods):
        self._methods = methods

    def __getattr__(self, name):
        if name in self._methods:
            return self._methods[name]
        msg = f"_FakePro has no method {name!r}"
        raise AttributeError(msg)


# ---------------------------------------------------------------------------
# tushare: trading_calendar
# ---------------------------------------------------------------------------


def test_tushare_trading_calendar_maps_is_open_to_bool():
    raw = pd.DataFrame(
        {
            "exchange": ["SSE", "SSE", "SSE"],
            "cal_date": ["20260801", "20260802", "20260803"],
            "is_open": [0, 0, 1],
            "pretrade_date": ["20260731", "20260731", "20260731"],
        }
    )
    pro = _FakePro(trade_cal=lambda **_kw: raw)
    fetch = TUSHARE_FETCHERS["trading_calendar"]

    out = fetch(None, pro, "2026-08-01", "2026-08-03", None, None)

    assert list(out.columns) == ["date", "is_trading_day", "fetch_date", "_source"]
    assert out["date"].tolist() == ["2026-08-01", "2026-08-02", "2026-08-03"]
    assert out["is_trading_day"].tolist() == [False, False, True]
    assert (out["_source"] == "tushare").all()
    assert out["fetch_date"].notna().all()


def test_tushare_trading_calendar_empty_response():
    pro = _FakePro(trade_cal=lambda **_kw: pd.DataFrame())
    fetch = TUSHARE_FETCHERS["trading_calendar"]
    out = fetch(None, pro, "2026-08-01", "2026-08-01", None, None)
    assert out.empty
    assert list(out.columns) == ["date", "is_trading_day", "fetch_date", "_source"]


# ---------------------------------------------------------------------------
# tushare: margin_trading
# ---------------------------------------------------------------------------


def test_tushare_margin_trading_renames_and_normalizes_exchange():
    raw = pd.DataFrame(
        {
            "trade_date": ["20260801"],
            "exchange_id": ["SSE"],
            "rzye": [1_000_000.0],
            "rzmre": [50_000.0],
            "rzche": [40_000.0],
            "rqyl": [200_000.0],
            "rqmc": [1_000.0],
            "rqmcl": [999.0],  # schema 外字段，应被丢弃
        }
    )
    pro = _FakePro(margin=lambda **_kw: raw)
    fetch = TUSHARE_FETCHERS["margin_trading"]

    out = fetch(None, pro, "2026-08-01", "2026-08-01", ["000001.SZ"], None)

    assert list(out.columns) == [
        "symbol",
        "date",
        "margin_balance",
        "margin_buy",
        "margin_repay",
        "short_balance",
        "short_sell",
        "_source",
    ]
    assert out["symbol"].iloc[0] == "SSE.SH"
    assert out["date"].iloc[0] == "2026-08-01"
    assert out["margin_balance"].iloc[0] == 1_000_000.0
    assert out["short_sell"].iloc[0] == 1_000.0


def test_tushare_margin_trading_no_symbols_returns_empty():
    fetch = TUSHARE_FETCHERS["margin_trading"]
    out = fetch(None, _FakePro(), None, None, None, None)
    assert out.empty


# ---------------------------------------------------------------------------
# akshare: stock_info（cninfo，真实调用验证过实际列名，见 _akshare_auxiliary.py）
# ---------------------------------------------------------------------------


def test_akshare_stock_info_keyword_matches_chinese_columns(monkeypatch):
    raw = pd.DataFrame(
        [
            {
                "公司名称": "平安银行股份有限公司",
                "所属行业": "货币金融服务业",
                "上市日期": "1991-04-03",
            }
        ]
    )
    monkeypatch.setattr("akshare.stock_profile_cninfo", lambda symbol: raw)  # noqa: ARG005
    fetch = AKSHARE_FETCHERS["stock_info"]

    out = fetch(None, None, None, ["000001.SZ"], None)

    assert out.shape[0] == 1
    row = out.iloc[0]
    assert row["symbol"] == "000001.SZ"
    assert row["name"] == "平安银行股份有限公司"
    assert row["industry"] == "货币金融服务业"
    assert row["list_date"] == "1991-04-03"
    assert row["delist_date"] is None
    assert row["_source"] == "akshare"


def test_akshare_stock_info_no_symbols_returns_empty():
    fetch = AKSHARE_FETCHERS["stock_info"]
    out = fetch(None, None, None, None, None)
    assert out.empty


# ---------------------------------------------------------------------------
# akshare: share_structure
# ---------------------------------------------------------------------------


def test_akshare_share_structure_splits_into_three_rows(monkeypatch):
    raw = pd.DataFrame(
        {
            "总股本": [1000.0],
            "已流通股份": [800.0],
            "流通受限股份": [200.0],
            "变动日期": ["2024-06-30"],
        }
    )
    monkeypatch.setattr(
        "akshare.stock_share_change_cninfo",
        lambda symbol, start_date, end_date: raw,  # noqa: ARG005
    )
    fetch = AKSHARE_FETCHERS["share_structure"]

    out = fetch(None, None, None, ["000001.SZ"], None)

    assert set(out["share_type"]) == {"total", "circulating", "restricted"}
    circulating = out[out["share_type"] == "circulating"].iloc[0]
    assert circulating["share_count"] == 800.0
    assert circulating["share_ratio"] == pytest.approx(0.8)
    assert (out["symbol"] == "000001.SZ").all()


# ---------------------------------------------------------------------------
# akshare: margin_trading（交易所官网，比 tushare 版本精细到单只股票）
# ---------------------------------------------------------------------------


def test_akshare_margin_trading_maps_sse_and_appends_suffix(monkeypatch):
    sse_raw = pd.DataFrame(
        {
            "信用交易日期": ["20260731"],
            "标的证券代码": ["600000"],
            "融资余额": [100.0],
            "融资买入额": [10.0],
            "融资偿还额": [5.0],
            "融券余量": [1.0],
            "融券卖出量": [0.5],
        }
    )
    monkeypatch.setattr(
        "akshare.stock_margin_detail_sse",
        lambda date: sse_raw,  # noqa: ARG005
    )
    monkeypatch.setattr(
        "akshare.stock_margin_detail_szse",
        lambda date: pd.DataFrame(),  # noqa: ARG005
    )
    fetch = AKSHARE_FETCHERS["margin_trading"]

    out = fetch(None, "2026-07-31", "2026-07-31", None, None)

    assert out.shape[0] == 1
    row = out.iloc[0]
    assert row["symbol"] == "600000.SH"
    assert row["date"] == "2026-07-31"
    assert row["margin_balance"] == 100.0
    assert row["_source"] == "akshare"


def test_akshare_margin_trading_filters_by_symbols(monkeypatch):
    sse_raw = pd.DataFrame(
        {
            "标的证券代码": ["600000", "600001"],
            "融资余额": [100.0, 200.0],
        }
    )
    monkeypatch.setattr("akshare.stock_margin_detail_sse", lambda date: sse_raw)  # noqa: ARG005
    monkeypatch.setattr(
        "akshare.stock_margin_detail_szse",
        lambda date: pd.DataFrame(),  # noqa: ARG005
    )
    fetch = AKSHARE_FETCHERS["margin_trading"]

    out = fetch(None, "2026-07-31", "2026-07-31", ["600000.SH"], None)

    assert out.shape[0] == 1
    assert out.iloc[0]["symbol"] == "600000.SH"


# ==================== akshare: ah_premium ====================
# 假数据取自真实 ak.stock_zh_ah_spot_em() 调用返回的真实几行，不是构造的。


_AH_PREMIUM_RAW = pd.DataFrame(
    {
        "名称": ["浙江世宝", "洛阳钼业"],
        "H股代码": ["01057", "03993"],
        "最新价-HKD": [4.355, 18.15],
        "A股代码": ["002703", "603993"],
        "最新价-RMB": [16.28, 20.19],
        "比价": [4.34, 1.29],
        "溢价": [334.58, 29.32],
    }
)


def test_akshare_ah_premium_maps_real_columns_and_guesses_exchange(monkeypatch):
    monkeypatch.setattr("akshare.stock_zh_ah_spot_em", lambda: _AH_PREMIUM_RAW)
    out = AKSHARE_FETCHERS["ah_premium"](None, None, None, None, None)

    assert set(out["symbol"]) == {"002703.SZ", "603993.SH"}
    row = out.set_index("symbol").loc["002703.SZ"]
    assert row["a_price"] == 16.28
    assert row["h_price"] == 4.355
    assert row["premium_rate"] == 334.58
    assert pd.isna(row["exchange_rate"])  # 已知缺口，见 _akshare_auxiliary.py
    assert row["_source"] == "akshare"


def test_akshare_ah_premium_filters_by_symbols(monkeypatch):
    monkeypatch.setattr("akshare.stock_zh_ah_spot_em", lambda: _AH_PREMIUM_RAW)
    out = AKSHARE_FETCHERS["ah_premium"](None, None, None, ["002703.SZ"], None)

    assert list(out["symbol"]) == ["002703.SZ"]
