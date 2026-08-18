"""stock_valuation / daily_basic 的取数策略：多 symbol 时必须走按日 bulk。

两张表共用 `pro.daily_basic()` 端点。该端点支持 `trade_date=` 一次返回
全市场（实测单请求 ~5500 行）。原实现无条件逐 symbol 循环，全市场同步
一天要发 ~5850 次请求，必然撞 Tushare "每分钟最多访问该接口 500 次"。
旧栈 data_download/fetcher.py 本来有这条 bulk 路径（注释：11047 symbols
× 1 天 = 1 次 API），新引擎迁移时丢失。

用假 pro 对象计请求数，不依赖网络。
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.data.sources._tushare_valuation import (
    _fetch_daily_basic,
    _fetch_stock_valuation,
)

_MARKET = ["000001.SZ", "600000.SH", "000002.SZ", "600519.SH"]


class _FakePro:
    """记录 daily_basic 的调用方式，返回构造的全市场快照。"""

    def __init__(self) -> None:
        self.bulk_calls: list[str] = []
        self.per_symbol_calls: list[str] = []

    def daily_basic(self, **kwargs):
        fields = kwargs.get("fields", "")
        if "trade_date" in kwargs:
            day = kwargs["trade_date"]
            self.bulk_calls.append(day)
            rows = _MARKET
        else:
            self.per_symbol_calls.append(kwargs.get("ts_code", ""))
            rows = [kwargs.get("ts_code", "")]
            day = "20260803"
        return _frame(rows, day, fields)


def _frame(codes: list[str], day: str, fields: str) -> pd.DataFrame:
    cols = [c.strip() for c in fields.split(",") if c.strip()]
    data: dict[str, list] = {"ts_code": list(codes), "trade_date": [day] * len(codes)}
    for c in cols:
        if c in ("ts_code", "trade_date"):
            continue
        data[c] = [1.0] * len(codes)
    return pd.DataFrame(data)


@pytest.mark.parametrize(
    "fetcher",
    [_fetch_stock_valuation, _fetch_daily_basic],
    ids=["valuation", "daily_basic"],
)
def test_many_symbols_uses_bulk_by_date_not_per_symbol(fetcher):
    pro = _FakePro()
    df = fetcher(None, pro, "2026-08-03", "2026-08-05", _MARKET, None)

    assert pro.per_symbol_calls == [], (
        f"多 symbol 时不应逐 symbol 请求，实际发了 {len(pro.per_symbol_calls)} 次"
    )
    # 请求数 = 天数（3 天），与 symbol 数无关
    assert len(pro.bulk_calls) == 3, f"应按日 bulk 请求 3 次，实际 {pro.bulk_calls}"
    assert not df.empty
    assert set(df["symbol"]) == set(_MARKET)


@pytest.mark.parametrize(
    "fetcher",
    [_fetch_stock_valuation, _fetch_daily_basic],
    ids=["valuation", "daily_basic"],
)
def test_few_symbols_still_uses_per_symbol_range_query(fetcher):
    """symbol 很少时逐 symbol 用 start/end 一次覆盖整区间，比按日循环更省。"""
    pro = _FakePro()
    fetcher(None, pro, "2026-08-03", "2026-08-05", ["000001.SZ"], None)
    assert pro.bulk_calls == []
    assert pro.per_symbol_calls == ["000001.SZ"]


@pytest.mark.parametrize(
    "fetcher",
    [_fetch_stock_valuation, _fetch_daily_basic],
    ids=["valuation", "daily_basic"],
)
def test_bulk_filters_back_to_requested_symbols(fetcher):
    """bulk 返回全市场，必须过滤回调用方请求的子集，与逐 symbol 路径等价。"""
    pro = _FakePro()
    wanted = ["000001.SZ", "600519.SH"]
    df = fetcher(
        None, pro, "2026-08-03", "2026-08-05", [*wanted, "000002.SZ", "600000.SH"], None
    )
    assert set(df["symbol"]) == set(_MARKET)

    pro2 = _FakePro()
    df2 = fetcher(None, pro2, "2026-08-03", "2026-08-05", wanted, None)
    assert set(df2["symbol"]) == set(wanted), "bulk 结果未按请求的 symbols 过滤"


@pytest.mark.parametrize(
    "fetcher",
    [_fetch_stock_valuation, _fetch_daily_basic],
    ids=["valuation", "daily_basic"],
)
def test_no_date_range_falls_back_to_per_symbol(fetcher):
    """日期区间未知时不猜交易日历，退回逐 symbol。"""
    pro = _FakePro()
    fetcher(None, pro, None, None, _MARKET, None)
    assert pro.bulk_calls == []
    assert len(pro.per_symbol_calls) == len(_MARKET)
