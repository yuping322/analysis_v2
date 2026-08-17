"""`get_trading_calendar` 必须只返回开市日。

实测（2026-08-14，修复前）：

    >>> ds.get_trading_calendar("2026-01-01", "2026-01-31")
    31 个日期，其中 9 个周末，含 2026-01-01（元旦）

这个函数把表里每一行的 `date` 都返回，**完全不看 `is_trading_day` 这一列**
——而两个源都老老实实写了它（tushare 用 `is_open == 1`，akshare 按新浪的
开市日列表补齐 True/False）。

影响面是 Layer 0 级的：十几个调用点把返回值直接当交易日用
（`signals/calendar.py`、`signals/market_breadth.py`、`factor_batch` 的日期
门控、`factors/pipeline.py` 等）。清缓存时发现旧因子缓存里存在
`2025-01-01`（元旦）这个日期目录，就是这条路径喂出来的。

不联网、不读 data_cache：用内存 manager 构造日历表。
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.data.domains.auxiliary import AuxiliaryDataMixin


class _FakeManager:
    """只实现 `read()` 的最小 manager。"""

    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df

    def read(self, _table: str, **_kw) -> pd.DataFrame:
        return self._df.copy()

    def list_partitions(self, _table: str) -> list[str]:
        # 空表时 `_warn_if_never_downloaded` 会问一句"这张表下过没有"
        return [] if self._df.empty else ["fetch_date=2026-08-14"]


class _View(AuxiliaryDataMixin):
    def __init__(self, df: pd.DataFrame) -> None:
        self.manager = _FakeManager(df)


def _calendar_frame() -> pd.DataFrame:
    """2026-01 整月，周末 + 元旦标 False，其余 True。"""
    days = pd.date_range("2026-01-01", "2026-01-31", freq="D")
    is_open = [(d.weekday() < 5 and d != pd.Timestamp("2026-01-01")) for d in days]
    return pd.DataFrame(
        {
            "date": days,
            "is_trading_day": is_open,
            "fetch_date": "2026-08-14",
            "_source": "test",
        }
    )


def test_weekends_and_holidays_are_excluded():
    cal = _View(_calendar_frame()).get_trading_calendar("2026-01-01", "2026-01-31")

    assert len(cal) == 21, (
        f"2026-01 工作日应为 21 天（22 个工作日减元旦），实际 {len(cal)}"
    )
    assert not [d for d in cal if d.weekday() >= 5], "周末被当成交易日返回了"
    assert pd.Timestamp("2026-01-01") not in cal, "元旦被当成交易日返回了"


def test_count_returns_last_n_trading_days():
    """`count=N` 必须是最后 N 个**交易日**，不是最后 N 个自然日。"""
    cal = _View(_calendar_frame()).get_trading_calendar(count=3)

    assert len(cal) == 3
    assert not [d for d in cal if d.weekday() >= 5], (
        f"count 取到了周末：{[str(d.date()) for d in cal]}"
    )
    # 2026-01-31 是周六、30 周五、29 周四、28 周三
    assert [str(d.date()) for d in cal] == ["2026-01-28", "2026-01-29", "2026-01-30"]


def test_missing_column_falls_back_loudly(caplog):
    """老数据没有这一列时维持原行为，但要留日志——不静默降级。"""
    import logging

    df = _calendar_frame().drop(columns=["is_trading_day"])

    with caplog.at_level(logging.WARNING):
        cal = _View(df).get_trading_calendar("2026-01-01", "2026-01-31")

    assert len(cal) == 31, "没有该列时应维持原样返回全部日期"
    assert any("is_trading_day" in r.getMessage() for r in caplog.records), (
        "降级了却一条日志都没有"
    )


def test_empty_calendar_returns_empty_index():
    cal = _View(pd.DataFrame()).get_trading_calendar("2026-01-01", "2026-01-31")
    assert len(cal) == 0
