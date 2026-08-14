"""同一天重复同步同一张表不能炸在 merge 上。

实测（2026-08-14）：

    $ analysis-v2 data sync --tables trading_calendar --force   # 当天第二次
    table=trading_calendar 下载失败: ValueError: You are trying to merge on
    datetime64[us] and str columns for key 'fetch_date'

fetcher 普遍把日期列写成 `.strftime("%Y-%m-%d")` 字符串（tushare/akshare 两个
`_fetch_trading_calendar` 都是），落盘再读回来是 datetime64。`upsert_write`
在合并同分区旧数据时按主键 merge，两侧类型对不上就抛。

`manager.py` 里本来有一行修复，但**只对齐了名字恰好是 `date` 的那一列**，
而 `trading_calendar` 的主键是 `["date", "fetch_date"]`——`date` 被救了，
`fetch_date` 没人管。凡是以 date 型列做主键/分区键的表都会踩，不是日历独有。

本文件直接测 `_align_pk_dtypes`，不落盘、不联网。
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.core.store.manager import _align_pk_dtypes

_SCHEMA = {"date": "date", "fetch_date": "date", "is_trading_day": "bool"}


def _existing() -> pd.DataFrame:
    """从 parquet 读回来的样子：日期列是 datetime64。"""
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-05", "2026-01-06"]),
            "fetch_date": pd.to_datetime(["2026-08-14", "2026-08-14"]),
            "is_trading_day": [True, True],
        }
    )


def _incoming() -> pd.DataFrame:
    """fetcher 刚产出的样子：日期列是字符串。"""
    return pd.DataFrame(
        {
            "date": ["2026-01-06", "2026-01-07"],
            "fetch_date": ["2026-08-14", "2026-08-14"],
            "is_trading_day": [True, True],
        }
    )


def test_all_date_pk_columns_are_aligned():
    """事故现场那一列：`fetch_date` 也必须被对齐，不能只管 `date`。"""
    existing, data = _existing(), _incoming()

    _align_pk_dtypes(existing, data, ["date", "fetch_date"], _SCHEMA)

    for col in ("date", "fetch_date"):
        assert existing[col].dtype == data[col].dtype, f"{col} 两侧 dtype 仍不一致"
        assert pd.api.types.is_datetime64_any_dtype(data[col]), (
            f"{col} 声明的是 date，应统一成 datetime"
        )


def test_merge_succeeds_after_alignment():
    """对齐之后 merge 必须真的跑得通——这才是事故里失败的那一步。"""
    existing, data = _existing(), _incoming()
    _align_pk_dtypes(existing, data, ["date", "fetch_date"], _SCHEMA)

    merged = existing.merge(data, on=["date", "fetch_date"], how="outer")

    assert len(merged) == 3, f"两侧各 2 行、重叠 1 行，应得 3 行，实际 {len(merged)}"


def test_merge_without_alignment_still_raises():
    """确认这不是"以后可能坏"，是当前 pandas 上确定会炸。"""
    import pytest

    with pytest.raises(ValueError, match="merge on datetime64"):
        _existing().merge(_incoming(), on=["date", "fetch_date"], how="outer")


def test_non_date_pk_falls_back_to_str():
    """非 date 型主键列统一转 str，同样能 merge。"""
    existing = pd.DataFrame({"symbol": [1, 2], "v": [1.0, 2.0]})
    data = pd.DataFrame({"symbol": ["2", "3"], "v": [3.0, 4.0]})

    _align_pk_dtypes(existing, data, ["symbol"], {"symbol": "string"})

    assert existing["symbol"].dtype == data["symbol"].dtype
    assert len(existing.merge(data, on=["symbol"], how="outer")) == 3


def test_already_matching_dtypes_are_left_alone():
    """两侧本来就一致时不该动——避免把 datetime 无谓转成别的。"""
    existing, data = _existing(), _existing()

    _align_pk_dtypes(existing, data, ["date", "fetch_date"], _SCHEMA)

    assert pd.api.types.is_datetime64_any_dtype(existing["date"])
    assert pd.api.types.is_datetime64_any_dtype(data["date"])


def test_missing_column_is_skipped():
    """某一侧没有这个主键列时直接跳过，不抛。"""
    existing = pd.DataFrame({"date": pd.to_datetime(["2026-01-05"])})
    data = pd.DataFrame({"other": ["x"]})

    _align_pk_dtypes(existing, data, ["date", "fetch_date"], _SCHEMA)  # 不该抛


def test_none_pk_is_noop():
    _align_pk_dtypes(_existing(), _incoming(), None, _SCHEMA)  # 不该抛
