"""K 线周期转换（日K → 周K/月K；1分钟 → 5/15/30/60分钟）。"""
from __future__ import annotations

import datetime
from collections import defaultdict
from copy import deepcopy
from typing import Any


def _parse_date_int(date_val: int | str) -> datetime.datetime:
    s = str(date_val)
    if len(s) == 8:
        return datetime.datetime.strptime(s, "%Y%m%d")
    if len(s) == 14:
        return datetime.datetime.strptime(s, "%Y%m%d%H%M%S")
    raise ValueError(f"unsupported date format: {date_val}")


def merge_to_period(
    daily_data: list[dict[str, Any]], frequency: str
) -> list[dict[str, Any]]:
    """日K 聚合成周K/月K。"""
    if not daily_data:
        return []

    sorted_data = sorted(daily_data, key=lambda x: x.get("date", 0))
    grouped: dict[Any, list[dict[str, Any]]] = defaultdict(list)

    for item in sorted_data:
        try:
            dt = _parse_date_int(item["date"])
        except (KeyError, ValueError):
            continue
        if frequency == "1w":
            iso = dt.isocalendar()
            key = (iso[0], iso[1])
        elif frequency == "1M":
            key = (dt.year, dt.month)
        else:
            key = (dt.year, dt.month)
        grouped[key].append(item)

    merged: list[dict[str, Any]] = []
    for key in sorted(grouped):
        items = grouped[key]
        first, last = items[0], items[-1]
        high = max(x.get("high", 0.0) for x in items)
        low = min(x.get("low", float("inf")) for x in items)
        volume = sum(x.get("volume", 0) for x in items)
        amount = sum(x.get("amount", 0) for x in items)

        pre_close = (
            merged[-1]["close"]
            if merged
            else first.get("pre_close", first.get("open"))
        )
        item = {
            "date": last.get("date"),
            "code": last.get("code"),
            "name": last.get("name", ""),
            "open": first.get("open"),
            "high": high,
            "low": low,
            "close": last.get("close"),
            "pre_close": pre_close,
            "volume": volume,
            "amount": amount,
        }
        if pre_close:
            item["pct_chg"] = round(
                ((item["close"] - pre_close) / pre_close) * 100, 3
            )
            item["amplitude"] = round(((high - low) / pre_close) * 100, 3)
        for f in (
            "turnover",
            "vol_ratio",
            "pe_ttm",
            "pb",
            "total_mv",
            "float_mv",
            "total_share",
            "float_share",
            "is_st",
        ):
            if f in last:
                item[f] = last[f]
        merged.append(item)
    return merged


def merge_minutes_to_period(
    minute_data: list[dict[str, Any]], frequency: str
) -> list[dict[str, Any]]:
    """1分钟K 聚合成 N分钟K。"""
    if not minute_data:
        return []

    interval = int(frequency[:-1])
    sorted_data = sorted(minute_data, key=lambda x: x.get("date", 0))
    grouped: dict[tuple[int, int, int, int], list[dict[str, Any]]] = defaultdict(list)

    for item in sorted_data:
        try:
            dt = _parse_date_int(item["date"])
        except (KeyError, ValueError):
            continue
        total_minutes = dt.hour * 60 + dt.minute
        group_idx = (total_minutes - 1) // interval
        end_mins = (group_idx + 1) * interval
        key = (dt.year, dt.month, dt.day, end_mins)
        grouped[key].append(item)

    merged: list[dict[str, Any]] = []
    for key in sorted(grouped):
        year, month, day, end_mins = key
        items = grouped[key]
        first, last = items[0], items[-1]
        high = max(x.get("high", 0.0) for x in items)
        low = min(x.get("low", float("inf")) for x in items)
        volume = sum(x.get("volume", 0) for x in items)
        amount = sum(x.get("amount", 0) for x in items)

        end_hour = end_mins // 60
        end_minute = end_mins % 60
        if end_hour >= 24:
            end_hour, end_minute = 23, 59
        aligned = int(
            f"{year:04d}{month:02d}{day:02d}{end_hour:02d}{end_minute:02d}00"
        )

        pre_close = (
            merged[-1]["close"]
            if merged
            else first.get("pre_close", first.get("open"))
        )
        item = {
            "date": aligned,
            "code": last.get("code"),
            "name": last.get("name", ""),
            "open": first.get("open"),
            "high": high,
            "low": low,
            "close": last.get("close"),
            "pre_close": pre_close,
            "volume": volume,
            "amount": amount,
        }
        if pre_close:
            item["pct_chg"] = round(
                ((item["close"] - pre_close) / pre_close) * 100, 3
            )
            item["amplitude"] = round(((high - low) / pre_close) * 100, 3)
        for f in (
            "vol_ratio",
            "pe_ttm",
            "pb",
            "total_mv",
            "float_mv",
            "total_share",
            "float_share",
            "is_st",
        ):
            if f in last:
                item[f] = last[f]
        merged.append(item)
    return merged


def resample(
    records: list[dict[str, Any]], frequency: str
) -> list[dict[str, Any]]:
    if frequency in ("1w", "1M"):
        return merge_to_period(records, frequency)
    if frequency in ("5m", "15m", "30m", "60m"):
        return merge_minutes_to_period(records, frequency)
    return deepcopy(records)
