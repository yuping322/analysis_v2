"""
雪球多周期业绩数据 — IO 层（数据获取与缓存）

拆自 etf.achievement，供 etf/ 和 fund/ 共享。
提供:
  - fetch_batch:    批量抓取并缓存到 parquet
  - load_cached:    从 parquet 加载已缓存的数据
  - parse_rank:     将 "rank/total" 转为百分位
  - extract_yearly_data:  提取年度业绩宽表
  - build_achievement_map:  构建基金代码到业绩数据的映射
"""

from __future__ import annotations

import glob
import os
import time
from datetime import datetime
from typing import Any

import pandas as pd

from analysis_v2.core.config import MARKET_DATA_DIR as _MARKET_DATA_DIR

ACH_CACHE_BASE = str(_MARKET_DATA_DIR / "meta" / "achievement_xq")
_RATE_LIMIT = 0.15


def _rate_sleep():
    time.sleep(_RATE_LIMIT)


def parse_rank(rank_str: Any) -> float | None:
    """将 'rank/total' 转为百分位 (0~1, 越小越好)"""
    if rank_str is None or not isinstance(rank_str, str):
        return None
    try:
        parts = rank_str.strip().split("/")
        if len(parts) != 2:
            return None
        rank, total = int(parts[0]), int(parts[1])
        if total == 0:
            return None
        return rank / total
    except (ValueError, IndexError):
        return None


def fetch_one(code: str) -> pd.DataFrame | None:
    """获取一只基金的雪球多周期业绩"""
    try:
        # 2026-08-10：akshare_adapter.py 按用户指示直接删除，不迁移——
        # 新栈 `data/sources/akshare.py` 目前只实现新浪股票行情，没有
        # 雪球业绩端点。缺失时按下面已有的 "df is None" 分支返回 None，
        # 需要时再补新栈实现。
        from analysis_v2.data.akshare_adapter import (
            get_fund_individual_achievement_xq,
        )
    except ImportError:
        return None

    _rate_sleep()
    df = get_fund_individual_achievement_xq(code)
    if df is None or df.empty:
        return None

    df = df.copy()
    df["fund_code"] = code
    return df


def fetch_batch(
    codes: list[str], batch_size: int = 100, force: bool = False
) -> pd.DataFrame:
    """批量抓取雪球业绩, 支持断点续传"""
    # 过滤为纯数字6位代码（排除OF等无法处理的代码）
    codes = [c for c in codes if isinstance(c, str) and len(c) == 6 and c.isdigit()]
    if not codes:
        print("  无有效代码需要抓取")
        return load_cached()

    cached_codes = _load_cached_index()
    if not force:
        remaining = [c for c in codes if c not in cached_codes]
    else:
        remaining = list(codes)

    if not remaining:
        print(f"  所有 {len(codes)} 只均已缓存, 无需重抓")
        return load_cached()

    print(f"  需要抓取 {len(remaining)}/{len(codes)} 只基金...")
    all_rows = []

    for i, code in enumerate(remaining):
        result = fetch_one(code)
        if result is not None:
            all_rows.append(result)

        if (i + 1) % batch_size == 0 or i == len(remaining) - 1:
            success = len(all_rows)
            fail = (i + 1) - success
            print(
                f"    进度 {i + 1}/{len(remaining)} [✓{success}"
                + (f" ✗{fail}]" if fail else "]")
            )
            if all_rows:
                partial = pd.concat(all_rows, ignore_index=True)
                updated_codes = cached_codes | set(remaining[: i + 1])
                _save_partial(partial, updated_codes)
            else:
                # 即使无数据也保存索引, 避免重复抓取
                updated_codes = cached_codes | set(remaining[: i + 1])
                _save_partial(pd.DataFrame(), updated_codes)

    try:
        final = load_cached()
        if not final.empty and "fund_code" in final.columns:
            print(f"  完成: {len(final)} 条记录, {final['fund_code'].nunique()} 只基金")
        else:
            print("  完成, 但缓存中无有效数据")
    except Exception:
        print(f"  完成: {len(all_rows)} 行新数据 (缓存加载异常)")
    return final


def _load_cached_index() -> set:
    index_path = os.path.join(_latest_cache_dir(), "_index.parquet")
    if not os.path.exists(index_path):
        return set()
    try:
        df = pd.read_parquet(index_path)
        return set(df["fund_code"].tolist())
    except Exception:
        return set()


def _latest_cache_dir() -> str:
    dirs = sorted(glob.glob(os.path.join(ACH_CACHE_BASE, "fetch_date=*")))
    if dirs:
        return dirs[-1]
    today = datetime.now().strftime("%Y-%m-%d")
    path = os.path.join(ACH_CACHE_BASE, f"fetch_date={today}")
    os.makedirs(path, exist_ok=True)
    return path


def _save_partial(rows: pd.DataFrame, fetched_codes: set):
    if rows.empty or len(rows) == 0:
        # 无数据: 只保存索引, 避免重复抓取
        path = _latest_cache_dir()
        idx_df = pd.DataFrame({"fund_code": list(fetched_codes)})
        idx_df.to_parquet(os.path.join(path, "_index.parquet"), index=False)
        return
    path = _latest_cache_dir()
    data_path = os.path.join(path, "data.parquet")
    if os.path.exists(data_path):
        existing = pd.read_parquet(data_path)
        combined = pd.concat([existing, rows], ignore_index=True)
        combined = combined.drop_duplicates(subset=["fund_code", "周期", "业绩类型"])
    else:
        combined = rows
    combined.to_parquet(data_path, index=False)
    idx_df = pd.DataFrame({"fund_code": list(fetched_codes)})
    idx_df.to_parquet(os.path.join(path, "_index.parquet"), index=False)


def load_cached(date_str: str | None = None) -> pd.DataFrame:
    """从缓存加载雪球业绩数据"""
    if date_str:
        path = os.path.join(ACH_CACHE_BASE, f"fetch_date={date_str}")
    else:
        path = _latest_cache_dir()
    data_path = os.path.join(path, "data.parquet")
    if not os.path.exists(data_path):
        return pd.DataFrame(
            columns=[
                "fund_code",
                "业绩类型",
                "周期",
                "本产品区间收益",
                "本产品最大回撤",
                "周期收益同类排名",
            ]
        )
    df = pd.read_parquet(data_path)
    df["周期"] = df["周期"].astype(str)
    return df


def extract_yearly_data(
    df: pd.DataFrame, target_codes: list[str] | None = None
) -> pd.DataFrame:
    """提取年度业绩宽表: fund_code | ret_2023 | ret_2024 | ret_2025 | rank_均值 | ..."""
    records = df[df["业绩类型"] == "年度业绩"].copy()
    if target_codes:
        records = records[records["fund_code"].isin(target_codes)]
    if records.empty:
        return pd.DataFrame()

    records["rank_pct"] = records["周期收益同类排名"].apply(parse_rank)

    ret_pivot = records.pivot_table(
        index="fund_code", columns="周期", values="本产品区间收益", aggfunc="first"
    ).reset_index()
    ret_pivot.columns = [
        f"ret_{c}" if c != "fund_code" else c for c in ret_pivot.columns
    ]

    rank_pivot = records.pivot_table(
        index="fund_code", columns="周期", values="rank_pct", aggfunc="first"
    ).reset_index()
    rank_pivot.columns = [
        f"rank_{c}" if c != "fund_code" else c for c in rank_pivot.columns
    ]

    merged = ret_pivot.merge(rank_pivot, on="fund_code", how="outer")

    rank_cols = [
        c
        for c in merged.columns
        if c.startswith("rank_") and c not in ("rank_成立以来",)
    ]
    if len(rank_cols) >= 2:
        merged["rank_mean"] = merged[rank_cols].mean(axis=1, skipna=True)
        merged["rank_std"] = merged[rank_cols].std(axis=1, skipna=True)
        merged["rank_n_years"] = merged[rank_cols].notna().sum(axis=1)

    return merged


def build_achievement_map(df: pd.DataFrame) -> dict:
    """
    构建 {fund_code: pd.Series} 的映射, 每行包含所选指标

    Series fields:
      ret_2025, ret_2024, ret_2023, ret_今年以来
      rank_2025, rank_2024, rank_2023, rank_今年以来
      rank_mean, rank_std, rank_n_years
    """
    yearly = extract_yearly_data(df)
    if yearly.empty:
        return {}

    # 用 fund_code 做索引, 每行转 Series
    yearly = yearly.set_index("fund_code")
    result = {}
    for code in yearly.index:
        result[code] = yearly.loc[code]
    return result
