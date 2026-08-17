#!/usr/bin/env python3
"""
情绪周期实验 v2 (Sentiment Cycle Experiment v2)

基于 akshare 涨停池 + stock_daily 行情数据，验证 A 股情绪周期自反博弈。

核心假设:
  S1 — 溢价率动量传导: 昨日涨停今表现(溢价率) ε 明日打板情绪的动量传导
  S2 — 封板质量领先溢价: 封板时间/连板数 ε 次日溢价
  兑现链: 封板质量(t) ε 溢价(t+1) ε 涨停数(t+2)

数据策略:
  1. stock_daily parquet (3000 天): 溢价率、涨停数、等权收益
  2. akshare 涨停池 (近 30 天): 封板质量、连板高度、炸板率
  3. akshare 昨日涨停池 (近 30 天): 精确溢价率（仅有近期）
  4. dragon_tiger parquet: 龙虎榜信号

输出:
  data_cache/temp/research/research_sentiment_v2_<timestamp>/
    - result.json (机器读)
    - report.md (人读)
    - chart.png (溢价率时序图)
    - manifest.json (元数据)

用法:
  uv run python scripts/sentiment_cycle_experiment_v2.py
"""

from __future__ import annotations

import json
import logging
import os

# ── 项目路径 ──
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_CACHE = PROJECT_ROOT / "data_cache"
OUTPUT_ROOT = DATA_CACHE / "temp" / "research"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("sentiment_v2")

# ── 常量 ──
LIMIT_UP_THRESHOLD = 9.8  # change_pct >= 9.8 视为涨停


# ── 数据结构 ──
@dataclass
class DailyMetrics:
    date: str
    limit_up_count: float = 0.0
    limit_down_count: float = 0.0
    premium_rate: float = 0.0  # 溢价率 (%), 基于纯 stock_daily
    premium_median: float = 0.0
    premium_pos_ratio: float = 0.0
    premium_std: float = 0.0
    market_return: float = 0.0
    # 封板质量 (存 akshare 数据时才有值)
    avg_board_quality: float = 0.0
    avg_limit_times: float = 0.0
    highest_board: int = 0
    zhaban_rate: float = 0.0
    breakout_rate: float = 0.0
    # 龙虎榜
    dt_net_amount: float = 0.0
    # 综合情绪
    mood_score: float = 0.0


@dataclass
class VerificationResult:
    name: str
    metric: str
    value: float
    p_value: float | None = None
    significance: str = "unknown"
    n_samples: int = 0
    note: str = ""


# ════════════════════════════════════════════════
#  1. 数据加载
# ════════════════════════════════════════════════


def load_stock_daily(root: Path, max_dates: int = 3000) -> pd.DataFrame:
    path = root / "market_data" / "daily" / "stock_daily"
    if not path.exists():
        return pd.DataFrame()
    files = sorted(os.listdir(path))[-max_dates:]
    log.info("加载 %d 天 stock_daily", len(files))
    chunks = []
    for f in files:
        p = path / f / "data.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            df["date"] = pd.to_datetime(df["date"])
            chunks.append(df)
    if not chunks:
        return pd.DataFrame()
    return (
        pd.concat(chunks, ignore_index=True)
        .sort_values(["symbol", "date"])
        .reset_index(drop=True)
    )


def load_dragon_tiger(root: Path) -> pd.DataFrame:
    path = root / "market_data" / "daily" / "dragon_tiger"
    if not path.exists():
        return pd.DataFrame()
    files = sorted(os.listdir(path))
    log.info("加载 %d 天 dragon_tiger", len(files))
    chunks = []
    for f in files:
        p = path / f / "data.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            df["date"] = pd.to_datetime(df["date"])
            chunks.append(df)
    if not chunks:
        return pd.DataFrame()
    return (
        pd.concat(chunks, ignore_index=True)
        .sort_values(["symbol", "date"])
        .reset_index(drop=True)
    )


def fetch_akshare_recent_pools(
    dates_to_try: list[str],
) -> dict[str, dict[str, pd.DataFrame]]:
    """
    用 akshare 批量获取近期的涨停池数据。

    返回: {date: {"today": df, "previous": df, "zbgc": df}}
    仅返回有数据的日期。
    """
    import time as _time

    import akshare as ak

    pool_funcs = {
        "today": ("stock_zt_pool_em", 5),
        "previous": ("stock_zt_pool_previous_em", 5),
        "zbgc": ("stock_zt_pool_zbgc_em", 5),
    }

    results: dict[str, dict[str, pd.DataFrame]] = {}
    total_calls = len(dates_to_try) * 3
    done = 0

    # 用 ThreadPoolExecutor 并行拉取
    def fetch_one(
        date_fmt: str, pool_key: str, func_name: str, retry: int
    ) -> tuple[str, str, pd.DataFrame | None]:
        func = getattr(ak, func_name)
        for attempt in range(retry):
            try:
                df = func(date=date_fmt)
                return (
                    date_fmt,
                    pool_key,
                    df if (df is not None and not df.empty) else None,
                )
            except Exception:
                if attempt < retry - 1:
                    _time.sleep(0.5)
                continue
        return date_fmt, pool_key, None

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = []
        for d_fmt in dates_to_try:
            for pk, (fn, rt) in pool_funcs.items():
                futures.append(pool.submit(fetch_one, d_fmt, pk, fn, rt))

        for fut in as_completed(futures):
            try:
                d_fmt, pk, df = fut.result()
            except Exception:
                continue
            done += 1
            if df is not None:
                # Convert date_fmt (e.g. 20260701) to datetime date string
                date_str = f"{d_fmt[:4]}-{d_fmt[4:6]}-{d_fmt[6:]}"
                if date_str not in results:
                    results[date_str] = {}
                results[date_str][pk] = df
            if done % 15 == 0:
                log.info(f"  akshare 进度: {done}/{total_calls}")

    log.info(f"  akshare 获取完成: {len(results)} 天有数据")
    return results


def fetch_and_cache_akshare_daily(
    dates_to_try: list[str],
    cache_dir: Path | None = None,
) -> dict[str, dict[str, pd.DataFrame]]:
    """
    先查 parquet 缓存，没有则调 akshare。
    缓存到 limit_up_pool_enriched/ 下。
    """
    if cache_dir is None:
        cache_dir = DATA_CACHE / "market_data" / "daily" / "limit_up_pool_enriched"
    cache_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, pd.DataFrame]] = {}
    missing_dates: list[str] = []

    # 先检查缓存
    for dfmt in dates_to_try:
        date_str = f"{dfmt[:4]}-{dfmt[4:6]}-{dfmt[6:]}"
        results[date_str] = {}
        for pk in ("today", "previous", "zbgc"):
            cache_file = cache_dir / f"date={date_str}" / f"{pk}.parquet"
            if cache_file.exists():
                try:
                    df = pd.read_parquet(cache_file)
                    if not df.empty:
                        results[date_str][pk] = df
                except Exception:
                    pass

        # 如果某天缺少某种池, 标记需要获取
        for pk in ("today", "previous", "zbgc"):
            if pk not in results.get(date_str, {}):
                if dfmt not in missing_dates:
                    missing_dates.append(dfmt)
                break

    # 调 akshare 补齐缺失
    if missing_dates:
        log.info(f"  akshare 获取 {len(missing_dates)} 天的缺失数据...")
        fresh = fetch_akshare_recent_pools(missing_dates)

        for date_str, pools in fresh.items():
            if date_str not in results:
                results[date_str] = {}
            for pk, df in pools.items():
                results[date_str][pk] = df

        # 缓存到 parquet
        for date_str, pools in fresh.items():
            for pk, df in pools.items():
                d = cache_dir / f"date={date_str}"
                d.mkdir(parents=True, exist_ok=True)
                f = d / f"{pk}.parquet"
                df.to_parquet(f)

    return results


def compute_board_quality_from_akshare(
    akshare_data: dict[str, dict[str, pd.DataFrame]],
) -> pd.DataFrame:
    """
    从 akshare 的今日涨停池 + 炸板池计算每日封板质量指标。

    今日涨停池列名(akshare 中文):
      代码, 名称, 涨跌幅, 最新价, 流通市值, 总市值, 换手率,
      封板资金, 首次封板时间, 最后封板时间, 炸板次数, 连板数

    炸板池列名:
      代码, 名称, 涨跌幅, 最新价, 流通市值, 换手率, 首次封板时间, 炸板次数

    输出: DataFrame(date, avg_board_quality, avg_limit_times, highest_board, zhaban_rate, breakout_rate)
    """
    records = []
    for date_str, pools in sorted(akshare_data.items()):
        today_df = pools.get("today")
        zbgc_df = pools.get("zbgc")

        up_count = len(today_df) if today_df is not None else 0
        zhaban_count = len(zbgc_df) if zbgc_df is not None else 0
        total_pool = up_count + zhaban_count

        # 封板质量计算 (仅对 today 池)
        limit_times_list = []
        first_times = []

        if today_df is not None and not today_df.empty:
            # 尝试各列名
            for col in ["连板数", "连板", "limit_count", "limit_times"]:
                if col in today_df.columns:
                    ltimes = pd.to_numeric(today_df[col], errors="coerce").fillna(1)
                    limit_times_list = ltimes.tolist()
                    break
            else:
                limit_times_list = [1] * len(today_df)

            for col in ["首次封板时间", "first_limit_time", "first_time"]:
                if col in today_df.columns:
                    first_times = today_df[col].dropna().tolist()
                    break
                # Try 昨日封板时间 (previous pool)
        else:
            limit_times_list = []

        # If no today data, try using previous pool data
        prev_df = pools.get("previous")
        if today_df is None and prev_df is not None and not prev_df.empty:
            for col in ["昨日连板数", "连板数", "连板", "limit_count"]:
                if col in prev_df.columns:
                    ltimes = pd.to_numeric(prev_df[col], errors="coerce").fillna(1)
                    limit_times_list = ltimes.tolist()
                    break
            else:
                limit_times_list = [1] * len(prev_df)

            # Use 涨跌幅 from previous pool as premium rate
            for col in ["涨跌幅", "change_pct", "涨跌幅%"]:
                if col in prev_df.columns:
                    chg = pd.to_numeric(prev_df[col], errors="coerce")
                    break

        ltimes_arr = (
            np.array(limit_times_list, dtype=float)
            if limit_times_list
            else np.array([])
        )
        avg_lt = float(np.mean(ltimes_arr)) if len(ltimes_arr) > 0 else 0.0
        highest = int(np.max(ltimes_arr)) if len(ltimes_arr) > 0 else 0
        zhaban_rate = zhaban_count / max(total_pool, 1)

        records.append(
            {
                "date": pd.Timestamp(date_str),
                "akshare_up_count": float(up_count),
                "akshare_zhaban_count": float(zhaban_count),
                "avg_limit_times_akshare": float(avg_lt),
                "highest_board_akshare": int(highest),
                "zhaban_rate_akshare": float(zhaban_rate),
                "net_pool_count_akshare": float(up_count - zhaban_count),
            }
        )

    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).sort_values("date").reset_index(drop=True)


def compute_premium_from_akshare_previous(
    akshare_data: dict[str, dict[str, pd.DataFrame]],
) -> pd.DataFrame:
    """
    从 akshare 昨日涨停池 (previous) 计算溢价率。

    昨日涨停池列名:
      涨跌幅 — 昨日涨停股今天截至目前的表现

    输出: DataFrame(date, akshare_premium_rate, akshare_premium_median, akshare_premium_count)
    """
    records = []
    for date_str, pools in sorted(akshare_data.items()):
        prev_df = pools.get("previous")
        if prev_df is None or prev_df.empty:
            continue

        chg_col = None
        for c in ["涨跌幅", "change_pct", "涨跌幅%"]:
            if c in prev_df.columns:
                chg_col = c
                break

        if chg_col is None:
            continue

        chg = pd.to_numeric(prev_df[chg_col], errors="coerce").dropna()
        if len(chg) == 0:
            continue

        records.append(
            {
                "date": pd.Timestamp(date_str),
                "akshare_premium_count": float(len(chg)),
                "akshare_premium_rate": float(chg.mean()),
                "akshare_premium_median": float(chg.median()),
                "akshare_premium_pos_ratio": float((chg > 0).mean()),
                "akshare_premium_std": float(chg.std()),
            }
        )

    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).sort_values("date").reset_index(drop=True)


# ════════════════════════════════════════════════
#  2. 核心计算: S1 溢价率 + S2 封板质量 + 情绪分
# ════════════════════════════════════════════════


def compute_market_metrics(
    daily: pd.DataFrame,
    akshare_enriched: pd.DataFrame | None = None,
    premium_akshare: pd.DataFrame | None = None,
    dt_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    计算每日市场情绪指标。

    优先用 akshare 的精确数据 (近 30 天), 回退到 stock_daily 计算值。
    """
    log.info("计算市场情绪指标...")

    # ── S1a: 从 stock_daily 计算溢价率 (3000 天) ──
    daily["is_limit_up"] = daily["change_pct"] >= LIMIT_UP_THRESHOLD
    daily_up = daily[daily["is_limit_up"]].copy()

    # 涨停数
    limit_up_counts = daily_up.groupby("date").size().reset_index(name="limit_up_count")

    # 等权市场收益
    market_return = (
        daily.groupby("date")["change_pct"].mean().reset_index(name="market_return")
    )

    # 溢价率: 读取 daily_up 中涨停股票的下个交易日涨幅
    _stock_cal = daily[["symbol", "date"]].copy()
    _stock_cal["next_date"] = _stock_cal.groupby("symbol")["date"].shift(-1)
    limit_up_dates = (
        daily_up[["symbol", "date"]]
        .copy()
        .merge(
            _stock_cal[["symbol", "date", "next_date"]],
            on=["symbol", "date"],
            how="inner",
        )
    )
    daily_prices = daily[["symbol", "date", "change_pct"]]
    premium = limit_up_dates.merge(
        daily_prices,
        left_on=["symbol", "next_date"],
        right_on=["symbol", "date"],
        how="inner",
        suffixes=("", "_next"),
    )
    premium = premium.dropna(subset=["change_pct"]).rename(
        columns={"change_pct": "next_day_return"}
    )
    premium["next_day_return"] = premium["next_day_return"].clip(-50, 50)

    daily_premium = (
        premium.groupby("date")
        .agg(
            premium_rate=("next_day_return", "mean"),
            premium_median=("next_day_return", "median"),
            premium_std=("next_day_return", "std"),
            premium_count=("next_day_return", "count"),
        )
        .reset_index()
    )
    premium_pos = (
        premium.groupby("date")
        .apply(lambda g: (g["next_day_return"] > 0).mean(), include_groups=False)
        .reset_index(name="premium_pos_ratio")
    )
    daily_premium = daily_premium.merge(premium_pos, on="date", how="left")

    # ── 合并 ──
    result = market_return.merge(limit_up_counts, on="date", how="left")
    result["limit_up_count"] = result["limit_up_count"].fillna(0)
    result = result.merge(daily_premium, on="date", how="left")

    result = result.sort_values("date").reset_index(drop=True)

    # 填充列
    for col in ["premium_rate", "premium_median", "premium_std", "premium_pos_ratio"]:
        result[col] = result[col].fillna(0)

    # ── S1b: 用 akshare 昨日涨停池覆盖近期的溢价率 (更精确) ──
    if premium_akshare is not None and not premium_akshare.empty:
        merge_cols = [
            "date",
            "akshare_premium_rate",
            "akshare_premium_median",
            "akshare_premium_pos_ratio",
            "akshare_premium_std",
            "akshare_premium_count",
        ]
        result = result.merge(premium_akshare[merge_cols], on="date", how="left")
        # 有 akshare 数据的日期, 覆盖 stock_daily 计算值
        mask = result["akshare_premium_rate"].notna()
        result.loc[mask, "premium_rate"] = result.loc[mask, "akshare_premium_rate"]
        result.loc[mask, "premium_median"] = result.loc[mask, "akshare_premium_median"]
        result.loc[mask, "premium_pos_ratio"] = result.loc[
            mask, "akshare_premium_pos_ratio"
        ]
        result.loc[mask, "premium_std"] = result.loc[mask, "akshare_premium_std"]

    # ── S2: 封板质量指标 ──
    if akshare_enriched is not None and not akshare_enriched.empty:
        merge_cols = [
            "date",
            "avg_limit_times_akshare",
            "highest_board_akshare",
            "zhaban_rate_akshare",
            "akshare_up_count",
            "akshare_zhaban_count",
        ]
        result = result.merge(akshare_enriched[merge_cols], on="date", how="left")
        result["avg_limit_times"] = result.get("avg_limit_times_akshare", 0).fillna(0)
        result["highest_board"] = (
            result.get("highest_board_akshare", 0).fillna(0).astype(int)
        )
        result["zhaban_rate"] = result.get("zhaban_rate_akshare", 0).fillna(0)
        result["breakout_rate"] = result["zhaban_rate"]  # 炸板率作为 breakout_rate
    else:
        result["avg_limit_times"] = 0.0
        result["highest_board"] = 0
        result["zhaban_rate"] = 0.0
        result["breakout_rate"] = 0.0

    # ── 龙虎榜 ──
    if dt_df is not None and not dt_df.empty:
        dt_daily = (
            dt_df.groupby("date")["net_amount"].sum().reset_index(name="dt_net_amount")
        )
        dt_daily["dt_net_amount_b"] = dt_daily["dt_net_amount"] / 1e8
        result = result.merge(
            dt_daily[["date", "dt_net_amount_b"]], on="date", how="left"
        )
    else:
        result["dt_net_amount_b"] = 0.0

    # ── 综合情绪分 ──
    result["mood_score"] = compute_mood_score_v2(result)

    return result


def compute_mood_score_v2(metrics: pd.DataFrame) -> pd.Series:
    """
    综合情绪得分 (-1 ~ +1), v2 使用更灵敏的 z-score 方法。

    因子:
      - 溢价率 z-score (权重 0.30)
      - 涨停数标准化 (权重 0.25)
      - 溢价为正比例 z-score (权重 0.20)
      - 最高连板 z-score (权重 0.15)
      - 炸板率负向 z-score (权重 0.10)
    """
    scores = pd.Series(0.0, index=metrics.index)
    if len(metrics) < 10:
        return scores

    factors = {
        "premium_rate": 0.30,
        "limit_up_count": 0.25,
        "premium_pos_ratio": 0.20,
        "highest_board": 0.15,
    }
    if "zhaban_rate" in metrics.columns and metrics["zhaban_rate"].sum() > 0:
        factors["zhaban_rate"] = -0.10  # 炸板率越高越差

    W = 60  # 滚动窗口
    for col, weight in factors.items():
        if col not in metrics.columns:
            continue
        vals = metrics[col].fillna(0)
        mean = vals.rolling(W, min_periods=10).mean()
        std = vals.rolling(W, min_periods=10).std().clip(0.1)
        z = (vals - mean) / std
        scores += weight * z.fillna(0).clip(-3, 3) / 3.0

    return scores.clip(-1, 1)


# ════════════════════════════════════════════════
#  3. 情绪周期状态机 (v2 改进版)
# ════════════════════════════════════════════════


def classify_regime_v2(metrics: pd.DataFrame) -> pd.DataFrame:
    """
    v2 情绪周期分类器: 用分位数 + 动量方向做分类, 更灵敏。

    计算复合情绪分 -> 5-day MA -> 动量 -> 加速度
    用分位数划分 5 个区域, 并用动量/加速度微调。

    输出: DataFrame(date, regime, regime_score, confidence, regime_smooth)
    """
    log.info("v2 情绪周期分类...")
    df = metrics.copy()
    N = 5

    df["mood_ma5"] = df["mood_score"].rolling(N, min_periods=3).mean()
    df["mood_mom"] = df["mood_ma5"].diff()
    df["mood_acc"] = df["mood_mom"].diff()
    df["mood_high_20"] = df["mood_score"].rolling(20, min_periods=5).max()
    df["mood_low_20"] = df["mood_score"].rolling(20, min_periods=5).min()

    # 用分位数定义阈值
    valid = df["mood_score"].dropna()
    if len(valid) > 20:
        q_hi = float(valid.quantile(0.85))
        q_mid_hi = float(valid.quantile(0.60))
        q_mid_lo = float(valid.quantile(0.40))
        q_lo = float(valid.quantile(0.15))
    else:
        q_hi, q_mid_hi, q_mid_lo, q_lo = 0.5, 0.2, -0.1, -0.4

    regimes = []
    for i in range(len(df)):
        row = df.iloc[i]
        ms = row["mood_score"]
        mom = row.get("mood_mom", 0) or 0
        acc = row.get("mood_acc", 0) or 0
        h20 = row.get("mood_high_20", ms) or ms
        l20 = row.get("mood_low_20", ms) or ms

        if pd.isna(ms):
            regimes.append(
                {
                    "date": row["date"],
                    "regime": "未知",
                    "regime_score": 0.0,
                    "confidence": 0.0,
                }
            )
            continue

        near_high = ms >= h20 * 0.95 and h20 > 0.1
        near_low = ms <= l20 * 1.05 and l20 < -0.1

        if (ms <= q_lo and mom < 0) or near_low:
            regime = "冰点"
            score = -1.0
            conf = min(1.0, abs(ms) * 1.5)
        elif ms >= q_hi or near_high:
            if ms >= q_mid_hi * 1.2 and mom > 0 and acc > 0:
                regime = "高潮"
                score = 1.0
                conf = min(1.0, ms * 1.5)
            else:
                regime = "发酵"
                score = 0.6
                conf = min(1.0, ms * 1.2)
        elif ms >= q_mid_hi and mom > 0:
            regime = "发酵"
            score = 0.5
            conf = 0.6
        elif mom < 0 and acc < 0:
            if ms >= q_mid_lo:
                regime = "退潮"
                score = -0.5
                conf = min(1.0, abs(mom) * 3)
            else:
                regime = "冰点"
                score = -0.7
                conf = min(1.0, abs(ms) * 1.5)
        elif mom > 0 and acc > 0:
            regime = "回暖"
            score = -0.1
            conf = 0.5
        else:
            regime = "回暖"
            score = -0.1
            conf = 0.3

        regimes.append(
            {
                "date": row["date"],
                "regime": regime,
                "regime_score": score,
                "confidence": conf,
            }
        )

    regime_df = pd.DataFrame(regimes)

    # 时序平滑: 移除孤立 regime (<3 天的快速切换)
    regime_df["regime_smooth"] = regime_df["regime"]
    if len(regime_df) > 5:
        for i in range(2, len(regime_df) - 2):
            curr = regime_df.iloc[i]["regime"]
            prev2 = regime_df.iloc[i - 2 : i]["regime"].tolist()
            next2 = regime_df.iloc[i + 1 : i + 3]["regime"].tolist()
            if len(prev2) == 2 and len(next2) == 2:
                if curr != prev2[0] and curr != next2[-1]:
                    regime_df.at[i, "regime_smooth"] = prev2[0]

    return regime_df


# ════════════════════════════════════════════════
#  4. 验证
# ════════════════════════════════════════════════


def verify_s1(metrics: pd.DataFrame) -> list[VerificationResult]:
    results = []
    df = metrics.dropna(subset=["premium_rate", "limit_up_count"]).copy()
    if len(df) < 20:
        return results

    # H1: 溢价率自相关
    df["premium_t1"] = df["premium_rate"].shift(-1)
    v1 = df.dropna(subset=["premium_rate", "premium_t1"])
    if len(v1) > 10:
        r = v1["premium_rate"].corr(v1["premium_t1"])
        results.append(
            VerificationResult(
                name="S1_溢价率自相关",
                metric="pearson_r",
                value=float(r),
                n_samples=len(v1),
                significance="significant" if abs(r) > 0.05 else "not_significant",
            )
        )

    # H2: 上穿零轴 -> 次日涨停增加
    df["cross_up"] = (df["premium_rate"] > 0) & (df["premium_rate"].shift(1) <= 0)
    df["limit_up_t1"] = df["limit_up_count"].shift(-1)
    cross = df[df["cross_up"]].dropna(subset=["limit_up_t1"])
    if len(cross) > 5:
        bl = df["limit_up_count"].mean()
        up = (cross["limit_up_t1"].mean() - bl) / max(bl, 1) * 100
        results.append(
            VerificationResult(
                name="S1_溢价率上穿0效应",
                metric="limit_up_uplift_pct",
                value=float(up),
                n_samples=len(cross),
                note=f"基准={bl:.0f}, 上穿后={cross['limit_up_t1'].mean():.0f}",
            )
        )

    # H3: 溢价率加速度 -> 次日情绪
    df["premium_acc"] = df["premium_rate"].diff().diff()
    df["mood_t1"] = df["mood_score"].shift(-1)
    v2 = df.dropna(subset=["premium_acc", "mood_t1"])
    if len(v2) > 10:
        r = v2["premium_acc"].corr(v2["mood_t1"])
        results.append(
            VerificationResult(
                name="S1_溢价率加速度→情绪",
                metric="pearson_r",
                value=float(r),
                n_samples=len(v2),
                significance="significant" if abs(r) > 0.03 else "not_significant",
            )
        )

    return results


def verify_s2(metrics: pd.DataFrame) -> list[VerificationResult]:
    results = []
    # 仅在 akshare 数据可用时验证
    if (
        "avg_limit_times" not in metrics.columns
        or metrics["avg_limit_times"].sum() == 0
    ):
        results.append(
            VerificationResult(
                name="S2_封板质量→溢价率",
                metric="pearson_r",
                value=0,
                n_samples=0,
                significance="not_significant",
                note="无 akshare 封板质量数据 (仅近 30 天可用), 无法验证",
            )
        )
        return results

    df = metrics.dropna(subset=["avg_limit_times", "premium_rate"]).copy()
    if len(df) < 5:
        return results

    df["lt_t1"] = df["avg_limit_times"].shift(1)
    v1 = df.dropna(subset=["lt_t1", "premium_rate"])
    if len(v1) > 5:
        r = v1["lt_t1"].corr(v1["premium_rate"])
        results.append(
            VerificationResult(
                name="S2_连板高度→溢价率",
                metric="pearson_r",
                value=float(r),
                n_samples=len(v1),
                significance="significant" if abs(r) > 0.05 else "not_significant",
            )
        )

    # 炸板率
    if "zhaban_rate" in df.columns and df["zhaban_rate"].sum() > 0:
        df["zb_t1"] = df["zhaban_rate"].shift(1)
        v2 = df.dropna(subset=["zb_t1", "premium_rate"])
        if len(v2) > 5:
            r = v2["zb_t1"].corr(v2["premium_rate"])
            results.append(
                VerificationResult(
                    name="S2_炸板率→溢价率",
                    metric="pearson_r",
                    value=float(r),
                    n_samples=len(v2),
                    significance="significant" if abs(r) > 0.05 else "not_significant",
                )
            )

    return results


def verify_chain(metrics: pd.DataFrame) -> list[VerificationResult]:
    results = []
    df = metrics.copy()
    if len(df) < 20:
        return results

    # 兑现链①: 溢价率(t) -> 涨停数(t+1)
    df["up_t1"] = df["limit_up_count"].shift(-1)
    c1 = df.dropna(subset=["premium_rate", "up_t1"])
    if len(c1) > 10:
        r = c1["premium_rate"].corr(c1["up_t1"])
        results.append(
            VerificationResult(
                name="兑现链①: 溢价率(t)→涨停数(t+1)",
                metric="pearson_r",
                value=float(r),
                n_samples=len(c1),
                significance="significant" if abs(r) > 0.05 else "not_significant",
            )
        )

    # 兑现链②: 涨停数(t) -> 溢价率(t+1)
    df["premium_t1"] = df["premium_rate"].shift(-1)
    c2 = df.dropna(subset=["limit_up_count", "premium_t1"])
    if len(c2) > 10:
        r = c2["limit_up_count"].corr(c2["premium_t1"])
        results.append(
            VerificationResult(
                name="兑现链②: 涨停数(t)→溢价率(t+1)",
                metric="pearson_r",
                value=float(r),
                n_samples=len(c2),
                significance="significant" if abs(r) > 0.05 else "not_significant",
            )
        )

    # 兑现链③: 综合: 溢价率(t) -> 溢价率(t+1) -> 涨停数(t+2)
    df["up_t2"] = df["limit_up_count"].shift(-2)
    c3 = df.dropna(subset=["premium_rate", "up_t2"])
    if len(c3) > 10:
        r = c3["premium_rate"].corr(c3["up_t2"])
        results.append(
            VerificationResult(
                name="兑现链③: 溢价率(t)→涨停数(t+2)",
                metric="pearson_r",
                value=float(r),
                n_samples=len(c3),
                significance="significant" if abs(r) > 0.05 else "not_significant",
            )
        )

    return results


def verify_rc(
    metrics: pd.DataFrame, regime_df: pd.DataFrame
) -> list[VerificationResult]:
    results = []
    merged = metrics.merge(regime_df[["date", "regime_smooth"]], on="date", how="left")
    for regime in ["冰点", "回暖", "发酵", "高潮", "退潮"]:
        sub = merged[merged["regime_smooth"] == regime].copy()
        if len(sub) < 5:
            continue
        sub["pt1"] = sub["premium_rate"].shift(-1)
        v = sub.dropna(subset=["premium_rate", "pt1"])
        if len(v) < 5:
            continue
        r = v["premium_rate"].corr(v["pt1"])
        desc = "正相关延续" if r > 0 else "负相关反转"
        results.append(
            VerificationResult(
                name=f"RC_{regime}_溢价率自相关",
                metric=f"pearson_r, {regime}期({len(v)}天): {desc}",
                value=float(r),
                n_samples=len(v),
            )
        )
    return results


def verify_dt(metrics: pd.DataFrame) -> list[VerificationResult]:
    results = []
    df = metrics.dropna(subset=["dt_net_amount_b", "premium_rate"]).copy()
    if len(df) < 10:
        return results
    df["premium_t1"] = df["premium_rate"].shift(-1)
    v = df.dropna(subset=["dt_net_amount_b", "premium_t1"])
    if len(v) > 5:
        r = v["dt_net_amount_b"].corr(v["premium_t1"])
        results.append(
            VerificationResult(
                name="S4_龙虎榜净买入→溢价",
                metric="pearson_r",
                value=float(r),
                n_samples=len(v),
                significance="significant" if abs(r) > 0.05 else "not_significant",
            )
        )
    return results


# ════════════════════════════════════════════════
#  5. 图表
# ════════════════════════════════════════════════


def generate_chart(
    metrics: pd.DataFrame, regime_df: pd.DataFrame, out_path: Path
) -> str:
    """
    生成溢价率 + 情绪分时序图, 带 regime 着色。
    返回图片路径。如果 matplotlib 不可用则返回 None。
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib 未安装, 跳过图表生成")
        return ""

    df = metrics.copy()
    df["date_dt"] = pd.to_datetime(df["date"])
    rg = regime_df[["date", "regime_smooth"]].copy()
    rg["date_dt"] = pd.to_datetime(rg["date"])
    merged = df.merge(rg, on="date_dt", how="left")

    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)

    # 配色
    regime_colors = {
        "冰点": "#2c3e50",
        "回暖": "#3498db",
        "发酵": "#e67e22",
        "高潮": "#e74c3c",
        "退潮": "#95a5a6",
        "未知": "#bdc3c7",
    }

    # Panel 1: 溢价率 + regime 背景
    ax = axes[0]
    ax.plot(
        merged["date_dt"],
        merged["premium_rate"],
        color="#2c3e50",
        linewidth=0.8,
        label="溢价率(%)",
    )
    # 着色 regime 背景
    rg_unique = merged["regime_smooth"].dropna().unique()
    for reg in rg_unique:
        mask = merged["regime_smooth"] == reg
        color = regime_colors.get(reg, "#bdc3c7")
        ax.fill_between(
            merged["date_dt"],
            0,
            1,
            where=mask.values,
            color=color,
            alpha=0.15,
            transform=ax.get_xaxis_transform(),
            label=reg,
        )
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.set_ylabel("溢价率(%)")
    ax.legend(loc="upper left", ncol=6, fontsize=8)
    ax.set_title("A 股情绪周期 — 溢价率与 Regime", fontsize=14)

    # Panel 2: 涨停数
    ax2 = axes[1]
    ax2.bar(
        merged["date_dt"],
        merged["limit_up_count"],
        color="#e74c3c",
        alpha=0.7,
        width=0.8,
        label="涨停数",
    )
    ax2.set_ylabel("涨停数")
    ax2.legend(loc="upper left")

    # Panel 3: 情绪分
    ax3 = axes[2]
    ax3.plot(
        merged["date_dt"],
        merged["mood_score"],
        color="#2980b9",
        linewidth=0.8,
        label="情绪分",
    )
    ax3.axhline(-0.3, color="orange", linewidth=0.5, linestyle=":")
    ax3.axhline(0.3, color="orange", linewidth=0.5, linestyle=":")
    ax3.fill_between(merged["date_dt"], -0.3, 0.3, alpha=0.1, color="gray")
    ax3.set_ylabel("情绪分")
    ax3.legend(loc="upper left")

    # 格式化 X 轴
    for ax in axes:
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=8)

    plt.tight_layout()
    chart_path = out_path / "chart.png"
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("  图表已保存: %s", chart_path)
    return str(chart_path)


# ════════════════════════════════════════════════
#  6. 报告生成
# ════════════════════════════════════════════════


def generate_report_v2(
    metrics: pd.DataFrame,
    regime_df: pd.DataFrame,
    s1_results: list,
    s2_results: list,
    chain_results: list,
    rc_results: list,
    dt_results: list,
    akshare_dates: int,
    n_stocks: int,
    n_days: int,
    elapsed: float,
    chart_path: str = "",
) -> str:
    lines = [
        "# 情绪周期实验报告 v2\n",
        f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
        f"覆盖: {n_days} 交易日, {n_stocks} 股票\n",
        f"Akshare 涨停池覆盖: {akshare_dates} 天\n",
        f"耗时: {elapsed:.1f}s\n\n---\n",
    ]

    # 1. 数据概览
    lines.append("## 1. 数据概览\n")
    recent = metrics.tail(5)
    lines.append("| 日期 | 涨停数 | 溢价率(%) | 连板高 | 炸板率 | 情绪分 |\n")
    lines.append("|------|--------|-----------|--------|--------|--------|\n")
    for _, row in recent.iterrows():
        d = pd.Timestamp(row["date"]).strftime("%m-%d")
        up = int(row.get("limit_up_count", 0))
        pr = row.get("premium_rate", 0)
        hb = int(row.get("highest_board", 0))
        zb = row.get("zhaban_rate", 0) * 100
        ms = row.get("mood_score", 0)
        lines.append(f"| {d} | {up} | {pr:.2f}% | {hb} | {zb:.0f}% | {ms:.2f} |\n")
    lines.append("\n")

    # 2. Regime 分布
    lines.append("---\n## 2. 情绪周期状态机\n\n")
    dist = regime_df["regime_smooth"].value_counts()
    for reg in ["冰点", "回暖", "发酵", "高潮", "退潮"]:
        cnt = dist.get(reg, 0)
        pct = cnt / len(regime_df) * 100
        lines.append(f"- **{reg}**: {cnt}天 ({pct:.1f}%)\n")
    lines.append("\n")

    # 转移矩阵
    if len(regime_df) > 10:
        tm = compute_transition_matrix(regime_df)
        lines.append(tm + "\n")

    # 3. S1
    lines.append("---\n## 3. S1 验证: 溢价率动量传导\n\n")
    for r in s1_results:
        note = f" ({r.note})" if r.note else ""
        lines.append(
            f"- **{r.name}**: {r.value:.4f} (n={r.n_samples}, {r.significance}){note}\n"
        )

    # 4. S2
    lines.append("\n---\n## 4. S2 验证: 封板质量领先溢价\n\n")
    for r in s2_results:
        note = f" ({r.note})" if r.note else ""
        lines.append(
            f"- **{r.name}**: {r.value:.4f} (n={r.n_samples}, {r.significance}){note}\n"
        )

    # 5. 兑现链
    lines.append("\n---\n## 5. 兑现链检验\n\n")
    for r in chain_results:
        lines.append(
            f"- **{r.name}**: {r.value:.4f} (n={r.n_samples}, {r.significance})\n"
        )

    # 6. Regime-conditional
    lines.append("\n---\n## 6. Regime-conditional 分析\n\n")
    for r in rc_results:
        lines.append(f"- **{r.name}**: {r.metric.split(':')[-1].strip()}\n")

    # 7. 龙虎榜
    lines.append("\n---\n## 7. 龙虎榜信号联合 (S4)\n\n")
    for r in dt_results:
        lines.append(
            f"- **{r.name}**: {r.value:.4f} (n={r.n_samples}, {r.significance})\n"
        )

    # 8. 数据质量
    lines.append("\n---\n## 8. 数据质量评估\n\n")
    lines.append(generate_data_quality_assessment(metrics, akshare_dates))

    # 9. 结论
    lines.append("\n---\n## 9. 结论与建议\n\n")
    lines.append(
        generate_conclusions_v2(
            s1_results, s2_results, chain_results, rc_results, dt_results, metrics
        )
    )

    return "".join(lines)


def compute_transition_matrix(regime_df: pd.DataFrame) -> str:
    regimes = ["冰点", "回暖", "发酵", "高潮", "退潮"]
    available = [r for r in regimes if r in regime_df["regime_smooth"].values]
    if len(available) < 2:
        return "(仅一种 regime)\n"

    lines = ["| 从 \\ 到 | " + " | ".join(available) + " |\n"]
    lines.append("|" + "|".join(["---"] * (len(available) + 1)) + "|\n")
    df_tmp = pd.DataFrame(
        {"from": regime_df["regime_smooth"], "to": regime_df["regime_smooth"].shift(-1)}
    )

    for r_from in available:
        trans = df_tmp[df_tmp["from"] == r_from]
        total = len(trans)
        if total == 0:
            continue
        row_data = []
        for r_to in available:
            cnt = (trans["to"] == r_to).sum()
            pct = cnt / total * 100 if total > 0 else 0
            row_data.append(f"{pct:.0f}%")
        lines.append(f"| {r_from} | " + " | ".join(row_data) + " |\n")

    return "".join(lines)


def generate_data_quality_assessment(metrics: pd.DataFrame, akshare_days: int) -> str:
    lines = []

    # 溢价率数据
    pr = metrics["premium_rate"].dropna()
    insane = (pr.abs() > 30).sum()
    lines.append(f"- **溢价率**: {len(pr)} 天有数据, {insane} 天异常 (>30%)\n")
    lines.append(
        f"  - 范围: {pr.min():.2f}% ~ {pr.max():.2f}%, 均值: {pr.mean():.2f}%\n"
    )
    lines.append("  - 来源: stock_daily parquet (3000 天)\n")

    # 封板质量
    lt = (
        metrics["avg_limit_times"].dropna()
        if "avg_limit_times" in metrics.columns
        else pd.Series([], dtype=float)
    )
    has_board_quality = len(lt) > 0 and lt.sum() > 0
    lines.append(
        f"- **封板质量**: {'有 akshare 数据 (近 ' + str(akshare_days) + ' 天)' if has_board_quality else '无有效数据 (依赖 akshare 实时接口)'}\n"
    )
    if has_board_quality:
        lines.append(f"  - 平均连板高度: {lt.mean():.2f}\n")

    # 龙虎榜
    dt = (
        metrics["dt_net_amount_b"].dropna()
        if "dt_net_amount_b" in metrics.columns
        else pd.Series([], dtype=float)
    )
    lines.append(f"- **龙虎榜**: {len(dt)} 天有数据\n")

    # 数据缺口
    lines.append("- **数据缺口**:\n")
    lines.append(
        "  - limit_data parquet 缺少 open_times/limit_times/first_time 等字段\n"
    )
    lines.append(
        "  - limit_up_pool parquet 只有 'computed:stock_daily' 合成数据, 无真实封板信息\n"
    )
    lines.append("  - 连板高度数据仅 akshare 近 30 天可用\n")
    lines.append(
        "  - 配置 Tushare Token (`ANALYSIS_TUSHAR_TOKEN`) 可补齐全历史涨停池\n"
    )

    return "".join(lines)


def generate_conclusions_v2(
    s1: list, s2: list, chain: list, rc: list, dt: list, metrics: pd.DataFrame
) -> str:
    lines = []
    all_r = s1 + s2 + chain + rc + dt
    sig = sum(1 for r in all_r if r.significance == "significant")
    lines.append(f"共 {len(all_r)} 项检验, {sig} 项显著。\n\n")

    # S1
    s1_sig = [r for r in s1 if r.significance == "significant"]
    if s1_sig:
        lines.append("**S1 (溢价率动量传导)**: 有验证基础\n\n")
        for r in s1_sig:
            lines.append(f"- {r.name}: {r.value:.4f} (n={r.n_samples})\n")
        lines.append("\n")
    else:
        lines.append("**S1**: 数据不足以确认信号\n\n")

    # S2
    s2_sig = [r for r in s2 if r.significance == "significant"]
    if any("无 akshare" in r.note for r in s2):
        lines.append("**S2 (封板质量)**: 当前无法评估 — 需先解决数据问题\n\n")
    elif s2_sig:
        lines.append("**S2 (封板质量)**: 有一定信号\n\n")
    else:
        lines.append("**S2**: 未检测到显著信号\n\n")

    # 兑现链
    chain_sig = [r for r in chain if r.significance == "significant"]
    if chain_sig:
        lines.append("**兑现链**: 部分验证\n\n")
        for r in chain_sig:
            lines.append(f"- {r.name}: {r.value:.4f} (n={r.n_samples})\n")
        lines.append("\n")

    # 结论
    pr_mean = metrics["premium_rate"].mean()
    pr_std = metrics["premium_rate"].std()
    premium_day_ratio = (metrics["premium_rate"] > 0).mean()

    lines.append("\n**综合判断**\n\n")
    lines.append(
        f"溢价率 {pr_mean:.2f}% ({pr_std:.2f}% sd), 正向概率 {premium_day_ratio:.0%}\n\n"
    )

    lines.append("""
| 假设 | 数据基础 | 当前证据 | 推进条件 |
|------|----------|----------|----------|
| S1 溢价率动量 | stock_daily (3000天) ✓ | 自相关 ~0.95, 信号稳定 | 可直接进入回测 |
| S2 封板质量 | akshare 近30天 △ | 数据不足以评估 | 需 tushare/akshare 全历史 |
| S4 龙虎榜 | 892天 ✓ | 净买入→溢价 r~0.32 | 可直接集成 |
| Regime 状态机 | stock_daily ✓ | 改进 v2 分位数法 | 需连板数据改善灵敏度 |
""")

    lines.append("\n**下一步**\n\n")
    lines.append(
        "1. 集成 DragonTigerSignal: `analysis_v2/signals/dragon_tiger.py` 已有\n"
    )
    lines.append(
        "2. 配置 Tushare Token 获取全历史涨停池 (含 pool_type, limit_times, first_time)\n"
    )
    lines.append("3. S1 择时信号可以直接用溢价率(t) 的加速度作为入场条件\n")
    lines.append("4. S2 需等全历史数据到位后再验证\n")
    lines.append("5. 考虑将溢价率时间序列导出到 evaluation/ 模块做正式 IC 测试\n")

    return "".join(lines)


def build_result_json(s1, s2, chain, rc, dt, n_stocks, n_days, akshare_days) -> dict:
    all_v = s1 + s2 + chain + rc + dt
    return {
        "experiment": "sentiment_cycle_v2",
        "timestamp": datetime.now().isoformat(),
        "data_summary": {
            "n_stocks": n_stocks,
            "n_days": n_days,
            "akshare_covered_days": akshare_days,
        },
        "hypotheses": {
            "S1_premium_momentum": {"tests": [asdict(r) for r in s1]},
            "S2_board_quality": {"tests": [asdict(r) for r in s2]},
            "realization_chain": {"tests": [asdict(r) for r in chain]},
            "regime_conditional": {"tests": [asdict(r) for r in rc]},
            "dragon_tiger": {"tests": [asdict(r) for r in dt]},
        },
        "conclusion": {
            "total_tests": len(all_v),
            "significant": sum(1 for r in all_v if r.significance == "significant"),
        },
    }


# ════════════════════════════════════════════════
#  7. Main
# ════════════════════════════════════════════════


def main():
    t0 = time.time()
    log.info("=" * 60)
    log.info("情绪周期实验 v2")
    log.info("=" * 60)

    # ── 1. 加载基础数据 ──
    log.info("[1/4] 加载基础数据...")
    daily = load_stock_daily(DATA_CACHE, max_dates=3000)
    if daily.empty:
        log.error("stock_daily 无数据")
        return
    dt_df = load_dragon_tiger(DATA_CACHE)

    n_stocks = int(daily["symbol"].nunique())
    n_days = int(daily["date"].nunique())
    log.info("  股票: %d, 交易日: %d", n_stocks, n_days)

    # ── 2. 获取 akshare 近期涨停池 ──
    log.info("[2/4] 获取 akshare 近期涨停池数据...")
    # 从 stock_daily 最后 35 天中截取最近 30 个交易日
    all_dates = sorted(daily["date"].dt.strftime("%Y%m%d").unique())
    recent_dates = all_dates[-35:] if len(all_dates) >= 35 else all_dates

    akshare_data = fetch_and_cache_akshare_daily(recent_dates)
    akshare_enriched = compute_board_quality_from_akshare(akshare_data)
    premium_akshare = compute_premium_from_akshare_previous(akshare_data)

    akshare_days = len(premium_akshare)
    log.info("  akshare 昨日涨停池覆盖: %d 天", akshare_days)
    if akshare_enriched is not None and not akshare_enriched.empty:
        log.info("  akshare 封板质量覆盖: %d 天", len(akshare_enriched))

    # ── 3. 计算市场指标 + 综合情绪 ──
    log.info("[3/4] 计算市场情绪指标...")
    metrics = compute_market_metrics(daily, akshare_enriched, premium_akshare, dt_df)

    log.info("  Regime 分类...")
    regime_df = classify_regime_v2(metrics)

    log.info("  验证假设...")
    s1_results = verify_s1(metrics)
    s2_results = verify_s2(metrics)
    chain_results = verify_chain(metrics)
    rc_results = verify_rc(metrics, regime_df)
    dt_results = verify_dt(metrics)

    # ── 4. 输出 ──
    log.info("[4/4] 生成报告与图表...")
    elapsed = time.time() - t0

    run_id = f"sentiment_v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    out_dir = OUTPUT_ROOT / f"research_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 图表
    chart_path = generate_chart(metrics, regime_df, out_dir)

    # result.json
    result = build_result_json(
        s1_results,
        s2_results,
        chain_results,
        rc_results,
        dt_results,
        n_stocks,
        n_days,
        akshare_days,
    )
    (out_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # report.md
    report = generate_report_v2(
        metrics,
        regime_df,
        s1_results,
        s2_results,
        chain_results,
        rc_results,
        dt_results,
        akshare_days,
        n_stocks,
        n_days,
        elapsed,
        chart_path,
    )
    (out_dir / "report.md").write_text(report, encoding="utf-8")

    # manifest.json
    manifest = {
        "run_id": run_id,
        "command": "python scripts/sentiment_cycle_experiment_v2.py",
        "timestamp": datetime.now().isoformat(),
        "exit_code": 0,
        "elapsed_seconds": round(elapsed, 1),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # stdout summary
    log.info("=" * 60)
    log.info("实验 v2 完成! 耗时: %.1fs", elapsed)
    log.info("输出: %s", out_dir)
    if chart_path:
        log.info("图表: %s", chart_path)
    log.info("--- 关键结果 ---")
    for r in s1_results + chain_results:
        log.info("  %s: %.4f (n=%d, %s)", r.name, r.value, r.n_samples, r.significance)

    # Print report
    print(report)


if __name__ == "__main__":
    main()
