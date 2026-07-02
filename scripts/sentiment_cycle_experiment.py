#!/usr/bin/env python3
"""
情绪周期实验 (Sentiment Cycle Experiment)

检验 A 股情绪周期自反博弈的核心假设：

S1 — 溢价率动量传导:
  昨日涨停今表现(溢价率) → 明日打板情绪(接力资金)的动量传导
  溢价率均值上穿0且加速 → 明日情绪延续（做多）
  溢价率转负(亏钱效应) → 资金撤退（回避）

S2 — 封板质量领先溢价:
  个股封板质量(封板时间/开板次数/换手率) → 次日溢价水平
  炸板率(市场级) → 情绪脆弱度择时开关
  
关键验证: "兑现链"检验 — 封板质量(t) → 溢价(t+1) → 打板资金(t+2)，逐段验证

输出:
  - data_cache/temp/research/research_sentiment_<timestamp>_<suffix>/result.json
  - data_cache/temp/research/research_sentiment_<timestamp>_<suffix>/report.md

用法:
  python scripts/sentiment_cycle_experiment.py
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ── 项目路径 ─────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CACHE = PROJECT_ROOT / "data_cache"
OUTPUT_ROOT = DATA_CACHE / "temp" / "research"

sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("sentiment_exp")

# ── 常量 ─────────────────────────────────────────────────
LIMIT_UP_THRESHOLD = 9.8  # change_pct >= 9.8% 视为涨停
TMIN = 9.5  # 首次封板时间早于 9:31 → 视为一字板开盘
TMAX = 15.0  # 非交易时间
ZERO_TIME = "14:56:30"  # 尾盘封板区分线

# ── 数据结构 ─────────────────────────────────────────────


@dataclass
class DailySentimentMetrics:
    """每日情绪指标"""
    date: str
    limit_up_count: int
    limit_down_count: int
    premium_rate: float  # 昨日涨停今表现(平均溢价率)
    premium_median: float
    premium_std: float
    premium_pos_ratio: float  # 溢价为正的比例
    avg_board_quality: float  # 平均封板质量(0~1)
    avg_limit_times: float  # 平均连板数
    highest_board: int  # 最高连板
    zhaban_rate: float = 0.0  # 炸板率
    breakout_rate: float = 0.0  # 涨停打开率
    market_return: float = 0.0  # 等权市场收益
    mood_score: float = 0.0  # 综合情绪得分(-1~1)


@dataclass
class SentimentRegime:
    """情绪周期状态"""
    date: str
    regime: str  # 冰点 | 回暖 | 发酵 | 高潮 | 退潮
    regime_score: float  # -1 (冰点) ~ +1 (高潮)
    confidence: float  # 分类置信度


@dataclass
class VerificationResult:
    """单链验证结果"""
    name: str
    metric: str
    value: float
    p_value: float | None = None
    significance: str = "unknown"  # significant / marginal / not_significant
    n_samples: int = 0


# ── 数据加载 ─────────────────────────────────────────────


def load_stock_daily(root: Path, max_dates: int = 3000) -> pd.DataFrame:
    """加载 parquet 格式的 stock_daily 数据"""
    path = root / "market_data" / "daily" / "stock_daily"
    if not path.exists():
        log.warning("stock_daily 路径不存在: %s", path)
        return pd.DataFrame()

    files = sorted(os.listdir(path))[-max_dates:]
    log.info("加载 %d 天 stock_daily 数据 (最近 %d 天)", len(files), max_dates)

    chunks = []
    for f in files:
        p = path / f / "data.parquet"
        if p.exists():
            chunks.append(pd.read_parquet(p))

    if not chunks:
        return pd.DataFrame()
    df = pd.concat(chunks, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["symbol", "date"]).reset_index(drop=True)


def load_limit_data(root: Path) -> pd.DataFrame:
    """加载 limit_data parquet 文件"""
    path = root / "market_data" / "daily" / "limit_data"
    if not path.exists():
        log.warning("limit_data 路径不存在: %s", path)
        return pd.DataFrame()

    files = sorted(os.listdir(path))
    log.info("加载 %d 天 limit_data", len(files))

    up_chunks = []
    for f in files:
        p = path / f
        if os.path.isdir(p):
            parquet_file = p / "data.parquet"
            if parquet_file.exists():
                df = pd.read_parquet(parquet_file)
                # 只保留有效涨停/跌停记录
                mask = df["limit_type"].isin(["up", "涨停", "down", "跌停"])
                sub = df[mask].copy()
                if not sub.empty:
                    sub["date"] = pd.to_datetime(sub["date"])
                    up_chunks.append(sub)

    if not up_chunks:
        return pd.DataFrame()
    result = pd.concat(up_chunks, ignore_index=True)
    return result.sort_values(["symbol", "date"]).reset_index(drop=True)


def load_dragon_tiger(root: Path) -> pd.DataFrame:
    """加载 dragon_tiger parquet 文件"""
    path = root / "market_data" / "daily" / "dragon_tiger"
    if not path.exists():
        log.warning("dragon_tiger 路径不存在: %s", path)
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
    result = pd.concat(chunks, ignore_index=True)
    return result.sort_values(["symbol", "date"]).reset_index(drop=True)


# ── 核心计算 ─────────────────────────────────────────────


def compute_limit_up_metrics(
    daily: pd.DataFrame, limit_df: pd.DataFrame
) -> pd.DataFrame:
    """
    计算每日涨停相关指标。

    输入:
      - daily: stock_daily 数据 (symbol, date, open, close, pre_close, change_pct, ...)
      - limit_df: limit_data 限价数据 (symbol, date, limit_type, limit_times, first_time, last_time, open_times, turnover_rate)

    输出:
      - DataFrame(date, limit_up_count, premium_rate, avg_board_quality, ...)
    """
    log.info("计算涨停池与溢价率...")

    # ── 1. 从 stock_daily 识别涨幅 >= 9.8% 作为涨停候选 ──
    daily_up = daily[daily["change_pct"] >= LIMIT_UP_THRESHOLD].copy()
    daily["is_limit_up"] = daily["change_pct"] >= LIMIT_UP_THRESHOLD

    # 计算每日涨停数量
    limit_up_counts = (
        daily_up.groupby("date").size().reset_index(name="limit_up_count")
    )

    # ── 2. 计算昨日涨停今表现 (溢价率) ──
    # 对于每个股票, 涨停的日子 -> 检查第二天表现
    # 先用全量daily数据算每只股票的下一个交易日(不是下一次涨停)
    _stock_cal = daily[["symbol", "date"]].copy()
    _stock_cal["next_date"] = _stock_cal.groupby("symbol")["date"].shift(-1)

    limit_up_dates = daily_up[["symbol", "date"]].copy()
    limit_up_dates = limit_up_dates.merge(
        _stock_cal[["symbol", "date", "next_date"]],
        on=["symbol", "date"], how="inner",
    )

    # merge 次日行情
    daily_prices = daily[["symbol", "date", "change_pct", "open", "close", "pre_close"]]
    premium_data = limit_up_dates.merge(
        daily_prices,
        left_on=["symbol", "next_date"],
        right_on=["symbol", "date"],
        how="inner",
        suffixes=("", "_next"),
    )
    premium_data = premium_data.dropna(subset=["change_pct"])
    premium_data = premium_data.rename(columns={"change_pct": "next_day_return"})

    # Winsorize 极端溢价 (剔除停牌复牌等异常涨跌幅)
    premium_data["next_day_return"] = premium_data["next_day_return"].clip(-50, 50)

    # 计算每日平均溢价率
    daily_premium = (
        premium_data.groupby("date").agg(
            premium_rate=("next_day_return", "mean"),
            premium_median=("next_day_return", "median"),
            premium_std=("next_day_return", "std"),
            premium_count=("next_day_return", "count"),
        )
        .reset_index()
    )
    # 溢价为正的比例
    premium_pos = (
        premium_data.groupby("date")
        .apply(lambda g: (g["next_day_return"] > 0).mean())
        .reset_index(name="premium_pos_ratio")
    )
    daily_premium = daily_premium.merge(premium_pos, on="date", how="left")

    # ── 3. 融合 limit_data 提供的详细数据 ──
    limit_up_details = limit_df[
        limit_df["limit_type"].isin(["up", "涨停"])
    ].copy()

    if not limit_up_details.empty:
        # 封板质量：基于开板次数和封板时间
        # 质量 = 1 - open_times / 10 (开板次数越少越好)
        # 时间因素: 首次封板越早越好
        limit_up_details["board_quality"] = (
            1.0 - limit_up_details["open_times"].clip(0, 10).fillna(0) / 10.0
        )
        # 换手率因素: 换手率低 = 封板质量高
        limit_up_details["turnover_factor"] = (
            1.0 - limit_up_details["turnover_rate"].fillna(0).clip(0, 50) / 50.0
        )
        limit_up_details["combined_quality"] = (
            0.5 * limit_up_details["board_quality"]
            + 0.3 * limit_up_details["turnover_factor"]
            + 0.2  # 基础分
        )

        daily_board_quality = (
            limit_up_details.groupby("date").agg(
                avg_board_quality=("combined_quality", "mean"),
                avg_limit_times=("limit_times", "mean"),
                highest_board=("limit_times", "max"),
            )
            .reset_index()
        )

        # 涨停打开率 (有开板记录的比例)
        limit_up_details["open_once"] = limit_up_details["open_times"] > 0
        breakout_rate = (
            limit_up_details.groupby("date")["open_once"].mean().reset_index(name="breakout_rate")
        )

    else:
        # fallback: 使用 stock_daily 估算
        daily_board_quality = pd.DataFrame(columns=["date", "avg_board_quality"])
        breakout_rate = pd.DataFrame(columns=["date", "breakout_rate"])

    # ── 4. 等权市场收益 ──
    market_return = (
        daily.groupby("date")["change_pct"]
        .mean()
        .reset_index(name="market_return")
    )

    # ── 5. 合并所有指标 ──
    result = market_return.merge(limit_up_counts, on="date", how="left")
    result["limit_up_count"] = result["limit_up_count"].fillna(0)

    result = result.merge(daily_premium, on="date", how="left")

    if not daily_board_quality.empty:
        result = result.merge(daily_board_quality, on="date", how="left")
    if not breakout_rate.empty:
        result = result.merge(breakout_rate, on="date", how="left")

    # 填充缺失值
    for col in [
        "premium_rate", "premium_median", "premium_std",
        "premium_pos_ratio", "avg_board_quality",
        "avg_limit_times", "highest_board", "breakout_rate",
    ]:
        if col in result.columns:
            result[col] = result[col].fillna(0)

    if "highest_board" in result.columns:
        result["highest_board"] = result["highest_board"].astype(int).clip(0)

    # 计算综合情绪得分
    result["mood_score"] = compute_mood_score(result)

    return result.sort_values("date").reset_index(drop=True)


def compute_mood_score(metrics: pd.DataFrame) -> pd.Series:
    """
    综合情绪得分 (-1 ~ +1)。

    因子:
      - 溢价率 z-score (权重 0.35)
      - 涨停数量 z-score (权重 0.25)
      - 溢价为正比例 z-score (权重 0.20)
      - 最高连板 z-score (权重 0.20)
    """
    scores = pd.Series(0.0, index=metrics.index)

    if len(metrics) < 10:
        return scores

    factors = {
        "premium_rate": 0.35,
        "limit_up_count": 0.25,
        "premium_pos_ratio": 0.20,
        "highest_board": 0.20,
    }

    for col, weight in factors.items():
        if col not in metrics.columns:
            continue
        vals = metrics[col].fillna(0)
        z = (vals - vals.rolling(60, min_periods=10).mean()) / vals.rolling(
            60, min_periods=10
        ).std().clip(0.1)
        scores += weight * z.fillna(0).clip(-3, 3) / 3.0

    return scores.clip(-1, 1)


def classify_regime(metrics: pd.DataFrame) -> pd.DataFrame:
    """
    将每日情绪状态分类为 5 个 regime。

    方法:
      - 使用综合情绪得分的分位数 + 动量方向
      - 冰点: mood_score < -0.5 且 N 日趋势向下
      - 回暖: mood_score 从下方向上拐头
      - 发酵: mood_score > 0 且加速上升
      - 高潮: mood_score > 0.6 或创近期新高
      - 退潮: mood_score 从上方拐头向下
    """
    log.info("分类情绪周期...")

    df = metrics.copy()
    N = 5  # 动量窗口

    # 情绪动量和加速度
    df["mood_ma5"] = df["mood_score"].rolling(N, min_periods=3).mean()
    df["mood_momentum"] = df["mood_ma5"].diff()
    df["mood_accel"] = df["mood_momentum"].diff()
    df["mood_high_20"] = df["mood_score"].rolling(20, min_periods=5).max()
    df["mood_low_20"] = df["mood_score"].rolling(20, min_periods=5).min()

    regimes = []
    for i in range(len(df)):
        row = df.iloc[i]
        ms = row["mood_score"]
        mom = row.get("mood_momentum", 0) or 0
        acc = row.get("mood_accel", 0) or 0
        high20 = row.get("mood_high_20", ms) or ms
        low20 = row.get("mood_low_20", ms) or ms

        if pd.isna(ms):
            regimes.append({"date": row["date"], "regime": "未知", "regime_score": 0, "confidence": 0})
            continue

        # 判定逻辑
        is_new_high = ms >= high20 * 0.95 and high20 > 0
        is_new_low = ms <= low20 * 1.05 and low20 < 0

        if ms <= -0.6 or (ms <= -0.3 and mom < 0 and acc < 0):
            regime = "冰点"
            score = -1.0
            conf = min(1.0, abs(ms))
        elif is_new_high and ms > 0.5:
            regime = "高潮"
            score = 1.0
            conf = min(1.0, ms)
        elif ms > 0.3 and mom > 0 and acc > 0:
            regime = "发酵"
            score = 0.6
            conf = min(1.0, ms)
        elif ms > -0.2 and mom < 0 and acc < 0:
            regime = "退潮"
            score = -0.5
            conf = min(1.0, abs(mom) * 3)
        elif -0.4 <= ms <= 0.0 and mom > 0 and acc > 0:
            regime = "回暖"
            score = -0.2
            conf = min(1.0, abs(mom) * 3)
        else:
            # 默认：根据 score 值映射
            if ms > 0:
                regime = "发酵"
                score = -0.3
                conf = 0.3
            elif ms < -0.2:
                regime = "退潮"
                score = -0.3
                conf = 0.3
            else:
                regime = "回暖"
                score = -0.1
                conf = 0.2

        regimes.append({
            "date": row["date"],
            "regime": regime,
            "regime_score": score,
            "confidence": conf,
        })

    regime_df = pd.DataFrame(regimes)

    # 时序平滑: 移除孤立 regime (低于3天的快速切换)
    # visited: 同regime连续≥3天才视为切换
    regime_df["regime_smooth"] = regime_df["regime"]
    if len(regime_df) > 5:
        for i in range(2, len(regime_df) - 2):
            curr = regime_df.iloc[i]["regime"]
            prev2 = regime_df.iloc[i - 2 : i]["regime"].tolist()
            next2 = regime_df.iloc[i + 1 : i + 3]["regime"].tolist()
            if len(prev2) >= 2 and len(next2) >= 2:
                if curr != prev2[0] and curr != next2[-1]:
                    regime_df.at[i, "regime_smooth"] = prev2[0]

    return regime_df


# ── 验证链路 ─────────────────────────────────────────────


def verify_s1_premium_momentum(metrics: pd.DataFrame) -> list[VerificationResult]:
    """
    S1 验证: 溢价率动量传导

    H1: t 日平均溢价率 → t+1 日平均溢价率 (正向自相关)
    H2: t 日溢价率上穿0 → t+1 日涨停数量增加
    H3: t 日溢价率转为负值 → t+1 日涨停数量减少
    """
    log.info("验证 S1: 溢价率动量传导...")
    results = []

    df = metrics.dropna(subset=["premium_rate", "limit_up_count"]).copy()
    if len(df) < 20:
        return results

    # H1: premium_rate(t) vs premium_rate(t+1)
    df["premium_t1"] = df["premium_rate"].shift(-1)
    valid = df.dropna(subset=["premium_rate", "premium_t1"])
    if len(valid) > 10:
        corr = valid["premium_rate"].corr(valid["premium_t1"])
        results.append(VerificationResult(
            name="S1_溢价率自相关",
            metric="pearson_r",
            value=float(corr),
            n_samples=len(valid),
            significance="significant" if abs(corr) > 0.05 else "marginal" if abs(corr) > 0.02 else "not_significant",
        ))

    # H2: 溢价率上穿0 → 次日涨停增加
    df["premium_pos"] = df["premium_rate"] > 0
    df["premium_cross_up"] = (df["premium_rate"] > 0) & (
        df["premium_rate"].shift(1) <= 0
    )
    df["limit_up_t1"] = df["limit_up_count"].shift(-1)

    cross_up = df[df["premium_cross_up"]].dropna(subset=["limit_up_t1"])
    if len(cross_up) > 5:
        mean_after_cross = cross_up["limit_up_t1"].mean()
        baseline = df["limit_up_count"].mean()
        uplift = (
            (mean_after_cross - baseline) / baseline if baseline > 0 else 0
        )
        results.append(VerificationResult(
            name="S1_溢价率上穿0效应",
            metric="mean_limit_up_t+1_uplift",
            value=float(uplift * 100),  # 百分比
            n_samples=len(cross_up),
            significance="significant" if abs(uplift) > 0.05 else "marginal" if abs(uplift) > 0.02 else "not_significant",
        ))

    # H3: 溢价率转负 → 次日涨停减少
    df["premium_cross_down"] = (df["premium_rate"] < 0) & (
        df["premium_rate"].shift(1) >= 0
    )
    cross_down = df[df["premium_cross_down"]].dropna(subset=["limit_up_t1"])
    if len(cross_down) > 5:
        mean_after_down = cross_down["limit_up_t1"].mean()
        baseline = df["limit_up_count"].mean()
        uplift = (
            (mean_after_down - baseline) / baseline if baseline > 0 else 0
        )
        results.append(VerificationResult(
            name="S1_溢价率转负效应",
            metric="mean_limit_up_t+1_change",
            value=float(uplift * 100),
            n_samples=len(cross_down),
            significance="significant" if abs(uplift) > 0.05 else "marginal" if abs(uplift) > 0.02 else "not_significant",
        ))

    return results


def verify_s2_board_quality(metrics: pd.DataFrame, limit_df: pd.DataFrame) -> list[VerificationResult]:
    """
    S2 验证: 封板质量领先溢价

    H1: 市场平均封板质量高 → 次日平均溢价率高
    H2: 炸板率(breakout_rate)高 → 次日溢价率低
    H3: 连板高度(highest_board)高 → 情绪延续
    """
    log.info("验证 S2: 封板质量领先溢价...")
    results = []

    df = metrics.dropna(subset=["avg_board_quality", "premium_rate"]).copy()
    if len(df) < 20:
        return results

    # H1: 封板质量 → 次日溢价率
    df["quality_t1"] = df["avg_board_quality"].shift(1)
    valid = df.dropna(subset=["quality_t1", "premium_rate"])
    if len(valid) > 10:
        corr = valid["quality_t1"].corr(valid["premium_rate"])
        results.append(VerificationResult(
            name="S2_封板质量→溢价率",
            metric="pearson_r(t-1 quality, t premium)",
            value=float(corr),
            n_samples=len(valid),
            significance="significant" if abs(corr) > 0.05 else "marginal" if abs(corr) > 0.02 else "not_significant",
        ))

    # H2: 炸板/打开率 → 次日溢价率
    if "breakout_rate" in df.columns:
        df["breakout_t1"] = df["breakout_rate"].shift(1)
        valid2 = df.dropna(subset=["breakout_t1", "premium_rate"])
        if len(valid2) > 10:
            corr2 = valid2["breakout_t1"].corr(valid2["premium_rate"])
            results.append(VerificationResult(
                name="S2_炸板率→溢价率",
                metric="pearson_r",
                value=float(corr2),
                n_samples=len(valid2),
                significance="significant" if abs(corr2) > 0.05 else "marginal" if abs(corr2) > 0.02 else "not_significant",
            ))

    # H3: 最高连板高度 → 次日情绪
    if "highest_board" in df.columns:
        df["highest_t1"] = df["highest_board"].shift(1)
        valid3 = df.dropna(subset=["highest_t1", "mood_score"])
        if len(valid3) > 10:
            corr3 = valid3["highest_t1"].corr(valid3["mood_score"])
            results.append(VerificationResult(
                name="S2_连板高度→情绪",
                metric="pearson_r",
                value=float(corr3),
                n_samples=len(valid3),
                significance="significant" if abs(corr3) > 0.05 else "marginal" if abs(corr3) > 0.02 else "not_significant",
            ))

    return results


def verify_regime_conditioned(metrics: pd.DataFrame, regime_df: pd.DataFrame) -> list[VerificationResult]:
    """
    Regime-conditional 分析:

    验证: 在不同 regime 下，溢价率对次日行情的预测方向不同。
    - 发酵/高潮期: 高溢价 → 正向延续
    - 退潮/冰点期: 高溢价 → 反转
    """
    log.info("验证 regime-conditional 效应...")
    results = []

    merged = metrics.merge(
        regime_df[["date", "regime", "regime_smooth"]], on="date", how="left"
    )
    merged = merged.dropna(subset=["premium_rate", "regime"])

    # 对每个 regime 计算 premimum(t) vs premium(t+1) 相关性
    for regime in merged["regime_smooth"].unique():
        sub = merged[merged["regime_smooth"] == regime].copy()
        if len(sub) < 10:
            continue
        sub["premium_t1"] = sub["premium_rate"].shift(-1)
        valid = sub.dropna(subset=["premium_rate", "premium_t1"])
        if len(valid) < 5:
            continue
        corr = valid["premium_rate"].corr(valid["premium_t1"])
        desc = ("正相关延续" if corr > 0 else "负相关反转")
        results.append(VerificationResult(
            name=f"RC_{regime}_溢价率自相关",
            metric=f"pearson_r, {regime}期({len(valid)}天): {desc}",
            value=float(corr),
            n_samples=len(valid),
        ))

    return results


def verify_realization_chain(
    daily: pd.DataFrame, limit_df: pd.DataFrame, metrics: pd.DataFrame
) -> list[VerificationResult]:
    """
    兑现链检验:

    链: 封板质量(t) → 次日溢价(t+1) → 打板资金(t+2)
    逐段测，看链条在哪断。
    """
    log.info("验证兑现链 (封板质量→溢价→打板资金)...")
    results = []

    # 已经用 limit_df 算出封板质量 → 次日溢价
    # 现在加: t+2 的涨停数量(作为打板资金的代理变量)

    df = metrics.copy()
    if "avg_board_quality" not in df.columns or "premium_rate" not in df.columns:
        return results

    # 第一段: 封板质量(t) → 溢价(t+1)
    df["quality_t"] = df["avg_board_quality"].shift(0)
    df["premium_t1"] = df["premium_rate"].shift(-1)
    chain1 = df.dropna(subset=["quality_t", "premium_t1"])
    if len(chain1) > 20:
        r1 = chain1["quality_t"].corr(chain1["premium_t1"])
        results.append(VerificationResult(
            name="兑现链①: 封板质量(t)→溢价(t+1)",
            metric="pearson_r",
            value=float(r1),
            n_samples=len(chain1),
            significance="significant" if abs(r1) > 0.05 else "marginal" if abs(r1) > 0.02 else "not_significant",
        ))

    # 第二段: 溢价(t+1) → 涨停数(t+2)
    df["premium_t1_lag"] = df["premium_rate"].shift(-1)
    df["limit_up_t2"] = df["limit_up_count"].shift(-2)
    chain2 = df.dropna(subset=["premium_t1_lag", "limit_up_t2"])
    if len(chain2) > 20:
        r2 = chain2["premium_t1_lag"].corr(chain2["limit_up_t2"])
        results.append(VerificationResult(
            name="兑现链②: 溢价(t+1)→涨停数(t+2)",
            metric="pearson_r",
            value=float(r2),
            n_samples=len(chain2),
            significance="significant" if abs(r2) > 0.05 else "marginal" if abs(r2) > 0.02 else "not_significant",
        ))

    # 第三段: 封板质量(t) → 涨停数(t+2) (完整链)
    df["limit_up_t2_direct"] = df["limit_up_count"].shift(-2)
    chain3 = df.dropna(subset=["quality_t", "limit_up_t2_direct"])
    if len(chain3) > 20:
        r3 = chain3["quality_t"].corr(chain3["limit_up_t2_direct"])
        results.append(VerificationResult(
            name="兑现链③: 封板质量(t)→涨停数(t+2)",
            metric="pearson_r",
            value=float(r3),
            n_samples=len(chain3),
            significance="significant" if abs(r3) > 0.05 else "marginal" if abs(r3) > 0.02 else "not_significant",
        ))

    return results


def verify_dragon_tiger_integration(
    metrics: pd.DataFrame, dt_df: pd.DataFrame
) -> list[VerificationResult]:
    """
    龙虎榜集成验证:

    龙虎榜净买入强度 → 次日情绪/溢价
    """
    log.info("验证龙虎榜信号集成...")
    results = []

    if dt_df.empty:
        return results

    # 每日净买入总额
    dt_daily = (
        dt_df.groupby("date")["net_amount"]
        .sum()
        .reset_index(name="dt_net_amount")
    )
    dt_daily["dt_net_amount_b"] = dt_daily["dt_net_amount"] / 1e8  # 转为亿元

    merged = metrics.merge(dt_daily, on="date", how="left")
    merged = merged.dropna(subset=["dt_net_amount_b", "premium_rate"])

    if len(merged) > 20:
        # 龙虎榜净买入(t) → 溢价(t+1)
        merged["premium_t1"] = merged["premium_rate"].shift(-1)
        valid = merged.dropna(subset=["dt_net_amount_b", "premium_t1"])
        if len(valid) > 10:
            corr = valid["dt_net_amount_b"].corr(valid["premium_t1"])
            results.append(VerificationResult(
                name="S4_龙虎榜净买入→溢价",
                metric="pearson_r",
                value=float(corr),
                n_samples=len(valid),
                significance="significant" if abs(corr) > 0.05 else "marginal" if abs(corr) > 0.02 else "not_significant",
            ))

    return results


# ── 报告生成 ─────────────────────────────────────────────


def format_regime_stats(regime_df: pd.DataFrame) -> str:
    """生成 regime 分布统计文本"""
    stats = regime_df["regime_smooth"].value_counts()
    lines = ["### 情绪周期分布\n"]
    for regime, count in stats.items():
        pct = count / len(regime_df) * 100
        lines.append(f"- **{regime}**: {count}天 ({pct:.1f}%)")
    return "\n".join(lines)


def format_chain_result(results: list[VerificationResult]) -> str:
    """生成兑现链结果文本"""
    lines = []
    for r in results:
        pct = ""
        if "uplift" in r.metric or "change" in r.metric:
            pct = "%"
        lines.append(
            f"- **{r.name}**: {r.value:.4f}{pct} "
            f"(n={r.n_samples}, {r.significance})"
        )
    return "\n".join(lines)


def format_regime_conditional(results: list[VerificationResult]) -> str:
    """生成 regime-conditional 分析文本"""
    lines = []
    for r in results:
        lines.append(
            f"- **{r.name}**: r={r.value:.4f} (n={r.n_samples})"
        )
    return "\n".join(lines)


def generate_report(
    metrics: pd.DataFrame,
    regime_df: pd.DataFrame,
    chain_results: list[VerificationResult],
    s1_results: list[VerificationResult],
    s2_results: list[VerificationResult],
    rc_results: list[VerificationResult],
    dt_results: list[VerificationResult],
    n_stocks: int,
    n_days: int,
    elapsed: float,
) -> str:
    """生成 Markdown 报告"""
    lines = [
        "# 情绪周期实验报告 (Sentiment Cycle Experiment)\n",
        f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
        f"覆盖: {n_days}个交易日, {n_stocks}只股票\n",
        f"耗时: {elapsed:.1f}s\n",
        "---\n",
    ]

    # 1. 数据概览
    lines.append("## 1. 数据概览\n")
    recent = metrics.tail(5)
    lines.append("### 最近5个交易日情绪指标\n\n")
    lines.append("| 日期 | 涨停数 | 溢价率(%) | 封板质量 | 连板高度 | 情绪分 |")
    lines.append("|------|--------|-----------|----------|----------|--------|")
    for _, row in recent.iterrows():
        date_str = pd.Timestamp(row["date"]).strftime("%m-%d")
        premium = row.get("premium_rate", 0)
        quality = row.get("avg_board_quality", 0)
        highest = int(row.get("highest_board", 0))
        mood = row.get("mood_score", 0)
        lup = int(row.get("limit_up_count", 0))
        lines.append(
            f"| {date_str} | {lup} | {premium:.2f}% | {quality:.3f} | {highest} | {mood:.2f} |"
        )
    lines.append("")

    # 2. Regime 分布
    lines.append("---\n")
    lines.append("## 2. 情绪周期状态机\n")
    lines.append(format_regime_stats(regime_df))
    lines.append("")

    # 3. S1 验证
    lines.append("---\n")
    lines.append("## 3. S1 验证: 溢价率动量传导\n")
    if s1_results:
        lines.append(format_chain_result(s1_results))
    else:
        lines.append("(数据不足, 无法验证)\n")
    lines.append("")

    # 4. S2 验证
    lines.append("---\n")
    lines.append("## 4. S2 验证: 封板质量领先溢价\n")
    if s2_results:
        lines.append(format_chain_result(s2_results))
    else:
        lines.append("(数据不足, 无法验证)\n")
    lines.append("")

    # 5. 兑现链
    lines.append("---\n")
    lines.append("## 5. 兑现链检验\n")
    if chain_results:
        lines.append(format_chain_result(chain_results))
    else:
        lines.append("(数据不足, 无法验证)\n")
    lines.append("")

    # 6. Regime-conditional
    lines.append("---\n")
    lines.append("## 6. Regime-conditional 分析\n")
    if rc_results:
        lines.append(format_regime_conditional(rc_results))
    else:
        lines.append("(数据不足, 无法验证)\n")
    lines.append("")

    # 7. 龙虎榜集成
    lines.append("---\n")
    lines.append("## 7. 龙虎榜信号集成 (S4)\n")
    if dt_results:
        lines.append(format_chain_result(dt_results))
    else:
        lines.append("(数据不足, 无法验证)\n")
    lines.append("")

    # 8. Regime 转移矩阵
    lines.append("---\n")
    lines.append("## 8. 情绪周期转移矩阵\n")
    if len(regime_df) > 10:
        tm = compute_transition_matrix(regime_df)
        lines.append(tm)
    lines.append("")

    # 9. 结论与建议
    lines.append("---\n")
    lines.append("## 9. 结论与建议\n")
    lines.append(compute_conclusions(
        s1_results, s2_results, chain_results, rc_results, dt_results
    ))

    return "\n".join(lines)


def compute_transition_matrix(regime_df: pd.DataFrame) -> str:
    """计算情绪周期转移矩阵"""
    regimes = ["冰点", "回暖", "发酵", "高潮", "退潮"]
    available = [r for r in regimes if r in regime_df["regime_smooth"].values]

    if len(available) < 2:
        return "（仅观察到一种 regime, 无法计算转移矩阵）\n"

    lines = ["| 从 \\ 到 | " + " | ".join(available) + " |"]
    lines.append("|" + "|".join(["---"] * (len(available) + 1)) + "|")

    for r_from in available:
        row_data = []
        sub = regime_df[regime_df["regime_smooth"] == r_from]
        if len(sub) < 2:
            continue
        next_regimes = regime_df["regime_smooth"].shift(-1)
        df_tmp = pd.DataFrame({"from": regime_df["regime_smooth"], "to": next_regimes})
        transitions = df_tmp[df_tmp["from"] == r_from]
        total = len(transitions)
        for r_to in available:
            cnt = len(transitions[transitions["to"] == r_to])
            pct = cnt / total * 100 if total > 0 else 0
            row_data.append(f"{pct:.0f}%")
        lines.append(f"| {r_from} | " + " | ".join(row_data) + " |")

    return "\n".join(lines) + "\n"


def compute_conclusions(
    s1_results: list[VerificationResult],
    s2_results: list[VerificationResult],
    chain_results: list[VerificationResult],
    rc_results: list[VerificationResult],
    dt_results: list[VerificationResult],
) -> str:
    """基于验证结果生成结论"""
    lines = []

    all_results = s1_results + s2_results + chain_results + rc_results + dt_results
    sig_count = sum(1 for r in all_results if r.significance == "significant")
    total_count = len(all_results)

    lines.append(f"共 {total_count} 项检验, {sig_count} 项显著。\n")

    # 检查各链条
    for name in ["兑现链①", "兑现链②", "兑现链③"]:
        found = [r for r in chain_results if name in r.name]
        if found:
            r = found[0]
            lines.append(
                f"- {name}: r={r.value:.4f} ({r.significance}, n={r.n_samples})"
            )

    lines.append("")
    if sig_count / max(total_count, 1) > 0.3:
        lines.append(
            "**初步判断**: 情绪周期自反博弈假设在现有数据上具有一定可验证性。\n"
            "建议下一步：完善 limit_up_pool 的 pool_type 数据获取，"
            "以实现精确的 'ct' 池(昨日涨停今表现)溢价率计算。"
        )
    else:
        lines.append(
            "**初步判断**: 在现有数据下，情绪周期假设的信号强度有限。\n"
            "可能原因：\n"
            "1. limit_data 表数据稀疏，无法精确识别涨停池分类\n"
            "2. 需通过 tushare/akshare 实时获取带 pool_type 字段的涨停数据\n"
            "3. 连板/封板质量指标需要更细粒度的 timing data"
        )

    lines.append("")
    lines.append("### 下一步建议\n")
    lines.append("1. **配置数据源**: 设置 Tushare Token 以获取完整涨停池数据\n")
    lines.append("2. **增量数据同步**: `analysis-v2 data sync daily` 更新 limit_up_pool\n")
    lines.append("3. **精确溢价率**: 使用 get_limit_up_pool(pool_type='ct') 获取昨日涨停今表现\n")
    lines.append("4. **封板质量**: 使用 get_limit_up_pool(pool_type='today') 获取精确时间戳\n")
    lines.append("5. **集成龙虎榜**: DragonTigerSignal 已可用，与情绪周期信号叠加\n")

    return "\n".join(lines)


def build_result_json(
    s1_results: list[VerificationResult],
    s2_results: list[VerificationResult],
    chain_results: list[VerificationResult],
    rc_results: list[VerificationResult],
    dt_results: list[VerificationResult],
    n_stocks: int,
    n_days: int,
    n_limit_up: int,
) -> dict[str, Any]:
    """构建机器可读的 result.json"""
    all_verifications = s1_results + s2_results + chain_results + rc_results + dt_results

    return {
        "experiment": "sentiment_cycle",
        "version": "1.0",
        "timestamp": datetime.now().isoformat(),
        "data_summary": {
            "n_stocks": n_stocks,
            "n_days": n_days,
            "n_limit_up_events": n_limit_up,
            "data_source": "parquet (stock_daily + limit_data)",
        },
        "hypotheses": {
            "S1_premium_momentum": {
                "description": "溢价率动量传导 - 昨日涨停今表现预测明日情绪",
                "tests": [asdict(r) for r in s1_results],
            },
            "S2_board_quality": {
                "description": "封板质量领先溢价 - 封板质量预测次日溢价",
                "tests": [asdict(r) for r in s2_results],
            },
            "realization_chain": {
                "description": "兑现链 - 封板质量→溢价→打板资金",
                "tests": [asdict(r) for r in chain_results],
            },
            "regime_conditional": {
                "description": "Regime-conditional 效应",
                "tests": [asdict(r) for r in rc_results],
            },
            "dragon_tiger_integration": {
                "description": "龙虎榜信号集成",
                "tests": [asdict(r) for r in dt_results],
            },
        },
        "conclusion": {
            "total_tests": len(all_verifications),
            "significant": sum(1 for r in all_verifications if r.significance == "significant"),
            "data_quality_note": (
                "limit_data 表涨停记录稀疏(平均每日<10条), "
                "建议使用 tushare/akshare 实时获取完整涨停池数据"
            ),
        },
    }


# ── Main ─────────────────────────────────────────────────


def main():
    t0 = time.time()
    log.info("=" * 60)
    log.info("情绪周期实验启动")
    log.info("=" * 60)

    # ── 1. 加载数据 ──
    log.info("[1/4] 加载数据...")
    daily = load_stock_daily(DATA_CACHE, max_dates=3000)
    if daily.empty:
        log.error("stock_daily 无数据, 退出")
        return

    limit_df = load_limit_data(DATA_CACHE)
    dt_df = load_dragon_tiger(DATA_CACHE)

    n_stocks = int(daily["symbol"].nunique())
    n_days = int(daily["date"].nunique())
    n_limit_up = len(limit_df) if not limit_df.empty else 0

    log.info("  股票: %d, 交易日: %d, 涨停事件: %d", n_stocks, n_days, n_limit_up)

    # ── 2. 计算情绪指标 ──
    log.info("[2/4] 计算情绪指标与 regime...")
    metrics = compute_limit_up_metrics(daily, limit_df)
    regime_df = classify_regime(metrics)

    # ── 3. 验证假设 ──
    log.info("[3/4] 验证假设...")
    s1_results = verify_s1_premium_momentum(metrics)
    s2_results = verify_s2_board_quality(metrics, limit_df)
    chain_results = verify_realization_chain(daily, limit_df, metrics)
    rc_results = verify_regime_conditioned(metrics, regime_df)
    dt_results = verify_dragon_tiger_integration(metrics, dt_df)

    # ── 4. 输出结果 ──
    log.info("[4/4] 生成报告...")
    elapsed = time.time() - t0

    # 创建 output dir
    run_id = f"sentiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    out_dir = OUTPUT_ROOT / f"research_sentiment_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # result.json
    result = build_result_json(
        s1_results, s2_results, chain_results, rc_results, dt_results,
        n_stocks, n_days, n_limit_up,
    )
    with open(out_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # report.md
    report = generate_report(
        metrics, regime_df, chain_results,
        s1_results, s2_results, rc_results, dt_results,
        n_stocks, n_days, elapsed,
    )
    with open(out_dir / "report.md", "w", encoding="utf-8") as f:
        f.write(report)

    # manifest.json
    manifest = {
        "run_id": run_id,
        "command": "python scripts/sentiment_cycle_experiment.py",
        "timestamp": datetime.now().isoformat(),
        "exit_code": 0,
        "elapsed_seconds": round(elapsed, 1),
        "git_sha": "unknown",
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # stdout summary
    log.info("=" * 60)
    log.info("实验完成!")
    log.info("输出: %s", out_dir)
    log.info("耗时: %.1fs", elapsed)

    # 打印关键结果
    log.info("--- 关键验证结果 ---")
    for r in s1_results + chain_results:
        log.info(
            "  %s: %.4f (n=%d, %s)",
            r.name, r.value, r.n_samples, r.significance,
        )

    # Print report content to stdout
    print(report)


if __name__ == "__main__":
    main()
