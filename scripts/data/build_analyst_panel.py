#!/usr/bin/env python3
"""
构建分析师预期日频面板
==============================

基于业绩预告 (performance_forecast) 构建分析师预期日频面板：
对每个 (symbol, trading_day)，使用该日之前最新的业绩预告同比变动幅度作为代理信号。

业绩预告 (预增/预减/首亏 + change_ratio) 是企业发布的盈利前瞻，
与分析师一致预期在精神上同向 —— 都反映"市场对公司未来盈利的预期"。

输出:
  data_cache/temp/evaluation/market_analysis/analyst_panel.csv
  columns: [date, symbol, change_ratio, forecast_type, period, announce_date]
"""

from __future__ import annotations

import glob
import logging
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("analyst_panel")

CACHE_DIR = Path("data_cache/market_data/event/performance_forecast")
OUTPUT_DIR = Path("data_cache/temp/evaluation/market_analysis")
MERGED_DAILY = OUTPUT_DIR / "merged_daily_alpha.csv"

PANEL_OUT = OUTPUT_DIR / "analyst_panel.csv"


def load_forecasts() -> pd.DataFrame:
    """加载所有业绩预告，按 (symbol, period) 去重保留最新公告。"""
    files = sorted(glob.glob(str(CACHE_DIR / "announce_date=*" / "data.parquet")))
    logger.info("加载 %d 个分区...", len(files))
    dfs = []
    for i, f in enumerate(files):
        if i % 200 == 0:
            logger.info("  [%d/%d]", i, len(files))
        try:
            df = pd.read_parquet(f)
            dfs.append(df)
        except Exception as e:
            logger.warning("  %s: %s", f, e)
    if not dfs:
        return pd.DataFrame()
    full = pd.concat(dfs, ignore_index=True)
    full = full[full["change_ratio_lower"].notna()].copy()
    full = full.sort_values("announce_date").drop_duplicates(
        subset=["symbol", "period"], keep="last"
    )
    full = full.rename(columns={"change_ratio_lower": "change_ratio"})
    logger.info("有效预测: %d 行, %d 唯一 symbol", len(full), full["symbol"].nunique())
    return full[
        ["symbol", "announce_date", "period", "forecast_type", "change_ratio"]
    ].reset_index(drop=True)


def load_calendar() -> pd.DatetimeIndex:
    df = pd.read_csv(MERGED_DAILY, usecols=["date"])
    df["date"] = pd.to_datetime(df["date"])
    cal = pd.DatetimeIndex(sorted(df["date"].unique()))
    logger.info(
        "交易日历: %s → %s (%d 天)", cal.min().date(), cal.max().date(), len(cal)
    )
    return cal


def build_panel(forecasts: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """对每个 symbol，构建 [首份预测-7d, today] 的日频面板，merge_asof 取最新预测。"""
    forecasts = forecasts.sort_values("announce_date").reset_index(drop=True)
    sym_first = forecasts.groupby("symbol")["announce_date"].min().sort_values()
    symbols = sym_first.index.tolist()
    logger.info("构建面板: %d symbols × %d days", len(symbols), len(calendar))

    panel_parts: list[pd.DataFrame] = []
    for i, sym in enumerate(symbols):
        if i % 500 == 0:
            logger.info("  [%d/%d] %s", i, len(symbols), sym)
        sym_fc = forecasts[forecasts["symbol"] == sym]
        if sym_fc.empty:
            continue
        first_ad = sym_fc["announce_date"].min()
        grid_start = max(first_ad - pd.Timedelta(days=7), calendar.min())
        grid_dates = calendar[calendar >= grid_start]
        if len(grid_dates) == 0:
            continue
        grid = pd.DataFrame({"date": grid_dates})
        merged = pd.merge_asof(
            grid,
            sym_fc[["announce_date", "change_ratio", "forecast_type", "period"]],
            left_on="date",
            right_on="announce_date",
            direction="backward",
        )
        merged["symbol"] = sym
        panel_parts.append(merged)

    panel = pd.concat(panel_parts, ignore_index=True)
    return panel[
        ["date", "symbol", "announce_date", "period", "forecast_type", "change_ratio"]
    ]


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    forecasts = load_forecasts()
    if forecasts.empty:
        logger.error("没有业绩预告数据可加载")
        return 1
    calendar = load_calendar()
    panel = build_panel(forecasts, calendar)
    panel.to_csv(PANEL_OUT, index=False)
    logger.info("写入 %s: %d 行", PANEL_OUT, len(panel))
    logger.info(
        "覆盖率: %d symbols × %d days, change_ratio 非空率 %.2f%%",
        panel["symbol"].nunique(),
        panel["date"].nunique(),
        100 * panel["change_ratio"].notna().mean(),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
