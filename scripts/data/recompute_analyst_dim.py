#!/usr/bin/env python3
"""
重算 Analyst 维度的日频 alpha 并替换到 merged_daily_alpha.csv
================================================================

输入:
  - data_cache/temp/evaluation/market_analysis/analyst_panel.csv
      (build_analyst_panel.py 输出: date, symbol, change_ratio, ...)
  - data_cache/market_data/daily/stock_daily/
      (每日个股收盘价)

方法:
  每日截面按 change_ratio 排序，取 Top 10% 的次日收益均值 - 全市场次日收益均值
  即为 Analyst 维度日频 alpha。

输出:
  - data_cache/temp/evaluation/market_analysis/analyst_daily_alpha.csv
  - data_cache/temp/evaluation/market_analysis/merged_daily_alpha.csv
      (原文件 + 替换 Analyst 列)
"""
from __future__ import annotations

import glob
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("recompute_analyst")

OUTPUT_DIR = Path("data_cache/temp/evaluation/market_analysis")
PANEL_FILE = OUTPUT_DIR / "analyst_panel.csv"
STOCK_DAILY_DIR = Path("data_cache/market_data/daily/stock_daily")
MERGED_DAILY = OUTPUT_DIR / "merged_daily_alpha.csv"
ALPHA_OUT = OUTPUT_DIR / "analyst_daily_alpha.csv"

TOP_PCT = 0.10
MIN_N = 30  # 至少 30 只股票有数据才算有效


def load_panel() -> pd.DataFrame:
    df = pd.read_csv(PANEL_FILE)
    df["date"] = pd.to_datetime(df["date"])
    logger.info("panel: %d 行, %d symbols", len(df), df["symbol"].nunique())
    return df


def compute_next_day_returns() -> pd.DataFrame:
    """从 stock_daily 计算次日收益率 close/pre_close - 1。"""
    files = sorted(glob.glob(str(STOCK_DAILY_DIR / "date=*" / "data.parquet")))
    logger.info("加载 stock_daily (%d 个分区)...", len(files))
    rows = []
    for i, f in enumerate(files):
        if i % 500 == 0 and i > 0:
            logger.info("  [%d/%d]", i, len(files))
        try:
            d = pd.read_parquet(f, columns=["symbol", "date", "close", "pre_close"])
            d = d.dropna(subset=["close", "pre_close"])
            d = d[d["pre_close"] > 0]
            rows.append(d)
        except Exception:  # noqa: BLE001
            pass
    full = pd.concat(rows, ignore_index=True)
    full["date"] = pd.to_datetime(full["date"])
    full["next_ret"] = full["close"] / full["pre_close"] - 1.0
    logger.info("次日收益: %d 行", len(full))
    return full[["symbol", "date", "next_ret"]]


def compute_daily_alpha(panel: pd.DataFrame, rets: pd.DataFrame) -> pd.DataFrame:
    merged = panel.merge(rets, on=["date", "symbol"], how="inner")
    merged = merged.dropna(subset=["change_ratio", "next_ret"])
    logger.info("merged: %d 行, %d days", len(merged), merged["date"].nunique())

    def per_date(g: pd.DataFrame) -> pd.Series:
        if len(g) < MIN_N:
            return pd.Series(
                {"analyst_alpha": np.nan, "n_top": 0, "n_all": int(len(g))}
            )
        cutoff = g["change_ratio"].quantile(1 - TOP_PCT)
        top = g[g["change_ratio"] >= cutoff]
        return pd.Series(
            {
                "analyst_alpha": float(top["next_ret"].mean() - g["next_ret"].mean()),
                "n_top": int(len(top)),
                "n_all": int(len(g)),
            }
        )

    out = merged.groupby("date").apply(per_date, include_groups=False).reset_index()
    return out


def replace_in_merged(daily_alpha: pd.DataFrame) -> None:
    df = pd.read_csv(MERGED_DAILY)
    df["date"] = pd.to_datetime(df["date"])
    before = df["Analyst"].notna().sum()
    df = df.drop(columns=["Analyst"]).merge(
        daily_alpha[["date", "analyst_alpha"]].rename(columns={"analyst_alpha": "Analyst"}),
        on="date",
        how="left",
    )
    after = df["Analyst"].notna().sum()
    df.to_csv(MERGED_DAILY, index=False)
    logger.info("merged_daily_alpha.csv: Analyst 非空 %d → %d", before, after)


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not PANEL_FILE.exists():
        logger.error("panel 不存在: %s (先跑 build_analyst_panel.py)", PANEL_FILE)
        return 1
    panel = load_panel()
    rets = compute_next_day_returns()
    daily = compute_daily_alpha(panel, rets)
    daily.to_csv(ALPHA_OUT, index=False)
    logger.info("写入 %s: %d days, mean=%.4f bp", ALPHA_OUT, len(daily),
                daily["analyst_alpha"].mean() * 1e4)
    replace_in_merged(daily)
    return 0


if __name__ == "__main__":
    sys.exit(main())
