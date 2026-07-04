#!/usr/bin/env python3
"""
回填分析师预期数据 (2014-2026)
====================================

业绩预告 (performance_forecast) 是企业发布的盈利前瞻，可作为"分析师预期"
的代理信号：包含预告类型(预增/预减/首亏)与同比变动幅度。

akshare 接口 ``stock_yjyg_em(date=YYYYMMDD)`` 一次拉取某个报告期(Q1/H1/Q3/Annual)
对应的所有业绩预告，覆盖 2008-12-31 至今。

输出:
  data_cache/market_data/event/performance_forecast/announce_date=YYYY-MM-DD/data.parquet

用法:
  python scripts/data/backfill_analyst_data.py --years 2014:2026
  python scripts/data/backfill_analyst_data.py --years 2024:2026   # 仅补空缓存
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import akshare as ak
import pandas as pd
from analysis_v2.core.field_mapping import normalize_symbol


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("backfill_analyst")

CACHE_DIR = Path("data_cache/market_data/event/performance_forecast")

# 报告期: Q1=03-31, H1=06-30, Q3=09-30, Annual=12-31
REPORT_PERIODS = ["0331", "0630", "0930", "1231"]


# ── 工具函数 ─────────────────────────────────────────────────────────


def normalize_code(code):
    code = str(code).strip()
    if not code.isdigit():
        return code.lower()
    if code.startswith(("60", "68", "90", "5")):
        return f"{code}.sh"
    if code.startswith(("00", "30", "20")):
        return f"{code}.sz"
    if code.startswith(("8", "4")):
        return f"{code}.bj"
    return code.lower()


def fetch_one(report_date: str, retries: int = 3) -> pd.DataFrame | None:
    """拉取单期业绩预告，带指数退避。"""
    for attempt in range(retries):
        try:
            df = ak.stock_yjyg_em(date=report_date)
            if df is None or df.empty:
                return None
            return df
        except Exception as e:  # noqa: BLE001
            msg = str(e)[:80]
            if attempt < retries - 1:
                wait = 2 ** attempt
                logger.warning("  %s 第 %d 次失败 (%s)，%ds 后重试", report_date, attempt + 1, msg, wait)
                time.sleep(wait)
            else:
                logger.error("  %s 三次均失败: %s", report_date, msg)
                return None
    return None


def normalize(raw: pd.DataFrame, report_date: str) -> pd.DataFrame:
    """akshare 原始数据 → 缓存 schema。"""
    col_map = {
        "股票代码": "symbol_raw",
        "公告日期": "announce_date",
        "预测数值": "forecast_value",
        "业绩变动幅度": "change_ratio",
        "预告类型": "forecast_type",
    }
    df = raw.rename(columns=col_map)
    df["symbol"] = df["symbol_raw"].apply(normalize_symbol)

    rd = pd.Timestamp(f"{report_date[:4]}-{report_date[4:6]}-{report_date[6:8]}")
    df["period"] = f"{rd.year}-{rd.month:02d}"

    df["announce_date"] = pd.to_datetime(df["announce_date"], errors="coerce")
    df["change_ratio_lower"] = pd.to_numeric(df["change_ratio"], errors="coerce")
    df["change_ratio_upper"] = df["change_ratio_lower"]
    df["net_profit_lower"] = pd.to_numeric(df["forecast_value"], errors="coerce")
    df["net_profit_upper"] = df["net_profit_lower"]
    df["forecast_type"] = df["forecast_type"].astype("string").fillna(pd.NA)

    out = df[
        [
            "symbol",
            "announce_date",
            "period",
            "forecast_type",
            "net_profit_lower",
            "net_profit_upper",
            "change_ratio_lower",
            "change_ratio_upper",
        ]
    ].copy()
    out = out.dropna(subset=["announce_date", "symbol"])
    return out


def save_partitioned(rows: pd.DataFrame) -> int:
    """按 announce_date 分区写入 parquet，已有真实数据则跳过。"""
    rows["announce_date"] = pd.to_datetime(rows["announce_date"]).dt.normalize()
    written = 0
    for ad, grp in rows.groupby(rows["announce_date"].dt.date):
        ad_str = ad.strftime("%Y-%m-%d")
        out_dir = CACHE_DIR / f"announce_date={ad_str}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "data.parquet"

        existing: pd.DataFrame | None = None
        if out_file.exists():
            try:
                existing = pd.read_parquet(out_file)
                if (
                    "change_ratio_lower" in existing.columns
                    and existing["change_ratio_lower"].notna().sum() > 0
                ):
                    continue
            except Exception:  # noqa: BLE001
                existing = None

        if existing is not None and not existing.empty:
            combined = pd.concat([existing, grp], ignore_index=True)
            combined = combined.drop_duplicates(
                subset=["symbol", "announce_date", "period"], keep="last"
            )
        else:
            combined = grp.copy()

        combined.to_parquet(out_file, index=False)
        written += 1
    return written


# ── 主流程 ─────────────────────────────────────────────────────────


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--years",
        default="2014:2026",
        help="年份范围，冒号分隔，如 2014:2026",
    )
    parser.add_argument(
        "--rate-limit",
        type=float,
        default=0.5,
        help="每两次请求间隔秒数（防封）",
    )
    args = parser.parse_args()

    a, b = args.years.split(":")
    years = range(int(a), int(b) + 1)

    report_dates: list[str] = []
    for y in years:
        for p in REPORT_PERIODS:
            report_dates.append(f"{y}{p}")

    today = pd.Timestamp.today().normalize()
    report_dates = [
        d
        for d in report_dates
        if pd.Timestamp(f"{d[:4]}-{d[4:6]}-{d[6:8]}") <= today
    ]

    logger.info("开始回填 %d 个财报期，区间 %d-%d", len(report_dates), years.start, years.stop - 1)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    success = 0
    failed: list[str] = []

    for i, rd in enumerate(report_dates, 1):
        logger.info("[%d/%d] %s ...", i, len(report_dates), rd)
        raw = fetch_one(rd)
        if raw is None:
            failed.append(rd)
            time.sleep(args.rate_limit)
            continue

        try:
            rows = normalize(raw, rd)
        except Exception as e:  # noqa: BLE001
            logger.error("  normalize 失败 %s: %s", rd, e)
            failed.append(rd)
            time.sleep(args.rate_limit)
            continue

        if len(rows) == 0:
            logger.warning("  %s 无有效行", rd)
            time.sleep(args.rate_limit)
            continue

        written = save_partitioned(rows)
        total_rows += len(rows)
        success += 1
        logger.info("  → %d 行，%d 分区写入", len(rows), written)

        time.sleep(args.rate_limit)

    logger.info("")
    logger.info("=== 回填完成 ===")
    logger.info("成功 %d/%d 期，共 %d 行", success, len(report_dates), total_rows)
    if failed:
        logger.warning("失败: %s", ", ".join(failed))

    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
