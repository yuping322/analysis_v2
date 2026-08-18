"""补齐最近几个交易日的 stock_daily 数据（走 StoreManager 标准写入）。

背景：sync 框架 stage 0 (stock_daily) 近期静默漏拉 7/24~8/3 的分区，
导致市场评估只有端点 7/23 和 8/3。本脚本直接从 tushare daily(trade_date=)
逐日拉取，经 StoreManager.upsert_write 按注册 schema 写入，保证 schema 一致。

用法: uv run python3 scripts/debug/backfill_recent_stock_daily.py
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import tushare as ts

from analysis_v2.core.config import CACHE_DIR, TUSHARE_TOKEN
from analysis_v2.core.store.manager import StoreManager
from analysis_v2.schemas.base import TABLES

# 需要补齐的交易日（周一~周五，不含周六日）
DATES = [
    "20260724",
    "20260727",
    "20260728",
    "20260729",
    "20260730",
    "20260731",
    "20260803",
]


def main() -> None:
    ts.set_token(TUSHARE_TOKEN)
    pro = ts.pro_api()
    store = StoreManager(CACHE_DIR / "market_data", table_registry=TABLES)

    for d in DATES:
        df = pro.daily(trade_date=d)
        if df is None or df.empty:
            print(f"{d}: NO DATA from tushare, skip")
            continue

        df = df.rename(
            columns={
                "ts_code": "symbol",
                "trade_date": "date",
                "pct_chg": "change_pct",
                "vol": "volume",
            }
        )
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.date
        # 派生 amplitude（幅%）与 turnover_rate
        df["amplitude"] = (df["high"] - df["low"]) / df["pre_close"] * 100
        df["turnover_rate"] = None
        df["adjust"] = "none"
        df["_source"] = "tushare"
        cols = [
            "symbol",
            "date",
            "open",
            "high",
            "low",
            "close",
            "pre_close",
            "change",
            "change_pct",
            "amplitude",
            "volume",
            "amount",
            "turnover_rate",
            "adjust",
            "_source",
        ]
        df = df[cols]
        part_date = dt.date.fromisoformat(f"{d[:4]}-{d[4:6]}-{d[6:]}")
        n = store.upsert_write(
            "stock_daily",
            df,
            partition_value=str(part_date),
        )
        print(f"{d} -> wrote {n} rows (input {len(df)})")


if __name__ == "__main__":
    main()
