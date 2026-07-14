# ruff: noqa
"""批量下载目标 ETF 日线到本地 parquet 缓存。

由于 `analysis-v2 data fetch` 自动补全对 etf_hist 的起始日期处理不完整，
这里直接用 TushareDataSource 拉 2020-01-01 至今的数据，写入
`data_cache/market_data/daily/etf_hist/date=YYYY-MM-DD/data.parquet`，
与框架缓存格式保持一致。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from analysis_v2.data.tushare_adapter import TushareDataSource

# 目标 ETF 池：宽基 + 行业 + 主题 + 商品 + 跨境 + 债券货币
TARGET_ETFS = [
    # 宽基
    "510300.SH", "510050.SH", "510500.SH", "512100.SH", "159915.SZ", "588000.SH",
    # 金融地产
    "512880.SH", "512800.SH", "512200.SH",
    # 消费医药
    "512690.SH", "159928.SZ", "512010.SH", "512170.SH",
    # 科技制造
    "512760.SH", "512480.SH", "515700.SH", "515030.SH", "515050.SH",
    # 周期商品
    "159980.SZ", "518880.SH",
    # 跨境
    "513100.SH", "513500.SH", "513050.SH", "513180.SH",
    # 债券货币
    "511010.SH", "511220.SH", "511880.SH",
    # 新增主题
    "589090.SH",  # 科创AI
    "589230.SH",  # 科创人工智能
    "159272.SZ",  # 机器人
    "517770.SH",  # 游戏传媒
    "159869.SZ",  # 游戏
    "560080.SH",  # 中药
    "159297.SZ",  # 港股通创新药
    "159153.SZ",  # 消费电子
    "159273.SZ",  # 云计算
    "516700.SH",  # 大数据
    "159701.SZ",  # 物联网
    "159667.SZ",  # 工业母机
    "159715.SZ",  # 稀土
    "512620.SH",  # 农业
    "159172.SZ",  # 养殖
    "562510.SH",  # 旅游
    "515730.SH",  # 家居家电
    "159133.SZ",  # 化工
    "159787.SZ",  # 建材
    "516530.SH",  # 物流
    "513360.SH",  # 教育
]

START_DATE = "2020-01-01"
END_DATE = "2026-07-03"
CACHE_DIR = Path("data_cache/market_data/daily/etf_hist")


def main():
    src = TushareDataSource()
    all_data = []
    for code in TARGET_ETFS:
        print(f"Fetching {code} ...")
        try:
            df = src.get_etf_hist(code, start_date=START_DATE, end_date=END_DATE)
            if df.empty:
                print(f"  WARNING: empty data for {code}")
                continue
            df = df.reset_index()
            df = df.rename(columns={
                "ts_code": "etf_code",
                "date": "date",
                "open": "open",
                "high": "high",
                "low": "low",
                "close": "close",
                "vol": "volume",
                "amount": "amount",
            })
            df["etf_code"] = code
            df["_source"] = "tushare"
            df = df[["etf_code", "date", "open", "high", "low", "close", "volume", "amount", "_source"]]
            df["date"] = pd.to_datetime(df["date"])
            all_data.append(df)
            print(f"  rows: {len(df)}")
        except Exception as e:
            print(f"  ERROR: {e}")

    if not all_data:
        print("No data downloaded")
        return

    full_df = pd.concat(all_data, ignore_index=True)
    full_df["date"] = pd.to_datetime(full_df["date"])

    # 按 date 分区写入 parquet
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for date, group in full_df.groupby(full_df["date"].dt.date):
        out_dir = CACHE_DIR / f"date={date}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "data.parquet"

        # 如果已有数据，合并去重
        if out_file.exists():
            existing = pd.read_parquet(out_file)
            combined = pd.concat([existing, group], ignore_index=True)
            combined = combined.drop_duplicates(["etf_code", "date"])
        else:
            combined = group

        combined.to_parquet(out_file, index=False)
        print(f"Wrote {out_file} ({len(combined)} rows)")

    print(f"\nDone. Total rows: {len(full_df)}")


if __name__ == "__main__":
    main()
