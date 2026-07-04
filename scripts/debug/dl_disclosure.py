#!/usr/bin/env python3
"""Download disclosure_date from Tushare"""
import pandas as pd
from pathlib import Path
import os, sys, time

PROJ = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJ))
os.chdir(str(PROJ))

import dotenv
dotenv.load_dotenv(os.path.join(str(PROJ), '.env'))

import tushare as ts

TUSHARE_TOKEN = os.environ.get("ANALYSIS_TUSHARE_TOKEN")
ts.set_token(TOKEN)
pro = ts.pro_api(timeout=30)

MARKET_DATA = PROJ / "data_cache" / "market_data"
SLEEP = 0.35
td = MARKET_DATA / "event" / "disclosure_date"

if td.exists() and any(td.iterdir()):
    print("disclosure_date: 已有数据, 跳过")
    sys.exit(0)

si_dir = MARKET_DATA / "meta" / "stock_info"
for p in sorted(si_dir.iterdir()):
    try:
        if not (p / "data.parquet").exists():
            continue
        stocks = pd.read_parquet(p / "data.parquet")["symbol"].tolist()
    except:
        continue

    stocks = stocks[:100]  # 100 samples
    print(f"disclosure_date: {len(stocks)} stocks")

    frames = []
    for i, s in enumerate(stocks):
        ts_code = s.upper()
        if i % 20 == 0:
            print(f"  [{i}/{len(stocks)}] {ts_code}")
        try:
            df_s = pro.disclosure_date(ts_code=ts_code)
            if df_s is not None and not df_s.empty:
                df_s["report_date"] = df_s["actual_date"].fillna(df_s["ann_date"])
                df_s["symbol"] = ts_code.lower()
                frames.append(df_s)
        except Exception as e:
            if i < 5:
                print(f"    error: {e}")
        time.sleep(SLEEP)

    if not frames:
        print("disclosure_date: 无数据")
        sys.exit(1)

    df = pd.concat(frames, ignore_index=True)
    df = df.drop(columns=["ann_date", "pre_date", "actual_date"], errors="ignore")
    print(f"  Total: {len(df)} rows")

    td.mkdir(parents=True, exist_ok=True)
    parts = 0
    for d_val in df["report_date"].astype(str).unique():
        if d_val in ("None", "nan", ""):
            continue
        part_dir = td / f"report_date={d_val}"
        part_dir.mkdir(exist_ok=True)
        df[df["report_date"].astype(str) == d_val].to_parquet(part_dir / "data.parquet", index=False)
        parts += 1

    print(f"✅ disclosure_date: {parts} partitions, {td}")
    break
