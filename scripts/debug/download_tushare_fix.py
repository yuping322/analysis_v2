import os
#!/usr/bin/env python3
"""下载 index_spot 和 disclosure_date"""
from __future__ import annotations
import logging, os, sys, time
from pathlib import Path

import dotenv; dotenv.load_dotenv()
import pandas as pd
import tushare as ts

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("download")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import analysis_v2.core.schemas.daily as _ds
from analysis_v2.core.schemas.base import TABLES

MARKET_DATA = Path("data_cache") / "market_data"
TUSHARE_TOKEN = os.environ.get("ANALYSIS_TUSHARE_TOKEN")
SLEEP = 0.35

ts.set_token(TUSHARE_TOKEN)
pro = ts.pro_api(timeout=30)


def download_index_spot():
    ct = TABLES.get("index_spot")
    td = MARKET_DATA / ct.storage_layer / "index_spot"
    td = td.resolve()
    
    if td.exists() and any(td.iterdir()):
        logger.info("index_spot: 已有数据，跳过")
        return True

    # Get dates
    cal_dir = MARKET_DATA / "meta" / "trading_calendar"
    dates = []
    if cal_dir.exists():
        for p in sorted(cal_dir.iterdir()):
            try:
                if not (p / "data.parquet").exists(): continue
                cal = pd.read_parquet(p / "data.parquet")
                if "cal_date" in cal.columns:
                    dates.extend(cal["cal_date"].dropna().astype(str).tolist())
            except:
                pass
    if not dates:
        dates = [d.strftime("%Y%m%d") for d in pd.date_range(end="2026-07-03", periods=252, freq="B")]
    dates = sorted(set(dates))[-252:]
    logger.info(f"index_spot: {len(dates)} 个交易日")

    frames = []
    for i, d in enumerate(dates):
        try:
            df_d = pro.index_daily(trade_date=d.replace("-", ""))
            if df_d is not None and not df_d.empty:
                df_d["date"] = d
                frames.append(df_d)
                if len(frames) % 50 == 1:
                    logger.info(f"  [{len(frames)}/{len(dates)}] last: {d}")
        except Exception as e:
            if i < 3: logger.warning(f"  {d}: {e}")
        time.sleep(SLEEP)

    if not frames:
        logger.error("index_spot: 无数据")
        return False

    df = pd.concat(frames, ignore_index=True)
    logger.info(f"index_spot: {len(df)} 行, {len(frames)} 个交易日有数据")
    
    td.mkdir(parents=True, exist_ok=True)
    for d_val in df["date"].astype(str).unique():
        part_dir = td / f"date={d_val}"
        part_dir.mkdir(exist_ok=True)
        df[df["date"].astype(str) == d_val].to_parquet(part_dir / "data.parquet", index=False)
    
    n_parts = len(df["date"].unique())
    logger.info(f"✅ index_spot: {n_parts} 分区, 保存到 {td}")
    return True


def download_disclosure_date():
    ct = TABLES.get("disclosure_date")
    td = MARKET_DATA / ct.storage_layer / "disclosure_date"
    td = td.resolve()
    
    if td.exists() and any(td.iterdir()):
        logger.info("disclosure_date: 已有数据，跳过")
        return True

    si_dir = MARKET_DATA / "meta" / "stock_info"
    if not si_dir.exists():
        logger.error("disclosure_date: stock_info 目录不存在")
        return False

    for p in sorted(si_dir.iterdir()):
        try:
            if not (p / "data.parquet").exists(): continue
            stocks = pd.read_parquet(p / "data.parquet")["symbol"].tolist()
        except:
            continue

        # Use first 500 stocks (sample)
        stocks = stocks[:100]
        logger.info(f"disclosure_date: {len(stocks)} 只股票")

        frames = []
        errors = 0
        for i, s in enumerate(stocks):
            try:
                df_s = pro.disclosure_date(ts_code=s, start_date="20000101", end_date="20260703")
                if df_s is not None and not df_s.empty:
                    df_s = df_s.rename(columns={"ann_date": "report_date"})
                    df_s["symbol"] = s
                    frames.append(df_s)
            except Exception as e:
                errors += 1
                if errors > 5:
                    logger.warning(f"  Too many errors ({errors}), stopping")
                    break
            if (i + 1) % 20 == 0:
                logger.info(f"  [{i+1}/{len(stocks)}] stocks done")
            time.sleep(SLEEP)

        if not frames:
            logger.warning("disclosure_date: 无数据")
            return False

        df = pd.concat(frames, ignore_index=True)
        logger.info(f"disclosure_date: {len(df)} 行")
        
        td.mkdir(parents=True, exist_ok=True)
        for d_val in df["report_date"].astype(str).unique():
            part_dir = td / f"report_date={d_val}"
            part_dir.mkdir(exist_ok=True)
            df[df["report_date"].astype(str) == d_val].to_parquet(part_dir / "data.parquet", index=False)
        
        n_parts = len(df["report_date"].unique())
        logger.info(f"✅ disclosure_date: {n_parts} 分区, 保存到 {td}")
        return True
    
    return False


if __name__ == "__main__":
    download_index_spot()
    download_disclosure_date()
    logger.info("完成")
