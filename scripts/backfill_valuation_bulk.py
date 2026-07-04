"""
批量回填 stock_valuation 数据
使用 Tushare daily_basic(trade_date=...) 批量获取全市场股票估值数据
仅回填损坏（<1000只）或缺失的日期，不覆盖已有有效数据
"""
import os, sys, time, warnings
from analysis_v2.core.config import TUSHARE_TOKEN
from pathlib import Path
import pandas as pd
import numpy as np
from analysis_v2.core.field_mapping import normalize_symbol


warnings.filterwarnings("ignore")

# ── 配置 ──
CACHE = Path("data_cache/market_data/daily")
STOCK_DAILY_DIR = CACHE / "stock_daily"
STOCK_VALUATION_DIR = CACHE / "stock_valuation"
TUSHARE_TOKEN = os.environ.get("ANALYSIS_TUSHARE_TOKEN",
    "4b33969578cd316eb788f60605711745360834aded78ac672f2a0537")
API_DELAY = 0.35  # Tushare 限速 ≈ 200 calls/min

# ── 字段映射（Tushare -> 内部 schema）──
COLUMN_MAP = {
    "trade_date": "date",
    "pe": "pe_ratio_static",
    "pe_ttm": "pe_ratio",
    "pb": "pb_ratio",
    "ps": "ps_ratio_static",
    "ps_ttm": "ps_ratio",
    "total_mv": "market_cap",
    "circ_mv": "circulating_market_cap",
    "dv_ratio": "dv_ratio",
    "dv_ttm": "dv_ttm",
    "turnover_rate": "turnover_ratio",
    "total_share": "total_shares",
    "float_share": "circulating_shares",
}
API_FIELDS = list(COLUMN_MAP.keys()) + ["ts_code"]

# 内部 schema columns
SCHEMA_COLS = [
    "symbol", "date", "pe_ratio", "pb_ratio", "ps_ratio",
    "pcf_ratio", "peg_ratio", "market_cap", "circulating_market_cap",
    "total_shares", "circulating_shares", "dv_ratio", "dv_ttm",
    "turnover_ratio", "_source",
]


def needs_backfill(d: str) -> bool:
    """检查某日期是否需要回填"""
    dpath = STOCK_VALUATION_DIR / f"date={d}"
    if not dpath.exists():
        return True
    files = list(dpath.glob("*.parquet"))
    if not files:
        return True
    try:
        df = pd.read_parquet(files[0])
        if len(df) < 1000:
            return True
        # 已有 dv_ratio 数据说明已经回填过
        if "dv_ratio" in df.columns and df["dv_ratio"].notna().sum() > 100:
            return False
        return False  # Has stocks (>1000) but no dv_ratio - keep old format
    except Exception:
        return True




def fetch_and_store(d: str) -> int:
    """Fetch daily_basic for one date and write to parquet"""
    import tushare as ts
    ts.set_token(TUSHARE_TOKEN)
    pro = ts.pro_api()

    raw = pro.daily_basic(
        trade_date=d.replace("-", ""),
        fields=",".join(API_FIELDS),
    )
    if raw is None or raw.empty:
        return 0

    # Column mapping & clean
    df = raw.rename(columns=COLUMN_MAP)
    df["date"] = pd.to_datetime(df["date"])
    df["symbol"] = df["ts_code"].apply(normalize_symbol)
    df = df.drop(columns=["ts_code"])

    # Scale market_cap from 万元 → 元
    for col in ["market_cap", "circulating_market_cap"]:
        if col in df.columns:
            df[col] = df[col].astype(float) * 10000

    # Ensure all schema columns exist (fill missing with NaN)
    for col in SCHEMA_COLS:
        if col not in df.columns:
            df[col] = np.nan

    # Keep only schema columns
    df = df[SCHEMA_COLS]
    df["_source"] = "tushare_backfill"

    # Write parquet (partitioned by date)
    part_dir = STOCK_VALUATION_DIR / f"date={d}"
    part_dir.mkdir(parents=True, exist_ok=True)
    out_path = part_dir / "data.parquet"
    df.to_parquet(out_path, index=False)
    return len(df)


def main():
    import tushare as ts  # verify tushare works
    ts.set_token(TUSHARE_TOKEN)

    # Get trading dates from stock_daily
    dates = sorted([
        d.split("=")[1] for d in os.listdir(STOCK_DAILY_DIR)
        if d.startswith("date=")
    ])
    dates = [d for d in dates if "2025-09-01" <= d <= "2026-06-26"]

    # Filter to dates that actually need backfill
    backfill_dates = [d for d in dates if needs_backfill(d)]
    print(f"Total dates: {len(dates)}, needs backfill: {len(backfill_dates)}")

    if backfill_dates:
        print(f"Backfill dates (first/last 5): {backfill_dates[:5]} ... {backfill_dates[-5:]}")
    else:
        print("No dates need backfill.")
        return

    # Fetch and store
    total_rows = 0
    for i, d in enumerate(backfill_dates):
        if i > 0:
            time.sleep(API_DELAY)
        try:
            n = fetch_and_store(d)
            total_rows += n
            print(f"  [{i+1}/{len(backfill_dates)}] {d}: {n} rows")
        except Exception as e:
            print(f"  [{i+1}/{len(backfill_dates)}] {d}: FAILED: {e}")

    print(f"\nDone. Backfilled {len(backfill_dates)} dates, {total_rows} total rows")

    # Verify latest dates
    print("\nVerification (last 5 dates):")
    latest_dates = sorted([
        d.split("=")[1] for d in os.listdir(STOCK_VALUATION_DIR)
        if d.startswith("date=")
    ])
    for d in latest_dates[-5:]:
        try:
            f = STOCK_VALUATION_DIR / f"date={d}" / "data.parquet"
            if not f.exists():
                print(f"  {d}: NO FILE")
                continue
            df = pd.read_parquet(f)
            dv_ok = df["dv_ratio"].notna().sum() if "dv_ratio" in df.columns else 0
            print(f"  {d}: {len(df)} stocks, dv_ratio={dv_ok} non-null")
        except Exception as e:
            print(f"  {d}: verify failed: {e}")


if __name__ == "__main__":
    main()
