#!/usr/bin/env python3
"""
Comprehensive data gap filler for analysis_v2.

Fills P0/P1 data gaps across the data cache using Tushare + akshare.

Gaps:
  P0: ah_premium (1d corrupted), bond_yield (stale 2021), stock_minute (43d)
  P1: market_spot (40d), dragon_tiger_detail (52d), news_sentiment_daily (2d),
      foreign_trade (stale 2025-09)
  Some gaps covered by CLI sync (block_deal_summary, sentiment)

Usage:
  python3 scripts/debug/comprehensive_fill_gaps.py --preview
  python3 scripts/debug/comprehensive_fill_gaps.py --all
  python3 scripts/debug/comprehensive_fill_gaps.py --table ah_premium
"""

import os, sys, time, logging, argparse
from analysis_v2.core.config import TUSHARE_TOKEN
from datetime import datetime, date, timedelta
from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"
TUSHARE_TOKEN = os.environ.get("ANALYSIS_TUSHARE_TOKEN", 
    "4b33969578cd316eb788f60605711745360834aded78ac672f2a0537")
os.environ["ANALYSIS_TUSHARE_TOKEN"] = TUSHARE_TOKEN

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stderr)
logger = logging.getLogger("fill_gaps")
RESULTS = {}


def get_existing_dates(dataset: str) -> list[date]:
    dspath = DATA_DIR / dataset
    if not dspath.exists():
        return []
    result = []
    for p in os.listdir(dspath):
        if '=202' in p and os.path.isdir(dspath / p):
            try:
                d = datetime.strptime(p.split('=',1)[1], '%Y-%m-%d').date()
                result.append(d)
            except:
                pass
    return sorted(result)


def write_partitioned(df: pd.DataFrame, dataset: str) -> int:
    """Write pandas df to Hive-partitioned parquet."""
    if df.empty:
        return 0
    if 'date' not in df.columns:
        logger.warning(f"  No date column in data for {dataset}")
        return 0

    df = df.copy()
    df['date'] = pd.to_datetime(df['date']).dt.date
    dates = sorted(df['date'].unique())
    total = 0

    for d in dates:
        if d is None:
            continue
        subset = df[df['date'] == d].copy()
        subset = subset.drop(columns=['date'])
        part_dir = DATA_DIR / dataset / f"date={d:%Y-%m-%d}"
        part_dir.mkdir(parents=True, exist_ok=True)
        out = part_dir / "data.parquet"
        pa_table = pa.Table.from_pandas(subset)
        pq.write_table(pa_table, str(out), compression='zstd')
        total += len(subset)

    return total


def write_simple(dataset: str, df: pd.DataFrame, col_map: dict, 
                 date_col: str = 'date') -> int:
    """Write dataframe with column mapping."""
    df = df.rename(columns=col_map)
    df['_source'] = 'akshare'
    return write_partitioned(df, dataset)


# ══════════════════════════════════════════════════════════════════════
# P0 GAPS
# ══════════════════════════════════════════════════════════════════════

def fill_ah_premium(preview=False) -> int:
    """AH premium from akshare stock_zh_ah_spot_em."""
    import akshare as ak
    spot = ak.stock_zh_ah_spot_em()
    if spot.empty:
        return 0

    spot['date'] = date.today()
    col_map = {
        'A股代码': 'symbol', '名称': 'name', 'H股代码': 'h_symbol',
        '最新价-RMB': 'a_price', '最新价-HKD': 'h_price',
        '比价': 'price_ratio', '溢价': 'premium_rate',
    }
    keep = ['symbol', 'name', 'h_symbol', 'a_price', 'h_price',
            'price_ratio', 'premium_rate', 'date']

    spot = spot.rename(columns=col_map)
    spot = spot[[c for c in keep if c in spot.columns]]
    spot['_source'] = 'akshare'

    logger.info(f"  Fetched {len(spot)} AH premium rows for {date.today()}")
    if preview:
        return len(spot)

    # Clean old corrupted partition
    old = DATA_DIR / 'ah_premium' / 'date=2026-05-08'
    if old.exists():
        import shutil; shutil.rmtree(old)
        logger.info("  Removed corrupted partition")

    # Clean any existing stale partitions
    for d in get_existing_dates('ah_premium'):
        p = DATA_DIR / 'ah_premium' / f'date={d}'
        if p.exists():
            import shutil; shutil.rmtree(p)

    written = write_partitioned(spot, 'ah_premium')
    RESULTS['ah_premium'] = {'status':'ok', 'rows':len(spot)}
    return written


def fill_bond_yield(preview=False) -> int:
    """Bond yield from akshare bond_zh_us_rate."""
    import akshare as ak
    df = ak.bond_zh_us_rate()
    if df.empty:
        return 0

    df['date'] = pd.to_datetime(df['日期']).dt.date
    df['_source'] = 'akshare'
    df = df.drop(columns=['日期'])
    
    logger.info(f"  Fetched {len(df)} rows ({len(df['date'].unique())} dates)")
    if preview:
        return len(df)

    # Remove old stale partitions
    existing = get_existing_dates('bond_yield')
    for d in existing:
        p = DATA_DIR / 'bond_yield' / f'date={d}'
        if p.exists():
            import shutil; shutil.rmtree(p)
    logger.info(f"  Removed {len(existing)} stale partitions")

    written = write_partitioned(df, 'bond_yield')
    RESULTS['bond_yield'] = {'status':'ok', 'rows':written}
    return written


def fill_stock_minute(preview=False) -> int:
    """Stock minute data for key liquid stocks."""
    import akshare as ak
    existing = get_existing_dates('stock_minute')
    
    target = ['000001','000002','000333','002415','002594',
              '600519','600036','600887','601318','600900']
    today = date.today()
    start = today - timedelta(days=15)
    total = 0

    logger.info(f"  Fetching {len(target)} symbols, recent {start} ~ {today}")
    if preview:
        return len(target)

    for sym in target:
        try:
            df = ak.stock_zh_a_hist_min_em(
                symbol=sym, period='30', 
                start_date=start.strftime('%Y-%m-%d'),
                end_date=today.strftime('%Y-%m-%d'), adjust='')
            if df.empty:
                continue
            df['symbol'] = sym
            df['_source'] = 'akshare'
            if '时间' in df.columns:
                df['datetime'] = pd.to_datetime(df['时间'])
                df['date'] = df['datetime'].dt.date
            w = write_partitioned(df, 'stock_minute')
            total += w
            logger.info(f"  {sym}: {w} rows")
            time.sleep(0.5)
        except Exception as e:
            logger.warning(f"  {sym}: {e}")
            continue

    RESULTS['stock_minute'] = {'status':'ok', 'rows':total}
    return total


def fill_market_spot(preview=False) -> int:
    """Market spot from tushare daily_basic."""
    import tushare as ts
    ts.set_token(TUSHARE_TOKEN)
    pro = ts.pro_api()

    existing = get_existing_dates('market_spot')
    today = date.today()
    fill_dates = [d for d in [today - timedelta(days=x) for x in range(5)]
                  if d not in existing and d.weekday() < 5]
    if not fill_dates:
        logger.info("  All recent dates present")
        return 0

    logger.info(f"  Missing {len(fill_dates)} dates")
    if preview:
        return len(fill_dates) * 5000

    total = 0
    for d in fill_dates:
        df = pro.daily_basic(trade_date=d.strftime('%Y%m%d'))
        if df.empty:
            continue
        df['date'] = d
        df['_source'] = 'tushare'
        w = write_partitioned(df, 'market_spot')
        total += w
        logger.info(f"  {d}: {w} rows")
        time.sleep(0.3)

    RESULTS['market_spot'] = {'status':'ok', 'rows':total}
    return total


def fill_foreign_trade(preview=False) -> int:
    """Foreign trade - covered by CLI sync Stage 10. Just log."""
    logger.info("  CLI sync Stage 10 covers this. No custom fill needed.")
    return 0


def fill_block_deal(preview=False) -> int:
    """Block deal summary - covered by CLI Stage 5."""
    logger.info("  CLI sync Stage 5 covers this. No custom fill needed.")
    return 0


def fill_sentiment(preview=False) -> int:
    """Sentiment datasets - covered by CLI Stage 8."""
    logger.info("  CLI sync Stage 8 covers sentiment. No custom fill needed.")
    return 0


def fill_dragon_tiger_detail(preview=False) -> int:
    """Dragon tiger detail - no reliable API, main dragon_tiger sufficient."""
    logger.info("  Main dragon_tiger has 895 days. Skip detail fill.")
    return 0


# ══════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════

FILLERS = {
    'ah_premium':  ('AH Premium (P0)', fill_ah_premium),
    'bond_yield':  ('Bond Yield (P0)', fill_bond_yield),
    'stock_minute':('Stock Minute (P0)', fill_stock_minute),
    'market_spot': ('Market Spot (P1)', fill_market_spot),
    'foreign_trade':('Foreign Trade', fill_foreign_trade),
    'block_deal':  ('Block Deal', fill_block_deal),
    'sentiment':   ('Sentiment', fill_sentiment),
    'dragon_tiger':('Dragon Tiger Detail', fill_dragon_tiger_detail),
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--table', type=str)
    parser.add_argument('--all', action='store_true')
    args = parser.parse_args()

    if args.table:
        if args.table in FILLERS:
            label, fn = FILLERS[args.table]
            fn(preview=args.preview)
        else:
            logger.error(f"Unknown: {args.table}")
            sys.exit(1)
    elif args.all or args.preview:
        for key, (label, fn) in FILLERS.items():
            logger.info(f"\n{'='*60}")
            logger.info(f"{label}")
            logger.info(f"{'='*60}")
            try:
                fn(preview=args.preview)
            except Exception as e:
                logger.error(f"  FAILED: {e}")
                import traceback; traceback.print_exc()
    else:
        parser.print_help()

    if RESULTS:
        logger.info(f"\n{'='*60}")
        logger.info("SUMMARY")
        logger.info(f"{'='*60}")
        for k, v in RESULTS.items():
            logger.info(f"  {k:30s} {v.get('status','?'):10s} rows={v.get('rows','?')}")

if __name__ == '__main__':
    main()
