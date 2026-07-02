"""
修复 stock_daily 数据中 pre_close/change/change_pct 列缺失问题。
策略：用同 symbol 的前一个交易日 close 推导 pre_close，然后计算 change/change_pct/amplitude。
对最近 120 个交易日，先用 tushare 获取准确的 pre_close，其余用推导法。
"""
import pandas as pd
import numpy as np
import logging
import os
import sys
from pathlib import Path
from datetime import datetime, timedelta
import tushare as ts

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
log = logging.getLogger(__name__)

DATA_DIR = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/daily/stock_daily")
TUSHARE_TOKEN = "4b33969578cd316eb788f60605711745360834aded78ac672f2a0537"

# Tushare 字段到 parquet 字段映射
TUSHARE_COLUMN_MAP = {
    'ts_code': 'symbol',     # 需要转换 ts_code -> symbol (小写 .sz/.sh)
    'trade_date': 'date',
    'open': 'open',
    'high': 'high',
    'low': 'low',
    'close': 'close',
    'pre_close': 'pre_close',
    'change': 'change',
    'pct_chg': 'change_pct',
    'vol': 'volume',
    'amount': 'amount',
}

def normalize_ts_code(code: str) -> str:
    """转换 ts_code 格式 (000001.SZ -> 000001.sz)"""
    code = code.strip()
    if '.' in code:
        parts = code.split('.')
        return f"{parts[0]}.{parts[1].lower()}"
    return code

def get_tushare_data(date_str: str) -> pd.DataFrame:
    """从 tushare 获取一天的股票日线数据"""
    try:
        ts.set_token(TUSHARE_TOKEN)
        pro = ts.pro_api()
        df = pro.daily(trade_date=date_str)
        if df is None or len(df) == 0:
            return None
        # 列映射
        df = df.rename(columns=TUSHARE_COLUMN_MAP)
        df['symbol'] = df['symbol'].apply(normalize_ts_code)
        df['date'] = pd.to_datetime(date_str)
        # 计算振幅
        df['amplitude'] = ((df['high'] - df['low']) / df['pre_close'].replace(0, np.nan) * 100).round(2)
        # tushare 不提供 turnover_rate
        df['turnover_rate'] = np.nan
        df['adjust'] = 'qfq'
        df['_source'] = 'tushare'
        return df
    except Exception as e:
        log.warning(f"tushare download failed for {date_str}: {e}")
        return None

def compute_pre_close_from_shift(all_data: pd.DataFrame) -> pd.DataFrame:
    """用 shift(1) 推导 pre_close，修复所有 NaN 的 pre_close"""
    df = all_data.copy()
    # 确保按 symbol + date 排序
    df = df.sort_values(['symbol', 'date'])
    # 每个 symbol 内部，用前一天的 close 做 pre_close
    df['pre_close_computed'] = df.groupby('symbol')['close'].shift(1)
    # 仅填充原来为 NaN 的 pre_close
    mask = df['pre_close'].isna()
    df.loc[mask, 'pre_close'] = df.loc[mask, 'pre_close_computed']
    # 重新计算 change
    df.loc[mask, 'change'] = df.loc[mask, 'close'] - df.loc[mask, 'pre_close']
    # 重新计算 change_pct (%)
    df.loc[mask, 'change_pct'] = (df.loc[mask, 'change'] / df.loc[mask, 'pre_close'].replace(0, np.nan) * 100).round(2)
    # 重新计算 amplitude
    amp_mask = df['amplitude'].isna()
    df.loc[amp_mask, 'amplitude'] = ((df.loc[amp_mask, 'high'] - df.loc[amp_mask, 'low']) / df.loc[amp_mask, 'pre_close'].replace(0, np.nan) * 100).round(2)
    df = df.drop(columns=['pre_close_computed'])
    return df

def list_all_dates():
    """列出所有已有的日期目录"""
    if not DATA_DIR.exists():
        return []
    dates = []
    for d in DATA_DIR.iterdir():
        if d.is_dir() and d.name.startswith('date='):
            dates.append(d.name.replace('date=', ''))
    return sorted(dates)

def get_trading_calendar(start_date, end_date):
    """获取交易日历（用已有的 stock_daily 数据推断）"""
    existing_dates = list_all_dates()
    # 过滤日期范围
    trading_dates = []
    for d in existing_dates:
        if start_date <= d <= end_date:
            trading_dates.append(d)
    return sorted(trading_dates)

def fix_stock_daily_with_tushare_recent(window_days=120):
    """用 tushare 修复最近 N 个交易日的 stock_daily"""
    existing_dates = list_all_dates()
    if not existing_dates:
        log.error("No stock_daily data found!")
        return
    
    # 取最近 window_days 个交易日
    recent_dates = existing_dates[-window_days:] if len(existing_dates) > window_days else existing_dates
    
    log.info(f"Found {len(existing_dates)} total dates, fixing last {len(recent_dates)} with tushare")
    
    fixed_count = 0
    for date_str in recent_dates:
        date_path = DATA_DIR / f"date={date_str}"
        if not date_path.exists():
            continue
        
        try:
            existing_df = pd.read_parquet(f"{date_path}/")
        except Exception as e:
            log.warning(f"  Cannot read {date_str}: {e}")
            continue
        
        # Check if pre_close is mostly missing
        pre_close_nan = existing_df['pre_close'].isna().mean() * 100
        if pre_close_nan < 5:
            # Already has decent data
            continue
        
        # Download from tushare
        ts_date = date_str.replace('-', '')
        ts_df = get_tushare_data(ts_date)
        if ts_df is None:
            log.warning(f"  tushare returned no data for {date_str}")
            continue
        
        log.info(f"  Fixing {date_str}: existing pre_close NaN%={pre_close_nan:.1f}%, tushare has {len(ts_df)} rows")
        
        # Merge: keep existing columns, overwrite key columns from tushare
        # Use symbol as merge key
        merged = existing_df.merge(
            ts_df[['symbol', 'pre_close', 'change', 'change_pct', 'amplitude']],
            on='symbol', how='left', suffixes=('', '_ts')
        )
        
        # Fill NaN values with tushare data
        for col in ['pre_close', 'change', 'change_pct', 'amplitude']:
            ts_col = f"{col}_ts"
            mask = merged[col].isna() & merged[ts_col].notna()
            merged.loc[mask, col] = merged.loc[mask, ts_col]
            merged = merged.drop(columns=[ts_col])
        
        # Update _source for fixed rows
        merged.loc[merged['_source'].isna() | (merged['_source'] == ''), '_source'] = 'tushare'
        
        # Save back
        merged.to_parquet(f"{date_path}/data.parquet", index=False)
        fixed_count += 1
    
    log.info(f"Fixed {fixed_count} dates with tushare data")

def fix_all_stock_daily_with_shift():
    """对所有日期用 shift 法补充剩余的 NaN"""
    log.info("Fixing remaining NaN values with shift method...")
    
    # Load all data
    all_dfs = []
    dates = list_all_dates()
    for date_str in dates:
        try:
            df = pd.read_parquet(f"{DATA_DIR}/date={date_str}/")
            all_dfs.append(df)
        except Exception as e:
            log.warning(f"  Cannot read {date_str}: {e}")
    
    if not all_dfs:
        log.error("No data loaded!")
        return
    
    all_data = pd.concat(all_dfs, ignore_index=True)
    log.info(f"Loaded {len(all_data)} rows across {len(dates)} dates")
    
    # Check remaining NaN
    pre_close_nan = all_data['pre_close'].isna().mean() * 100
    log.info(f"Before shift fix: pre_close NaN% = {pre_close_nan:.1f}%")
    
    # Fix with shift
    fixed = compute_pre_close_from_shift(all_data)
    
    # Save back by date
    for date_str in dates:
        mask = fixed['date'].astype(str) == date_str
        date_data = fixed[mask].copy()
        if len(date_data) > 0:
            # Drop pre_close_computed if exists
            for col in ['pre_close_computed']:
                if col in date_data.columns:
                    date_data = date_data.drop(columns=[col])
            date_data.to_parquet(f"{DATA_DIR}/date={date_str}/data.parquet", index=False)
    
    after_nan = fixed['pre_close'].isna().mean() * 100
    log.info(f"After shift fix: pre_close NaN% = {after_nan:.1f}%")

def verify_fix():
    """验证修复效果"""
    log.info("=== Verification ===")
    dates = list_all_dates()
    recent = dates[-10:]
    for date_str in recent:
        try:
            df = pd.read_parquet(f"{DATA_DIR}/date={date_str}/")
            nn_pre = df.pre_close.isna().mean() * 100
            nn_change = df.change_pct.isna().mean() * 100 if 'change_pct' in df.columns else 100
            nn_amp = df.amplitude.isna().mean() * 100 if 'amplitude' in df.columns else 100
            source = df['_source'].value_counts().to_dict() if '_source' in df.columns else {}
            log.info(f"  {date_str}: {len(df)} rows, pre_close NaN%={nn_pre:.1f}%, change_pct NaN%={nn_change:.1f}%, amplitude NaN%={nn_amp:.1f}%, sources={source}")
        except Exception as e:
            log.warning(f"  {date_str}: ERROR - {e}")

if __name__ == '__main__':
    log.info("=" * 60)
    log.info("Starting stock_daily data fix")
    log.info("=" * 60)
    
    # Step 1: Fix recent dates with tushare
    fix_stock_daily_with_tushare_recent(window_days=120)
    
    # Step 2: Fix remaining NaN with shift method
    fix_all_stock_daily_with_shift()
    
    # Step 3: Verify
    verify_fix()
    
    log.info("Done!")
