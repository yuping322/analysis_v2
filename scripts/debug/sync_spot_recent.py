"""
使用 ak.stock_zh_a_spot 一次性获取最新行情, 同步 6/29 和 6/30 数据
- 最新价 -> 6/30 close
- 昨收   -> 6/29 close
- 今开/最高/最低/成交量/成交额 -> 6/30 OHLCV
"""

import akshare as ak
import pandas as pd
import numpy as np
from pathlib import Path
import time
import warnings
warnings.filterwarnings("ignore")

CACHE_DIR = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache")
OUTPUT_DIR = CACHE_DIR / "market_data" / "daily" / "stock_daily"

t0 = time.time()
print("[1/4] 调用 ak.stock_zh_a_spot() ...")
spot = ak.stock_zh_a_spot()
print(f"  完成: {len(spot)} 只股票, 用时 {time.time()-t0:.1f}s")

# 提取并转换
spot = spot.rename(columns={
    '代码': 'code',
    '最新价': 'close_30',
    '昨收': 'close_29',
    '今开': 'open_30',
    '最高': 'high_30',
    '最低': 'low_30',
    '成交量': 'volume_30',
    '成交额': 'amount_30',
    '涨跌幅': 'change_pct',
    '涨跌额': 'change',
})

def code_to_symbol(c):
    c = str(c).lower()
    if c.startswith('bj'):
        return f"{c[2:]}.bj"
    elif c.startswith('sh'):
        return f"{c[2:]}.sh"
    elif c.startswith('sz'):
        return f"{c[2:]}.sz"
    return c

spot['symbol'] = spot['code'].apply(code_to_symbol)

# 6/30 数据
df_30 = spot[['symbol', 'open_30', 'high_30', 'low_30', 'close_30',
              'volume_30', 'amount_30']].copy()
df_30.columns = ['symbol', 'open', 'high', 'low', 'close', 'volume', 'amount']
df_30['date'] = pd.Timestamp('2026-06-30')
df_30['pre_close'] = spot['close_29'].values
df_30['change'] = spot['change'].values
df_30['change_pct'] = spot['change_pct'].values
df_30['amplitude'] = ((df_30['high'] - df_30['low']) / df_30['pre_close'] * 100).round(2)
df_30['turnover_rate'] = np.nan
df_30['adjust'] = 'qfq'
df_30['_source'] = 'spot'
df_30 = df_30[['symbol', 'date', 'open', 'high', 'low', 'close', 'pre_close',
               'change', 'change_pct', 'amplitude', 'volume', 'amount',
               'turnover_rate', 'adjust', '_source']]

# 6/29 数据 (只有 close 准确, 其他字段用 close 占位)
df_29 = spot[['symbol', 'close_29']].copy()
df_29.columns = ['symbol', 'close']
df_29['date'] = pd.Timestamp('2026-06-29')
df_29['open'] = df_29['close']
df_29['high'] = df_29['close']
df_29['low'] = df_29['close']
df_29['volume'] = np.nan
df_29['amount'] = np.nan
df_29['pre_close'] = np.nan
df_29['change'] = np.nan
df_29['change_pct'] = np.nan
df_29['amplitude'] = np.nan
df_29['turnover_rate'] = np.nan
df_29['adjust'] = 'qfq'
df_29['_source'] = 'spot_close_only'
df_29 = df_29[['symbol', 'date', 'open', 'high', 'low', 'close', 'pre_close',
               'change', 'change_pct', 'amplitude', 'volume', 'amount',
               'turnover_rate', 'adjust', '_source']]

# 验证
existing = pd.read_parquet(OUTPUT_DIR / "date=2026-06-26" / "data.parquet")
existing_syms = set(existing['symbol'].tolist())
df30_syms = set(df_30['symbol'].tolist())
print(f"\n[2/4] 验证...")
print(f"  6/26 已有: {len(existing_syms)} 只")
print(f"  6/30 新增: {len(df30_syms)} 只")
print(f"  匹配: {len(existing_syms & df30_syms)} 只")

# 保存
print(f"\n[3/4] 保存到缓存...")
out_29 = OUTPUT_DIR / "date=2026-06-29"
out_30 = OUTPUT_DIR / "date=2026-06-30"
out_29.mkdir(parents=True, exist_ok=True)
out_30.mkdir(parents=True, exist_ok=True)

df_29.to_parquet(out_29 / "data.parquet")
df_30.to_parquet(out_30 / "data.parquet")
print(f"  6/29 -> {out_29}/data.parquet ({len(df_29)} 行)")
print(f"  6/30 -> {out_30}/data.parquet ({len(df_30)} 行)")

print(f"\n[4/4] 完成, 总用时 {time.time()-t0:.1f}s")
print("\n注: 6/29 仅有 close 数据, OHLCV 为 close 占位")
print("    6/30 数据完整 (open/high/low/close/volume/amount)")
