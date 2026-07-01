"""
同步最近日期的指数和概念情绪数据
"""

import akshare as ak
import pandas as pd
import numpy as np
from pathlib import Path
import time
import warnings
warnings.filterwarnings("ignore")

CACHE_DIR = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache")
INDEX_DIR = CACHE_DIR / "market_data" / "daily" / "index_daily"
CONCEPT_DIR = CACHE_DIR / "market_data" / "daily" / "concept_sentiment"

# 主要指数列表
INDEX_LIST = [
    ('000001.SH', 'sh000001', '上证指数'),
    ('399006.SZ', 'sz399006', '创业板指'),
    ('000300.SH', 'sh000300', '沪深300'),
    ('000905.SH', 'sh000905', '中证500'),
    ('399102.SZ', 'sz399102', '深证综指'),
    ('000016.SH', 'sh000016', '上证50'),
    ('000906.SH', 'sh000906', '中证800'),
    ('000985.SH', 'sh000985', '中证全指'),
    ('399005.SZ', 'sz399005', '中小板指'),
    ('399101.SZ', 'sz399101', '中小板综'),
    ('399303.SZ', 'sz399303', '深证300'),
]

t0 = time.time()
print("[1/3] 同步指数数据...")
all_idx = []
for idx_code, tx_sym, name in INDEX_LIST:
    try:
        df = ak.stock_zh_index_daily(symbol=tx_sym)
        df = df[(df['date'] >= '2026-06-23') & (df['date'] <= '2026-06-30')]
        df['index_code'] = idx_code
        df['_source'] = None
        df = df.rename(columns={
            'open': 'open', 'high': 'high', 'low': 'low',
            'close': 'close', 'volume': 'volume', 'amount': 'amount'
        })
        all_idx.append(df)
        print(f"  {name}: {len(df)} 行")
    except Exception as e:
        print(f"  {name}: 错误 {e}")

if all_idx:
    idx_combined = pd.concat(all_idx, ignore_index=True)
    for date in sorted(idx_combined['date'].unique()):
        d_df = idx_combined[idx_combined['date'] == date].copy()
        out_path = INDEX_DIR / f"date={date}"
        out_path.mkdir(parents=True, exist_ok=True)
        d_df.to_parquet(out_path / "data.parquet")
        print(f"  保存 {date}: {len(d_df)} 行")

print(f"\n[2/3] 同步概念情绪数据...")
# 尝试获取概念列表
try:
    concept_list = ak.stock_board_concept_name_em()
    print(f"  概念数: {len(concept_list)}")
    # 模拟概念情绪 (因为没有现成的concept_sentiment接口)
    # 保存概念列表用于参考
    concept_list.to_csv(CACHE_DIR / "tmp" / "concept_list_em.csv", index=False)
except Exception as e:
    print(f"  概念列表获取失败: {e}")

print(f"\n[3/3] 完成, 总用时 {time.time()-t0:.1f}s")
