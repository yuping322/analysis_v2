#!/usr/bin/env python3
"""清理 institution_holdings 中的重复/空数据

删除 institution_code='nan' 且 holding_shares 为 NaN 的记录，
保留有效数据（包括 institution_code='TOTAL' 的新数据）。
"""

import pandas as pd
import glob
import os
from pathlib import Path

base_dir = 'data_cache/market_data/quarterly/institution_holdings'
dirs = [d for d in os.listdir(base_dir) if d.startswith('report_date=')]

total_cleaned = 0
total_kept = 0

for d in sorted(dirs):
    path = os.path.join(base_dir, d)
    files = glob.glob(os.path.join(path, '*.parquet'))
    
    for f in files:
        try:
            df = pd.read_parquet(f)
            original_len = len(df)
            
            # Remove rows where institution_code is 'nan' (string) and holding_shares is NaN
            # These are old empty placeholder records
            mask_empty = (df['institution_code'] == 'nan') & (df['holding_shares'].isna())
            cleaned = df[~mask_empty].copy()
            
            if len(cleaned) < original_len:
                cleaned.to_parquet(f, index=False)
                removed = original_len - len(cleaned)
                total_cleaned += removed
                total_kept += len(cleaned)
                print(f"{d}: removed {removed} empty rows, kept {len(cleaned)}")
            else:
                total_kept += original_len
        except Exception as e:
            print(f"Error processing {f}: {e}")

print(f"\nTotal cleaned: {total_cleaned} empty rows")
print(f"Total kept: {total_kept} valid rows")
