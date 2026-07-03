#!/usr/bin/env python3
"""快速修复：UUID 文件名 + 空表清理（不需要下载，几秒完成）"""
import os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
MD = ROOT / "data_cache" / "market_data"

import pyarrow.parquet as pq
import pyarrow as pa
import pandas as pd
import logging
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("fix_quick")

fixed = 0

# ── 1. UUID filenames in industry and stock_info ──
for table_name in ["industry", "stock_info"]:
    for layer_dir in [MD / "meta"]:
        td = layer_dir / table_name
        if not td.exists(): continue
        for part in sorted(td.iterdir()):
            if not part.is_dir() or "=" not in part.name: continue
            parquets = list(part.glob("*.parquet"))
            if not parquets: continue
            names = [f.name for f in parquets]
            if "data.parquet" in names: continue
            for f in parquets:
                if f.name.startswith(".tmp"): continue
                try:
                    df = pq.ParquetFile(f).read().to_pandas()
                    target = part / "data.parquet"
                    tmp = part / f".tmp_{os.urandom(4).hex()}.parquet"
                    pa.Table.from_pandas(df, preserve_index=False)
                    tbl = pa.Table.from_pandas(df, preserve_index=False)
                    pq.write_table(tbl, str(tmp))
                    os.replace(str(tmp), str(target))
                    f.unlink()
                    log.info(f"  ✅ {table_name}/{part.name}: {f.name} → data.parquet")
                    fixed += 1
                except Exception as e:
                    log.warning(f"  ⚠️ {table_name}/{f.name}: {e}")
                    
# ── 2. Empty partitions in etf_list, share_structure ──
for table_name in ["etf_list", "share_structure"]:
    for layer_dir in [MD / "meta"]:
        td = layer_dir / table_name
        if not td.exists(): continue
        for part in sorted(td.iterdir()):
            if not part.is_dir() or "=" not in part.name: continue
            parquets = list(part.glob("*.parquet"))
            if not parquets: continue
            empty = True
            for f in parquets:
                try:
                    pf = pq.ParquetFile(f)
                    if pf.metadata.num_rows > 0 and len(pf.schema_arrow) > 0:
                        empty = False
                        break
                except: pass
            if empty:
                for f in parquets: f.unlink()
                part.rmdir()
                log.info(f"  ✅ Removed empty partition: {table_name}/{part.name}")
                fixed += 1

log.info(f"\n🎉 Fixed {fixed} issues")
