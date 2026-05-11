"""统一 2026 年所有日期的列数。

用 2026-04-28（列数最多）作为基准，对齐所有日期。
"""

import json
import os
import time
import uuid
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

BASE_DIR = Path("data_cache/factors/2026")
BASE_DATE = "2026-04-28"


def main():
    print(f"基准日期: {BASE_DATE}")

    # 获取基准列
    pf = pq.ParquetFile(BASE_DIR / BASE_DATE / "factors.parquet")
    base_cols = set(pf.schema_arrow.names) - {
        "__fragment_index",
        "__batch_index",
        "__last_in_fragment",
        "__filename",
    }
    # 加载基准数据用于补充列
    base_df = pd.read_parquet(BASE_DIR / BASE_DATE / "factors.parquet")
    print(f"基准列数: {len(base_cols)}")

    # 扫描所有日期
    date_dirs = sorted([d for d in BASE_DIR.iterdir() if d.is_dir()])
    print(f"共 {len(date_dirs)} 个日期")

    fixed = 0
    for i, date_dir in enumerate(date_dirs):
        pf2 = pq.ParquetFile(date_dir / "factors.parquet")
        cols = set(pf2.schema_arrow.names) - {
            "__fragment_index",
            "__batch_index",
            "__last_in_fragment",
            "__filename",
        }

        missing = base_cols - cols
        extra = cols - base_cols

        if not missing and not extra:
            continue

        if extra:
            # 删除多出的列
            df = pd.read_parquet(date_dir / "factors.parquet")
            drop_cols = [c for c in df.columns if c in extra]
            if drop_cols:
                df = df.drop(columns=drop_cols)
                print(f"[{i+1}/{len(date_dirs)}] {date_dir.name}: 删除 {len(drop_cols)} 列")

        if missing:
            # 补充缺失列
            # 先加载当前数据
            if "df" not in dir():
                df = pd.read_parquet(date_dir / "factors.parquet")

            for col in missing:
                if col not in df.columns and col in base_df.columns:
                    # 从基准日期获取该列的值
                    base_values = (
                        pq.read_table(BASE_DIR / BASE_DATE / "factors.parquet", columns=["symbol", col])
                        .to_pandas()
                        .set_index("symbol")[col]
                    )
                    df_new = pd.DataFrame(
                        {"symbol": base_values.index, col: base_values.values}
                    )
                    df = df.merge(df_new, on="symbol", how="left")

            print(f"[{i+1}/{len(date_dirs)}] {date_dir.name}: 补充 {len(missing)} 列")

        # 重新写入
        target = date_dir / "factors.parquet"
        tmp = date_dir / f"factors.{uuid.uuid4().hex}.parquet.tmp"
        df.to_parquet(tmp, index=False, compression="snappy")
        os.replace(tmp, target)

        # 更新 meta
        meta_path = date_dir / "_meta.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            meta["date"] = date_dir.name
            meta["computed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            meta["row_count"] = len(df)
            meta["factor_count"] = len(
                [c for c in df.columns if c not in ("date", "symbol")]
            )
            meta["columns"] = list(df.columns)
            meta["fixed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)

        fixed += 1

    print(f"\n完成: 修复 {fixed}/{len(date_dirs)} 个日期")


if __name__ == "__main__":
    main()
