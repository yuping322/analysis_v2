"""快速回填 2026 年的因子列。

只处理 2026 年的缺失列。
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

FACTOR_CACHE_DIR = Path("data_cache/factors/2026")


def main() -> None:
    logger.info("=" * 60)
    logger.info("2026 因子列回填")
    logger.info("=" * 60)

    # 扫描 2026 所有日期
    date_dirs = sorted([d for d in FACTOR_CACHE_DIR.iterdir() if d.is_dir()])
    logger.info("共 %d 个日期", len(date_dirs))

    # 获取基准（用第一个日期作为基准）
    base_date = date_dirs[0]
    pf = pq.ParquetFile(base_date / "factors.parquet")
    base_cols = set(pf.schema_arrow.names)
    base_cols -= {"__fragment_index", "__batch_index", "__last_in_fragment", "__filename"}
    logger.info("基准列数: %d", len(base_cols))

    # 逐个处理
    fixed = 0
    for i, date_dir in enumerate(date_dirs):
        pf = pq.ParquetFile(date_dir / "factors.parquet")
        cols = set(pf.schema_arrow.names)
        cols -= {"__fragment_index", "__batch_index", "__last_in_fragment", "__filename"}

        missing = base_cols - cols
        if not missing:
            continue

        # 加载数据
        df = pd.read_parquet(date_dir / "factors.parquet")
        logger.info(
            "[%d/%d] %s: 缺失 %d 列，%d 行",
            i + 1, len(date_dirs), date_dir.name, len(missing), len(df)
        )

        # 补充缺失列
        for col in missing:
            base_values = pq.read_table(
                base_date / "factors.parquet", columns=["symbol", col]
            ).to_pandas().set_index("symbol")[col]
            df_base = pd.DataFrame({"symbol": base_values.index, col: base_values.values})
            df = df.merge(df_base, on="symbol", how="left")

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
            meta["factor_count"] = len([c for c in df.columns if c not in ("date", "symbol")])
            meta["columns"] = list(df.columns)
            meta["backfilled_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)

        fixed += 1
        logger.info("  完成: %d 行 × %d 列", len(df), len(df.columns))

    logger.info("=" * 60)
    logger.info("完成: 修复 %d/%d 个日期", fixed, len(date_dirs))
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
