"""快速统一 2026 年所有日期的列数。

用 DuckDB 批量处理，比 pandas 快 10 倍。
"""

import duckdb
import json
import os
import time
import uuid
from pathlib import Path

BASE_DIR = Path("data_cache/factors/2026")
BASE_DATE = "2026-04-28"


def main():
    conn = duckdb.connect()

    # 获取基准列
    pf_path = str(BASE_DIR / BASE_DATE / "factors.parquet")
    result = conn.execute(f"SELECT * FROM '{pf_path}' LIMIT 0")
    base_cols = [desc[0] for desc in result.description]
    base_cols = [c for c in base_cols if c not in {
        "__fragment_index", "__batch_index", "__last_in_fragment", "__filename"
    }]
    print(f"基准日期: {BASE_DATE}, 基准列数: {len(base_cols)}")

    # 扫描所有日期
    date_dirs = sorted([d for d in BASE_DIR.iterdir() if d.is_dir()])
    print(f"共 {len(date_dirs)} 个日期")

    fixed = 0
    for i, date_dir in enumerate(date_dirs):
        if date_dir.name == BASE_DATE:
            continue

        pf2_path = str(date_dir / "factors.parquet")
        pf2_new = f"{pf2_path}.new.parquet"

        # 获取当前列
        result2 = conn.execute(f"SELECT * FROM '{pf2_path}' LIMIT 0")
        cols = set([desc[0] for desc in result2.description])
        cols -= {"__fragment_index", "__batch_index", "__last_in_fragment", "__filename"}

        missing = set(base_cols) - cols

        if not missing:
            continue

        # 生成 SELECT 语句：补上缺失的列（用 NULL AS col）
        select_parts = []
        for col in base_cols:
            if col in cols:
                select_parts.append(f'"{col}"')
            else:
                select_parts.append(f"NULL AS \"{col}\"")

        sql = f"""
            COPY (
                SELECT {', '.join(select_parts)}
                FROM '{pf2_path}'
            ) TO '{pf2_new}' (FORMAT PARQUET, COMPRESSION 'snappy')
        """

        conn.execute(sql)

        # 替换文件
        os.replace(pf2_new, pf2_path)

        # 更新 meta
        meta_path = date_dir / "_meta.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            meta["date"] = date_dir.name
            meta["computed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            meta["columns"] = list(base_cols)
            meta["fixed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)

        fixed += 1
        print(f"[{i+1}/{len(date_dirs)}] {date_dir.name}: 补充 {len(missing)} 列")

    conn.close()
    print(f"\n完成: 修复 {fixed}/{len(date_dirs)} 个日期")


if __name__ == "__main__":
    main()
