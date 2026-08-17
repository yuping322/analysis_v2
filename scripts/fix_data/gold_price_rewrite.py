"""重写 gold_price 表：从 akshare 拉 COMEX USD+SGE CNY 黄金数据。用 DuckDB 或 parquet 批量写。"""

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from analysis_v2.data.context import DataSourceContext
from analysis_v2.schemas import get_table_schema

MARKET_DATA_DIR = Path("data_cache/market_data")
GOLD_DIR = MARKET_DATA_DIR / "daily" / "gold_price"


def main():
    ds = DataSourceContext.get_data_source()
    schema = get_table_schema("gold_price")

    df = ds.get_gold_price(start_date="2016-01-01", end_date="2026-07-07")
    print(f"fetched {len(df)} rows, cols={df.columns.tolist()}, idx={df.index.name}")

    if df.index.name == "date" or "date" in str(df.index):
        df = df.reset_index()
    elif "date" not in df.columns:
        df = df.reset_index()
    df["_source"] = "akshare"
    df["date"] = pd.to_datetime(df["date"])
    for col in schema.schema:
        if col not in df.columns:
            df[col] = None

    table = pa.Table.from_pandas(df[list(schema.schema)])

    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    written = 0
    for partition in range(len(table)):
        batch = table.slice(partition, 1)
        date_val = batch.column("date")[0].as_py()
        pv = date_val.strftime("%Y-%m-%d")
        part_dir = GOLD_DIR / f"date={pv}"
        part_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(batch, part_dir / "data.parquet")
        written += 1

    print(f"written {written} parquet files to {GOLD_DIR}")
    # Verify via DuckDB (avoid pyarrow schema merge issue)
    import duckdb

    con = duckdb.connect()
    v = con.execute(
        f"SELECT count(*) total FROM read_parquet('{GOLD_DIR}/**/*.parquet', hive_partitioning=true)"
    ).fetchone()
    print(f"verified: {v[0]} rows via DuckDB")
    v2 = con.execute(
        f"SELECT count(CASE WHEN gold_price_usd IS NULL THEN 1 END) usd_null, count(CASE WHEN gold_price_cny IS NULL THEN 1 END) cny_null, count(DISTINCT _source) sources FROM read_parquet('{GOLD_DIR}/**/*.parquet', hive_partitioning=true)"
    ).fetchone()
    print(f"  usd_nulls={v2[0]}, cny_nulls={v2[1]}, sources={v2[2]}")


if __name__ == "__main__":
    main()
