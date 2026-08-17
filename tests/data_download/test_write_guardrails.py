"""测试写入防护：write_atomic_parquet 的 schema 归一化。

P6-B1（2026-08-07）：本文件原有的 TestRowCountThreshold/
TestEmbeddedDateGuardrail/TestSymbolCoverageWarning 三个类测的是
`data_download/fetcher.py::DataFetcher._upsert_write`，随 fetcher.py 一起
删除（CLI 下载入口统一到 `data sync` 新链路，见
docs/plans/data_v2_migration_plan_20260803.md P6-B1 执行记录）。
TestWriteAtomicParquet 测的是 `core.store.parquet.write_atomic_parquet`，
跟 fetcher.py 无关，保留。
"""

from __future__ import annotations

import pandas as pd


class TestWriteAtomicParquet:
    """测试 write_atomic_parquet 的 schema 归一化"""

    def test_large_string_to_string(self, tmp_path):
        """large_string 列应被转换为 string"""
        from analysis_v2.core.store.parquet import write_atomic_parquet
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.table(
            {
                "symbol": pa.array(["000001.SZ", "600000.SH"], type=pa.large_string()),
                "close": [10.0, 12.0],
            }
        )
        df = table.to_pandas()
        target = tmp_path / "test.parquet"
        write_atomic_parquet(df, target)

        result = pq.read_table(target)
        assert pa.types.is_string(result.field("symbol").type), "large_string→string"

    def test_null_to_string_with_schema(self, tmp_path):
        """schema 要求 string 但全部为空时，应写为 string 而非 null"""
        from analysis_v2.core.store.parquet import write_atomic_parquet
        import pyarrow as pa
        import pyarrow.parquet as pq

        df = pd.DataFrame(
            {
                "symbol": ["000001.SZ"],
                "name": [None],  # 全部为空
            }
        )
        target = tmp_path / "test.parquet"
        write_atomic_parquet(
            df,
            target,
            schema={"symbol": "string", "name": "string"},
        )

        result = pq.read_table(target)
        assert pa.types.is_string(result.field("name").type), "null→string"
