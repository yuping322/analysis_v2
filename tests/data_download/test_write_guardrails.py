"""测试写入防护：行数阈值 + 嵌入式日期列丢弃 + symbol 覆盖率检测"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, PropertyMock, patch

import pandas as pd
import pytest


class TestRowCountThreshold:
    """_upsert_write 不再做行数阈值检测（MIN_ROWS 已移除），所有写入直接通过。"""

    @patch("analysis_v2.data_download.fetcher.get_table_schema")
    @patch("analysis_v2.data_download.fetcher.logger")
    def test_below_threshold_blocks_write(self, mock_logger, mock_get_schema):
        """阈值检测已移除，小数据集也应正常写入"""
        from analysis_v2.data_download.fetcher import DataFetcher

        mock_schema = MagicMock()
        mock_schema.partition_by = "date"
        mock_schema.schema = {"symbol": "string", "date": "date", "close": "float64"}
        mock_get_schema.return_value = mock_schema

        fetcher = DataFetcher()

        with patch.object(fetcher._manager, "upsert_write") as mock_write:
            data = pd.DataFrame({
                "symbol": ["000001.SZ"] * 5,
                "date": ["2026-01-02"] * 5,
                "close": [10.0] * 5,
            })
            fetcher._upsert_write("stock_daily", data)
            # 阈值检测已移除，始终调用 upsert_write
            assert mock_write.call_count > 0, "Should write (no threshold check)"

    @patch("analysis_v2.data_download.fetcher.get_table_schema")
    @patch("analysis_v2.data_download.fetcher.logger")
    def test_above_threshold_passes(self, mock_logger, mock_get_schema):
        """大量数据应正常写入"""
        from analysis_v2.data_download.fetcher import DataFetcher

        mock_schema = MagicMock()
        mock_schema.partition_by = "date"
        mock_schema.schema = {"symbol": "string", "date": "date", "close": "float64"}
        mock_get_schema.return_value = mock_schema

        fetcher = DataFetcher()
        n_rows = 1100  # hardcoded threshold
        data = pd.DataFrame({
            "symbol": [f"{i:06d}.SZ" for i in range(n_rows)],
            "date": ["2026-01-02"] * n_rows,
            "close": [10.0] * n_rows,
        })

        with patch.object(fetcher._manager, "upsert_write") as mock_write:
            fetcher._upsert_write("stock_daily", data)
            assert mock_write.call_count > 0, "Should write when above threshold"

    @patch("analysis_v2.data_download.fetcher.get_table_schema")
    @patch("analysis_v2.data_download.fetcher.logger")
    def test_unmonitored_table_untouched(self, mock_logger, mock_get_schema):
        """未知表应正常写入（阈值检测已移除）"""
        from analysis_v2.data_download.fetcher import DataFetcher

        mock_schema = MagicMock()
        mock_schema.partition_by = "date"
        mock_schema.schema = {"symbol": "string", "date": "date", "value": "float64"}
        mock_get_schema.return_value = mock_schema

        fetcher = DataFetcher()
        data = pd.DataFrame({
            "symbol": ["000001.SZ"],
            "date": ["2026-01-02"],
            "value": [1.0],
        })

        with patch.object(fetcher._manager, "upsert_write") as mock_write:
            fetcher._upsert_write("some_unknown_table", data)
            assert mock_write.call_count > 0, "Should pass through unmonitored table"


class TestEmbeddedDateGuardrail:
    """测试 AtomicWriter.write() 丢弃嵌入式日期列的防护"""

    def test_drops_embedded_date_column(self, tmp_path):
        """当 data 同时包含 partition_by 列时，应在写入前丢弃"""
        from analysis_v2.core.store.parquet import AtomicWriter

        writer = AtomicWriter(str(tmp_path))
        data = pd.DataFrame({
            "symbol": ["000001.SZ", "600000.SH"],
            "date": ["2026-01-02", "2026-01-02"],
            "close": [10.0, 12.0],
        })
        target = writer.write(
            table="test_table",
            storage_layer="daily",
            data=data,
            partition_by="date",
            partition_value="2026-01-02",
            schema={"symbol": "string", "close": "float64"},
            skip_validation=True,
        )
        assert target.exists(), "Write should succeed"
        result = pd.read_parquet(target)
        assert "date" not in result.columns, "date column should have been dropped"
        assert len(result) == 2

    def test_drops_with_prefix_format(self, tmp_path):
        """symbol 为 sz000001 / sh600000 格式时，应标准化为 000001.SZ"""
        from analysis_v2.core.store.parquet import AtomicWriter

        writer = AtomicWriter(str(tmp_path))
        data = pd.DataFrame({
            "symbol": ["sz000001", "sh600000"],
            "date": ["2026-01-02", "2026-01-02"],
            "close": [10.0, 12.0],
        })
        target = writer.write(
            table="test_table",
            storage_layer="daily",
            data=data,
            partition_by="date",
            partition_value="2026-01-02",
            schema={"symbol": "string", "close": "float64"},
            skip_validation=True,
        )
        result = pd.read_parquet(target)
        assert "000001.SZ" in result["symbol"].values
        assert "600000.SH" in result["symbol"].values


class TestSymbolCoverageWarning:
    """symbol 覆盖率检测已移除，不再记录相关警告。"""

    @patch("analysis_v2.data_download.fetcher.get_table_schema")
    @patch("analysis_v2.data_download.fetcher.logger")
    def test_no_low_symbol_coverage_warning(self, mock_logger, mock_get_schema):
        """覆盖率检测已移除，任何数据都不应产生 LOW SYMBOL COVERAGE 警告"""
        from analysis_v2.data_download.fetcher import DataFetcher

        mock_schema = MagicMock()
        mock_schema.partition_by = "date"
        mock_schema.schema = {"symbol": "string", "date": "date", "close": "float64"}
        mock_get_schema.return_value = mock_schema

        fetcher = DataFetcher()

        data = pd.DataFrame({
            "symbol": ["000001.SZ"] * 200,
            "date": ["2026-01-02"] * 200,
            "close": [10.0] * 200,
        })

        with patch.object(fetcher._manager, "upsert_write") as mock_write:
            fetcher._upsert_write("stock_daily", data)
            low_coverage_calls = [
                c for c in mock_logger.warning.call_args_list
                if "LOW SYMBOL COVERAGE" in str(c)
            ]
            assert len(low_coverage_calls) == 0, "Should not warn (coverage check removed)"

    @patch("analysis_v2.data_download.fetcher.get_table_schema")
    @patch("analysis_v2.data_download.fetcher.logger")
    def test_normal_symbol_coverage_silent(self, mock_logger, mock_get_schema):
        """大量数据也应静默通过"""
        from analysis_v2.data_download.fetcher import DataFetcher

        mock_schema = MagicMock()
        mock_schema.partition_by = "date"
        mock_schema.schema = {"symbol": "string", "date": "date", "close": "float64"}
        mock_get_schema.return_value = mock_schema

        fetcher = DataFetcher()

        data = pd.DataFrame({
            "symbol": [f"{i:06d}.SZ" for i in range(150)],
            "date": ["2026-01-02"] * 150,
            "close": [10.0] * 150,
        })

        with patch.object(fetcher._manager, "upsert_write") as mock_write:
            fetcher._upsert_write("stock_daily", data)
            low_coverage_calls = [
                c for c in mock_logger.warning.call_args_list
                if "LOW SYMBOL COVERAGE" in str(c)
            ]
            assert len(low_coverage_calls) == 0, "Should not warn (coverage check removed)"


class TestWriteAtomicParquet:
    """测试 write_atomic_parquet 的 schema 归一化"""

    def test_large_string_to_string(self, tmp_path):
        """large_string 列应被转换为 string"""
        from analysis_v2.core.store.parquet import write_atomic_parquet
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.table({
            "symbol": pa.array(["000001.SZ", "600000.SH"], type=pa.large_string()),
            "close": [10.0, 12.0],
        })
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

        df = pd.DataFrame({
            "symbol": ["000001.SZ"],
            "name": [None],  # 全部为空
        })
        target = tmp_path / "test.parquet"
        write_atomic_parquet(
            df, target,
            schema={"symbol": "string", "name": "string"},
        )

        result = pq.read_table(target)
        assert pa.types.is_string(result.field("name").type), "null→string"
