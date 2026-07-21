"""测试数据质量修复方案中已实施的 6 项修复。

Fix 1: _align_read_schema — 读侧 schema 对齐 (core/store/manager.py)
Fix 2: fund_portfolio 列映射修正 (data/tushare_adapter.py)
Fix 3: ANALYST_REPORT schema 清理 (core/schemas/news_event.py)
Fix 4: consolidate_partitions 合并脚本 (scripts/migrate/consolidate_partitions.py)
Fix 5: AtomicWriter 旧文件清理 (core/store/parquet.py)
Fix 6: normalize_symbol bug 修复 (data/tushare_adapter.py)
"""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


# --- Helper for creating mock TushareDataSource instances ---


def _make_mock_adapter():
    """Create a TushareDataSource with mocked _pro and key methods.

    Uses real functions (not MagicMock) for _normalize_symbol and
    _normalize_date to avoid pandas apply/concat issues with MagicMock objects.
    """
    from analysis_v2.data.tushare_adapter import TushareDataSource

    adapter = TushareDataSource.__new__(TushareDataSource)
    adapter._pro = MagicMock()
    adapter._normalize_symbol = lambda x: x
    adapter._normalize_date = lambda x: x
    return adapter


# --- Fix 1: _align_read_schema tests ---


class TestAlignReadSchema:
    """读侧 schema 对齐（_align_read_schema）—— Fix 1."""

    @staticmethod
    def _make_cache_table(name="test_table", partition_by=None, schema=None):
        from analysis_v2.core.schemas.base import CacheTable

        default_schema = {
            "symbol": "string",
            "date": "date",
            "value": "float64",
            "count": "int64",
            "flag": "bool",
        }
        return CacheTable(
            name=name,
            partition_by=partition_by,
            ttl_hours=720,
            schema=schema or default_schema,
            primary_key=["symbol", "date"],
        )

    def test_injects_missing_schema_columns(self):
        """磁盘缺少 schema 定义的列时，补填 NaN。"""
        from analysis_v2.core.store.manager import StoreManager

        manager = StoreManager.__new__(StoreManager)
        schema_def = self._make_cache_table()
        df = pd.DataFrame({
            "symbol": ["000001.SZ"],
            "date": pd.to_datetime(["2025-01-01"]),
        })

        result = manager._align_read_schema(df, schema_def)

        for col in schema_def.schema:
            assert col in result.columns, f"Missing column: {col}"
        assert pd.isna(result["value"].iloc[0])
        assert pd.isna(result["count"].iloc[0])
        assert "flag" in result.columns

    def test_injects_partition_key_from_where(self):
        """where 中有分区键但 df 缺列时，注入分区键值。"""
        from analysis_v2.core.store.manager import StoreManager

        manager = StoreManager.__new__(StoreManager)
        schema_def = self._make_cache_table(partition_by="date")
        df = pd.DataFrame({"symbol": ["000001.SZ"], "value": [1.0]})

        result = manager._align_read_schema(
            df, schema_def, where={"date": "2025-01-01"}
        )

        assert "date" in result.columns
        assert str(result["date"].iloc[0])[:10] == "2025-01-01"

    def test_casts_dtypes(self):
        """按注册 schema 的 dtype 字符串强转列类型。"""
        from analysis_v2.core.store.manager import StoreManager

        manager = StoreManager.__new__(StoreManager)
        schema_def = self._make_cache_table()
        df = pd.DataFrame({
            "symbol": ["000001.SZ"],
            "date": ["2025-01-01"],
            "value": ["3.14"],
            "count": ["42"],
            "flag": ["True"],
        })

        result = manager._align_read_schema(df, schema_def)

        assert result["value"].dtype == np.float64
        assert result["count"].dtype == np.int64
        assert result["flag"].dtype == bool
        assert pd.api.types.is_datetime64_any_dtype(result["date"])

    def test_empty_df_passthrough(self):
        """空 DataFrame 原样返回。"""
        from analysis_v2.core.store.manager import StoreManager

        manager = StoreManager.__new__(StoreManager)
        schema_def = self._make_cache_table()

        result = manager._align_read_schema(pd.DataFrame(), schema_def)
        assert result.empty

        result2 = manager._align_read_schema(None, schema_def)
        assert isinstance(result2, pd.DataFrame)
        assert result2.empty

    def test_preserves_extra_columns(self):
        """磁盘多余的列保留（兼容 adapter 新增字段过渡期）。"""
        from analysis_v2.core.store.manager import StoreManager

        manager = StoreManager.__new__(StoreManager)
        schema_def = self._make_cache_table()
        df = pd.DataFrame({
            "symbol": ["000001.SZ"],
            "date": pd.to_datetime(["2025-01-01"]),
            "value": [1.0],
            "count": [10],
            "flag": [True],
            "new_field": ["extra"],
        })

        result = manager._align_read_schema(df, schema_def)
        assert "new_field" in result.columns


# --- Fix 2: fund_portfolio column mapping ---


class TestFundPortfolioMapping:
    """fund_portfolio 列映射修正 —— Fix 2."""

    def test_column_mapping(self):
        """验证 get_fund_portfolio 将 tushare 原始列映射到注册 schema。"""
        adapter = _make_mock_adapter()

        raw_df = pd.DataFrame({
            "ts_code": ["000001.SZ.OF"],
            "ann_date": ["2025-03-31"],
            "end_date": ["2025-03-31"],
            "symbol": ["000001.SZ"],
            "mkv": [12345678.0],
            "amount": [500000.0],
            "stk_mkv_ratio": [0.0523],
        })
        adapter._pro.fund_portfolio.return_value = raw_df

        result = adapter.get_fund_portfolio("000001.SZ.OF")

        assert len(result) == 1
        assert "weight" in result.columns
        assert "market_value" in result.columns
        assert "shares" in result.columns
        assert result.index.name == "date"

        assert result["weight"].iloc[0] == 0.0523
        assert result["market_value"].iloc[0] == 12345678.0
        assert result["shares"].iloc[0] == 500000.0

    def test_empty_result(self):
        """空 DataFrame 直接返回。"""
        adapter = _make_mock_adapter()
        adapter._pro.fund_portfolio.return_value = None

        result = adapter.get_fund_portfolio("000001.SZ.OF")
        assert result.empty


# --- Fix 3: ANALYST_REPORT schema cleanup ---


class TestAnalystReportSchema:
    """ANALYST_REPORT schema 清理 —— Fix 3."""

    def test_no_author_field(self):
        from analysis_v2.core.schemas.news_event import ANALYST_REPORT
        assert "author" not in ANALYST_REPORT.schema

    def test_no_target_price_field(self):
        from analysis_v2.core.schemas.news_event import ANALYST_REPORT
        assert "target_price" not in ANALYST_REPORT.schema

    def test_expected_fields_present(self):
        from analysis_v2.core.schemas.news_event import ANALYST_REPORT
        expected = {"symbol", "pub_date", "title", "broker", "rating", "url", "_source"}
        actual = set(ANALYST_REPORT.schema.keys())
        assert expected.issubset(actual), f"Missing: {expected - actual}"


# --- Fix 4: consolidate_partitions ---


class TestConsolidatePartitions:
    """dual-write 分区合并脚本 —— Fix 4."""

    @pytest.fixture
    def temp_market_data(self, tmp_path):
        base = tmp_path / "market_data"
        base.mkdir()
        return base

    @staticmethod
    def _write_consistent_files(part_dir, rows_per_file, n_files, pk_cols):
        """写 schema 完全一致的 parquet 文件，使用显式 Arrow 类型避免
        dictionary/large_string 编码差异导致的合并失败。"""
        part_dir.mkdir(parents=True)
        schema = pa.schema([
            pa.field("symbol", pa.string()),
            pa.field("date", pa.string()),
            pa.field("value", pa.float64()),
        ])
        for i in range(n_files):
            table = pa.table({
                "symbol": pa.array(
                    [f"{100000 + i * rows_per_file + j:06d}.SZ"
                     for j in range(rows_per_file)],
                    type=pa.string(),
                ),
                "date": pa.array(["2025-01-01"] * rows_per_file, type=pa.string()),
                "value": pa.array(
                    np.random.randn(rows_per_file).astype(np.float64),
                    type=pa.float64(),
                ),
            }, schema=schema)
            fpath = part_dir / f"part_{i}.parquet"
            pq.write_table(table, str(fpath))

    def test_consolidate_single_file_unchanged(self, temp_market_data):
        from scripts.migrate.consolidate_partitions import consolidate_table

        part_dir = temp_market_data / "daily" / "stock_daily" / "date=2025-01-01"
        self._write_consistent_files(part_dir, 100, 1, ["symbol", "date"])

        meta = {"layer": "daily", "pk": ["symbol", "date"]}
        stats = consolidate_table(temp_market_data, "stock_daily", meta)

        assert stats["skipped"] == 1
        assert stats["merged"] == 0
        assert len(list(part_dir.glob("*.parquet"))) == 1

    def test_consolidate_multi_file_merged(self, temp_market_data):
        from scripts.migrate.consolidate_partitions import consolidate_table

        part_dir = temp_market_data / "daily" / "stock_daily" / "date=2025-01-01"
        self._write_consistent_files(part_dir, 100, 3, ["symbol", "date"])

        meta = {"layer": "daily", "pk": ["symbol", "date"]}
        stats = consolidate_table(temp_market_data, "stock_daily", meta)

        assert stats["merged"] == 1
        assert stats["skipped"] == 0

        files = list(part_dir.glob("*.parquet"))
        assert len(files) == 1, f"Expected 1 file, got {[f.name for f in files]}"
        assert files[0].name == "data.parquet"

        result = pq.ParquetFile(str(files[0])).read().to_pandas()
        assert len(result) == 300

    def test_consolidate_row_count_preserved(self, temp_market_data):
        from scripts.migrate.consolidate_partitions import consolidate_table

        part_dir = temp_market_data / "daily" / "stock_valuation" / "date=2025-01-01"
        part_dir.mkdir(parents=True)

        schema = pa.schema([
            pa.field("symbol", pa.string()),
            pa.field("date", pa.string()),
            pa.field("value", pa.float64()),
        ])
        table1 = pa.table({
            "symbol": pa.array(["000001.SZ", "000002.SZ", "000003.SZ"], type=pa.string()),
            "date": pa.array(["2025-01-01"] * 3, type=pa.string()),
            "value": pa.array([1.0, 2.0, 3.0], type=pa.float64()),
        }, schema=schema)
        table2 = pa.table({
            "symbol": pa.array(["000002.SZ", "000003.SZ", "000004.SZ"], type=pa.string()),
            "date": pa.array(["2025-01-01"] * 3, type=pa.string()),
            "value": pa.array([2.5, 3.5, 4.0], type=pa.float64()),
        }, schema=schema)

        pq.write_table(table1, str(part_dir / "part_0.parquet"))
        pq.write_table(table2, str(part_dir / "part_1.parquet"))

        meta = {"layer": "daily", "pk": ["symbol", "date"]}
        stats = consolidate_table(temp_market_data, "stock_valuation", meta)

        assert stats["merged"] == 1

        result = pq.ParquetFile(str(part_dir / "data.parquet")).read().to_pandas()
        assert len(result) == 4
        result = result.sort_values("symbol").reset_index(drop=True)
        assert result["value"].tolist() == [1.0, 2.5, 3.5, 4.0]

    def test_dry_run_no_writes(self, temp_market_data):
        from scripts.migrate.consolidate_partitions import consolidate_table

        part_dir = temp_market_data / "daily" / "stock_daily" / "date=2025-01-01"
        self._write_consistent_files(part_dir, 100, 3, ["symbol", "date"])

        files_before = set(f.name for f in part_dir.glob("*.parquet"))

        meta = {"layer": "daily", "pk": ["symbol", "date"]}
        stats = consolidate_table(
            temp_market_data, "stock_daily", meta, dry_run=True
        )

        assert stats["merged"] == 1
        assert stats["skipped"] == 0

        files_after = set(f.name for f in part_dir.glob("*.parquet"))
        assert files_before == files_after, "dry-run should not modify files"

    def test_nonexistent_directory_handled(self, temp_market_data):
        from scripts.migrate.consolidate_partitions import consolidate_table

        meta = {"layer": "daily", "pk": ["symbol", "date"]}
        stats = consolidate_table(temp_market_data, "nonexistent", meta)
        assert stats["merged"] == 0
        assert stats["errors"] == 0


# --- Fix 5: AtomicWriter stale file cleanup ---


class TestAtomicWriterCleanup:
    """AtomicWriter 旧文件清理 —— Fix 5."""

    def test_cleans_stale_files_on_rewrite(self, tmp_path):
        from analysis_v2.core.store.parquet import AtomicWriter

        writer = AtomicWriter(tmp_path)

        schema = {"symbol": "string", "value": "float64"}
        df1 = pd.DataFrame({"symbol": ["000001.SZ"], "value": [1.0]})
        df2 = pd.DataFrame({"symbol": ["000002.SZ"], "value": [2.0]})

        writer.write(
            "test_cleanup", "daily", df1,
            partition_by="date", partition_value="2025-01-04",
            schema=schema,
        )
        writer.write(
            "test_cleanup", "daily", df2,
            partition_by="date", partition_value="2025-01-04",
            schema=schema,
        )

        part_dir = tmp_path / "daily" / "test_cleanup" / "date=2025-01-04"
        files = list(part_dir.glob("*.parquet"))
        assert len(files) == 1, f"Expected 1, got {len(files)}: {[f.name for f in files]}"

    def test_preserves_dot_tmp_not_matching_glob(self, tmp_path):
        """glob *.parquet 不匹配 .tmp 文件，不会被 stale 清理删除。"""
        from analysis_v2.core.store.parquet import AtomicWriter

        writer = AtomicWriter(tmp_path)

        schema = {"symbol": "string", "value": "float64"}
        df = pd.DataFrame({"symbol": ["000001.SZ"], "value": [1.0]})

        part_dir = tmp_path / "daily" / "test_tmp" / "date=2025-01-04"
        part_dir.mkdir(parents=True)
        tmp_file = part_dir / "stale_file.parquet.tmp"
        tmp_file.write_text("fake tmp")

        writer.write(
            "test_tmp", "daily", df,
            partition_by="date", partition_value="2025-01-04",
            schema=schema,
        )

        assert tmp_file.exists(), ".tmp file (different prefix) should be preserved"

    def test_stale_cleanup_leaves_only_current_file(self, tmp_path):
        from analysis_v2.core.store.parquet import AtomicWriter

        writer = AtomicWriter(tmp_path)

        schema = {"symbol": "string", "value": "float64"}
        for i in range(3):
            df = pd.DataFrame({"symbol": [f"{100000 + i:06d}.SZ"], "value": [float(i)]})
            writer.write(
                "test_multi", "daily", df,
                partition_by="date", partition_value="2025-01-04",
                schema=schema,
            )

        part_dir = tmp_path / "daily" / "test_multi" / "date=2025-01-04"
        files = list(part_dir.glob("*.parquet"))
        assert len(files) == 1, f"Expected 1 file after 3 writes, got {len(files)}"

    def test_multi_partition_independence(self, tmp_path):
        from analysis_v2.core.store.parquet import AtomicWriter

        writer = AtomicWriter(tmp_path)

        schema = {"symbol": "string", "value": "float64"}
        df = pd.DataFrame({"symbol": ["000001.SZ"], "value": [1.0]})

        writer.write(
            "test_indep", "daily", df,
            partition_by="date", partition_value="2025-01-04",
            schema=schema,
        )
        writer.write(
            "test_indep", "daily", df,
            partition_by="date", partition_value="2025-01-05",
            schema=schema,
        )

        part_a = tmp_path / "daily" / "test_indep" / "date=2025-01-04"
        part_b = tmp_path / "daily" / "test_indep" / "date=2025-01-05"
        assert len(list(part_a.glob("*.parquet"))) == 1
        assert len(list(part_b.glob("*.parquet"))) == 1


# --- Fix 6: normalize_symbol bug fix ---


class TestDividendDetailNormalizeSymbol:
    """get_dividend_detail 中 normalize_symbol 修复 —— Fix 6."""

    def test_uses_method_not_bare_function(self):
        """验证 get_dividend_detail 中 ts_code 列使用 self._normalize_symbol。"""
        tushare_path = (
            Path(__file__).parent.parent
            / "analysis_v2" / "data" / "tushare_adapter.py"
        )
        source = tushare_path.read_text()
        tree = ast.parse(source)

        found_method = False
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "get_dividend_detail":
                found_method = True
                found_self_normalize = False
                found_bare_normalize = False

                for child in ast.walk(node):
                    if isinstance(child, ast.Call):
                        if (
                            isinstance(child.func, ast.Attribute)
                            and child.func.attr == "apply"
                        ):
                            for arg in child.args:
                                if isinstance(arg, ast.Attribute):
                                    if arg.attr == "_normalize_symbol":
                                        if (
                                            isinstance(arg.value, ast.Name)
                                            and arg.value.id == "self"
                                        ):
                                            found_self_normalize = True
                                        else:
                                            found_bare_normalize = True
                                elif (
                                    isinstance(arg, ast.Name)
                                    and arg.id == "normalize_symbol"
                                ):
                                    found_bare_normalize = True

                assert found_self_normalize, (
                    "get_dividend_detail should use self._normalize_symbol"
                )
                assert not found_bare_normalize, (
                    "get_dividend_detail uses bare normalize_symbol "
                    "(should use self._normalize_symbol)"
                )
                return

        pytest.fail("get_dividend_detail method not found in tushare_adapter.py")

    def test_column_mapping(self):
        """验证 get_dividend_detail 的列映射。"""
        adapter = _make_mock_adapter()

        raw_df = pd.DataFrame({
            "ts_code": ["000001.SZ"],
            "ann_date": ["2025-06-01"],
            "stk_div": [0.5],
            "stk_bo_rate": [0.2],
            "stk_co_rate": [0.1],
            "div_proc": ["实施"],
            "cash_div": [0.3],
        })
        adapter._pro.dividend.return_value = raw_df

        result = adapter.get_dividend_detail("000001.SZ", "2025-01-01", "2025-06-01")

        assert len(result) == 1
        assert "ex_date" in result.columns, f"Columns: {result.columns.tolist()}"
        assert "stock_div" in result.columns
        assert "transfer_div" in result.columns
        assert "bonus_distribution" in result.columns
        assert "div_describe" in result.columns
        assert "symbol" in result.columns

        assert result["stock_div"].iloc[0] == 0.5
        assert result["transfer_div"].iloc[0] == 0.2
        assert result["div_describe"].iloc[0] == "实施"

    def test_empty_result(self):
        """空 DataFrame 直接返回。"""
        adapter = _make_mock_adapter()
        adapter._pro.dividend.return_value = None

        result = adapter.get_dividend_detail("000001.SZ")
        assert result.empty


# --- Fix 1 补充：_cast_column 单元测试 ---


class TestCastColumn:
    """_cast_column helper 单元测试。"""

    def test_cast_string(self):
        from analysis_v2.core.store.manager import _cast_column
        s = pd.Series([1, 2, 3])
        result = _cast_column(s, "string")
        assert pd.api.types.is_string_dtype(result.dtype) or result.dtype == object
        assert str(result.iloc[0]) == "1"

    def test_cast_float64(self):
        from analysis_v2.core.store.manager import _cast_column
        s = pd.Series(["3.14", "2.72"])
        result = _cast_column(s, "float64")
        assert result.dtype == np.float64

    def test_cast_int64(self):
        from analysis_v2.core.store.manager import _cast_column
        s = pd.Series(["42", "99"])
        result = _cast_column(s, "int64")
        assert result.dtype == np.int64

    def test_cast_date(self):
        from analysis_v2.core.store.manager import _cast_column
        s = pd.Series(["2025-01-01", "2025-06-15"])
        result = _cast_column(s, "date")
        assert pd.api.types.is_datetime64_any_dtype(result)

    def test_cast_bool(self):
        from analysis_v2.core.store.manager import _cast_column
        s = pd.Series(["True", "False", "True"])
        result = _cast_column(s, "bool")
        assert result.dtype == bool

    def test_unknown_dtype_passthrough(self):
        from analysis_v2.core.store.manager import _cast_column
        s = pd.Series([1, 2, 3])
        result = _cast_column(s, "unknown_type")
        assert result.equals(s)
