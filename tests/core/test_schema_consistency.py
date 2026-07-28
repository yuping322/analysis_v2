"""Schema 一致性：读侧 schema 防御回归测试。

覆盖 23 张表 schema-drift 问题的读侧修复（plan §2.4 方案 2-A）：

- ``compat_after_read(schema=..., preserve_extra=...)`` 缺失列补全 + 类型还原
- ``DuckDBEngine._resolve_table_schema`` / ``_infer_schema_from_path``
- ``FactorStore.read/read_multi/read_range`` 经过 duckdb 后分区缺
  失列自动填 NaN，跨分区 ``pd.concat`` 不报 KeyError

触发场景：analyst_report / financial_balance / financial_income /
financial_cashflow / finance_indicators 等表，旧分区未存分区键列
（pub_date），旧写未注入字段（num_institutions 等），跨分区
``pd.concat`` 触发 KeyError。读侧防御后：
- 缺失列被填 NaN（无害）
- 列顺序一致（避免 join 错位）
- 类型被还原（避免 int 静默变 float）
- 额外列保留（适配器升级期、新旧字段共存）
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis_v2.core.cache.store import FactorStore
from analysis_v2.core.schemas.factor_schemas import FACTOR_BASE_SCHEMA
from analysis_v2.core.store.duckdb import (
    _infer_schema_from_path,
    _resolve_table_schema,
)
from analysis_v2.core.store.normalize import compat_after_read


# ── compat_after_read schema 防御 ─────────────────────────────────


class TestCompatAfterReadSchema:
    def test_missing_schema_columns_filled_with_na(self) -> None:
        """最关键：分区缺列时读后被 NaN 填回（23 张表问题触发条件）。"""
        df = pd.DataFrame(
            {
                "symbol": ["000001.SZ", "000002.SZ"],
                "date": pd.to_datetime(["2026-01-04", "2026-01-04"]),
            }
        )
        schema = {
            "symbol": "string",
            "date": "date",
            "pe_ratio": "float64",
            "pb_ratio": "float64",
            "market_cap": "float64",
        }
        result = compat_after_read(
            df, schema=schema, primary_key=["symbol", "date"]
        )

        for col in ("pe_ratio", "pb_ratio", "market_cap"):
            assert col in result.columns, f"schema column {col} not injected"
            assert result[col].isna().all(), f"{col} should be all NaN"

    def test_column_order_schema_first_then_extras(self) -> None:
        """读后列顺序：schema 列在前，额外列按字母顺序追加。"""
        df = pd.DataFrame(
            {
                "market_cap": [1.0],
                "pe_ratio": [2.0],
                "symbol": ["000001.SZ"],
                "date": pd.to_datetime(["2026-01-04"]),
                "zz_extra": [999],
                "aa_extra": [111],
            }
        )
        schema = {
            "symbol": "string",
            "date": "date",
            "pe_ratio": "float64",
            "market_cap": "float64",
        }
        result = compat_after_read(df, schema=schema)
        assert list(result.columns) == [
            "symbol",
            "date",
            "pe_ratio",
            "market_cap",
            "aa_extra",
            "zz_extra",
        ]

    def test_int_restored_from_float(self) -> None:
        """DuckDB 返回 float64（因 NaN 混入），schema=int64 应被还原成 Int64。"""
        df = pd.DataFrame(
            {
                "symbol": ["A", "B", "C"],
                "count": pd.array([1.0, 2.0, None], dtype="float64"),
            }
        )
        schema = {"symbol": "string", "count": "int64"}
        result = compat_after_read(df, schema=schema)

        # 空值存在 → nullable Int64；全是非空 → int64
        assert str(result["count"].dtype) in ("Int64", "int64")
        assert result["count"].isna().any(), "NaN preserved"

    def test_extra_columns_preserved_by_default(self) -> None:
        """schema 之外的列（旧分区多列）默认保留（plan §2.4 方案 2-A 第 4 步）。"""
        df = pd.DataFrame(
            {
                "symbol": ["A"],
                "date": pd.to_datetime(["2026-01-04"]),
                "_source_extra": ["tushare"],
            }
        )
        schema = {"symbol": "string", "date": "date"}
        result = compat_after_read(df, schema=schema)
        assert "_source_extra" in result.columns, "extra columns must be preserved"

    def test_extra_columns_dropped_with_explicit_flag(self) -> None:
        """显式 ``preserve_extra=False`` 才过滤非 schema 列。"""
        df = pd.DataFrame(
            {
                "symbol": ["A"],
                "date": pd.to_datetime(["2026-01-04"]),
                "extra": [1],
            }
        )
        schema = {"symbol": "string", "date": "date"}
        result = compat_after_read(df, schema=schema, preserve_extra=False)
        assert "extra" not in result.columns

    def test_empty_dataframe_passthrough(self) -> None:
        empty = pd.DataFrame()
        result = compat_after_read(empty, schema={"x": "int64"})
        assert result.empty

    def test_none_schema_keeps_baseline_behavior(self) -> None:
        """``schema=None`` 不应填列（行为兼容——下游可能不期望补列）。"""
        df = pd.DataFrame({"a": [1.0]})
        result = compat_after_read(df, schema=None)
        assert "z" not in result.columns
        assert result["a"].iloc[0] == 1.0

    def test_primary_key_dedup(self) -> None:
        df = pd.DataFrame(
            {
                "symbol": ["A", "A", "B"],
                "date": pd.to_datetime(
                    ["2026-01-04", "2026-01-04", "2026-01-04"]
                ),
                "v": [1.0, 2.0, 3.0],
            }
        )
        result = compat_after_read(df, primary_key=["symbol", "date"])
        assert len(result) == 2
        # keep="last" → A 的 v 是 2.0
        a_vals = result.loc[result["symbol"] == "A", "v"]
        assert a_vals.iloc[0] == 2.0

    def test_symbol_uses_uppercase(self) -> None:
        """symbol 标准化走 ``normalize_symbol``——uppercase + strip + 大小写归一。

        这一行为由 ``field_mapping.normalize_symbol`` 锁定（不是大写处理错误）：
        ``sz000001`` → ``000001.SZ``，``000001.XSHE`` → ``000001.SZ``，
        ``600000.sh`` → ``600000.SH``。本测试覆盖其中 whitespace 处理。
        """
        df = pd.DataFrame(
            {
                "symbol": ["  600000.SH  ", " 000002.SZ"],
                "v": [1.0, 2.0],
            }
        )
        result = compat_after_read(df)
        # normalize_symbol: upper + strip
        assert result["symbol"].iloc[0] == "600000.SH"
        assert result["symbol"].iloc[1] == "000002.SZ"


# ── duckdb.py 的 schema 查找助手 ───────────────────────────────────


class TestDuckDBTableSchemaResolver:
    def test_resolve_registered_table(self) -> None:
        schema = _resolve_table_schema("stock_valuation")
        assert schema is not None
        assert "pe_ratio" in schema
        assert schema["pe_ratio"] == "float64"

    def test_resolve_unknown_table(self) -> None:
        assert _resolve_table_schema("__nonexistent_table_xyz__") is None

    def test_infer_schema_from_known_path(self) -> None:
        p = Path(
            "/data/data_cache/market_data/daily/stock_valuation"
            "/date=2026-01-04/data.parquet"
        )
        schema = _infer_schema_from_path(p)
        assert schema is not None
        assert "pe_ratio" in schema

    def test_infer_schema_from_unknown_path(self) -> None:
        p = Path(
            "/data/data_cache/market_data/daily/__nonexistent_table_xyz__"
            "/date=2026-01-04/data.parquet"
        )
        assert _infer_schema_from_path(p) is None

    def test_infer_schema_too_short_path(self) -> None:
        # 仅有一层——无法推断表名
        p = Path("/tmp/data.parquet")
        assert _infer_schema_from_path(p) is None

    def test_infer_schema_handles_partition_dir(self) -> None:
        """path.parent 为 ``date=...``，应回退到 ``date=.../..``。"""
        p = Path(
            "/data/market_data/daily/finance_indicators"
            "/date=2026-01-04/data.parquet"
        )
        schema = _infer_schema_from_path(p)
        # finance_indicators 不一定注册；只验证回退不会抛
        assert schema is None or isinstance(schema, dict)


# ── 集成：跨分区 pd.concat 不报 KeyError ────────────────────────────


class TestFactorStoreCrossPartitionSchema:
    """最小复现：plan §二 中的 schema-drift bug。

    模拟 ``stock_valuation`` 表，day-1 有全部 4 列，day-2 落盘时只
    有 3 列（模拟早期分区 upgrade 后 schema 漂移）。验证：

    - read_range() 返回的 df 在两个区间有完整列集合（缺列被填 NaN）
    - pd.concat 不抛 KeyError
    - 列顺序稳定
    """

    def _write_raw(
        self,
        store: FactorStore,
        date_dir: Path,
        file_name: str,
        df: pd.DataFrame,
    ) -> Path:
        """绕过 normalize_for_storage，直接落盘制造 schema drift 现场。"""
        target = date_dir / file_name
        df.to_parquet(target, index=False)
        return target

    def test_range_read_concatenates_drifting_partitions(
        self, tmp_path: Path
    ) -> None:
        store = FactorStore(tmp_path)

        # ── 日期 A：全 schema 列 ──
        d1 = store._date_dir("2026-01-04")
        d1.mkdir(parents=True)
        df_full = pd.DataFrame(
            {
                "symbol": ["000001.SZ", "000002.SZ"],
                "date": pd.to_datetime(
                    ["2026-01-04", "2026-01-04"]
                ),
                "factor_a": [1.0, 2.0],
                "factor_b": [3.0, 4.0],
            }
        )
        self._write_raw(store, d1, "factors.parquet", df_full)

        # ── 日期 B：缺 factor_b（模拟 schema upgrade 后旧分区） ──
        d2 = store._date_dir("2026-01-05")
        d2.mkdir(parents=True)
        df_drift = pd.DataFrame(
            {
                "symbol": ["000001.SZ", "000003.SZ"],
                "date": pd.to_datetime(
                    ["2026-01-05", "2026-01-05"]
                ),
                "factor_a": [5.0, 6.0],
                # 缺 factor_b
            }
        )
        self._write_raw(store, d2, "factors.parquet", df_drift)

        # ── 跨区间读，期望两边列集合对齐 ──
        result = store.read_range(
            "2026-01-04", "2026-01-05", category="factors"
        )

        assert "factor_a" in result.columns
        assert "factor_b" in result.columns, (
            "read_range must preserve factor_b; "
            "missing partition should result in NaN values, not drop"
        )

        # 跨分区 pd.concat 不应抛 KeyError
        rows = len(result)
        assert rows == 4

        # 日期 B 的 factor_b 应当 NaN（被填回）
        b_rows = result[result["date"] == pd.Timestamp("2026-01-05")]
        if not b_rows.empty and "factor_b" in b_rows.columns:
            assert b_rows["factor_b"].isna().all(), (
                "factor_b filled with NaN by read-side defense"
            )

    def test_single_partition_preserves_factor_columns(
        self, tmp_path: Path
    ) -> None:
        """没有 schema drift 时，read() 不应丢弃磁盘上的因子列。"""
        store = FactorStore(tmp_path)

        d = store._date_dir("2026-01-04")
        d.mkdir(parents=True)
        df = pd.DataFrame(
            {
                "symbol": ["A"],
                "date": pd.to_datetime(["2026-01-04"]),
                "factor_a": [1.0],
            }
        )
        self._write_raw(store, d, "factors.parquet", df)

        result = store.read("2026-01-04", category="factors")
        # FACTOR_BASE_SCHEMA 只有 {symbol, date}，factor_a 是 extra 列 → 必须保留
        assert set(result.columns) >= {"symbol", "date", "factor_a"}
        # symbol normalize: lowercase
        assert result["symbol"].iloc[0] == "A"  # normalize_symbol: uppercase
        assert result["factor_a"].iloc[0] == 1.0

    def test_factor_base_schema_minimal(self) -> None:
        """契约：FACTOR_BASE_SCHEMA 是 base schema，factor 列为 factor ext。
        读侧防御不应假设所有可能的 factor 列存在。"""
        assert "symbol" in FACTOR_BASE_SCHEMA
        assert "date" in FACTOR_BASE_SCHEMA
        # 故意不放任何 factor 列 → 留给 preserve_extra 流程
