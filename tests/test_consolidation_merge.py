"""merge.py::load_factor_panel / write_consolidated 回归测试。

防止以下两个 regressions 再次发生（详见
docs/plans/missing_factors_root_cause_20260723.md §3.1）：

1. 同名列 dup 直接 drop → 整列丢失（修前 daily 损 ~42 列，累积 ~501 列）
2. dropna(axis=1, how='all') 把全 NaN 列从输出 schema 里抹去 → 下游
   _scan_all_factors() 列扫发现不了因子名（修前 v3 schema 1405 vs 应有 1906）
"""

from __future__ import annotations

import pandas as pd
import pyarrow.parquet as pq
import pytest

from analysis_v2.factor_batch.consolidation.merge import (
    load_factor_panel,
    write_consolidated,
)


def _make_panel(
    rows: int, symbols: list[str], date: str, cols: list[str]
) -> pd.DataFrame:
    """生成空的因子面板 (symbol × [date + cols])。"""
    df = pd.DataFrame({"symbol": symbols[:rows], "date": [date] * rows})
    for c in cols:
        df[c] = pd.NA
    return df


def _build_date_dir(tmp_path, year: str, date: str):
    """构造 load_factor_panel 期待的布局: <factor_root>/<year>/<YYYY-MM-DD>/*.parquet

    返回 (factor_root, date_dir)。
    """
    factor_root = tmp_path / "factors"
    date_dir = factor_root / year / date
    date_dir.mkdir(parents=True, exist_ok=True)
    return factor_root, date_dir


class TestDupColumnMerge:
    """同名列不应被直接 drop 整列。"""

    def test_dup_col_base_filled_from_extra(self, tmp_path):
        """base 全 NaN 的同名列应被 extra 填充。"""
        base_df = _make_panel(2, ["000001.SZ", "000002.SZ"], "2026-01-05", ["X"])
        extra_df = _make_panel(2, ["000001.SZ", "000002.SZ"], "2026-01-05", ["X"])
        extra_df["X"] = [1.0, 2.0]

        factor_root, date_dir = _build_date_dir(tmp_path, "2026", "2026-01-05")
        base_df.to_parquet(date_dir / "factors_base.parquet", index=False)
        extra_df.to_parquet(date_dir / "factors_extra.parquet", index=False)

        result = load_factor_panel(str(factor_root), "2026-01-05")
        assert result is not None
        assert "X" in result.columns
        # base 全 NaN → 用 extra 填充
        assert result["X"].notna().sum() == 2

    def test_dup_col_base_keeps_when_base_has_data(self, tmp_path):
        """base 已有数据的列保留 base 值（不丢整列）。"""
        base_df = _make_panel(2, ["000001.SZ", "000002.SZ"], "2026-01-05", ["X"])
        base_df["X"] = [10.0, 20.0]
        extra_df = _make_panel(2, ["000001.SZ", "000002.SZ"], "2026-01-05", ["X"])
        extra_df["X"] = [99.0, 99.0]

        factor_root, date_dir = _build_date_dir(tmp_path, "2026", "2026-01-05")
        base_df.to_parquet(date_dir / "factors_base.parquet", index=False)
        extra_df.to_parquet(date_dir / "factors_extra.parquet", index=False)

        result = load_factor_panel(str(factor_root), "2026-01-05")
        assert result is not None
        assert "X" in result.columns, "同名列 X 不应被整列丢"
        assert result["X"].notna().sum() >= 2

    def test_extra_unique_columns_preserved(self, tmp_path):
        """extra 独有的列应通过 outer merge 进入 base。"""
        base_df = _make_panel(2, ["A.SZ", "B.SZ"], "2026-01-05", ["common"])
        base_df["common"] = [1.0, 2.0]
        extra_df = _make_panel(
            2, ["A.SZ", "B.SZ"], "2026-01-05", ["common", "extra_only"]
        )
        extra_df["common"] = [10.0, 20.0]
        extra_df["extra_only"] = [100.0, 200.0]

        factor_root, date_dir = _build_date_dir(tmp_path, "2026", "2026-01-05")
        base_df.to_parquet(date_dir / "factors_base.parquet", index=False)
        extra_df.to_parquet(date_dir / "factors_extra.parquet", index=False)

        result = load_factor_panel(str(factor_root), "2026-01-05")
        assert result is not None
        assert "extra_only" in result.columns
        assert "common" in result.columns


class TestKeyAlignment:
    """跨文件合并必须按 (symbol, date) 键对齐，而非按行位置。"""

    def test_different_row_order_aligns_by_key(self, tmp_path):
        """两个文件 symbol 行序不同 → extra 独有列的值应对齐到正确 symbol。"""
        # base: 只有键（X 列全 NaN，触发 extra 填充路径 + extra 独有列合并）
        base_df = pd.DataFrame(
            {"symbol": ["000001.SZ", "000002.SZ"], "date": ["2026-01-05"] * 2}
        )
        base_df["base_col"] = [1.0, 2.0]
        # extra: 行序颠倒，携带独有列 uniq
        extra_df = pd.DataFrame(
            {"symbol": ["000002.SZ", "000001.SZ"], "date": ["2026-01-05"] * 2}
        )
        extra_df["uniq"] = [22.0, 11.0]  # 000002→22, 000001→11

        factor_root, date_dir = _build_date_dir(tmp_path, "2026", "2026-01-05")
        base_df.to_parquet(date_dir / "factors_base.parquet", index=False)
        extra_df.to_parquet(date_dir / "factors_extra.parquet", index=False)

        result = load_factor_panel(str(factor_root), "2026-01-05")
        assert result is not None
        r = result.set_index("symbol")
        # 按键对齐：000001 的 uniq=11、000002 的 uniq=22（位置对齐会错配成 22/11）
        assert r.loc["000001.SZ", "uniq"] == 11.0
        assert r.loc["000002.SZ", "uniq"] == 22.0
        assert r.loc["000001.SZ", "base_col"] == 1.0
        assert r.loc["000002.SZ", "base_col"] == 2.0


class TestKeepAllNanColumns:
    """全 NaN 列应保留在 load_factor_panel 输出和 write_consolidated 输出中。"""

    def test_load_factor_panel_keeps_all_nan_column(self, tmp_path):
        """load_factor_panel 不应 dropna(axis=1, how='all')。"""
        df = _make_panel(
            3, ["A.SZ", "B.SZ", "C.SZ"], "2026-01-05", ["has_data", "all_nan"]
        )
        df["has_data"] = [1.0, 2.0, 3.0]

        factor_root, date_dir = _build_date_dir(tmp_path, "2026", "2026-01-05")
        df.to_parquet(date_dir / "factors_only.parquet", index=False)

        result = load_factor_panel(str(factor_root), "2026-01-05")
        assert result is not None
        assert "all_nan" in result.columns, "全 NaN 列应保留"
        assert "has_data" in result.columns
        assert result["all_nan"].isna().all()

    def test_write_consolidated_keeps_all_nan_column(self, tmp_path):
        """write_consolidated 写出的 parquet schema 仍应包含全 NaN 列。"""
        df = _make_panel(2, ["A.SZ", "B.SZ"], "2026-01-05", ["has_data", "all_nan"])
        df["has_data"] = [1.0, 2.0]

        out_path = write_consolidated(df, str(tmp_path), "2026", "2026-01-05")
        schema_names = set(pq.read_schema(out_path).names)
        assert "all_nan" in schema_names, "write_consolidated 不应丢全 NaN 列"
        assert "has_data" in schema_names


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--no-cov"])
