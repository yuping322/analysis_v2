"""测试 merge_factor_parquets.py — parquet 文件合并逻辑."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SCRIPT = Path(__file__).parents[2] / "scripts" / "merge_factor_parquets.py"
_spec = importlib.util.spec_from_file_location("merge_mod", _SCRIPT)
merge_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(merge_mod)


class TestParseDateFromDir:
    """parse_date_from_dir(date_dir: str) -> str"""

    def test_normal_date(self):
        assert merge_mod.parse_date_from_dir("2024-01-02") == "20240102"

    def test_december(self):
        assert merge_mod.parse_date_from_dir("2024-12-31") == "20241231"

    def test_single_digit_month(self):
        assert merge_mod.parse_date_from_dir("2024-03-05") == "20240305"

    def test_single_digit_day(self):
        assert merge_mod.parse_date_from_dir("2024-11-07") == "20241107"


class TestLoadFactorPanel:
    """load_factor_panel(factor_root, date) -> pd.DataFrame | None"""

    def test_nonexistent_dir_returns_none(self, temp_output_dir):
        result = merge_mod.load_factor_panel(str(temp_output_dir), "2024-01-02")
        assert result is None

    def test_single_parquet_returns_df(self, temp_parquet_file):
        date_dir = temp_parquet_file.parent
        root = date_dir.parent
        year_dir = root / "2024"
        year_dir.mkdir(parents=True, exist_ok=True)
        date_subdir = year_dir / "2024-12-01"
        date_subdir.mkdir(exist_ok=True)
        import shutil
        dest = date_subdir / "test.parquet"
        shutil.copy(str(temp_parquet_file), str(dest))

        result = merge_mod.load_factor_panel(str(root), "2024-12-01")
        assert result is not None
        assert isinstance(result, pd.DataFrame)
        assert not result.empty
        assert "instrument" in result.columns

    def test_multiple_parquets_same_keys(self, temp_output_dir):
        """多个 parquet 有相同的 instrument/date 键时正确合并。"""
        date_dir = temp_output_dir / "2024" / "2024-12-01"
        date_dir.mkdir(parents=True)

        df1 = pd.DataFrame({
            "instrument": ["000001.sz", "000002.sz"],
            "trade_date": ["2024-12-01", "2024-12-01"],
            "factor_a": [0.1, 0.2],
            "factor_b": [0.3, 0.4],
        })
        df2 = pd.DataFrame({
            "instrument": ["000001.sz", "000002.sz"],
            "trade_date": ["2024-12-01", "2024-12-01"],
            "factor_c": [0.5, 0.6],
        })
        df1.to_parquet(date_dir / "group_a.parquet", index=False)
        df2.to_parquet(date_dir / "group_b.parquet", index=False)

        result = merge_mod.load_factor_panel(str(temp_output_dir), "2024-12-01")
        assert result is not None
        assert "factor_a" in result.columns
        assert "factor_c" in result.columns
        assert len(result) == 2

    def test_empty_parquet_skipped(self, temp_output_dir):
        date_dir = temp_output_dir / "2024" / "2024-12-01"
        date_dir.mkdir(parents=True)
        empty = pd.DataFrame()
        empty.to_parquet(date_dir / "empty.parquet", index=False)

        result = merge_mod.load_factor_panel(str(temp_output_dir), "2024-12-01")
        assert result is None

    def test_key_type_conflict_resolved(self, temp_output_dir):
        """instrument 列类型冲突时被正确协同。"""
        date_dir = temp_output_dir / "2024" / "2024-12-01"
        date_dir.mkdir(parents=True)

        df1 = pd.DataFrame({
            "instrument": ["000001.sz", "000002.sz"],
            "trade_date": ["2024-12-01", "2024-12-01"],
            "factor_a": [0.1, 0.2],
        })
        df2 = pd.DataFrame({
            "instrument": pd.array(["000001.sz", "000002.sz"], dtype="string"),
            "trade_date": ["2024-12-01", "2024-12-01"],
            "factor_b": [0.3, 0.4],
        })
        df1.to_parquet(date_dir / "a.parquet", index=False)
        df2.to_parquet(date_dir / "b.parquet", index=False)

        result = merge_mod.load_factor_panel(str(temp_output_dir), "2024-12-01")
        assert result is not None
        assert "factor_a" in result.columns
        assert "factor_b" in result.columns


class TestWriteConsolidated:
    """write_consolidated(df, output_dir, year, date_str) -> str"""

    def test_writes_parquet(self, temp_output_dir):
        df = pd.DataFrame({
            "instrument": ["000001.sz", "000002.sz"],
            "trade_date": ["2024-12-01", "2024-12-01"],
            "factor_a": [0.1, 0.2],
        })
        out_path = merge_mod.write_consolidated(df, str(temp_output_dir), "2024", "2024-12-01")
        assert os.path.exists(out_path)
        assert out_path.endswith(".parquet")
        loaded = pd.read_parquet(out_path)
        assert len(loaded) == 2
        assert list(loaded.columns) == ["instrument", "trade_date", "factor_a"]

    def test_creates_year_subdir(self, temp_output_dir):
        df = pd.DataFrame({"instrument": ["000001.sz"], "trade_date": ["2024-12-01"], "f": [0.1]})
        out_path = merge_mod.write_consolidated(df, str(temp_output_dir), "2025", "2025-01-01")
        assert os.path.exists(os.path.join(str(temp_output_dir), "2025"))

    def test_naming_convention(self, temp_output_dir):
        df = pd.DataFrame({"instrument": ["000001.sz"], "trade_date": ["2024-12-01"], "f": [0.1]})
        out_path = merge_mod.write_consolidated(df, str(temp_output_dir), "2024", "2024-12-01")
        assert "factors_20241201" in out_path
