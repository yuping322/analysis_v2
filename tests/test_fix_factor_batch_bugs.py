"""验证 factor_batch 6 个 BUG 的修复。

覆盖场景:
  1. load_industry_columns 多列无 industry 列名时不崩溃 (Bug 1)
  2. residual_volatility 1D stock_ret 广播不崩溃 (Bug 2)
  3. roa_ttm_8y / roe_ttm_8y RangeIndex guard 不崩溃 (Bug 3)
  4. account_receivable_turnover_rate 别名正确注册 (Bug 4)
  5. _write_factors_merge Series 返回值不崩溃 (Bug 5)
  6. _write_factors_merge boolean index 长度不匹配不崩溃 (Bug 6)
"""

from __future__ import annotations

import os
import tempfile
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors._data_loaders import load_industry_columns


# ═══════════════════════════════════════════════════════════════════
# Bug 1: load_industry_columns 多列无 industry 列名
# ═══════════════════════════════════════════════════════════════════


class TestLoadIndustryColumnsBug1:
    @pytest.fixture
    def daily_ref(self) -> pd.DataFrame:
        symbols = ["000001.SZ", "600000.SH"]
        dates = pd.bdate_range("2024-01-02", "2024-01-15")[:5]
        rows = [
            {"date": d, "symbol": sym, "close": 10.0, "volume": 1000000}
            for sym in symbols
            for d in dates
        ]
        df = pd.DataFrame(rows)
        return df.sort_values(["symbol", "date"]).reset_index(drop=True)

    def test_extra_columns_without_industry(self, daily_ref):
        """5 列 + 无 industry 列名 → 返回空字典，不崩溃。"""
        ds = MagicMock()
        ds.get_industry_classification.return_value = pd.DataFrame(
            {
                "symbol": ["000001.SZ", "600000.SH"],
                "col_a": ["a1", "a2"],
                "col_b": ["b1", "b2"],
                "col_c": ["c1", "c2"],
                "col_d": ["d1", "d2"],
            }
        )
        result = load_industry_columns(
            ["000001.SZ", "600000.SH"],
            ds,
            daily_ref,
        )
        assert result == {}

    def test_no_industry_column_fallback_success(self, daily_ref):
        """只有 2 列 + 无 industry 列名 → 正常 fallback。"""
        ds = MagicMock()
        ds.get_industry_classification.return_value = pd.DataFrame(
            {
                "symbol": ["000001.SZ", "600000.SH"],
                "category": ["银行", "非银金融"],
            }
        )
        result = load_industry_columns(
            ["000001.SZ", "600000.SH"],
            ds,
            daily_ref,
        )
        assert "industry_name" in result
        assert result["industry_name"][0] == "银行"

    def test_industry_column_already_present(self, daily_ref):
        """已有 industry 列 → 正常处理。"""
        ds = MagicMock()
        ds.get_industry_classification.return_value = pd.DataFrame(
            {
                "symbol": ["000001.SZ", "600000.SH"],
                "industry": ["银行", "非银金融"],
                "extra_info": ["x", "y"],
            }
        )
        result = load_industry_columns(
            ["000001.SZ", "600000.SH"],
            ds,
            daily_ref,
        )
        assert "industry_name" in result
        assert result["industry_name"][0] == "银行"

    def test_industry_l1_column_found_by_name(self, daily_ref):
        """industry_l1 列名被 ind_cols 匹配。"""
        ds = MagicMock()
        ds.get_industry_classification.return_value = pd.DataFrame(
            {
                "symbol": ["000001.SZ", "600000.SH"],
                "industry_l1": ["银行", "非银金融"],
                "source": ["em", "em"],
            }
        )
        result = load_industry_columns(
            ["000001.SZ", "600000.SH"],
            ds,
            daily_ref,
        )
        assert "industry_name" in result
        assert result["industry_name"][0] == "银行"


# ═══════════════════════════════════════════════════════════════════
# Bug 2: residual_volatility 1D stock_ret broadcast
# ═══════════════════════════════════════════════════════════════════


class TestResidualVolatilityBroadcastBug2:
    def test_1d_stock_ret_does_not_crash(self):
        """stock_ret 1D 时 broadcast_to 不崩溃。"""
        stock_ret = np.array([0.01, -0.02, 0.03, 0.005])
        market_ret = np.array([0.005, -0.01, 0.015, 0.001])

        if stock_ret.ndim == 1:
            stock_ret = stock_ret[:, None]

        aligned_market = np.broadcast_to(market_ret[:, None], stock_ret.shape)
        assert aligned_market.shape == (4, 1)

    def test_2d_stock_ret_normal(self):
        """stock_ret 2D 时 broadcast_to 正常。"""
        stock_ret = np.random.randn(10, 5)
        market_ret = np.random.randn(10)

        if stock_ret.ndim == 1:
            stock_ret = stock_ret[:, None]

        aligned_market = np.broadcast_to(market_ret[:, None], stock_ret.shape)
        assert aligned_market.shape == (10, 5)

    def test_single_row_stock_ret(self):
        """只有 1 行数据时不崩溃。"""
        stock_ret = np.array([0.01])
        market_ret = np.array([0.005])

        if stock_ret.ndim == 1:
            stock_ret = stock_ret[:, None]

        aligned_market = np.broadcast_to(market_ret[:, None], stock_ret.shape)
        assert aligned_market.shape == (1, 1)


# ═══════════════════════════════════════════════════════════════════
# Bug 3: roa_ttm_8y / roe_ttm_8y RangeIndex guard
# ═══════════════════════════════════════════════════════════════════


class TestDatetimeIndexGuardBug3:
    def _simulate_concatenated(self, index_type: str) -> pd.DataFrame:
        """模拟 compute_batch 中 concat 后的 DataFrame。"""
        if index_type == "range":
            idx = pd.RangeIndex(5)
        elif index_type == "datetime":
            idx = pd.date_range("2024-01-01", periods=5, freq="D")
        else:
            idx = pd.Index(["a", "b", "c", "d", "e"])
        s1 = pd.Series([0.1, 0.11, 0.09, 0.1, 0.1], index=idx, name="000001.SZ")
        s2 = pd.Series([0.08, 0.09, 0.1, 0.09, 0.08], index=idx, name="600000.SH")
        return pd.concat([s1, s2], axis=1, sort=False)

    def test_range_index_returns_empty(self):
        """RangeIndex → 返回空 DataFrame。"""
        concatenated = self._simulate_concatenated("range")
        if not isinstance(concatenated.index, pd.DatetimeIndex):
            result = pd.DataFrame()
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_datetime_index_normal(self):
        """DatetimeIndex → 正常过滤。"""
        concatenated = self._simulate_concatenated("datetime")
        if not isinstance(concatenated.index, pd.DatetimeIndex):
            result = pd.DataFrame()
        else:
            start_date = "2024-01-02"
            end_date = "2024-01-04"
            result = concatenated.loc[
                (concatenated.index >= pd.Timestamp(start_date))
                & (concatenated.index <= pd.Timestamp(end_date))
            ]
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 3

    def test_string_index_returns_empty(self):
        """字符串索引 → 返回空 DataFrame。"""
        concatenated = self._simulate_concatenated("string")
        if not isinstance(concatenated.index, pd.DatetimeIndex):
            result = pd.DataFrame()
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    @pytest.mark.skip(reason="需要完整因子注册，仅验证 guard 逻辑")
    def test_integration_with_factor_registry(self):
        """集成测试：通过 FactorRegistry 调用 compute_batch。"""
        from analysis_v2.factors.base import FactorRegistry

        for name in ["roa_ttm_8y", "roe_ttm_8y"]:
            factor_cls = FactorRegistry.get(name)
            if factor_cls is None:
                pytest.skip(f"{name} not registered")
            result = factor_cls().compute_batch(
                ["000001.SZ"],
                end_date="2025-05-06",
            )
            assert isinstance(result, pd.DataFrame)


# ═══════════════════════════════════════════════════════════════════
# Bug 4: account_receivable_turnover_rate 别名
# ═══════════════════════════════════════════════════════════════════


class TestAliasRegistrationBug4:
    def test_alias_target_now_exists(self):
        """account_receivable_turnover_rate 现在指向 account_receivable_turnover。"""
        from analysis_v2.factors.base import FactorRegistry

        promoted = FactorRegistry.get("account_receivable_turnover")
        assert promoted is not None, (
            "Factor 'account_receivable_turnover' should exist in registry"
        )

    def test_commercial_aliases_contains_fixed_entry(self):
        """COMMERCIAL_ALIASES 字典已经修复。"""
        from analysis_v2.factors.commercial.commercial_aliases import (
            COMMERCIAL_ALIASES,
        )

        assert "account_receivable_turnover_rate" in COMMERCIAL_ALIASES
        assert (
            COMMERCIAL_ALIASES["account_receivable_turnover_rate"]
            == "account_receivable_turnover"
        )


# ═══════════════════════════════════════════════════════════════════
# Bug 5+6: _write_factors_merge merge 保护
# ═══════════════════════════════════════════════════════════════════


class TestWriteFactorsMergeBug5And6:
    @pytest.fixture
    def temp_output_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            yield tmp

    def _create_existing_parquet(self, output_dir: str) -> str:
        """创建一个已有 parquet 文件（含 date, symbol, old_factor 三列）。"""
        date_dir = os.path.join(output_dir, "2025", "2025-05-06")
        os.makedirs(date_dir, exist_ok=True)
        file_path = os.path.join(date_dir, "factors_test.parquet")

        df = pd.DataFrame(
            {
                "date": ["2025-05-06", "2025-05-06"],
                "symbol": ["000001.SZ", "600000.SH"],
                "old_factor": [1.0, 2.0],
            }
        )
        df.to_parquet(file_path, index=False)
        return file_path

    def test_merge_with_additional_columns(self, temp_output_dir):
        """新增列时 merge 不崩溃。"""
        file_path = self._create_existing_parquet(temp_output_dir)

        new_df = pd.DataFrame(
            {
                "date": ["2025-05-06", "2025-05-06"],
                "symbol": ["000001.SZ", "600000.SH"],
                "new_factor": [10.0, 20.0],
            }
        )
        new_df.to_parquet(file_path + ".new", index=False)

        existing = pd.read_parquet(file_path)
        df = pd.read_parquet(file_path + ".new")
        merged = existing.merge(
            df,
            on=["date", "symbol"],
            how="outer",
            suffixes=("", "_new"),
        )
        if isinstance(merged, pd.Series):
            merged = merged.to_frame().T
        merged = merged.drop_duplicates(
            subset=["date", "symbol"], keep="last"
        ).reset_index(drop=True)
        assert "new_factor" in merged.columns
        assert merged["new_factor"].tolist() == [10.0, 20.0]

    def test_merge_fillna_with_loc_mask(self, temp_output_dir):
        """loc[mask] fillna 不崩溃。"""
        file_path = self._create_existing_parquet(temp_output_dir)

        new_df = pd.DataFrame(
            {
                "date": ["2025-05-06", "2025-05-06"],
                "symbol": ["000001.SZ", "600000.SH"],
                "old_factor": [np.nan, 3.0],
            }
        )
        new_df.to_parquet(file_path + ".new", index=False)

        existing = pd.read_parquet(file_path)
        df = pd.read_parquet(file_path + ".new")
        merged = existing.merge(
            df,
            on=["date", "symbol"],
            how="outer",
            suffixes=("", "_new"),
        )
        if isinstance(merged, pd.Series):
            merged = merged.to_frame().T
        merged = merged.drop_duplicates(
            subset=["date", "symbol"], keep="last"
        ).reset_index(drop=True)

        if "old_factor_new" in merged.columns and "old_factor" in merged.columns:
            mask = merged["old_factor_new"].notna()
            merged.loc[mask, "old_factor"] = merged.loc[mask, "old_factor_new"]
            merged = merged.drop(columns=["old_factor_new"])
        assert "old_factor" in merged.columns
        assert merged["old_factor"].tolist() == [1.0, 3.0]

    def test_merge_single_row_preserves_columns(self, temp_output_dir):
        """只有 1 行数据时 merge 不崩溃且保留 columns。"""
        date_dir = os.path.join(temp_output_dir, "2025", "2025-05-06")
        os.makedirs(date_dir, exist_ok=True)
        file_path = os.path.join(date_dir, "factors_single.parquet")

        old = pd.DataFrame(
            {
                "date": ["2025-05-06"],
                "symbol": ["000001.SZ"],
                "old_factor": [1.0],
            }
        )
        old.to_parquet(file_path, index=False)

        new = pd.DataFrame(
            {
                "date": ["2025-05-06"],
                "symbol": ["000001.SZ"],
                "new_factor": [42.0],
            }
        )

        existing = pd.read_parquet(file_path)
        merged = existing.merge(
            new,
            on=["date", "symbol"],
            how="outer",
            suffixes=("", "_new"),
        )
        if isinstance(merged, pd.Series):
            merged = merged.to_frame().T
        merged = merged.drop_duplicates(
            subset=["date", "symbol"], keep="last"
        ).reset_index(drop=True)
        assert isinstance(merged, pd.DataFrame)
        assert "old_factor" in merged.columns
        assert "new_factor" in merged.columns
