"""测试 historical_dim_alpha_v2.py — 维度 alpha 计算 + 显著性检验."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ── Dynamic load the script as a module ──
_SCRIPT = Path(__file__).parents[2] / "scripts" / "historical_dim_alpha_v2.py"
_spec = importlib.util.spec_from_file_location("hist_alpha_mod", _SCRIPT)
hist_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hist_mod)

DIMS = hist_mod.DIMENSIONS


class TestComputeDimZscore:
    """compute_dim_zscore(df_day, factor_cols) -> pd.Series"""

    def test_normal_zscore_single_factor(self, zscore_test_data):
        """单因子列: z = (x - mean) / std, clipped to [-3, 3]."""
        result = hist_mod.compute_dim_zscore(zscore_test_data, ["factor_a"])
        assert not result.isna().all()
        # z-score mean approx 0, std approx 1
        assert abs(result.mean()) < 1e-10
        assert abs(result.std() - 1.0) < 0.15

    def test_zscore_clipped_at_3(self):
        """极端值被 clip 到 [-3, 3]."""
        df = pd.DataFrame({"f": [1.0, 2.0, 3.0, 100.0, -100.0]})
        result = hist_mod.compute_dim_zscore(df, ["f"])
        assert result.max() <= 3.0
        assert result.min() >= -3.0

    def test_all_nan_returns_nan(self):
        """全是 NaN 的列返回 NaN series."""
        df = pd.DataFrame({"f": [np.nan] * 10})
        result = hist_mod.compute_dim_zscore(df, ["f"])
        assert result.isna().all()

    def test_mixed_nan_columns(self, zscore_test_data):
        """混合 NaN 和非 NaN 列 (factor_d_all_nan 全 NaN, 应跳过)."""
        result = hist_mod.compute_dim_zscore(
            zscore_test_data, ["factor_a", "factor_d_all_nan"]
        )
        assert not result.isna().all()

    def test_inf_values_filtered(self):
        """inf/-inf 值被替换为 NaN 后处理。"""
        df = pd.DataFrame({"f": [np.inf, 1.0, 2.0, 3.0, 4.0, 5.0]})
        result = hist_mod.compute_dim_zscore(df, ["f"])
        assert not result.isna().all()
        # inf was replaced with NaN then the z-score for that index element will be NaN
        # because it maps to NaN in the original series

    def test_zero_std_column_skipped(self, zscore_test_data):
        """标准差为 0 的列应跳过 - 结果全 NaN。"""
        result = hist_mod.compute_dim_zscore(zscore_test_data, ["factor_e_const"])
        assert result.isna().all()

    def test_empty_factor_cols_returns_nan(self, zscore_test_data):
        result = hist_mod.compute_dim_zscore(zscore_test_data, [])
        assert result.isna().all()
        assert len(result) == len(zscore_test_data)

    def test_no_available_columns_returns_nan(self, zscore_test_data):
        """不存在的列名。"""
        result = hist_mod.compute_dim_zscore(zscore_test_data, ["nonexistent"])
        assert result.isna().all()

    def test_returns_same_index(self, zscore_test_data):
        result = hist_mod.compute_dim_zscore(zscore_test_data, ["factor_a"])
        assert list(result.index) == list(zscore_test_data.index)

    def test_mixed_int_and_float(self):
        """int 和 float 列混合。"""
        df = pd.DataFrame(
            {"f_int": [1, 2, 3, 4, 5], "f_float": [0.1, 0.2, 0.3, 0.4, 0.5]}
        )
        result = hist_mod.compute_dim_zscore(df, ["f_int", "f_float"])
        assert not result.isna().all()
        assert result.dtype == np.float64

    def test_partial_nan_column(self, zscore_test_data):
        """部分 NaN 列: factor_c 前 5 行 NaN 后 5 行有值。"""
        result = hist_mod.compute_dim_zscore(zscore_test_data, ["factor_c"])
        assert result.iloc[:5].isna().all()
        assert not result.iloc[5:].isna().any()

    def test_single_row_returns_nan(self):
        """单行时 std=0, 返回 NaN。"""
        df = pd.DataFrame({"f": [42.0]})
        result = hist_mod.compute_dim_zscore(df, ["f"])
        assert result.isna().all()

    def test_two_rows_works(self):
        """2 行可工作 (std != 0)."""
        df = pd.DataFrame({"f": [1.0, 2.0]})
        result = hist_mod.compute_dim_zscore(df, ["f"])
        assert not result.isna().any()

    def test_equal_weight_multi_factor(self, zscore_test_data):
        """多因子等权合成: 结果应为各单因子 z-score 的平均。"""
        single_a = hist_mod.compute_dim_zscore(zscore_test_data, ["factor_a"]).fillna(0)
        single_b = hist_mod.compute_dim_zscore(zscore_test_data, ["factor_b"]).fillna(0)
        both = hist_mod.compute_dim_zscore(
            zscore_test_data, ["factor_a", "factor_b"]
        ).fillna(0)
        expected = (single_a + single_b) / 2
        pd.testing.assert_series_equal(both, expected)


class TestGetDimensionFactors:
    """get_dimension_factors(df, dim_name, factor_catalog) -> list[str]"""

    def test_with_catalog_uses_catalog(
        self, synthetic_factor_df, synthetic_factor_catalog
    ):
        """有 catalog 时优先使用 catalog。"""
        cols = hist_mod.get_dimension_factors(
            synthetic_factor_df, "防御底仓(Defense)", synthetic_factor_catalog
        )
        assert len(cols) >= 1
        for c in cols:
            assert c in synthetic_factor_df.columns

    def test_without_catalog_uses_keywords(self, synthetic_factor_df):
        """无 catalog 且无关键词匹配时返回空列表（不再回退到全部数值列）。

        synthetic 因子名是 factor_0..9，不匹配任何关键词，也不会被
        assign_dimensions() 映射到任何维度。get_dimension_factors() 对此
        故意不再 fallback 到"全部数值列"——见生产代码里的注释
        "No match found — skip this dimension instead of polluting with all
        columns / Previously returned all numeric columns, which caused
        dimensions with zero mapped factors to use every available factor
        (creating false signals)"，这是 db6b7c9 引入的既有修复，本测试之前的
        断言（>= 1）和这条修复本身在同一个 PR 里就已经互相矛盾。
        """
        cols = hist_mod.get_dimension_factors(synthetic_factor_df, "进攻Alpha(Alpha)")
        assert cols == []

    def test_catalog_no_match_fallsback(self, synthetic_factor_df):
        """catalog 为空、关键词也无匹配时同样返回空列表，不污染维度。"""
        empty_cat = pd.DataFrame(columns=["dimension", "factor", "category"])
        cols = hist_mod.get_dimension_factors(
            synthetic_factor_df, "防御底仓(Defense)", empty_cat
        )
        assert cols == []

    def test_all_factors_unavailable(self):
        """DataFrame 无匹配列时返回 numeric cols fallback。"""
        df = pd.DataFrame(
            {"instrument": ["000001.sz"], "close": [10.0], "date": ["2024-01-01"]}
        )
        cols = hist_mod.get_dimension_factors(df, "进攻Alpha(Alpha)")
        # metadata 列都被排除, 空列表
        assert isinstance(cols, list)

    def test_fallback_returns_max_20(self):
        """fallback 最多返回 20 列。"""
        cols_data = {f"col_{i}": np.random.randn(10) for i in range(30)}
        cols_data["instrument"] = ["a"] * 10
        df = pd.DataFrame(cols_data)
        result = hist_mod.get_dimension_factors(df, "防御底仓(Defense)")
        assert len(result) <= 20

    def test_different_dims_return_different_cols(
        self, synthetic_factor_df, synthetic_factor_catalog
    ):
        """不同维度返回不同因子集。"""
        defense = hist_mod.get_dimension_factors(
            synthetic_factor_df, "防御底仓(Defense)", synthetic_factor_catalog
        )
        alpha = hist_mod.get_dimension_factors(
            synthetic_factor_df, "进攻Alpha(Alpha)", synthetic_factor_catalog
        )
        assert defense != alpha


class TestLoadFactorCatalog:
    """load_factor_catalog() -> pd.DataFrame"""

    def test_returns_empty_df_when_file_missing(self):
        """无 catalog 文件时返回空 DataFrame。"""
        # The function checks a specific path. When the file doesn't exist, returns empty.
        result = hist_mod.load_factor_catalog()
        if isinstance(result, pd.DataFrame):
            # No assertion needed - just verify type
            pass
        assert hasattr(result, "empty")

    def test_catalog_has_expected_columns(
        self, temp_output_dir, synthetic_factor_catalog
    ):
        """catalog 有 dimension, factor, category 三列。"""
        cat_path = temp_output_dir / "dimension_factor_catalog.csv"
        synthetic_factor_catalog.to_csv(str(cat_path), index=False)
        assert list(synthetic_factor_catalog.columns) == [
            "dimension",
            "factor",
            "category",
        ]


class TestLoadFactorsConsolidated:
    """load_factors_consolidated(data_dir, years) -> pd.DataFrame"""

    def test_nonexistent_dir_returns_empty(self, temp_output_dir):
        result = hist_mod.load_factors_consolidated(str(temp_output_dir), [2024])
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_empty_dir_returns_empty(self, temp_output_dir):
        (temp_output_dir / "2024").mkdir(parents=True)
        result = hist_mod.load_factors_consolidated(str(temp_output_dir), [2024])
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_loads_parquet_files(self, temp_factor_data_dir):
        result = hist_mod.load_factors_consolidated(str(temp_factor_data_dir), [2024])
        assert isinstance(result, pd.DataFrame)
        assert not result.empty
        assert "instrument" in result.columns
        assert "future_return_1d" in result.columns


class TestLoadFactorsFileGroup:
    """load_factors_file_group(data_dir, years) -> pd.DataFrame"""

    def test_nonexistent_dir_returns_empty(self, temp_output_dir):
        result = hist_mod.load_factors_file_group(str(temp_output_dir), [2024])
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_loads_file_groups(self, temp_file_group_dir):
        result = hist_mod.load_factors_file_group(str(temp_file_group_dir), [2024])
        assert isinstance(result, pd.DataFrame)
        assert not result.empty

    def test_merges_multiple_groups(self, temp_file_group_dir):
        result = hist_mod.load_factors_file_group(str(temp_file_group_dir), [2024])
        factor_cols = [c for c in result.columns if c.startswith("factor_")]
        assert len(factor_cols) >= 8


class TestMain:
    """main() 端到端验证."""

    def test_main_creates_output_files(
        self,
        temp_factor_data_dir,
        temp_output_dir,
        synthetic_factor_catalog,
        monkeypatch,
    ):
        output = str(temp_output_dir / "output")
        os.makedirs(output, exist_ok=True)

        # get_dimension_factors() 故意不再 fallback 到"全部数值列"（见
        # TestGetDimensionFactors 的说明），所以 synthetic 的 factor_0..9
        # 必须靠 catalog 才能匹配到任何维度——main() 内部 load_factor_catalog()
        # 读的是硬编码的仓库路径，测试沙箱里没有那个文件，这里注入合成 catalog
        # 让 Step 2/3 有真实数据可算，否则 main() 会在"没有计算出任何 alpha"
        # 分支提前 return，不写任何输出文件。
        monkeypatch.setattr(
            hist_mod, "load_factor_catalog", lambda: synthetic_factor_catalog
        )

        test_args = [
            "historical_dim_alpha_v2.py",
            "--years",
            "2024",
            "--parquet-dir",
            str(temp_factor_data_dir),
            "--output-dir",
            output,
            "--consolidated",
            "--max-dim-factors",
            "3",
        ]
        monkeypatch.setattr(sys, "argv", test_args)
        try:
            hist_mod.main()
        except SystemExit:
            pass

        expected_files = [
            "historical_alpha_summary_v2.csv",
            "historical_alpha_monthly_v2.csv",
            "historical_alpha_monthly_se_v2.csv",
            "historical_alpha_daily_v2.csv",
        ]
        for fname in expected_files:
            fpath = os.path.join(output, fname)
            assert os.path.exists(fpath), f"缺少输出文件: {fpath}"

    def test_main_with_file_group(
        self,
        temp_file_group_dir,
        temp_output_dir,
        synthetic_factor_catalog,
        monkeypatch,
    ):
        output = str(temp_output_dir / "output")
        os.makedirs(output, exist_ok=True)

        # 同 test_main_creates_output_files：注入合成 catalog，否则 factor_0..9
        # 匹配不到任何维度，main() 会提前 return，不写输出文件。
        monkeypatch.setattr(
            hist_mod, "load_factor_catalog", lambda: synthetic_factor_catalog
        )

        test_args = [
            "historical_dim_alpha_v2.py",
            "--years",
            "2024",
            "--parquet-dir",
            str(temp_file_group_dir),
            "--output-dir",
            output,
            "--max-dim-factors",
            "3",
            "--skip-nan-filter",
        ]
        monkeypatch.setattr(sys, "argv", test_args)
        try:
            hist_mod.main()
        except SystemExit:
            pass

        summary_path = os.path.join(output, "historical_alpha_summary_v2.csv")
        assert os.path.exists(summary_path), f"缺少: {summary_path}"

    def test_main_no_data_graceful_exit(self, temp_output_dir, monkeypatch):
        test_args = [
            "historical_dim_alpha_v2.py",
            "--years",
            "2099",
            "--parquet-dir",
            str(temp_output_dir),
            "--output-dir",
            str(temp_output_dir),
            "--consolidated",
        ]
        monkeypatch.setattr(sys, "argv", test_args)
        try:
            hist_mod.main()
        except SystemExit:
            pass


class TestLoadFactorFunctions:
    """load_factors_{consolidated,file_group} 边缘情况测试."""

    def test_consolidated_empty_dir_returns_empty(self, temp_output_dir):
        """空目录应返回空 DataFrame."""
        result = hist_mod.load_factors_consolidated(str(temp_output_dir), [2099])
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_file_group_single_file_per_date(self, temp_output_dir):
        """每日期只一个 parquet 文件, 无需 merge."""
        data_dir = temp_output_dir / "factors"
        year_dir = data_dir / "2024"
        year_dir.mkdir(parents=True, exist_ok=True)
        date_dir = year_dir / "2024-12-01"
        date_dir.mkdir()
        df = pd.DataFrame(
            {
                "instrument": [f"{i:06d}.sz" for i in range(1, 101)],
                "trade_date": ["2024-12-01"] * 100,
                "future_return_1d": [0.01] * 100,
                "factor_0": np.random.randn(100),
            }
        )
        df.to_parquet(date_dir / "all.parquet", index=False)

        result = hist_mod.load_factors_file_group(str(data_dir), [2024])
        assert not result.empty
        assert "trade_date" in result.columns
        assert "future_return_1d" in result.columns

    def test_file_group_empty_date_dir(self, temp_output_dir):
        """空日期目录应被跳过."""
        data_dir = temp_output_dir / "factors"
        year_dir = data_dir / "2024"
        year_dir.mkdir(parents=True, exist_ok=True)
        empty_dir = year_dir / "2024-12-01"
        empty_dir.mkdir()

        result = hist_mod.load_factors_file_group(str(data_dir), [2024])
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_file_group_multiple_years(self, temp_output_dir):
        """多年份文件组加载."""
        data_dir = temp_output_dir / "factors"
        for year, date_str in [(2024, "2024-12-01"), (2025, "2025-06-01")]:
            year_dir = data_dir / str(year)
            year_dir.mkdir(parents=True, exist_ok=True)
            date_dir = year_dir / date_str
            date_dir.mkdir()
            df = pd.DataFrame(
                {
                    "instrument": [f"{i:06d}.sz" for i in range(1, 101)],
                    "trade_date": [date_str] * 100,
                    "future_return_1d": [0.01] * 100,
                    "factor_0": np.random.randn(100),
                }
            )
            df.to_parquet(date_dir / "all.parquet", index=False)

        result = hist_mod.load_factors_file_group(str(data_dir), [2024, 2025])
        assert len(result) == 200  # 100 + 100
        assert result["trade_date"].nunique() == 2


class TestAlphaCalculationEdgeCases:
    """Alpha 计算边界情况."""

    def test_alpha_exactly_100_stocks(self):
        """恰好 100 个股, 应能计算 alpha (>=100 检查)."""
        dates = pd.date_range("2024-12-01", periods=3, freq="D")
        records = []
        for d in dates:
            for i in range(100):
                records.append(
                    {
                        "instrument": f"{i:06d}.sz",
                        "date": d,
                        "future_return_1d": np.random.normal(0.0005, 0.02),
                        "factor_0": np.random.normal(0, 1),
                    }
                )
        df = pd.DataFrame(records)

        score = hist_mod.compute_dim_zscore(
            df[df["date"] == dates[0]].copy(), ["factor_0"]
        )
        # Should not be all NaN
        assert not score.isna().all(), "100 stocks should produce non-NaN z-score"

    def test_fewer_than_50_stocks_skipped(self):
        """低于 50 个股 (去掉 score NaN 后) 应跳过 alpha 计算."""
        # Date with only 30 stocks
        df = pd.DataFrame(
            {
                "instrument": [f"{i:06d}.sz" for i in range(30)],
                "date": [pd.Timestamp("2024-12-01")] * 30,
                "future_return_1d": [0.01] * 30,
                "factor_0": np.random.randn(30),
            }
        )
        score = hist_mod.compute_dim_zscore(df, ["factor_0"])
        # Score should be valid but the alpha logic in main() would skip len(v) < 50
        assert not score.isna().all()
        # The alpha calc in main() does: if len(v) < 50: continue
        # Not testing main, just that the data is valid


class TestDataIntegrity:
    """数据完整性和配置一致性验证。"""

    def test_dimensions_consistency(self):
        """DIMENSIONS 列表正确。"""
        expected = [
            "防御底仓(Defense)",
            "进攻Alpha(Alpha)",
            "小盘SMB(SMB)",
            "短线题材(Theme)",
            "成长性(Growth)",
            "杠杆风险(Leverage)",
            "会计质量(Accounting)",
            "交易活跃(Activity)",
            "技术摆动(Oscillator)",
            "流动性偿债(Liquidity)",
            "运营效率(Efficiency)",
            "现金流质量(CashFlow)",
            "分析师预期(Analyst)",
        ]
        assert hist_mod.DIMENSIONS == expected

    def test_max_nan_ratio_constant(self):
        assert hist_mod.MAX_NAN_RATIO == 0.99

    def test_nan_filter_boundary(self):
        """99% NaN 阈值边界测试。"""
        df = pd.DataFrame(
            {
                "f_99pct_nan": [np.nan] * 99 + [1.0],
                "f_70pct_nan": [np.nan] * 70 + [1.0] * 30,
            }
        )
        assert df["f_99pct_nan"].isna().mean() == 0.99
        assert df["f_70pct_nan"].isna().mean() == 0.70

    def test_filter_has_all_dimensions(self):
        """DIMENSION_FILTERS 覆盖所有 13 个维度。"""
        assert set(hist_mod.DIMENSION_FILTERS.keys()) == set(hist_mod.DIMENSIONS)

    def test_keyword_map_has_all_dimensions(self):
        """DIMENSION_KEYWORDS 覆盖所有 13 个维度。"""
        assert set(hist_mod.DIMENSION_KEYWORDS.keys()) == set(hist_mod.DIMENSIONS)

    def test_dimension_filter_has_categories(self):
        """每个维度至少有 1 个 category filter。"""
        for dim, cats in hist_mod.DIMENSION_FILTERS.items():
            assert len(cats) >= 1, f"{dim} 没有 category filter!"

    def test_dimension_keywords_nonempty(self):
        """每个维度至少有 1 个关键词。"""
        for dim, kws in hist_mod.DIMENSION_KEYWORDS.items():
            assert len(kws) >= 1, f"{dim} 没有关键词!"


class TestCrossSectionAlpha:
    """截面 alpha 分布无系统性偏倚。"""

    def test_alpha_distribution_balanced(self):
        """随机因子截面 alpha 均值为 0, 标准差接近 1。"""
        from tests.scripts.conftest import make_synthetic_factor_data

        df = make_synthetic_factor_data(n_dates=5, n_symbols=100, n_factors=3)
        for date in df["date"].unique():
            day_df = df[df["date"] == date]
            result = hist_mod.compute_dim_zscore(
                day_df, ["factor_0", "factor_1", "factor_2"]
            )
            valid = result.dropna()
            if len(valid) > 10:
                assert abs(valid.mean()) < 0.5
                assert 0.5 < valid.std() < 1.5


class TestSignificance:
    """统计显著性检验。"""

    def test_p_value_range_0_1(self):
        """p-value 在 [0, 1] 范围内。"""
        daily_data = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=60, freq="B"),
            }
        )
        for dim in DIMS:
            daily_data[dim] = np.random.RandomState(42).normal(0.001, 0.01, 60)
        daily_data["month"] = daily_data["date"].dt.to_period("M")

        from scipy import stats

        for dim in DIMS:
            for month in daily_data["month"].unique():
                vals = daily_data.loc[daily_data["month"] == month, dim].dropna()
                if len(vals) < 3:
                    continue
                _t_stat, p_val = stats.ttest_1samp(vals, 0, alternative="greater")
                assert 0 <= p_val <= 1

    def test_p_value_reproducible(self):
        """p-value 计算可重现。"""
        daily_data = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=21, freq="B"),
            }
        )
        for dim in DIMS[:3]:
            daily_data[dim] = np.random.RandomState(42).normal(0.001, 0.01, 21)
        daily_data["month"] = daily_data["date"].dt.to_period("M")

        from scipy import stats

        for dim in DIMS[:3]:
            vals = daily_data[dim].dropna()
            _t1, p1 = stats.ttest_1samp(vals, 0, alternative="greater")
            _t2, p2 = stats.ttest_1samp(vals, 0, alternative="greater")
            assert abs(p1 - p2) < 1e-10


class TestDIMENSION_FILTERS:
    """DIMENSION_FILTERS 映射一致性。"""

    def test_all_categories_valid(self):
        """DIMENSION_FILTERS 中的 category 都是已知类别。"""
        known_cats = {
            "valuation",
            "quality",
            "volatility",
            "risk_factors",
            "risk",
            "barra",
            "momentum",
            "return_derived",
            "gs_quant",
            "talib",
            "technical",
            "volume",
            "sentiment",
            "signal",
            "events",
            "news",
            "northbound",
            "financial",
            "growth",
            "guosheng",
            "macro",
            "industry",
            "compound",
            "custom",
            "expression",
        }
        for dim, cats in hist_mod.DIMENSION_FILTERS.items():
            for cat in cats:
                assert cat in known_cats, f"{dim} 中有未知 category: {cat}"

    def test_no_empty_dimension_filter(self):
        """DIMENSION_FILTERS 中无空列表。"""
        for dim, cats in hist_mod.DIMENSION_FILTERS.items():
            assert len(cats) > 0, f"{dim} 的 filter 为空!"
