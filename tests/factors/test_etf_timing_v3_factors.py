"""wip_etf_timing 因子注册与计算回归测试。

覆盖：
  1. 23 个 @FactorRegistry.register 全部可见 + 别名解析
  2. Symbol 类 (trend/volatility) 在 MockDataSource 下能产出 0/1 或 [0,1] 序列
  3. compute_xxx 兼容函数：用合成 panel 直接测，验证算法语义（不依赖 DataSource）
  4. MacroFactorBase 广播：compute_batch 在多 symbol 下输出 ≥ 1 列
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.data.context import DataSourceContext
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.factors.base import FactorRegistry

# 触发 23 个 etf_* 因子的 @FactorRegistry.register
import analysis_v2.factors.etf_timing as _etf_timing_register  # 触发 @register


# ── 公共 fixture ────────────────────────────────────────────────────────


@pytest.fixture
def mock_ds():
    ds = MockDataSource()
    DataSourceContext.set_data_source(ds)
    return ds


@pytest.fixture
def close_panel():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01", periods=120, freq="B")
    cols = ["510300.SH", "510500.SH", "159915.SZ"]
    rets = rng.normal(0.0005, 0.012, (len(dates), len(cols)))
    return pd.DataFrame(
        100 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=cols
    )


@pytest.fixture
def high_low(close_panel):
    rng = np.random.default_rng(43)
    high = close_panel * (1 + np.abs(rng.normal(0.005, 0.003, close_panel.shape)))
    low = close_panel * (1 - np.abs(rng.normal(0.005, 0.003, close_panel.shape)))
    return high, low


EXPECTED_FACTORS = [
    "etf_donchian_breakout",
    "etf_adx_trend",
    "etf_ma_alignment",
    "etf_macd_cross_signal",
    "etf_trend_r2_60d",
    "etf_realized_vol_pct_60d",
    "etf_vol_target_weight",
    "etf_industry_breadth_chg_pct",
    "etf_north_money_signal_z",
    "etf_super_large_inflow_z",
    "etf_margin_balance_chg_5d",
    "etf_large_small_rotation",
    "etf_ind_mom_12m1m",
    "etf_ind_mansfield_rs_240d",
    "etf_ind_crowding_5_60",
    "etf_dt_activity_5_60",
    "etf_limit_up_ratio_5d_ma",
    "etf_index_pe_percentile",
    "etf_eyby",
    "etf_div_yield_premium",
    "etf_usd_index_trend_z",
    "etf_ah_premium_z_60d",
    "etf_dispersion_20d",
]


# ── 1. 注册可见性 ────────────────────────────────────────────────────────


class TestRegistration:
    def test_all_factors_registered(self):

        missing = []
        for name in EXPECTED_FACTORS:
            try:
                FactorRegistry.get(name)
            except ValueError:
                missing.append(name)
        assert not missing, f"missing registrations: {missing}"

    @pytest.mark.parametrize(
        ("alias", "canonical"),
        [
            ("donchian_breakout_20", "etf_donchian_breakout"),
            ("adx_trend_14_25", "etf_adx_trend"),
            ("ma_alignment_20_60_120", "etf_ma_alignment"),
            ("macd_cross_12_26_9", "etf_macd_cross_signal"),
            ("trend_r2_60", "etf_trend_r2_60d"),
            ("realized_vol_pct_60d", "etf_realized_vol_pct_60d"),
            ("vol_target_weight_20_15", "etf_vol_target_weight"),
            ("industry_breadth_chg_pct", "etf_industry_breadth_chg_pct"),
            ("north_money_signal_z", "etf_north_money_signal_z"),
            ("super_large_inflow_z", "etf_super_large_inflow_z"),
            ("margin_balance_chg_5d", "etf_margin_balance_chg_5d"),
            ("large_small_rotation_60d", "etf_large_small_rotation"),
            ("ind_mom_12m1m", "etf_ind_mom_12m1m"),
            ("ind_mansfield_rs_240d", "etf_ind_mansfield_rs_240d"),
            ("ind_crowding_5_60", "etf_ind_crowding_5_60"),
            ("dt_activity_5_60", "etf_dt_activity_5_60"),
            ("limit_up_ratio_5d_ma", "etf_limit_up_ratio_5d_ma"),
            ("index_pe_percentile", "etf_index_pe_percentile"),
            ("eyby", "etf_eyby"),
            ("div_yield_premium", "etf_div_yield_premium"),
            ("usd_index_trend_z", "etf_usd_index_trend_z"),
            ("ah_premium_z_60d", "etf_ah_premium_z_60d"),
            ("dispersion_20d", "etf_dispersion_20d"),
        ],
    )
    def test_alias_resolves(self, alias, canonical):

        f = FactorRegistry.get(alias)
        assert f.name == canonical

    def test_category_assigned(self):

        for name in EXPECTED_FACTORS:
            f = FactorRegistry.get(name)
            assert f.category == "etf_timing", f"{name} category={f.category}"

    def test_factor_count(self):
        """确保至少这 23 个被注册（防止其他模块覆盖同名）。"""

        count = sum(1 for n in EXPECTED_FACTORS if FactorRegistry.get(n) is not None)
        assert count == len(EXPECTED_FACTORS)


# ── 2. Symbol 因子在 MockDataSource 下产出 0/1 ─────────────────────────


class TestSymbolFactorCompute:
    @pytest.mark.parametrize(
        "name",
        [
            "etf_donchian_breakout",
            "etf_adx_trend",
            "etf_ma_alignment",
            "etf_macd_cross_signal",
            "etf_trend_r2_60d",
            "etf_vol_target_weight",
        ],
    )
    def test_compute_returns_series(self, name, mock_ds):

        f = FactorRegistry.get(name)
        s = f.compute("510300.SH", end_date="2024-12-31")
        assert isinstance(s, pd.Series)
        assert not s.empty, f"{name} returned empty under MockDataSource"

    def test_donchian_breakout_binary(self, mock_ds):

        f = FactorRegistry.get("etf_donchian_breakout")
        s = f.compute("510300.SH", end_date="2024-12-31", window=10)
        valid = s.dropna().unique()
        assert set(valid).issubset({0.0, 1.0}), f"unexpected values: {valid}"

    def test_etf_vol_target_weight_bounded(self, mock_ds):

        f = FactorRegistry.get("etf_vol_target_weight")
        s = f.compute("510300.SH", end_date="2024-12-31")
        valid = s.dropna().values
        assert ((valid >= 0) & (valid <= 1)).all(), f"weights > 1 or < 0: {valid[:5]}"


# ── 3. Market (Macro) 因子在 MockDataSource 下不抛异常 ──────────────────


class TestMarketFactorComputeNoCrash:
    """多数 Market 因子直接读本地 parquet；MockDataSource 下应返回空 Series 而非抛错。"""

    @pytest.mark.parametrize(
        "name",
        [
            "etf_realized_vol_pct_60d",
            "etf_industry_breadth_chg_pct",
            "etf_north_money_signal_z",
            "etf_super_large_inflow_z",
            "etf_margin_balance_chg_5d",
            "etf_large_small_rotation",
            "etf_ind_mom_12m1m",
            "etf_ind_mansfield_rs_240d",
            "etf_ind_crowding_5_60",
            "etf_dt_activity_5_60",
            "etf_limit_up_ratio_5d_ma",
            "etf_index_pe_percentile",
            "etf_eyby",
            "etf_div_yield_premium",
            "etf_usd_index_trend_z",
            "etf_ah_premium_z_60d",
            "etf_dispersion_20d",
        ],
    )
    def test_compute_does_not_raise(self, name, mock_ds):

        f = FactorRegistry.get(name)
        try:
            s = f.compute("", end_date="2024-12-31")
        except Exception as e:
            pytest.fail(f"{name} raised {type(e).__name__}: {e}")
        assert isinstance(s, pd.Series)


# ── 4. compat compute_xxx 算法语义（不依赖 DataSource） ─────────────────


class TestCompatComputexxx:
    """直接调 compat 函数，用合成面板验证算法语义。"""

    def test_compute_donchian_breakout_shape_and_values(self, close_panel):
        from analysis_v2.factors.etf_timing.trend.donchian_breakout import (
            compute_donchian_breakout,
        )

        out = compute_donchian_breakout(close_panel, window=20)
        assert out.shape == close_panel.shape
        assert set(out.values.flatten()).issubset({0.0, 1.0})

    def test_compute_adx_returns_binary(self, close_panel, high_low):
        from analysis_v2.factors.etf_timing.trend.adx import compute_adx

        high, low = high_low
        out = compute_adx(high, low, close_panel, window=14, threshold=25.0)
        assert out.shape == close_panel.shape
        assert set(out.values.flatten()).issubset({0.0, 1.0})

    def test_compute_ma_alignment_binary(self, close_panel):
        from analysis_v2.factors.etf_timing.trend.ma_alignment import (
            compute_ma_alignment,
        )

        out = compute_ma_alignment(close_panel, windows=(5, 10, 20))
        assert out.shape == close_panel.shape
        assert set(out.values.flatten()).issubset({0.0, 1.0})

    def test_compute_macd_cross_signal_in_neg1_0_1(self, close_panel):
        from analysis_v2.factors.etf_timing.trend.macd_cross import (
            compute_macd_cross_signal,
        )

        out = compute_macd_cross_signal(close_panel, fast=5, slow=10, signal=3)
        assert out.shape == close_panel.shape
        assert set(out.values.flatten()).issubset({-1.0, 0.0, 1.0})

    def test_compute_trend_r2_score_in_0_1(self, close_panel):
        from analysis_v2.factors.etf_timing.trend.trend_r2 import compute_trend_r2_score

        out = compute_trend_r2_score(close_panel, window=30)
        valid = out.values[~np.isnan(out.values)]
        assert (valid >= 0).all()
        assert (valid <= 1).all()

    def test_compute_realized_vol_percentile_in_0_1(self, close_panel):
        from analysis_v2.factors.etf_timing.volatility.realized_vol import (
            compute_realized_vol_percentile,
        )

        out = compute_realized_vol_percentile(close_panel, window=10, rank_window=60)
        assert out.shape == close_panel.shape
        valid = out.values[~np.isnan(out.values)]
        assert ((valid >= 0) & (valid <= 1)).all()

    def test_compute_vol_target_weight_bounded(self, close_panel):
        from analysis_v2.factors.etf_timing.volatility.vol_target import (
            compute_vol_target_weight,
        )

        out = compute_vol_target_weight(close_panel, window=10, target_vol=0.20)
        valid = out.values[~np.isnan(out.values)]
        assert ((valid >= 0) & (valid <= 1)).all()


# ── 5. compute_batch 在多 symbol 下不崩 ─────────────────────────────────


class TestComputeBatchBroadcast:
    """Symbol 因子的 compute_batch 应输出 DataFrame 且列为 symbols 子集。"""

    def test_donchian_compute_batch(self, mock_ds):

        f = FactorRegistry.get("etf_donchian_breakout")
        df = f.compute_batch(["510300.SH", "510500.SH"], end_date="2024-12-31")
        assert isinstance(df, pd.DataFrame)
        # 多列 × 多行
        assert df.shape[0] > 0
        assert set(df.columns).issubset({"510300.SH", "510500.SH"})
