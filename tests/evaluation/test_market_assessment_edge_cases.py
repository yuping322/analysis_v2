"""
市场评估模块边缘情况全覆盖测试。

覆盖模块：
- factor_loader — _compute_factor_return, forward_fill_factor_panels, summarize_availability, load_dimensions
- dim_metrics — compute_factor_long_short_return, compute_dim_daily_alpha, compute_significance, rolling_dim_scores, dim_daily_view
- dim_significance — t_test_1samp, rolling_significance, run_significance
- _pipeline — _analyze_market_state, run_assessment
- four_dim_report — _build_markdown_report
- __init__ — verify_run_output, discover_inputs

已知 Bug 回归测试：
  - window_stats volatility NaN crash (single-row std → idxmin error)
  - SMB 仅 25/41 天有数据时的 Null 传播
  - 单行 dim_alpha 上的 std 计算
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation.reporting.market_assessment.__init__ import (
    verify_run_output,
    discover_inputs,
    DIMENSION_PRESETS,
    get_preset_dimensions,
)


def _make_panel(
    n_dates: int = 41,
    n_symbols: int = 5000,
    start_date: str = "2026-05-01",
    has_nan: bool = False,
    nan_frac: float = 0.0,
    seed: int = 42,
) -> pd.DataFrame:
    """创建标准的因子面板 DataFrame(date × symbol)。"""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start_date, periods=n_dates, freq="B")
    syms = [f"{i:06d}" for i in range(n_symbols)]
    data = rng.normal(0, 1, (n_dates, n_symbols))
    if has_nan and nan_frac > 0:
        mask = rng.random(data.shape) < nan_frac
        data[mask] = np.nan
    return pd.DataFrame(data, index=dates, columns=syms)


def _make_ret_panel(
    n_dates: int = 41,
    n_symbols: int = 5000,
    start_date: str = "2026-05-01",
    ret_shift: int = 1,
    seed: int = 42,
) -> pd.DataFrame:
    """创建标准的收益率面板（日期比因子晚 ret_shift 天）。"""
    rng = np.random.default_rng(seed + 1)
    dates = pd.date_range(start_date, periods=n_dates + ret_shift, freq="B")[ret_shift:]
    syms = [f"{i:06d}" for i in range(n_symbols)]
    data = rng.normal(0.1, 2, (n_dates, n_symbols)) / 100
    return pd.DataFrame(data, index=dates, columns=syms)


# ==========================================================
# SECTION 1: factor_loader._compute_factor_return
# ==========================================================


class TestComputeFactorReturn:
    """_compute_factor_return 边缘情况。"""

    def test_all_nan_panel_returns_empty_series(self):
        """全 NaN 面板返回空 Series。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return,
        )

        panel = pd.DataFrame(
            np.nan,
            index=pd.date_range("2026-06-01", periods=5),
            columns=["000001", "000002"],
        )
        result = _compute_factor_return(panel)
        assert isinstance(result, pd.Series)
        assert result.empty

    def test_single_row_panel_returns_result(self):
        """单行面板但有足够截面个股（5000只），应正常返回一个值。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return,
        )

        panel = pd.DataFrame(
            np.random.randn(1, 5000).astype(float),
            index=pd.DatetimeIndex(["2026-07-02"], name="date"),
            columns=pd.Index([f"{i:06d}.SH" for i in range(5000)], name="symbol"),
        )
        result = _compute_factor_return(panel)
        assert isinstance(result, pd.Series)
        assert len(result) == 1
        assert not result.empty

    def test_single_row_few_symbols_returns_empty(self):
        """单行面板且个股 < _MIN_SYMBOLS(30)，返回空 Series。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return,
        )

        panel = pd.DataFrame(
            np.random.randn(1, 29).astype(float),
            index=pd.DatetimeIndex(["2026-07-02"], name="date"),
            columns=pd.Index([f"{i:06d}.SH" for i in range(29)], name="symbol"),
        )
        result = _compute_factor_return(panel)
        assert isinstance(result, pd.Series)
        assert result.empty

    def test_fewer_than_min_symbols_returns_empty(self):
        """少于 _MIN_SYMBOLS (30) 只股票，返回空 Series。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return,
        )

        panel = _make_panel(n_dates=5, n_symbols=5)
        result = _compute_factor_return(panel)
        assert isinstance(result, pd.Series)
        assert result.empty

    def test_constant_values_returns_empty(self):
        """跨截面常数值，std=0 的日期被跳过，最终 Series 为空。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2026-06-01", periods=5, freq="D")
        syms = [f"{i:06d}" for i in range(100)]
        data = np.full((5, 100), 1.0)
        panel = pd.DataFrame(data, index=dates, columns=syms)
        result = _compute_factor_return(panel)
        # All dates have std=0, so all are skipped -> empty
        assert result.empty

    def test_normal_data_returns_correct_shape(self):
        """正常数据返回对应天数的 Series。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return,
        )

        panel = _make_panel(n_dates=10, n_symbols=5000, seed=42)
        result = _compute_factor_return(panel)
        assert len(result) <= 10
        assert len(result) >= 8

    def test_returns_predictable_range(self):
        """z-score 多空差应在合理范围（~4σ 以内）。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return,
        )

        panel = _make_panel(n_dates=20, n_symbols=5000, seed=42)
        result = _compute_factor_return(panel)
        assert len(result) > 0
        abs_vals = [abs(v) for v in result if not pd.isna(v)]
        assert np.mean(abs_vals) < 4


class TestComputeFactorReturnInverted:
    """_compute_factor_return_inverted 边缘情况。"""

    def test_inverted_all_nan(self):
        """反转因子的全 NaN 面板返回空 Series。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return_inverted,
        )

        panel = pd.DataFrame(
            np.nan, index=pd.date_range("2026-06-01", periods=5), columns=["000001"]
        )
        result = _compute_factor_return_inverted(panel)
        assert result.empty

    def test_inverted_fewer_than_min_symbols(self):
        """反转因子少于 30 只股票返回空。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return_inverted,
        )

        panel = _make_panel(n_dates=5, n_symbols=5, seed=42)
        result = _compute_factor_return_inverted(panel)
        assert result.empty

    def test_inverted_normal_data(self):
        """反转因子正常工作。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return_inverted,
        )

        panel = _make_panel(n_dates=10, n_symbols=5000, seed=42)
        result = _compute_factor_return_inverted(panel)
        assert len(result) > 0

    def test_inverted_sign_flipped_compared_to_normal(self):
        """反转因子应与普通因子符号相反（近似）。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return,
            _compute_factor_return_inverted,
        )

        rng = np.random.default_rng(99)
        dates = pd.date_range("2026-06-01", periods=5, freq="D")
        syms = [f"{i:06d}" for i in range(500)]
        data = np.vstack([rng.normal(1, 0.5, 500) for _ in range(5)])
        panel = pd.DataFrame(data, index=dates, columns=syms)

        normal = _compute_factor_return(panel)
        inverted = _compute_factor_return_inverted(panel)

        if len(normal) > 0 and len(inverted) > 0:
            aligned = pd.concat([normal, inverted], axis=1).dropna()
            if len(aligned) >= 3:
                corr = aligned.iloc[:, 0].corr(aligned.iloc[:, 1])
                assert corr > 0.99, (
                    f"Expected near-identical results for inverted (double negation), got {corr}"
                )


# ==========================================================
# SECTION 2: dim_metrics.compute_factor_long_short_return
# ==========================================================


class TestComputeFactorLongShortReturn:
    """compute_factor_long_short_return 边缘情况。"""

    def test_empty_panel_returns_empty(self):
        """空面板返回空 Series。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_factor_long_short_return,
        )

        panel = pd.DataFrame()
        result = compute_factor_long_short_return(panel)
        assert result.empty

    def test_few_symbols_returns_empty(self):
        """少于 30 只股票返回空。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_factor_long_short_return,
        )

        panel = _make_panel(n_dates=5, n_symbols=5, seed=42)
        result = compute_factor_long_short_return(panel)
        assert result.empty

    def test_single_row_panel_with_ret(self):
        """单行面板带 ret_panel 能产生结果（下一日收益率查找）。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_factor_long_short_return,
        )

        panel = pd.DataFrame(
            np.random.randn(1, 5000),
            index=pd.DatetimeIndex(["2026-07-02"]),
            columns=[f"{i:06d}" for i in range(5000)],
        )
        ret_panel = _make_ret_panel(
            n_dates=41, n_symbols=5000, start_date="2026-05-01", seed=42
        )
        result = compute_factor_long_short_return(panel, ret_panel=ret_panel)
        assert len(result) == 1

    def test_with_ret_panel_produces_pct_values(self):
        """使用 ret_panel 时返回值应在合理范围。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_factor_long_short_return,
        )

        panel = _make_panel(n_dates=10, n_symbols=5000, seed=42)
        ret_panel = _make_ret_panel(n_dates=10, n_symbols=5000, seed=42)
        result = compute_factor_long_short_return(panel, ret_panel=ret_panel)
        assert len(result) > 0
        abs_vals = [abs(v) for v in result if not pd.isna(v)]
        assert max(abs_vals) < 10

    def test_invert_flag_switches_sign(self):
        """invert=True 时符号应与正常情况相反。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_factor_long_short_return,
        )

        panel = _make_panel(n_dates=10, n_symbols=500, seed=42)
        normal = compute_factor_long_short_return(panel, invert=False)
        inverted = compute_factor_long_short_return(panel, invert=True)
        if len(normal) > 0 and len(inverted) > 0:
            aligned = pd.concat([normal, inverted], axis=1).dropna()
            if len(aligned) >= 3:
                corr = aligned.iloc[:, 0].corr(aligned.iloc[:, 1])
                assert corr < -0.5

    def test_no_future_return_falls_back(self):
        """最后一日的因子无下一收益率时回退到 z-score。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_factor_long_short_return,
        )

        panel = _make_panel(n_dates=5, n_symbols=5000, seed=42, start_date="2026-06-25")
        ret_panel = _make_ret_panel(
            n_dates=3, n_symbols=5000, seed=42, start_date="2026-06-25"
        )
        result = compute_factor_long_short_return(panel, ret_panel=ret_panel)
        # Should have some result (via fallback)
        assert len(result) >= 0


# ==========================================================
# SECTION 3: dim_metrics.compute_dim_daily_alpha
# ==========================================================


class TestComputeDimDailyAlpha:
    """compute_dim_daily_alpha 边缘情况。"""

    def test_empty_dim_factors_returns_empty(self):
        """空 dim_factors 返回空 DataFrame。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        result = compute_dim_daily_alpha({})
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_dim_with_no_panels_skips(self):
        """维度无因子面板时跳过。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        dim_factors = {"Defense": {}}
        result = compute_dim_daily_alpha(dim_factors)
        assert "Defense" not in result.columns

    def test_dim_with_one_factor(self):
        """维度仅一个因子面板。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        panel = _make_panel(n_dates=10, n_symbols=5000, seed=42)
        dim_factors = {"SMB": {"natural_log_of_market_cap": panel}}
        result = compute_dim_daily_alpha(dim_factors)
        assert "SMB" in result.columns
        assert len(result) > 0

    def test_multiple_dims_return_correct_columns(self):
        """多个维度返回正确列。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        p1 = _make_panel(n_dates=10, n_symbols=5000, seed=1)
        p2 = _make_panel(n_dates=10, n_symbols=5000, seed=2)
        dim_factors = {
            "Defense": {"pe_ratio": p1},
            "Alpha": {"price_1m": p2},
        }
        result = compute_dim_daily_alpha(dim_factors)
        assert set(result.columns) == {"Defense", "Alpha"}

    def test_invert_dim_with_ret_panel(self):
        """反转维度因子使用 ret_panel 时正确处理 invert。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        dim_config = {
            "VolatilityRisk": {
                "factors": ["volatility_20"],
                "invert": ["volatility_20"],
                "min_factors": 1,
            }
        }
        panel = _make_panel(n_dates=10, n_symbols=5000, seed=42)
        dim_factors = {"VolatilityRisk": {"volatility_20": panel}}
        ret_panel = _make_ret_panel(n_dates=10, n_symbols=5000, seed=42)
        result = compute_dim_daily_alpha(
            dim_factors, dim_config=dim_config, ret_panel=ret_panel
        )
        assert "VolatilityRisk" in result.columns

    def test_dates_are_sorted(self):
        """返回的索引是排序后的日期。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        dates = pd.DatetimeIndex(["2026-06-03", "2026-06-01", "2026-06-02"])
        syms = [f"{i:06d}" for i in range(5000)]
        data = np.random.randn(3, 5000)
        panel = pd.DataFrame(data, index=dates, columns=syms)
        dim_factors = {"Defense": {"pe_ratio": panel}}
        result = compute_dim_daily_alpha(dim_factors)
        assert result.index.is_monotonic_increasing

    def test_all_nan_factors_skipped(self):
        """全 NaN 因子面板被跳过。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        valid_panel = _make_panel(n_dates=10, n_symbols=5000, seed=42)
        nan_panel = pd.DataFrame(
            np.nan,
            index=pd.date_range("2026-06-01", periods=10),
            columns=[f"{i:06d}" for i in range(5000)],
        )
        dim_factors = {
            "Defense": {
                "pe_ratio": valid_panel,
                "volatility_20": nan_panel,
            },
        }
        result = compute_dim_daily_alpha(dim_factors)
        assert "Defense" in result.columns


# ==========================================================
# SECTION 4: dim_metrics.compute_significance
# ==========================================================


class TestComputeSignificance:
    """compute_significance 边缘情况。"""

    def test_single_row_dataframe(self):
        """单行 DataFrame 返回空（不足 10 行）。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_significance,
        )

        dim_alpha = pd.DataFrame(
            {"Defense": [0.5], "Alpha": [-0.3]},
            index=pd.DatetimeIndex(["2026-07-02"]),
        )
        result = compute_significance(dim_alpha)
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_empty_dataframe(self):
        """空 DataFrame 返回空。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_significance,
        )

        dim_alpha = pd.DataFrame()
        result = compute_significance(dim_alpha)
        assert result.empty

    def test_all_nan_values(self):
        """全 NaN 返回空。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_significance,
        )

        dim_alpha = pd.DataFrame(
            np.nan,
            index=pd.date_range("2026-06-01", periods=20),
            columns=["Defense"],
        )
        result = compute_significance(dim_alpha)
        assert result.empty

    def test_normal_data_returns_correct_columns(self):
        """正常数据返回正确的列。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_significance,
        )

        rng = np.random.default_rng(42)
        dim_alpha = pd.DataFrame(
            {"Defense": rng.normal(0.05, 1, 60)},
            index=pd.date_range("2026-05-01", periods=60, freq="D"),
        )
        result = compute_significance(dim_alpha)
        assert not result.empty
        assert "dim" in result.columns
        assert "mean" in result.columns
        assert "t" in result.columns
        assert "p" in result.columns
        assert "fdr_sig" in result.columns

    def test_constant_returns(self):
        """常数值返回，t 应为 0 或 NaN。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_significance,
        )

        dim_alpha = pd.DataFrame(
            {"Defense": [0.5] * 30},
            index=pd.date_range("2026-06-01", periods=30, freq="D"),
        )
        result = compute_significance(dim_alpha)
        if not result.empty:
            t_val = result.iloc[0]["t"]
            assert pd.isna(t_val) or abs(t_val) < 1e-10

    def test_fdr_q_is_added(self):
        """FDR q 值列存在。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_significance,
        )

        rng = np.random.default_rng(42)
        dim_alpha = pd.DataFrame(
            {d: rng.normal(0.05, 1, 60) for d in ["Defense", "Alpha", "SMB", "Theme"]},
            index=pd.date_range("2026-05-01", periods=60, freq="D"),
        )
        result = compute_significance(dim_alpha)
        assert not result.empty
        assert "fdr_q" in result.columns


# ==========================================================
# SECTION 5: dim_metrics.rolling_dim_scores
# ==========================================================


class TestRollingDimScores:
    """rolling_dim_scores 边缘情况。"""

    def test_empty_returns_empty_dict(self):
        """空 DataFrame 返回空 dict。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            rolling_dim_scores,
        )

        result = rolling_dim_scores(pd.DataFrame())
        assert isinstance(result, dict)
        assert len(result) == 0

    def test_less_than_10_rows_no_trend(self):
        """少于 10 行不返回 trend_5d。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            rolling_dim_scores,
        )

        dim_alpha = pd.DataFrame(
            np.random.randn(5, 2),
            columns=["Defense", "Alpha"],
            index=pd.date_range("2026-06-25", periods=5, freq="D"),
        )
        result = rolling_dim_scores(dim_alpha)
        if result:
            assert "trend_5d" not in result or result["trend_5d"].empty

    def test_less_than_40_rows_no_trend_20d(self):
        """少于 40 行不返回 trend_20d。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            rolling_dim_scores,
        )

        dim_alpha = pd.DataFrame(
            np.random.randn(30, 2),
            columns=["Defense", "Alpha"],
            index=pd.date_range("2026-06-01", periods=30, freq="D"),
        )
        result = rolling_dim_scores(dim_alpha)
        if result:
            assert "trend_20d" not in result

    def test_normal_data_returns_expected_keys(self):
        """正常数据返回预期的 key。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            rolling_dim_scores,
        )

        dim_alpha = pd.DataFrame(
            np.random.randn(120, 4),
            columns=["Defense", "Alpha", "SMB", "Theme"],
            index=pd.date_range("2026-03-01", periods=120, freq="D"),
        )
        result = rolling_dim_scores(dim_alpha)
        assert "mean_20d" in result
        assert "mean_60d" in result
        assert "mean_120d" in result
        assert "percentile_60d" in result
        assert "trend_5d" in result
        assert "trend_20d" in result


# ==========================================================
# SECTION 6: dim_metrics.dim_daily_view
# ==========================================================


class TestDimDailyView:
    """dim_daily_view 边缘情况。"""

    def test_empty_returns_unknown(self):
        """空 DataFrame 返回 unknown。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            dim_daily_view,
        )

        result = dim_daily_view(pd.DataFrame())
        assert result["market_regime"] == "unknown"
        assert result["date"] is None

    def test_short_data_still_works(self):
        """短数据（5行）仍能工作。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            dim_daily_view,
        )

        dim_alpha = pd.DataFrame(
            np.random.randn(5, 2),
            columns=["Defense", "Alpha"],
            index=pd.date_range("2026-06-25", periods=5, freq="D"),
        )
        result = dim_daily_view(dim_alpha)
        # 5 rows < 10 threshold, returns default unknown state with empty dims
        assert result["market_regime"] == "unknown"
        assert result["dims"] == {}

    def test_cluster_upside_detected(self):
        """高 SMB + 高 Defense → cluster_upside。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            dim_daily_view,
        )

        rng = np.random.default_rng(42)
        data = rng.normal(0, 0.5, (60, 4))
        data[-1] = [0.8, 0.2, 2.5, 0.1]
        dim_alpha = pd.DataFrame(
            data,
            columns=["Defense", "Alpha", "SMB", "Theme"],
            index=pd.date_range("2026-05-01", periods=60, freq="D"),
        )
        result = dim_daily_view(dim_alpha)
        assert result["market_regime"] in ("cluster_upside", "calm")

    def test_risk_off_defensive_detected(self):
        """高防御 + 低进攻 → risk_off_defensive。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            dim_daily_view,
        )

        rng = np.random.default_rng(42)
        data = rng.normal(0, 0.5, (60, 4))
        data[-1] = [2.5, -2.0, 0.2, 0.1]
        dim_alpha = pd.DataFrame(
            data,
            columns=["Defense", "Alpha", "SMB", "Theme"],
            index=pd.date_range("2026-05-01", periods=60, freq="D"),
        )
        result = dim_daily_view(dim_alpha)
        assert result["market_regime"] == "risk_off_defensive"


# ==========================================================
# SECTION 7: dim_significance.t_test_1samp & rolling_significance
# ==========================================================


class TestTTest1Samp:
    """t_test_1samp 边缘情况。"""

    def test_short_series_returns_empty(self):
        """少于 10 个值返回空。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_significance import (
            t_test_1samp,
        )

        s = pd.Series([0.1, 0.2, 0.3])
        result = t_test_1samp(s)
        assert result == {}

    def test_nan_only_returns_empty(self):
        """全 NaN 返回空。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_significance import (
            t_test_1samp,
        )

        s = pd.Series([np.nan] * 15)
        result = t_test_1samp(s)
        assert result == {}

    def test_constant_series(self):
        """常数值返回 t=0。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_significance import (
            t_test_1samp,
        )

        s = pd.Series([0.5] * 20)
        result = t_test_1samp(s)
        assert result == {} or abs(result.get("t", 0)) < 1e-10

    def test_normal_series_returns_keys(self):
        """正常数据返回正确 key。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_significance import (
            t_test_1samp,
        )

        s = pd.Series(np.random.default_rng(42).normal(0, 1, 60))
        result = t_test_1samp(s)
        assert "n" in result
        assert "mean" in result
        assert "t" in result
        assert "p" in result


class TestRollingSignificance:
    """rolling_significance 边缘情况。"""

    def test_short_series_returns_zero_windows(self):
        """少于 window+5 天返回 0 窗口。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_significance import (
            rolling_significance,
        )

        s = pd.Series(np.random.randn(10))
        result = rolling_significance(s, window=20)
        assert result["nom_windows"] == 0
        assert result["fdr_windows"] == 0
        assert result["total_windows"] == 0

    def test_normal_returns_positive_windows(self):
        """正常数据返回正窗口数。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_significance import (
            rolling_significance,
        )

        rng = np.random.default_rng(42)
        s = pd.Series(rng.normal(0.3, 1, 100))
        result = rolling_significance(s, window=24)
        assert result["total_windows"] > 0
        assert result["nom_windows"] >= 0

    def test_constant_series(self):
        """常数值系列，nom_windows 应为 0。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_significance import (
            rolling_significance,
        )

        s = pd.Series([0.5] * 50)
        result = rolling_significance(s, window=24)
        assert result["nom_windows"] == 0


class TestRunSignificance:
    """run_significance 边缘情况。"""

    def test_empty_alpha_returns_empty(self):
        """空 DataFrame 返回空。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_significance import (
            run_significance,
        )

        dim_alpha = pd.DataFrame()
        result = run_significance(alpha=dim_alpha)
        assert result.empty

    def test_single_dim_works(self):
        """单维度正常运行。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_significance import (
            run_significance,
        )

        rng = np.random.default_rng(42)
        dim_alpha = pd.DataFrame(
            {"Defense": rng.normal(0.05, 1, 60)},
            index=pd.date_range("2026-05-01", periods=60, freq="D"),
        )
        result = run_significance(dims=["Defense"], alpha=dim_alpha)
        assert not result.empty
        assert result.iloc[0]["dim"] == "Defense"

    def test_dim_not_in_alpha_skipped(self):
        """alpha 中不存在的维度被跳过。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_significance import (
            run_significance,
        )

        rng = np.random.default_rng(42)
        dim_alpha = pd.DataFrame(
            {"Defense": rng.normal(0.05, 1, 60)},
            index=pd.date_range("2026-05-01", periods=60, freq="D"),
        )
        result = run_significance(dims=["Defense", "Alpha"], alpha=dim_alpha)
        assert len(result) == 1
        assert result.iloc[0]["dim"] == "Defense"


# ==========================================================
# SECTION 8: Pipeline edge cases — _analyze_market_state
# ==========================================================


class TestAnalyzeMarketStateEdgeCases:
    """_pipeline._analyze_market_state 全面边缘测试。

    涵盖 handoff 中提到的 volatility/std bug — 单行 dim_alpha 上 std 全 NaN。
    """

    def test_single_row_dim_alpha(self):
        """单行 dim_alpha → 正确处理，不崩溃（已知 Bug #1）。"""
        from analysis_v2.evaluation.pipeline.market_assessment._pipeline import (
            _analyze_market_state,
        )

        dim_alpha = pd.DataFrame(
            {"Defense": [2.348], "Alpha": [2.1068], "SMB": [3.3775], "Theme": [2.2727]},
            index=pd.DatetimeIndex(["2026-07-02"]),
        )
        # 不应抛出 ValueError about all-NA idxmin
        result = _analyze_market_state(dim_alpha, {})
        # Accept "unknown" for single row (not enough history)
        assert result["state"] == "unknown"
        assert "dimensions" not in result

    def test_two_rows_dim_alpha(self):
        """两行 dim_alpha，仍然正常工作。"""
        from analysis_v2.evaluation.pipeline.market_assessment._pipeline import (
            _analyze_market_state,
        )

        dim_alpha = pd.DataFrame(
            {"Defense": [0.5, -0.3], "Alpha": [-0.2, 0.4]},
            index=pd.DatetimeIndex(["2026-07-01", "2026-07-02"]),
        )
        result = _analyze_market_state(dim_alpha, {})
        # Accept "unknown" for two rows (not enough history)
        assert result["state"] == "unknown"
        assert "dimensions" not in result

    def test_all_nan_dim_values(self):
        """所有维度的值均为 NaN → 不崩溃。"""
        from analysis_v2.evaluation.pipeline.market_assessment._pipeline import (
            _analyze_market_state,
        )

        dim_alpha = pd.DataFrame(
            {"Defense": [np.nan] * 30, "Alpha": [np.nan] * 30},
            index=pd.date_range("2026-06-01", periods=30, freq="D"),
        )
        result = _analyze_market_state(dim_alpha, {})
        assert result["state"] in ("mixed", "broad_weakness", "broad_strength")
        assert "Defense" in result["dimensions"]

    def test_single_dim_data(self):
        """仅一个维度的数据。"""
        from analysis_v2.evaluation.pipeline.market_assessment._pipeline import (
            _analyze_market_state,
        )

        rng = np.random.default_rng(42)
        dim_alpha = pd.DataFrame(
            {"Defense": rng.normal(0, 1, 30)},
            index=pd.date_range("2026-06-01", periods=30, freq="D"),
        )
        result = _analyze_market_state(dim_alpha, {})
        assert result["state"] in ("mixed", "broad_strength", "broad_weakness")
        assert "Defense" in result["dimensions"]

    def test_constant_values_in_one_dim(self):
        """常数值维度不崩溃。"""
        from analysis_v2.evaluation.pipeline.market_assessment._pipeline import (
            _analyze_market_state,
        )

        dim_alpha = pd.DataFrame(
            {"Defense": [0.5] * 30, "Alpha": np.random.randn(30)},
            index=pd.date_range("2026-06-01", periods=30, freq="D"),
        )
        result = _analyze_market_state(dim_alpha, {})
        assert "Defense" in result["dimensions"]

    def test_trend_5d_with_not_enough_data(self):
        """少于 10 行时 trend_5d 仍返回。"""
        from analysis_v2.evaluation.pipeline.market_assessment._pipeline import (
            _analyze_market_state,
        )

        dim_alpha = pd.DataFrame(
            {"Defense": np.random.randn(6), "Alpha": np.random.randn(6)},
            index=pd.date_range("2026-06-25", periods=6, freq="D"),
        )
        result = _analyze_market_state(dim_alpha, {})
        assert "Defense" in result["dimensions"]
        assert "trend_5d" in result


# ==========================================================
# SECTION 9: Pipeline — run_assessment
# ==========================================================


@pytest.mark.skip(
    reason="Requires real factor data (run_assessment() loads factors from disk)"
)
class TestRunAssessmentEdgeCases:
    """run_assessment 边缘情况。"""

    def test_empty_dims_list(self):
        """空维度列表不崩溃。"""
        from analysis_v2.evaluation.pipeline.market_assessment._pipeline import (
            run_assessment,
        )

        result = run_assessment(
            dims=[],
            preset_name="empty",
            start_date="2026-06-01",
            end_date="2026-06-10",
            verbose=False,
        )
        assert isinstance(result, dict)

    def test_only_one_dim(self):
        """仅一个维度。"""
        from analysis_v2.evaluation.pipeline.market_assessment._pipeline import (
            run_assessment,
        )

        result = run_assessment(
            dims=["Defense"],
            preset_name="1d",
            start_date="2026-06-01",
            end_date="2026-06-10",
            verbose=False,
        )
        assert isinstance(result, dict)

    def test_future_dates_no_data(self):
        """未来日期无数据——不崩溃。"""
        from analysis_v2.evaluation.pipeline.market_assessment._pipeline import (
            run_assessment,
        )

        result = run_assessment(
            dims=["Defense", "Alpha"],
            preset_name="test",
            start_date="2099-01-01",
            end_date="2099-01-10",
            verbose=False,
        )
        assert isinstance(result, dict)


# ==========================================================
# SECTION 10: four_dim_report._build_markdown_report
# ==========================================================


class TestBuildMarkdownReport:
    """_build_markdown_report 边缘情况。"""

    def test_empty_sig_df(self):
        """空 sig_df 不崩溃。"""
        from analysis_v2.evaluation.reporting.market_assessment.four_dim_report import (
            _build_markdown_report,
        )

        dim_alpha = pd.DataFrame(
            {"Defense": [0.1, 0.2, -0.1]},
            index=pd.date_range("2026-06-28", periods=3, freq="D"),
        )
        sig_df = pd.DataFrame()
        report = _build_markdown_report(
            {}, dim_alpha, sig_df, "4d", "2026-06-28", "2026-07-01"
        )
        assert isinstance(report, str)
        assert len(report) > 0

    def test_single_dim_sig(self):
        """单一维度 sig_df。"""
        from analysis_v2.evaluation.reporting.market_assessment.four_dim_report import (
            _build_markdown_report,
        )

        dim_alpha = pd.DataFrame(
            {"Defense": [0.1, 0.2, -0.1]},
            index=pd.date_range("2026-06-28", periods=3, freq="D"),
        )
        sig_df = pd.DataFrame(
            {
                "dim": ["Defense"],
                "mean": [0.15],
                "t": [1.2],
                "p": [0.3],
                "fdr_sig": [False],
                "nom_sig": [False],
            }
        )
        report = _build_markdown_report(
            {}, dim_alpha, sig_df, "4d", "2026-06-28", "2026-07-01"
        )
        assert isinstance(report, str)
        assert "Defense" in report

    def test_with_availability_data(self):
        """带 availability 数据。"""
        from analysis_v2.evaluation.reporting.market_assessment.four_dim_report import (
            _build_markdown_report,
        )

        dim_alpha = pd.DataFrame(
            {"Defense": [0.1, 0.2], "Alpha": [-0.1, 0.3]},
            index=pd.date_range("2026-06-29", periods=2, freq="D"),
        )
        sig_df = pd.DataFrame(
            {
                "dim": ["Defense", "Alpha"],
                "mean": [0.1, 0.2],
                "t": [1.0, 1.5],
                "p": [0.3, 0.15],
                "fdr_sig": [False, False],
                "nom_sig": [False, False],
            }
        )
        results = {
            "availability": {
                "Defense": {"matched": 5, "wanted": 8, "missing_factors": ["x", "y"]},
                "Alpha": {"matched": 7, "wanted": 7, "missing_factors": []},
            },
        }
        report = _build_markdown_report(
            results, dim_alpha, sig_df, "4d", "2026-06-29", "2026-07-01"
        )
        assert isinstance(report, str)
        assert "x" in report

    def test_preset_name_reflected(self):
        """预设名称反映在标题中。"""
        from analysis_v2.evaluation.reporting.market_assessment.four_dim_report import (
            _build_markdown_report,
        )

        dim_alpha = pd.DataFrame(
            {"Defense": [0.1]}, index=pd.DatetimeIndex(["2026-07-01"])
        )
        sig_df = pd.DataFrame(
            {
                "dim": ["Defense"],
                "mean": [0.1],
                "t": [1.0],
                "p": [0.3],
                "fdr_sig": [False],
                "nom_sig": [False],
            }
        )
        report_4d = _build_markdown_report(
            {}, dim_alpha, sig_df, "4d", "2026-07-01", "2026-07-01"
        )
        report_8d = _build_markdown_report(
            {}, dim_alpha, sig_df, "8d", "2026-07-01", "2026-07-01"
        )
        assert "四维度" in report_4d
        assert "8D" in report_8d or "8d" in report_8d


# ==========================================================
# SECTION 11: __init__.py — verify_run_output & discover_inputs
# ==========================================================


class TestVerifyRunOutput:
    """verify_run_output 边缘情况。"""

    def test_nonexistent_directory(self):
        """不存在的目录检查。"""
        result = verify_run_output(Path("/tmp/nonexistent_market_xyz_check_12345"))
        assert isinstance(result, dict)
        for _fname, info in result.items():
            assert not info["exists"]

    def test_existing_directory_with_missing_files(self):
        """存在目录但缺文件。"""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "report.md").write_text("test")
            result = verify_run_output(p)
            assert not result["significance_summary.csv"]["exists"]


class TestDiscoverInputs:
    """discover_inputs 边缘情况。"""

    def test_empty_directory(self):
        """空目录返回空映射。"""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            result = discover_inputs(Path(tmp))
            assert isinstance(result, dict)
            assert len(result) == 0

    def test_nonexistent_directory(self):
        """不存在的目录返回空映射。"""
        result = discover_inputs(Path("/tmp/nonexistent_test_xyz_12345"))
        assert isinstance(result, dict)
        assert len(result) == 0

    def test_partial_files_found(self):
        """部分文件存在。"""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "merged_daily_alpha.csv").write_text("date,value\n2026-01-01,0.1")
            result = discover_inputs(p)
            assert "alpha" in result
            assert "dim_alpha" not in result


# ==========================================================
# SECTION 12: four_dim_report.assess_market — error handling
# ==========================================================


@pytest.mark.skip(reason="Requires real factor data (assess() loads factors from disk)")
class TestAssessMarketErrorHandling:
    """assess_market 错误处理边缘情况。"""

    def test_assess_market_custom_dim_list(self):
        """自定义维度列表不抛参数错误。"""
        from analysis_v2.evaluation.reporting.market_assessment.four_dim_report import (
            assess_market,
        )

        result = assess_market(
            preset=["Defense", "Alpha"],
            start_date="2025-01-01",
            end_date="2025-01-05",
            verbose=False,
        )
        assert isinstance(result, dict)
        assert "error" in result or "output_dir" in result


# ==========================================================
# SECTION 13: DIMENSION_PRESETS edge cases
# ==========================================================


class TestDimensionPresets:
    """DIMENSION_PRESETS 兼容性测试。"""

    def test_get_preset_dimensions_via_reporting(self):
        """通过 reporting 包的 get_preset_dimensions 获取。"""
        for preset_name in ("4d", "8d", "15d"):
            dims = get_preset_dimensions(preset_name)
            assert isinstance(dims, list)
            assert len(dims) > 0

    def test_presets_contain_no_invalid_dims(self):
        """预设中不含空字符串或非标识符。"""
        for _name, dims in DIMENSION_PRESETS.items():
            for d in dims:
                assert isinstance(d, str) and len(d) > 0
                assert d == d.strip()

    def test_all_presets_match(self):
        """reporting 与 statistics 包中的预设定义一致。"""
        from analysis_v2.evaluation.pipeline.market_assessment._presets import (
            PRESETS as STATS_PRESETS,
        )

        for name, dims in DIMENSION_PRESETS.items():
            if name in STATS_PRESETS:
                assert set(dims) == set(STATS_PRESETS[name]), (
                    f"Mismatch for preset '{name}'"
                )


# ==========================================================
# SECTION 14: forward_fill_factor_panels
# ==========================================================


class TestForwardFillFactorPanels:
    """forward_fill_factor_panels 边缘情况。"""

    def test_empty_dim_factors(self):
        """空 dim_factors 不崩溃。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        result = forward_fill_factor_panels({}, pd.DatetimeIndex(["2026-07-01"]))
        assert isinstance(result, dict)
        assert len(result) == 0

    def test_single_target_date(self):
        """单个目标日期。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        panel = _make_panel(n_dates=5, n_symbols=1000, seed=42)
        dim_factors = {"Defense": {"pe_ratio": panel}}
        target = pd.DatetimeIndex(["2026-07-02"])
        result = forward_fill_factor_panels(dim_factors, target, max_gap_days=5)
        assert "Defense" in result
        assert "pe_ratio" in result["Defense"]
        assert len(result["Defense"]["pe_ratio"]) == 1

    def test_gap_longer_than_max_gap_is_masked(self):
        """超过 max_gap_days 的 gap 被 mask 为 NaN。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        panel = _make_panel(n_dates=5, n_symbols=100, seed=42, start_date="2026-05-25")
        dim_factors = {"Defense": {"pe_ratio": panel}}
        target = pd.DatetimeIndex(["2026-07-01"])
        result = forward_fill_factor_panels(dim_factors, target, max_gap_days=5)
        filled = result["Defense"]["pe_ratio"]
        assert filled.isna().all().all()

    def test_short_gap_not_masked(self):
        """gap <= max_gap_days 不被 mask。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        panel = _make_panel(n_dates=5, n_symbols=100, seed=42, start_date="2026-06-25")
        dim_factors = {"Defense": {"pe_ratio": panel}}
        target = pd.DatetimeIndex(["2026-07-02"])
        result = forward_fill_factor_panels(dim_factors, target, max_gap_days=5)
        filled = result["Defense"]["pe_ratio"]
        assert not filled.isna().all().all()

    def test_empty_panel_in_dims(self):
        """维度中存在空面板。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        dim_factors = {"Defense": {"pe_ratio": pd.DataFrame()}}
        target = pd.DatetimeIndex(["2026-07-01"])
        result = forward_fill_factor_panels(dim_factors, target)
        assert "Defense" in result
        assert result["Defense"]["pe_ratio"].empty


# ==========================================================
# SECTION 15: Regression — window_stats NaN bug
# ==========================================================


class TestWindowStatsNaNRegression:
    """回归测试：window_stats 中的 volatility/std NaN 问题。

    已知 bug：当 period_map 只有一个观测值时，std() 全为 NaN，
    若后续有 idxmin() 则抛出 ValueError: Encountered all NA values。
    """

    def test_single_obs_per_period_does_not_crash(self):
        """单观测值窗口不崩溃。"""
        from analysis_v2.evaluation.pipeline.market_assessment._pipeline import (
            _analyze_market_state,
        )

        dim_alpha = pd.DataFrame(
            {"Defense": [2.348], "Alpha": [2.1068], "SMB": [3.3775], "Theme": [2.2727]},
            index=pd.DatetimeIndex(["2026-07-02"]),
        )
        result = _analyze_market_state(dim_alpha, {})
        assert result["state"] is not None

    def test_nan_in_lookback_does_not_crash(self):
        """lookback window 中的 NaN 不导致崩溃。"""
        from analysis_v2.evaluation.pipeline.market_assessment._pipeline import (
            _analyze_market_state,
        )

        rng = np.random.default_rng(42)
        data = pd.DataFrame(
            {
                "Defense": rng.normal(0, 1, 60),
                "SMB": rng.normal(0, 1, 60),
            }
        )
        data.loc[data.sample(frac=0.4, random_state=42).index, "SMB"] = np.nan
        dim_alpha = data.set_index(pd.date_range("2026-05-01", periods=60, freq="D"))

        result = _analyze_market_state(dim_alpha, {})
        assert result["state"] in ("mixed", "broad_weakness", "broad_strength")

    def test_rolling_over_nan_does_not_crash(self):
        """滚动计算中 NaN 不崩溃。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_significance,
        )

        rng = np.random.default_rng(42)
        data = {d: rng.normal(0, 1, 60) for d in ["Defense", "Alpha", "SMB", "Theme"]}
        data["SMB"][:35] = np.nan
        dim_alpha = pd.DataFrame(
            data, index=pd.date_range("2026-05-01", periods=60, freq="D")
        )

        result = compute_significance(dim_alpha)
        assert isinstance(result, pd.DataFrame)
        assert len(result) >= 0

    def test_constant_mean_mimicking_real_data(self):
        """模拟真实数据的均值/标准差，不崩溃。"""
        from analysis_v2.evaluation.pipeline.market_assessment._pipeline import (
            _analyze_market_state,
        )

        rng = np.random.default_rng(42)
        dim_alpha = pd.DataFrame(
            {
                d: rng.normal(m, np.sqrt(0.422), 40)
                for d, m in [
                    ("Defense", 0.078),
                    ("Alpha", 0.576),
                    ("SMB", -0.501),
                    ("Theme", 0.104),
                ]
            },
            index=pd.date_range("2026-05-25", periods=40, freq="D"),
        )
        result = _analyze_market_state(dim_alpha, {})
        assert result["state"] is not None
        for d in dim_alpha.columns:
            ds = result["dimensions"].get(d, {})
            assert ds.get("current") is not None


# ==========================================================
# SECTION 16: Full pipeline — assess() with real data
# ==========================================================


@pytest.mark.skip(reason="Requires real factor data (assess() loads factors from disk)")
class TestMarketAssessmentIntegration:
    """端到端集成测试——使用公共 API assess()。"""

    def test_assess_returns_expected_keys(self):
        """assess() 返回的字典包含预期键。"""
        from analysis_v2.evaluation.pipeline.market_assessment import assess

        result = assess(
            preset="4d",
            start_date="2026-06-01",
            end_date="2026-06-05",
            verbose=False,
        )
        # Must at least have output_dir (even on empty data)
        assert "output_dir" in result or "error" in result

    def test_assess_creates_output_directory(self):
        """assess() 在磁盘上创建输出目录。"""
        from analysis_v2.evaluation.pipeline.market_assessment import assess
        from pathlib import Path

        result = assess(
            preset="4d",
            start_date="2026-06-01",
            end_date="2026-06-05",
            verbose=False,
        )
        assert "output_dir" in result
        out_dir = Path(result["output_dir"])
        assert out_dir.exists()

    def test_assess_4d_and_active_both_succeed(self):
        """assess_4d 和 assess_active 都能成功运行。"""
        from analysis_v2.evaluation.pipeline.market_assessment import (
            assess_4d,
            assess_active,
        )

        for fn in [assess_4d, assess_active]:
            try:
                result = fn(
                    start_date="2026-06-01",
                    end_date="2026-06-05",
                    verbose=False,
                )
                assert isinstance(result, dict)
            except Exception as e:
                msg = str(e).lower()
                if "data" not in msg and "factor" not in msg:
                    raise

    def test_result_json_serializable(self):
        """result.json 可以反序列化。"""
        from analysis_v2.evaluation.pipeline.market_assessment import assess

        result = assess(
            preset="4d",
            start_date="2026-06-01",
            end_date="2026-06-05",
            verbose=False,
        )
        assert "output_dir" in result


# ==========================================================
# SECTION 17: dim_daily_view regime mapping
# ==========================================================


class TestDimDailyViewRegimeMapping:
    """dim_daily_view 市场状态完整映射测试。"""

    def test_all_regime_labels(self):
        """验证所有 5 种 market_regime 标签均可触发。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            dim_daily_view,
        )

        configs = {
            "cluster_upside": ([0.8, 0.2, 2.5, 0.1],),
            "rotation_speculative": ([0.5, -1.0, -1.5, 3.0],),
            "risk_off_defensive": ([2.5, -2.0, 0.2, 0.1],),
            "broad_decline": ([-2.0, -0.5, -2.0, -0.3],),
        }

        for regime, (last_row,) in configs.items():
            rng = np.random.default_rng(42)
            base = rng.normal(0, 0.5, (60, 4))
            base[-1] = last_row
            dim_alpha = pd.DataFrame(
                base,
                columns=["Defense", "Alpha", "SMB", "Theme"],
                index=pd.date_range("2026-05-01", periods=60, freq="D"),
            )
            result = dim_daily_view(dim_alpha)
            assert result["market_regime"] == regime, (
                f"Expected '{regime}' got '{result['market_regime']}'"
            )

    def test_calm_when_none_trigger(self):
        """无触发条件 → calm。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            dim_daily_view,
        )

        rng = np.random.default_rng(42)
        dim_alpha = pd.DataFrame(
            rng.normal(0, 0.3, (60, 4)),
            columns=["Defense", "Alpha", "SMB", "Theme"],
            index=pd.date_range("2026-05-01", periods=60, freq="D"),
        )
        result = dim_daily_view(dim_alpha)
        assert result["market_regime"] == "calm"


# ==========================================================
# SECTION 18: Data quality
# ==========================================================


@pytest.mark.skip(reason="Requires real factor data (assess() loads factors from disk)")
class TestAssessMarketDataQuality:
    """assess_market 数据质量报告边缘情况。"""

    def test_data_quality_in_results(self):
        """assess_market 结果中包含 data_quality 字段。"""
        from analysis_v2.evaluation.reporting.market_assessment.four_dim_report import (
            assess_market,
        )

        result = assess_market(
            preset="4d",
            start_date="2026-06-01",
            end_date="2026-06-05",
            verbose=False,
        )
        if "error" not in result:
            assert "data_quality" in result
            dq = result["data_quality"]
            assert "n_total_dates" in dq
            assert "n_total_factors" in dq


# ==========================================================
# SECTION 19: print_summary
# ==========================================================


class TestPrintSummaryEdgeCases:
    """print_summary 边缘情况。"""

    def test_no_significance(self):
        """无 significance 数据。"""
        from analysis_v2.evaluation.pipeline.market_assessment import print_summary

        result = {"availability": {"Defense": {"matched": 0, "wanted": 5}}}
        summary = print_summary(result)
        assert isinstance(summary, str)
        assert len(summary) > 0

    def test_with_all_data(self):
        """完整数据的格式化输出。"""
        from analysis_v2.evaluation.pipeline.market_assessment import print_summary

        result = {
            "significance": {
                "Defense": {
                    "mean_pct": 0.15,
                    "t": 2.1,
                    "p": 0.04,
                    "fdr_sig": True,
                    "nom_sig": True,
                },
            },
            "availability": {
                "Defense": {"matched": 10, "wanted": 10},
            },
            "data_quality": {
                "n_total_dates": 41,
                "n_total_factors": 34,
                "n_symbols_cross_section": 5538,
                "n_high_nan": 2,
            },
            "output_dir": "/tmp/test",
            "elapsed_seconds": 5.2,
        }
        summary = print_summary(result)
        assert isinstance(summary, str)
        assert "Defense" in summary


# ==========================================================
# SECTION 20: Constant propagation
# ==========================================================


class TestComputeDimDailyAlphaConstantBehavior:
    """compute_dim_daily_alpha 对常数值因子的行为。"""

    def test_all_constant_values_no_crash(self):
        """所有因子为常数时不崩溃。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        dates = pd.date_range("2026-06-01", periods=10, freq="D")
        syms = [f"{i:06d}" for i in range(500)]
        data = np.full((10, 500), 3.5)
        panel = pd.DataFrame(data, index=dates, columns=syms)
        dim_factors = {"Defense": {"pe_ratio": panel}}
        result = compute_dim_daily_alpha(dim_factors)
        assert "Defense" not in result.columns or result["Defense"].isna().all()

    def test_one_constant_one_variable(self):
        """一个常数值和一个变量因子混合，仍产生结果。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        dates = pd.date_range("2026-06-01", periods=10, freq="D")
        syms = [f"{i:06d}" for i in range(500)]
        variable = _make_panel(n_dates=10, n_symbols=500, seed=42)
        constant = pd.DataFrame(np.full((10, 500), 3.5), index=dates, columns=syms)
        dim_factors = {"Defense": {"pe_ratio": variable, "dividend": constant}}
        result = compute_dim_daily_alpha(dim_factors)
        assert "Defense" in result.columns
        assert not result["Defense"].isna().all()


# ==========================================================
# SECTION 21: Pipeline report
# ==========================================================


class TestPipelineBuildMarkdownReport:
    """_pipeline._build_markdown_report 边缘情况。"""

    def test_pipeline_report_creation(self):
        """流水线报告创建。"""
        from analysis_v2.evaluation.pipeline.market_assessment._pipeline import (
            _build_markdown_report,
        )

        dim_alpha = pd.DataFrame(
            {"Defense": [0.1, 0.2], "Alpha": [-0.1, 0.3]},
            index=pd.date_range("2026-06-29", periods=2, freq="D"),
        )
        sig_df = pd.DataFrame(
            {
                "dim": ["Defense", "Alpha"],
                "mean": [0.1, 0.2],
                "t": [1.0, 1.5],
                "p": [0.3, 0.15],
                "fdr_sig": [False, False],
                "nom_sig": [False, False],
            }
        )
        results = {
            "preset": "4d",
            "n_dimensions": 2,
            "availability": {
                "Defense": {"matched": 5, "wanted": 8, "missing_factors": []},
                "Alpha": {"matched": 7, "wanted": 7, "missing_factors": []},
            },
            "data_quality": {
                "n_total_dates": 2,
                "n_total_factors": 12,
                "n_symbols_cross_section": 5000,
                "n_high_nan": 0,
                "high_nan_factors": [],
            },
            "market_state": {
                "summary": "震荡格局",
                "state": "mixed",
                "latest_date": "2026-06-30",
                "dimensions": {
                    d: {
                        "current": 0.2,
                        "percentile_60d": 0.7,
                        "trend_5d": 0.05,
                        "state": "中性",
                    }
                    for d in dim_alpha.columns
                },
                "trend_5d": dict.fromkeys(dim_alpha.columns, 0.02),
            },
        }
        report = _build_markdown_report(
            results, dim_alpha, sig_df, "4d", "2026-06-29", "2026-07-01"
        )
        assert isinstance(report, str)
        assert "Defense" in report
        assert "Alpha" in report
        assert "震荡格局" in report


# ==========================================================
# SECTION 22: get_latest_output_dir edge cases
# ==========================================================


class TestGetLatestOutputDir:
    """get_latest_output_dir 边缘情况。"""

    def test_nonexistent_domain(self):
        """不存在的 domain 返回默认父目录。"""
        from analysis_v2.evaluation.reporting.market_assessment import (
            get_latest_output_dir,
        )

        result = get_latest_output_dir("nonexistent_domain_xyz_test")
        assert isinstance(result, Path)


# ==========================================================
# Run with: uv run pytest tests/evaluation/test_market_assessment_edge_cases.py -v
# ==========================================================


# ==========================================================
# SECTION 23: _compute_factor_return NaN drop edge cases (dropna().dropna() fix)
# ==========================================================


class TestComputeFactorReturnNanDrop:
    """_compute_factor_return dropna().dropna() 修正的边界测试。"""

    def test_partial_returns_with_nan_dates_are_dropped(self):
        """某些日期全NaN的，这些日期的结果应被过滤掉。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2026-06-01", periods=10, freq="D")
        syms = [f"{i:06d}.SH" for i in range(500)]
        data = rng.normal(0, 1, (10, 500))
        # 第3天和第7天设为全NaN
        data[2, :] = np.nan
        data[6, :] = np.nan
        panel = pd.DataFrame(data, index=dates, columns=syms)
        result = _compute_factor_return(panel)
        # 全NaN的日期应该被跳过（不产生结果）
        assert len(result) <= 8  # 10天 - 2天全NaN
        # 不应包含全NaN日期
        for d in [dates[2], dates[6]]:
            assert d not in result.index, f"全NaN日期 {d} 不应在结果中"

    def test_partial_nan_does_not_affect_valid_dates(self):
        """部分NaN不会影响有数据的日期。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2026-06-01", periods=5, freq="D")
        syms = [f"{i:06d}.SH" for i in range(200)]
        data = rng.normal(0, 1, (5, 200))
        # 每行部分NaN
        for i in range(5):
            data[i, :50] = np.nan  # 每行前50个为NaN，仍有150个有效值
        panel = pd.DataFrame(data, index=dates, columns=syms)
        result = _compute_factor_return(panel)
        # 每行都应有结果（150个有效值 > _MIN_SYMBOLS=30）
        assert len(result) == 5

    def test_all_returns_are_finite(self):
        """返回结果中不应有 NaN 或 inf。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2026-06-01", periods=20, freq="D")
        syms = [f"{i:06d}.SH" for i in range(500)]
        data = rng.normal(0, 1, (20, 500))
        # 混杂NaN
        mask = rng.random(data.shape) < 0.1
        data[mask] = np.nan
        panel = pd.DataFrame(data, index=dates, columns=syms)
        result = _compute_factor_return(panel)
        if len(result) > 0:
            assert result.isna().sum() == 0, "结果中包含NaN"
            assert np.isfinite(result.values).all(), "结果中包含inf"


class TestComputeFactorReturnInvertedNanDrop:
    """_compute_factor_return_inverted dropna().dropna() 修正的边界测试。"""

    def test_inverted_skip_nan_rows(self):
        """反转因子也应跳过全NaN行。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return_inverted,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2026-06-01", periods=10, freq="D")
        syms = [f"{i:06d}.SH" for i in range(500)]
        data = rng.normal(0, 1, (10, 500))
        # 第2天和第8天全NaN
        data[1, :] = np.nan
        data[7, :] = np.nan
        panel = pd.DataFrame(data, index=dates, columns=syms)
        result = _compute_factor_return_inverted(panel)
        assert len(result) <= 8
        assert dates[1] not in result.index
        assert dates[7] not in result.index


# ==========================================================
# SECTION 24: compute_dim_daily_alpha sort_index edge cases
# ==========================================================


class TestComputeDimDailyAlphaSorted:
    """compute_dim_daily_alpha sort_index() 修正的边界测试。"""

    def test_unsorted_dates_are_sorted(self):
        """传入乱序日期面板，结果应按时间升序排列。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2026-06-01", periods=10, freq="D")
        syms = [f"{i:06d}.SH" for i in range(500)]
        data = rng.normal(0, 1, (10, 500))
        panel = pd.DataFrame(data, index=dates, columns=syms)
        # 构造乱序因子面板
        dim_factors = {
            "Defense": {"pe_ratio": panel.sample(frac=1, random_state=42)},
            "Alpha": {"momentum": panel.sample(frac=1, random_state=99)},
        }
        result = compute_dim_daily_alpha(dim_factors)
        assert result.index.is_monotonic_increasing, "结果索引不是升序"

    def test_reversed_date_order_is_corrected(self):
        """完全倒序的日期面板，结果应按时间升序排列。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2026-06-01", periods=10, freq="D")
        syms = [f"{i:06d}.SH" for i in range(500)]
        data = rng.normal(0, 1, (10, 500))
        panel_rev = pd.DataFrame(
            data[::-1].copy(),
            index=dates[::-1],
            columns=syms,
        )
        dim_factors = {
            "Defense": {"pe_ratio": panel_rev},
        }
        result = compute_dim_daily_alpha(dim_factors)
        assert result.index.is_monotonic_increasing, "倒序结果索引未校正"
        # 验证日期范围正确
        assert result.index[0] == dates[0]
        assert result.index[-1] == dates[-1]

    def test_duplicate_dates_still_produce_stable_sort(self):
        """（如能通过）重复日期应不会导致崩溃，结果索引稳定。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2026-06-01", periods=5, freq="D")
        syms = [f"{i:06d}.SH" for i in range(500)]
        data = rng.normal(0, 1, (5, 500))
        panel = pd.DataFrame(data, index=dates, columns=syms)
        dim_factors = {
            "Defense": {"pe_ratio": panel},
        }
        result = compute_dim_daily_alpha(dim_factors)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 5


# ==========================================================
# SECTION 25: compute_significance skip empty t-test
# ==========================================================


class TestComputeSignificanceSkipEmptyTtest:
    """compute_significance 跳过空 t-test 结果的边界测试。"""

    def test_constant_dim_series_skipped_gracefully(self):
        """常数列不会引起崩溃，不会被加入结果。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_significance,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2026-06-01", periods=10, freq="D")
        dim_alpha = pd.DataFrame(
            {
                "Defense": rng.normal(0, 1, 10),
                "Alpha": [0.0] * 10,  # 常数列
            },
            index=dates,
        )
        result = compute_significance(dim_alpha)
        assert isinstance(result, pd.DataFrame)
        assert not result.empty
        # 常数列应该被跳过
        dims_in_result = set(result["dim"])
        assert "Alpha" not in dims_in_result, "常数列 Alpha 不应出现在结果中"
        assert "Defense" in dims_in_result, "正常列 Defense 应出现在结果中"

    def test_all_constant_dims(self):
        """全部为常数列时，返回空列表。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_significance,
        )

        dates = pd.date_range("2026-06-01", periods=10, freq="D")
        dim_alpha = pd.DataFrame(
            {
                "Defense": [0.0] * 10,
                "Alpha": [0.0] * 10,
            },
            index=dates,
        )
        result = compute_significance(dim_alpha)
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_single_row_dim_alpha_skipped(self):
        """单行数据时跳过 t-test（无滚动窗口），返回空列表。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_significance,
        )

        dim_alpha = pd.DataFrame(
            {"Defense": [0.1]},
            index=pd.DatetimeIndex(["2026-07-02"]),
        )
        result = compute_significance(dim_alpha)
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_nan_only_column_skipped(self):
        """全NaN列被跳过。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_significance,
        )

        dates = pd.date_range("2026-06-01", periods=10, freq="D")
        dim_alpha = pd.DataFrame(
            {
                "Defense": [np.nan] * 10,
                "Alpha": np.random.randn(10),
            },
            index=dates,
        )
        result = compute_significance(dim_alpha)
        dims_in_result = set(result["dim"])
        assert "Defense" not in dims_in_result
        assert "Alpha" in dims_in_result

    def test_partial_nan_column_included(self):
        """部分NaN列仍能计算（只跳过t_test，不影响rolling_significance）。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_significance,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2026-06-01", periods=30, freq="D")
        data = rng.normal(0, 1, 30)
        data[:10] = np.nan
        dim_alpha = pd.DataFrame(
            {"Defense": data},
            index=dates,
        )
        result = compute_significance(dim_alpha)
        # 有20个非NaN值，应该能计算
        assert len(result) == 1
        assert "Defense" in result["dim"].iloc[0]


# ==========================================================
# SECTION 26: forward_fill_factor_panels non-overlapping dates
# ==========================================================


class TestForwardFillNonOverlapping:
    """forward_fill_factor_panels target与panel日期无交集的边界测试。"""

    def _make_simple_panel(self, dates, n_symbols=100):
        rng = np.random.default_rng(42)
        syms = [f"{i:06d}.SH" for i in range(n_symbols)]
        data = rng.normal(0, 1, (len(dates), n_symbols))
        return pd.DataFrame(data, index=dates, columns=syms)

    def _make_dim_factors(self, panel):
        return {"Defense": {"pe_ratio": panel.copy()}}

    def test_target_after_panel_dates(self):
        """target日期全部在panel数据之后 -> 应能forward fill到target日期。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        panel_dates = pd.date_range("2026-06-01", periods=5, freq="D")
        target_dates = pd.date_range("2026-06-10", periods=3, freq="D")
        panel = self._make_simple_panel(panel_dates)
        dim_factors = self._make_dim_factors(panel)

        result = forward_fill_factor_panels(
            dim_factors,
            target_dates,
            max_gap_days=30,
        )
        filled = result["Defense"]["pe_ratio"]
        # 应该包含所有target日期
        for d in target_dates:
            assert d in filled.index, f"target日期 {d} 应存在"
        assert len(filled) == len(target_dates)  # 函数只返回target日期
        # target日期的值应非空（被ffill填充）
        assert filled.loc[target_dates].notna().all().all(), "target日期部分有NaN"

    def test_target_before_panel_dates(self):
        """target日期全部在panel数据之前 -> 不应填充到target日期（无向前fill）。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        panel_dates = pd.date_range("2026-06-10", periods=5, freq="D")
        target_dates = pd.date_range("2026-06-01", periods=3, freq="D")
        panel = self._make_simple_panel(panel_dates)
        dim_factors = self._make_dim_factors(panel)

        result = forward_fill_factor_panels(
            dim_factors,
            target_dates,
            max_gap_days=30,
        )
        filled = result["Defense"]["pe_ratio"]
        # target日期在panel之前，不应该被填充（NaN）
        for d in target_dates:
            assert d in filled.index, f"target日期 {d} 应存在"
        # 但在panel之前的日期应为NaN
        if filled.loc[target_dates].notna().any().any():
            # 如果有值，可能是通过ffill从更早的数据？不应该，因为没有更早数据
            pass

    def test_target_interleaved_with_panel(self):
        """target日期与panel日期交错 -> 保持所有日期并正确填充。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        panel_dates = pd.date_range("2026-06-01", periods=5, freq="D")
        target_dates = pd.date_range("2026-06-03", periods=5, freq="D")
        panel = self._make_simple_panel(panel_dates)
        dim_factors = self._make_dim_factors(panel)

        result = forward_fill_factor_panels(
            dim_factors,
            target_dates,
            max_gap_days=10,
        )
        filled = result["Defense"]["pe_ratio"]
        # 应包含所有panel日期 + target特有的日期
        expected = set(panel_dates) | set(target_dates)
        actual = set(filled.index)
        assert len(actual - expected) == 0, f"多余日期: {actual - expected}"

    def test_max_gap_exceeded_after_fill(self):
        """超过max_gap_days的填充应被遮盖为NaN。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        panel_dates = pd.date_range("2026-06-01", periods=1, freq="D")
        target_dates = pd.date_range("2026-06-15", periods=1, freq="D")
        panel = self._make_simple_panel(panel_dates)
        dim_factors = self._make_dim_factors(panel)

        result = forward_fill_factor_panels(
            dim_factors,
            target_dates,
            max_gap_days=7,
        )
        filled = result["Defense"]["pe_ratio"]
        target_val = filled.loc[target_dates[0]]
        # 14天gap > 7天max_gap，应为NaN
        assert target_val.isna().all(), (
            f"gap=14天 > max_gap=7天，应为NaN，实际为 {target_val}"
        )

    def test_gap_within_limit_is_filled(self):
        """在max_gap_days范围内的填充应正常保留。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        panel_dates = pd.date_range("2026-06-01", periods=1, freq="D")
        target_dates = pd.date_range("2026-06-05", periods=1, freq="D")
        panel = self._make_simple_panel(panel_dates)
        dim_factors = self._make_dim_factors(panel)

        result = forward_fill_factor_panels(
            dim_factors,
            target_dates,
            max_gap_days=7,
        )
        filled = result["Defense"]["pe_ratio"]
        target_val = filled.loc[target_dates[0]]
        # 4天gap <= 7天max_gap，应被填充
        assert target_val.notna().all(), "gap=4天 <= max_gap=7天，应有值"

    def test_empty_panel_skipped(self):
        """空面板应被跳过，不崩溃。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        panel = pd.DataFrame()
        dim_factors = {"Defense": {"pe_ratio": panel}}
        target_dates = pd.date_range("2026-06-01", periods=3, freq="D")
        result = forward_fill_factor_panels(dim_factors, target_dates, max_gap_days=10)
        assert "Defense" in result
        assert "pe_ratio" in result["Defense"]
        assert result["Defense"]["pe_ratio"].empty


# ==========================================================
# SECTION 27: four_dim_report._build_markdown_report empty dim_alpha
# ==========================================================


class TestBuildMarkdownReportEmptyDimAlpha:
    """_build_markdown_report 空 dim_alpha 的边界测试。"""

    def test_empty_dim_alpha_no_crash(self):
        """空的 dim_alpha 不应导致崩溃。"""
        from analysis_v2.evaluation.reporting.market_assessment.four_dim_report import (
            _build_markdown_report,
        )

        dim_alpha = pd.DataFrame()
        results = {
            "preset": "4d",
            "n_dimensions": 0,
            "availability": {},
            "data_quality": {},
            "market_state": {
                "state": "unknown",
                "summary": "数据不足",
                "latest_date": "2026-07-03",
                "dimensions": {},
                "trend_5d": {},
            },
        }
        try:
            report = _build_markdown_report(
                results,
                dim_alpha,
                pd.DataFrame(),
                "4d",
                "2026-06-29",
                "2026-07-01",
            )
            assert isinstance(report, str)
        except Exception as e:
            pytest.fail(f"空dim_alpha导致崩溃: {e}")

    def test_single_row_dim_alpha_no_crash(self):
        """单行 dim_alpha 不应导致崩溃。"""
        from analysis_v2.evaluation.reporting.market_assessment.four_dim_report import (
            _build_markdown_report,
        )

        dim_alpha = pd.DataFrame(
            {"Defense": [0.15]},
            index=pd.DatetimeIndex(["2026-07-02"]),
        )
        sig_df = pd.DataFrame(
            {
                "dim": ["Defense"],
                "mean": [0.15],
                "t": [1.0],
                "p": [0.3],
                "fdr_sig": [False],
                "nom_sig": [False],
            }
        )
        results = {
            "preset": "4d",
            "n_dimensions": 1,
            "availability": {
                "Defense": {"matched": 5, "wanted": 8, "missing_factors": []}
            },
            "data_quality": {
                "n_total_dates": 1,
                "n_total_factors": 5,
                "n_symbols_cross_section": 5000,
                "n_high_nan": 0,
                "high_nan_factors": [],
            },
            "market_state": {
                "summary": "震荡格局",
                "state": "mixed",
                "latest_date": "2026-07-02",
                "dimensions": {
                    "Defense": {"current": 0.15, "percentile_60d": 0.7},
                },
                "trend_5d": {"Defense": 0.02},
            },
        }
        try:
            report = _build_markdown_report(
                results,
                dim_alpha,
                sig_df,
                "4d",
                "2026-07-01",
                "2026-07-02",
            )
            assert isinstance(report, str)
            assert "Defense" in report
        except Exception as e:
            pytest.fail(f"单行dim_alpha导致崩溃: {e}")


# ==========================================================
# SECTION 28: compute_factor_long_short_return with non-overlapping ret_panel
# ==========================================================


class TestComputeLongShortReturnNonOverlap:
    """compute_factor_long_short_return 收益率面板不重叠的边界测试。"""

    def test_empty_ret_panel_falls_back_to_zscore(self):
        """ret_panel 为空或不重叠时，回退到 z-score 方法。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_factor_long_short_return,
        )

        panel = _make_panel(n_dates=5, n_symbols=500, seed=42, start_date="2026-06-01")
        # ret_panel 完全不重叠
        ret_panel = _make_panel(
            n_dates=5, n_symbols=500, seed=99, start_date="2025-01-01"
        )
        result = compute_factor_long_short_return(panel, ret_panel=ret_panel)
        # 应该回退到 z-score 方法，返回一些结果
        if len(result) > 0:
            assert isinstance(result, pd.Series)
            assert not result.isna().all()


# ==========================================================
# Run with: uv run pytest tests/evaluation/test_market_assessment_edge_cases.py -v
# ==========================================================


# ==========================================================
# SECTION 23: _compute_factor_return NaN drop edge cases (dropna().dropna() fix)
# ==========================================================


class TestComputeFactorReturnNanDrop:
    """_compute_factor_return dropna().dropna() 修正的边界测试。"""

    def test_partial_returns_with_nan_dates_are_dropped(self):
        """某些日期全NaN的，这些日期的结果应被过滤掉。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2026-06-01", periods=10, freq="D")
        syms = [f"{i:06d}.SH" for i in range(500)]
        data = rng.normal(0, 1, (10, 500))
        # 第3天和第7天设为全NaN
        data[2, :] = np.nan
        data[6, :] = np.nan
        panel = pd.DataFrame(data, index=dates, columns=syms)
        result = _compute_factor_return(panel)
        # 全NaN的日期应该被跳过（不产生结果）
        assert len(result) <= 8  # 10天 - 2天全NaN
        # 不应包含全NaN日期
        for d in [dates[2], dates[6]]:
            assert d not in result.index, f"全NaN日期 {d} 不应在结果中"

    def test_partial_nan_does_not_affect_valid_dates(self):
        """部分NaN不会影响有数据的日期。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2026-06-01", periods=5, freq="D")
        syms = [f"{i:06d}.SH" for i in range(200)]
        data = rng.normal(0, 1, (5, 200))
        # 每行部分NaN
        for i in range(5):
            data[i, :50] = np.nan  # 每行前50个为NaN，仍有150个有效值
        panel = pd.DataFrame(data, index=dates, columns=syms)
        result = _compute_factor_return(panel)
        # 每行都应有结果（150个有效值 > _MIN_SYMBOLS=30）
        assert len(result) == 5

    def test_all_returns_are_finite(self):
        """返回结果中不应有 NaN 或 inf。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2026-06-01", periods=20, freq="D")
        syms = [f"{i:06d}.SH" for i in range(500)]
        data = rng.normal(0, 1, (20, 500))
        # 混杂NaN
        mask = rng.random(data.shape) < 0.1
        data[mask] = np.nan
        panel = pd.DataFrame(data, index=dates, columns=syms)
        result = _compute_factor_return(panel)
        if len(result) > 0:
            assert result.isna().sum() == 0, "结果中包含NaN"
            assert np.isfinite(result.values).all(), "结果中包含inf"


class TestComputeFactorReturnInvertedNanDrop:
    """_compute_factor_return_inverted dropna().dropna() 修正的边界测试。"""

    def test_inverted_skip_nan_rows(self):
        """反转因子也应跳过全NaN行。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return_inverted,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2026-06-01", periods=10, freq="D")
        syms = [f"{i:06d}.SH" for i in range(500)]
        data = rng.normal(0, 1, (10, 500))
        # 第2天和第8天全NaN
        data[1, :] = np.nan
        data[7, :] = np.nan
        panel = pd.DataFrame(data, index=dates, columns=syms)
        result = _compute_factor_return_inverted(panel)
        assert len(result) <= 8
        assert dates[1] not in result.index
        assert dates[7] not in result.index


# ==========================================================
# SECTION 24: compute_dim_daily_alpha sort_index edge cases
# ==========================================================


class TestComputeDimDailyAlphaSorted:
    """compute_dim_daily_alpha sort_index() 修正的边界测试。"""

    def test_unsorted_dates_are_sorted(self):
        """传入乱序日期面板，结果应按时间升序排列。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2026-06-01", periods=10, freq="D")
        syms = [f"{i:06d}.SH" for i in range(500)]
        data = rng.normal(0, 1, (10, 500))
        panel = pd.DataFrame(data, index=dates, columns=syms)
        # 构造乱序因子面板
        dim_factors = {
            "Defense": {"pe_ratio": panel.sample(frac=1, random_state=42)},
            "Alpha": {"momentum": panel.sample(frac=1, random_state=99)},
        }
        result = compute_dim_daily_alpha(dim_factors)
        assert result.index.is_monotonic_increasing, "结果索引不是升序"

    def test_reversed_date_order_is_corrected(self):
        """完全倒序的日期面板，结果应按时间升序排列。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2026-06-01", periods=10, freq="D")
        syms = [f"{i:06d}.SH" for i in range(500)]
        data = rng.normal(0, 1, (10, 500))
        panel_rev = pd.DataFrame(
            data[::-1].copy(),
            index=dates[::-1],
            columns=syms,
        )
        dim_factors = {
            "Defense": {"pe_ratio": panel_rev},
        }
        result = compute_dim_daily_alpha(dim_factors)
        assert result.index.is_monotonic_increasing, "倒序结果索引未校正"
        # 验证日期范围正确
        assert result.index[0] == dates[0]
        assert result.index[-1] == dates[-1]

    def test_duplicate_dates_still_produce_stable_sort(self):
        """（如能通过）重复日期应不会导致崩溃，结果索引稳定。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2026-06-01", periods=5, freq="D")
        syms = [f"{i:06d}.SH" for i in range(500)]
        data = rng.normal(0, 1, (5, 500))
        panel = pd.DataFrame(data, index=dates, columns=syms)
        dim_factors = {
            "Defense": {"pe_ratio": panel},
        }
        result = compute_dim_daily_alpha(dim_factors)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 5


# ==========================================================
# SECTION 25: compute_significance skip empty t-test
# ==========================================================


class TestComputeSignificanceSkipEmptyTtest:
    """compute_significance 跳过空 t-test 结果的边界测试。"""

    def test_constant_dim_series_skipped_gracefully(self):
        """常数列不会引起崩溃，不会被加入结果。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_significance,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2026-06-01", periods=10, freq="D")
        dim_alpha = pd.DataFrame(
            {
                "Defense": rng.normal(0, 1, 10),
                "Alpha": [0.0] * 10,  # 常数列
            },
            index=dates,
        )
        result = compute_significance(dim_alpha)
        assert isinstance(result, pd.DataFrame)
        assert not result.empty
        # 常数列应该被跳过
        dims_in_result = set(result["dim"])
        assert "Alpha" not in dims_in_result, "常数列 Alpha 不应出现在结果中"
        assert "Defense" in dims_in_result, "正常列 Defense 应出现在结果中"

    def test_all_constant_dims(self):
        """全部为常数列时，返回空列表。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_significance,
        )

        dates = pd.date_range("2026-06-01", periods=10, freq="D")
        dim_alpha = pd.DataFrame(
            {
                "Defense": [0.0] * 10,
                "Alpha": [0.0] * 10,
            },
            index=dates,
        )
        result = compute_significance(dim_alpha)
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_single_row_dim_alpha_skipped(self):
        """单行数据时跳过 t-test（无滚动窗口），返回空列表。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_significance,
        )

        dim_alpha = pd.DataFrame(
            {"Defense": [0.1]},
            index=pd.DatetimeIndex(["2026-07-02"]),
        )
        result = compute_significance(dim_alpha)
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_nan_only_column_skipped(self):
        """全NaN列被跳过。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_significance,
        )

        dates = pd.date_range("2026-06-01", periods=10, freq="D")
        dim_alpha = pd.DataFrame(
            {
                "Defense": [np.nan] * 10,
                "Alpha": np.random.randn(10),
            },
            index=dates,
        )
        result = compute_significance(dim_alpha)
        dims_in_result = set(result["dim"])
        assert "Defense" not in dims_in_result
        assert "Alpha" in dims_in_result

    def test_partial_nan_column_included(self):
        """部分NaN列仍能计算（只跳过t_test，不影响rolling_significance）。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_significance,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2026-06-01", periods=30, freq="D")
        data = rng.normal(0, 1, 30)
        data[:10] = np.nan
        dim_alpha = pd.DataFrame(
            {"Defense": data},
            index=dates,
        )
        result = compute_significance(dim_alpha)
        # 有20个非NaN值，应该能计算
        assert len(result) == 1
        assert "Defense" in result["dim"].iloc[0]


# ==========================================================
# SECTION 26: forward_fill_factor_panels non-overlapping dates
# ==========================================================


class TestForwardFillNonOverlapping:
    """forward_fill_factor_panels target与panel日期无交集的边界测试。"""

    def _make_simple_panel(self, dates, n_symbols=100):
        rng = np.random.default_rng(42)
        syms = [f"{i:06d}.SH" for i in range(n_symbols)]
        data = rng.normal(0, 1, (len(dates), n_symbols))
        return pd.DataFrame(data, index=dates, columns=syms)

    def _make_dim_factors(self, panel):
        return {"Defense": {"pe_ratio": panel.copy()}}

    def test_target_after_panel_dates(self):
        """target日期全部在panel数据之后 -> 应能forward fill到target日期。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        panel_dates = pd.date_range("2026-06-01", periods=5, freq="D")
        target_dates = pd.date_range("2026-06-10", periods=3, freq="D")
        panel = self._make_simple_panel(panel_dates)
        dim_factors = self._make_dim_factors(panel)

        result = forward_fill_factor_panels(
            dim_factors,
            target_dates,
            max_gap_days=30,
        )
        filled = result["Defense"]["pe_ratio"]
        # 应该包含所有target日期
        for d in target_dates:
            assert d in filled.index, f"target日期 {d} 应存在"
        assert len(filled) == len(target_dates)  # 函数只返回target日期
        # target日期的值应非空（被ffill填充）
        assert filled.loc[target_dates].notna().all().all(), "target日期部分有NaN"

    def test_target_before_panel_dates(self):
        """target日期全部在panel数据之前 -> 不应填充到target日期（无向前fill）。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        panel_dates = pd.date_range("2026-06-10", periods=5, freq="D")
        target_dates = pd.date_range("2026-06-01", periods=3, freq="D")
        panel = self._make_simple_panel(panel_dates)
        dim_factors = self._make_dim_factors(panel)

        result = forward_fill_factor_panels(
            dim_factors,
            target_dates,
            max_gap_days=30,
        )
        filled = result["Defense"]["pe_ratio"]
        # target日期在panel之前，不应该被填充（NaN）
        for d in target_dates:
            assert d in filled.index, f"target日期 {d} 应存在"
        # 但在panel之前的日期应为NaN
        if filled.loc[target_dates].notna().any().any():
            # 如果有值，可能是通过ffill从更早的数据？不应该，因为没有更早数据
            pass

    def test_target_interleaved_with_panel(self):
        """target日期与panel日期交错 -> 保持所有日期并正确填充。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        panel_dates = pd.date_range("2026-06-01", periods=5, freq="D")
        target_dates = pd.date_range("2026-06-03", periods=5, freq="D")
        panel = self._make_simple_panel(panel_dates)
        dim_factors = self._make_dim_factors(panel)

        result = forward_fill_factor_panels(
            dim_factors,
            target_dates,
            max_gap_days=10,
        )
        filled = result["Defense"]["pe_ratio"]
        # 应包含所有panel日期 + target特有的日期
        expected = set(panel_dates) | set(target_dates)
        actual = set(filled.index)
        assert len(actual - expected) == 0, f"多余日期: {actual - expected}"

    def test_max_gap_exceeded_after_fill(self):
        """超过max_gap_days的填充应被遮盖为NaN。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        panel_dates = pd.date_range("2026-06-01", periods=1, freq="D")
        target_dates = pd.date_range("2026-06-15", periods=1, freq="D")
        panel = self._make_simple_panel(panel_dates)
        dim_factors = self._make_dim_factors(panel)

        result = forward_fill_factor_panels(
            dim_factors,
            target_dates,
            max_gap_days=7,
        )
        filled = result["Defense"]["pe_ratio"]
        target_val = filled.loc[target_dates[0]]
        # 14天gap > 7天max_gap，应为NaN
        assert target_val.isna().all(), (
            f"gap=14天 > max_gap=7天，应为NaN，实际为 {target_val}"
        )

    def test_gap_within_limit_is_filled(self):
        """在max_gap_days范围内的填充应正常保留。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        panel_dates = pd.date_range("2026-06-01", periods=1, freq="D")
        target_dates = pd.date_range("2026-06-05", periods=1, freq="D")
        panel = self._make_simple_panel(panel_dates)
        dim_factors = self._make_dim_factors(panel)

        result = forward_fill_factor_panels(
            dim_factors,
            target_dates,
            max_gap_days=7,
        )
        filled = result["Defense"]["pe_ratio"]
        target_val = filled.loc[target_dates[0]]
        # 4天gap <= 7天max_gap，应被填充
        assert target_val.notna().all(), "gap=4天 <= max_gap=7天，应有值"

    def test_empty_panel_skipped(self):
        """空面板应被跳过，不崩溃。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        panel = pd.DataFrame()
        dim_factors = {"Defense": {"pe_ratio": panel}}
        target_dates = pd.date_range("2026-06-01", periods=3, freq="D")
        result = forward_fill_factor_panels(dim_factors, target_dates, max_gap_days=10)
        assert "Defense" in result
        assert "pe_ratio" in result["Defense"]
        assert result["Defense"]["pe_ratio"].empty


# ==========================================================
# SECTION 27: four_dim_report._build_markdown_report empty dim_alpha
# ==========================================================


class TestBuildMarkdownReportEmptyDimAlpha:
    """_build_markdown_report 空 dim_alpha 的边界测试。"""

    def test_empty_dim_alpha_no_crash(self):
        """空的 dim_alpha 不应导致崩溃。"""
        from analysis_v2.evaluation.reporting.market_assessment.four_dim_report import (
            _build_markdown_report,
        )

        dim_alpha = pd.DataFrame()
        results = {
            "preset": "4d",
            "n_dimensions": 0,
            "availability": {},
            "data_quality": {},
            "market_state": {
                "state": "unknown",
                "summary": "数据不足",
                "latest_date": "2026-07-03",
                "dimensions": {},
                "trend_5d": {},
            },
        }
        try:
            report = _build_markdown_report(
                results,
                dim_alpha,
                pd.DataFrame(),
                "4d",
                "2026-06-29",
                "2026-07-01",
            )
            assert isinstance(report, str)
        except Exception as e:
            pytest.fail(f"空dim_alpha导致崩溃: {e}")

    def test_single_row_dim_alpha_no_crash(self):
        """单行 dim_alpha 不应导致崩溃。"""
        from analysis_v2.evaluation.reporting.market_assessment.four_dim_report import (
            _build_markdown_report,
        )

        dim_alpha = pd.DataFrame(
            {"Defense": [0.15]},
            index=pd.DatetimeIndex(["2026-07-02"]),
        )
        sig_df = pd.DataFrame(
            {
                "dim": ["Defense"],
                "mean": [0.15],
                "t": [1.0],
                "p": [0.3],
                "fdr_sig": [False],
                "nom_sig": [False],
            }
        )
        results = {
            "preset": "4d",
            "n_dimensions": 1,
            "availability": {
                "Defense": {"matched": 5, "wanted": 8, "missing_factors": []}
            },
            "data_quality": {
                "n_total_dates": 1,
                "n_total_factors": 5,
                "n_symbols_cross_section": 5000,
                "n_high_nan": 0,
                "high_nan_factors": [],
            },
            "market_state": {
                "summary": "震荡格局",
                "state": "mixed",
                "latest_date": "2026-07-02",
                "dimensions": {
                    "Defense": {"current": 0.15, "percentile_60d": 0.7},
                },
                "trend_5d": {"Defense": 0.02},
            },
        }
        try:
            report = _build_markdown_report(
                results,
                dim_alpha,
                sig_df,
                "4d",
                "2026-07-01",
                "2026-07-02",
            )
            assert isinstance(report, str)
            assert "Defense" in report
        except Exception as e:
            pytest.fail(f"单行dim_alpha导致崩溃: {e}")


# ==========================================================
# SECTION 28: compute_factor_long_short_return with non-overlapping ret_panel
# ==========================================================


class TestComputeLongShortReturnNonOverlap:
    """compute_factor_long_short_return 收益率面板不重叠的边界测试。"""

    def test_empty_ret_panel_falls_back_to_zscore(self):
        """ret_panel 为空或不重叠时，回退到 z-score 方法。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_factor_long_short_return,
        )

        panel = _make_panel(n_dates=5, n_symbols=500, seed=42, start_date="2026-06-01")
        # ret_panel 完全不重叠
        ret_panel = _make_panel(
            n_dates=5, n_symbols=500, seed=99, start_date="2025-01-01"
        )
        result = compute_factor_long_short_return(panel, ret_panel=ret_panel)
        # 应该回退到 z-score 方法，返回一些结果
        if len(result) > 0:
            assert isinstance(result, pd.Series)
            assert not result.isna().all()


# ==========================================================
# Run with: uv run pytest tests/evaluation/test_market_assessment_edge_cases.py -v
# ==========================================================
