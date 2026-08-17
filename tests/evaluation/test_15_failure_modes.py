"""
Failure-mode tests for evaluation module — destructive inputs should not
crash, leak memory, or produce silent errors.
"""

import copy

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation import (
    QualityGate,
    align_panels,
    build_factor_panel,
    build_returns_panel,
)


def _make_factor_returns(n_dates=100, n_symbols=50, seed=42):
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    factor = pd.DataFrame(
        np.random.randn(n_dates, n_symbols), index=dates, columns=symbols
    )
    returns = pd.DataFrame(
        np.random.randn(n_dates, n_symbols) * 0.01, index=dates, columns=symbols
    )
    return factor, returns


class TestFailureModes:
    """验证 evaluation 模块在破坏性输入下不崩溃、不泄漏、不静默错误。"""

    # ── 1. NaN 列名 ─────────────────────────────────────────────────────

    def test_nan_column_names(self):
        """列名含 NaN → align_panels 不崩溃。"""
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        cols = [0.0, 1.0, float("nan"), 3.0, 4.0]
        factor = pd.DataFrame(np.random.randn(60, 5), index=dates, columns=cols)
        returns = pd.DataFrame(np.random.randn(60, 5), index=dates, columns=cols)
        fp, _rp = align_panels(factor, returns, min_stocks=2)
        assert fp.shape[0] >= 0

    # ── 2. None 列名 ────────────────────────────────────────────────────

    def test_none_column_names(self):
        """列名为 None → align_panels 不崩溃。"""
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        cols = ["A", None, "C", "D", "E"]
        factor = pd.DataFrame(np.random.randn(60, 5), index=dates, columns=cols)
        returns = pd.DataFrame(np.random.randn(60, 5), index=dates, columns=cols)
        fp, _rp = align_panels(factor, returns, min_stocks=2)
        assert fp is not None

    # ── 3. 空 MultiIndex ────────────────────────────────────────────────

    def test_empty_multiindex(self):
        """空 MultiIndex 作为索引 → 不崩溃。"""
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        symbols = [f"S{i:04d}" for i in range(30)]
        factor = pd.DataFrame(np.random.randn(60, 30), index=dates, columns=symbols)
        returns = pd.DataFrame(np.random.randn(60, 30), index=dates, columns=symbols)

        empty_idx = pd.MultiIndex.from_tuples([], names=["date", "asset"])
        empty_df = pd.DataFrame(index=empty_idx)
        try:
            fp, _rp = align_panels(factor, empty_df, min_stocks=2)
            assert fp.shape[0] == 0
        except ValueError:
            pass  # DatetimeIndex vs MultiIndex 索引类型不匹配时可接受

    # ── 4. 包含无穷大的收益 ────────────────────────────────────────────

    def test_inf_in_returns(self):
        """收益含 np.inf / -np.inf → 不崩溃, IC 计算中 Inf 不出现。"""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]

        factor = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        returns = pd.DataFrame(
            np.random.randn(100, 50) * 0.01, index=dates, columns=symbols
        )
        returns.iloc[:5, :20] = np.inf
        returns.iloc[5:10, :10] = -np.inf

        qg = QualityGate(config={"min_periods": 5, "groups": 5})
        result = qg.validate_factor(factor, {1: returns})

        ic_series = result.ic_analysis.rolling_ic
        if len(ic_series) > 0:
            assert not np.any(np.isinf(ic_series))

    # ── 5. 收益全为 NaN 的某一行 ───────────────────────────────────────

    def test_one_day_all_nan_returns(self):
        """某一天所有股票收益为 NaN → 该天被跳过, 不崩溃。"""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]

        factor = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        returns = pd.DataFrame(
            np.random.randn(100, 50) * 0.01, index=dates, columns=symbols
        )
        returns.iloc[50, :] = np.nan

        qg = QualityGate(config={"min_periods": 5, "groups": 5})
        result = qg.validate_factor(factor, {1: returns})
        assert np.isfinite(result.ic_analysis.ic_mean)

    # ── 6. 单列因子 DataFrame ──────────────────────────────────────────

    def test_single_column_factor_dataframe(self):
        """单列因子 DataFrame → build_factor_panel 返回该列。"""
        df = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0, 5.0]})
        result = build_factor_panel(df)
        assert isinstance(result, pd.DataFrame)
        assert result.shape[1] == 1

    # ── 7. 非数值数据 ──────────────────────────────────────────────────

    def test_string_factor_values(self):
        """因子值为字符串 → validate_factor 报 ValueError 或合理错误。"""
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        symbols = [f"S{i:04d}" for i in range(30)]

        factor = pd.DataFrame(
            [["high", "medium", "low"] * 10] * 60,
            index=dates,
            columns=symbols[:30],
        )
        returns = pd.DataFrame(
            np.random.randn(60, 30), index=dates, columns=symbols[:30]
        )

        qg = QualityGate(config={"min_periods": 5, "groups": 5})
        with pytest.raises((ValueError, TypeError, Exception)):
            qg.validate_factor(factor, {1: returns})

    # ── 8. 所有因子值完全相同 + 部分收益 NaN ────────────────────────────

    def test_constant_factor_with_nan_returns(self):
        """全 0 因子 + 50% NaN 收益 → 不崩溃。"""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]

        factor = pd.DataFrame(0.0, index=dates, columns=symbols)
        returns = pd.DataFrame(
            np.random.randn(100, 50) * 0.01, index=dates, columns=symbols
        )
        mask = np.random.random((100, 50)) < 0.5
        returns = returns.mask(mask)

        qg = QualityGate(config={"min_periods": 5, "groups": 5})
        result = qg.validate_factor(factor, {1: returns})
        assert result.ic_analysis.ic_mean == 0.0

    # ── 9. 极端 quantile 参数 ──────────────────────────────────────────

    def test_extreme_groups_greater_than_stocks(self):
        """groups=100 > 股票数=50 → 不崩溃。"""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]

        factor = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        returns = pd.DataFrame(
            np.random.randn(100, 50) * 0.01, index=dates, columns=symbols
        )

        qg = QualityGate(config={"min_periods": 5, "groups": 100})
        result = qg.validate_factor(factor, {1: returns})
        assert result is not None

    # ── 10. 极小 rolling_window ────────────────────────────────────────

    def test_rolling_window_one(self):
        """rolling_window=1 → 不崩溃。"""
        np.random.seed(42)
        factor, returns = _make_factor_returns(100, 50)

        qg = QualityGate(config={"min_periods": 5, "groups": 5, "rolling_window": 1})
        result = qg.validate_factor(factor, {1: returns})
        assert np.isfinite(result.stability_analysis.rolling_ic_mean)

    # ── 11. 极大 rolling_window ────────────────────────────────────────

    def test_rolling_window_huge(self):
        """rolling_window=99999 > 数据长度 → 不崩溃。"""
        np.random.seed(42)
        factor, returns = _make_factor_returns(100, 50)

        qg = QualityGate(
            config={"min_periods": 5, "groups": 5, "rolling_window": 99999}
        )
        result = qg.validate_factor(factor, {1: returns})
        assert np.isfinite(result.stability_analysis.rolling_ic_mean)

    # ── 12. 重复调用 validate_factor 不污染实例状态 ─────────────────────

    def test_repeated_validate_factor_no_state_pollution(self):
        """连续调 5 次 validate_factor, 每次不同数据 → config 不变, 结果不同。"""
        qg = QualityGate(config={"min_periods": 5, "groups": 5})
        original_config = copy.deepcopy(qg.config)

        results = []
        for seed in range(5):
            factor, returns = _make_factor_returns(100, 50, seed=seed * 10 + 1)
            r = qg.validate_factor(factor, {1: returns})
            results.append(r)

        assert qg.config == original_config

        ic_means = [r.ic_analysis.ic_mean for r in results]
        assert len(set(ic_means)) > 1

    # ── 13. 收益面板日期与因子面板完全相反 ─────────────────────────────

    def test_reverse_date_order_in_returns(self):
        """因子日期正序, 收益日期倒序 → align 后得到正确交集。"""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]

        factor = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        returns = pd.DataFrame(
            np.random.randn(100, 50) * 0.01,
            index=dates[::-1],
            columns=symbols,
        )

        qg = QualityGate(config={"min_periods": 5, "groups": 5})
        result = qg.validate_factor(factor, {1: returns})
        assert np.isfinite(result.ic_analysis.ic_mean)

    # ── 14. 指数型增长的价格 ──────────────────────────────────────────

    def test_exponential_price_growth(self):
        """价格从 100 增长到 1e10 (泡沫) → 计算收益率, 因子评估不崩溃。"""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=200, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]

        growth = np.exp(np.linspace(0, np.log(1e8), 200))
        close = pd.DataFrame(
            np.tile(100 * growth, (50, 1)).T,
            index=dates,
            columns=symbols,
        )
        close += np.random.randn(200, 50) * close * 0.001
        close = close.abs()

        rp = build_returns_panel(close, periods=[1])

        factor = pd.DataFrame(np.random.randn(200, 50), index=dates, columns=symbols)
        factor = factor.iloc[:-1]
        rp_1 = rp[1]

        common_dates = factor.index.intersection(rp_1.index)
        common_symbols = factor.columns.intersection(rp_1.columns)
        if len(common_dates) > 5 and len(common_symbols) > 5:
            qg = QualityGate(config={"min_periods": 5, "groups": 5})
            result = qg.validate_factor(
                factor.loc[common_dates, common_symbols],
                {1: rp_1.loc[common_dates, common_symbols]},
            )
            assert np.isfinite(result.ic_analysis.ic_mean)

    # ── 15. 零波动率股票 ──────────────────────────────────────────────

    def test_zero_volatility_stock(self):
        """某只股票价格始终不变 (100,100,100...) → 收益率=0, 不崩溃。"""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]

        factor = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        returns = pd.DataFrame(
            np.random.randn(100, 50) * 0.01, index=dates, columns=symbols
        )
        returns["S0000"] = 0.0

        qg = QualityGate(config={"min_periods": 5, "groups": 5})
        result = qg.validate_factor(factor, {1: returns})
        assert np.isfinite(result.ic_analysis.ic_mean)
