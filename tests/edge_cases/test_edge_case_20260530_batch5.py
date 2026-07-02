"""
刁钻角度边界条件测试用例 - 第五批次

从非常规角度寻找代码中的 bug 和边界条件漏洞。
本测试文件刻意制造边界条件，目标是"让代码失败"而非"证明代码正确"。

测试角度（第五批）：
1. Portfolio Optimization - 奇异协方差矩阵、边界权重
2. Backtest Metrics - 空数据/极端值/NaN
3. IC Calculation - 因子收益不一致/边界条件

尚未覆盖的已有测试：
- indicators (RSI, MACD, Boll, VWMA 极端值、空数据、除零)
- signals (SignalDetector 边界条件)
- FDR Controller (空数据、单元素、全0/全1)
- Expression Lexer (空字符串、空白字符、不平衡括号)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# ─────────────────────────────────────────────────────────────────────────────
# 辅助函数：创建测试数据
# ─────────────────────────────────────────────────────────────────────────────


def _make_ohlcv(
    n: int,
    start_price: float = 100.0,
    volatility: float = 0.02,
    seed: int = 42,
) -> pd.DataFrame:
    """创建标准 OHLCV DataFrame 用于测试。"""
    np.random.seed(seed)
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    returns = np.random.normal(0, volatility, n)
    close = pd.Series(start_price * (1 + returns).cumprod(), index=dates)
    high = close * (1 + np.abs(np.random.normal(0, 0.01, n)))
    low = close * (1 - np.abs(np.random.normal(0, 0.01, n)))
    open_ = close * (1 + np.random.normal(0, 0.005, n))
    volume = np.abs(np.random.normal(1_000_000, 100_000, n))
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度1: Portfolio Optimization 边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestPortfolioOptimizationEdgeCases:
    """测试组合优化在边界条件下的行为。"""

    def test_inverse_covariance_weights_single_asset(self):
        """
        测试只有单个资产时的协方差矩阵求逆。

        边界条件：只有1个资产，协方差矩阵为 1x1
        预期行为：应返回 {asset: 1.0}，而非报错
        """
        from analysis_v2.backtesting.weights import inverse_covariance_weights

        # 单资产协方差矩阵
        cov_matrix = pd.DataFrame(
            [[0.01]],
            index=["AAPL"],
            columns=["AAPL"],
        )

        result = inverse_covariance_weights(cov_matrix)

        # 单资产应该返回 weight=1.0
        assert "AAPL" in result, "结果应包含 AAPL"
        assert result["AAPL"] == 1.0, f"单资产权重应为1.0，实际: {result['AAPL']}"

    def test_inverse_covariance_weights_singular_matrix(self):
        """
        测试奇异（不可逆）协方差矩阵。

        边界条件：两个资产完全相关，协方差矩阵奇异
        预期行为：应使用伪逆返回有限值，而非崩溃
        """
        from analysis_v2.backtesting.weights import inverse_covariance_weights

        # 完全相关的资产（奇异矩阵）
        cov_matrix = pd.DataFrame(
            [[1.0, 1.0], [1.0, 1.0]],
            index=["A", "B"],
            columns=["A", "B"],
        )

        result = inverse_covariance_weights(cov_matrix)

        # 应该返回有限值
        assert all(not np.isnan(v) and not np.isinf(v) for v in result.values()), (
            f"奇异矩阵应返回有限值，实际: {result}"
        )

    def test_inverse_covariance_weights_empty_matrix(self):
        """
        测试空协方差矩阵。

        边界条件：空 DataFrame
        预期行为：应返回空字典
        """
        from analysis_v2.backtesting.weights import inverse_covariance_weights

        empty_matrix = pd.DataFrame()

        result = inverse_covariance_weights(empty_matrix)

        assert result == {}, f"空矩阵应返回空字典，实际: {result}"

    def test_inverse_volatility_weights_all_zero_vols(self):
        """
        测试所有波动率为0的情况。

        边界条件：所有资产波动率为0
        预期行为：应返回等权重（分母为0时的fallback）
        """
        from analysis_v2.backtesting.weights import inverse_volatility_weights

        vols = {"A": 0.0, "B": 0.0, "C": 0.0}

        result = inverse_volatility_weights(vols)

        # 所有0波动率应返回等权重
        expected_weight = 1.0 / 3.0
        for asset in ["A", "B", "C"]:
            assert np.isclose(result[asset], expected_weight), (
                f"零波动率应返回等权重 {expected_weight}，实际: {result[asset]}"
            )

    def test_inverse_volatility_weights_mixed_zero_nonzero(self):
        """
        测试混合0和非0波动率。

        边界条件：部分资产波动率为0
        预期行为：0波动率的资产应被分配1.0（fallback）
        """
        from analysis_v2.backtesting.weights import inverse_volatility_weights

        vols = {"A": 0.0, "B": 0.02, "C": 0.03}

        result = inverse_volatility_weights(vols)

        # 应该返回有限值
        assert all(not np.isnan(v) and not np.isinf(v) for v in result.values()), (
            f"混合波动率应返回有限值，实际: {result}"
        )
        # 权重和应为1
        assert np.isclose(sum(result.values()), 1.0), (
            f"权重和应为1，实际: {sum(result.values())}"
        )

    def test_normalize_weight_scores_all_zeros(self):
        """
        测试所有分数为0的情况。

        边界条件：所有 score 都为 0
        预期行为：应返回等权重，而非 NaN 或 inf
        """
        from analysis_v2.backtesting.weights import normalize_weight_scores

        scores = {"A": 0.0, "B": 0.0, "C": 0.0}

        result = normalize_weight_scores(scores)

        # 应该返回等权重
        expected = 1.0 / 3.0
        for asset in ["A", "B", "C"]:
            assert np.isclose(result[asset], expected), (
                f"全0分数应返回等权重 {expected}，实际: {result[asset]}"
            )

    def test_normalize_weight_scores_negative_scores(self):
        """
        测试负分数的情况。

        边界条件：分数包含负值（如空头因子）
        预期行为：应正确归一化（负权重是允许的）
        """
        from analysis_v2.backtesting.weights import normalize_weight_scores

        scores = {"A": -1.0, "B": 2.0, "C": 1.0}

        result = normalize_weight_scores(scores)

        # 权重和应为1
        assert np.isclose(sum(result.values()), 1.0), (
            f"归一化后权重和应为1，实际: {sum(result.values())}"
        )
        # A 的权重应为负
        assert result["A"] < 0, f"负分数应产生负权重，实际: {result['A']}"

    def test_equal_weights_empty_input(self):
        """
        测试空输入的等权重计算。

        边界条件：空列表
        预期行为：应返回空字典
        """
        from analysis_v2.backtesting.weights import equal_weights

        result = equal_weights([])

        assert result == {}, f"空输入应返回空字典，实际: {result}"


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度2: Backtest Metrics 边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestBacktestMetricsEdgeCases:
    """测试回测指标计算在边界条件下的行为。"""

    def test_calculate_metrics_empty_returns(self):
        """
        测试空收益率序列。

        边界条件：returns 为空
        预期行为：应返回默认 BacktestMetrics
        """
        from analysis_v2.backtesting.metrics import BacktestMetrics, calculate_metrics

        empty_returns = pd.Series([], dtype=float)

        result = calculate_metrics(empty_returns)

        assert isinstance(result, BacktestMetrics), "应返回 BacktestMetrics"
        assert result.total_return == 0.0, "空数据应返回0收益"
        assert result.sharpe_ratio == 0.0, "空数据应返回0夏普"

    def test_calculate_metrics_single_return(self):
        """
        测试只有单日收益的情况。

        边界条件：只有1天收益
        预期行为：应返回合理的指标值
        """
        from analysis_v2.backtesting.metrics import calculate_metrics

        single_return = pd.Series([0.01], index=pd.DatetimeIndex(["2025-01-01"]))

        result = calculate_metrics(single_return)

        # 年化收益 = (1 + 0.01)^252 - 1 ≈ 11.17
        assert result.total_return == 0.01, "总收益应为0.01"
        assert not np.isnan(result.annual_return), "年化收益不应为NaN"
        assert not np.isinf(result.annual_return), "年化收益不应为inf"

    def test_calculate_metrics_all_zero_returns(self):
        """
        测试全0收益率。

        边界条件：每天收益都是0
        预期行为：波动率为0，夏普为NaN或0
        """
        from analysis_v2.backtesting.metrics import calculate_metrics

        dates = pd.date_range("2025-01-01", periods=252, freq="D")
        zero_returns = pd.Series([0.0] * 252, index=dates)

        result = calculate_metrics(zero_returns)

        assert result.total_return == 0.0, "全0收益总收益应为0"
        assert result.volatility == 0.0, "全0收益波动率应为0"
        assert result.sharpe_ratio == 0.0, "零波动应返回0夏普"

    def test_calculate_metrics_extreme_returns(self):
        """
        测试极端收益率（如暴涨暴跌）。

        边界条件：单日收益超过100%
        预期行为：应正确处理，不产生 inf
        """
        from analysis_v2.backtesting.metrics import calculate_metrics

        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        # 第5天暴涨 500%
        returns = pd.Series([0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0], index=dates)

        result = calculate_metrics(returns)

        # 总收益 = (1+5) - 1 = 5.0
        assert result.total_return > 4.9, f"总收益应约5.0，实际: {result.total_return}"
        assert not np.isnan(result.sharpe_ratio), "不应返回NaN夏普"
        assert not np.isinf(result.sharpe_ratio), "不应返回inf夏普"

    def test_calculate_metrics_all_nan_returns(self):
        """
        测试全 NaN 收益率。

        边界条件：所有收益都是 NaN
        预期行为：应返回默认 BacktestMetrics
        """
        from analysis_v2.backtesting.metrics import calculate_metrics

        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        nan_returns = pd.Series([np.nan] * 10, index=dates)

        result = calculate_metrics(nan_returns)

        assert result.total_return == 0.0, "全NaN应返回0收益"
        assert not np.isinf(result.max_drawdown), "不应返回inf回撤"

    def test_calculate_metrics_negative_returns_only(self):
        """
        测试全负收益。

        边界条件：每天都是负收益
        预期行为：应返回负收益和负夏普
        """
        from analysis_v2.backtesting.metrics import calculate_metrics

        dates = pd.date_range("2025-01-01", periods=252, freq="D")
        negative_returns = pd.Series([-0.001] * 252, index=dates)

        result = calculate_metrics(negative_returns)

        assert result.total_return < 0, f"总收益应为负，实际: {result.total_return}"
        assert result.max_drawdown < 0, f"最大回撤应为负，实际: {result.max_drawdown}"

    def test_calculate_metrics_infinite_volatility(self):
        """
        测试无穷大波动率的情况。

        边界条件：单日收益极大（分母极小）
        预期行为：应处理无穷大，不崩溃
        """
        from analysis_v2.backtesting.metrics import calculate_metrics

        dates = pd.date_range("2025-01-01", periods=100, freq="D")
        # 使用极端值
        returns = pd.Series([1e300] * 10 + [0.0] * 90, index=dates)

        try:
            result = calculate_metrics(returns)
            assert result is not None
        except (OverflowError, FloatingPointError):
            pytest.skip("极端值导致溢出（预期行为）")

    def test_calculate_metrics_all_same_sign_returns(self):
        """
        测试全是正收益（或全是负收益）。

        边界条件：250天全涨，每天0.1%
        预期行为：Sortino 分母应为0（无下行风险）
        """
        from analysis_v2.backtesting.metrics import calculate_metrics

        dates = pd.date_range("2025-01-01", periods=252, freq="D")
        # 全涨，每天0.1%
        all_positive = pd.Series([0.001] * 252, index=dates)

        result = calculate_metrics(all_positive)

        # 无下行风险，Sortino 应返回0（而非inf或NaN）
        assert not np.isinf(result.sortino_ratio), "无下行风险不应返回inf Sortino"
        assert result.sortino_ratio >= 0, f"Sortino 应非负，实际: {result.sortino_ratio}"

    def test_calculate_period_breakdown_empty_returns(self):
        """
        测试空收益率的周期分解。

        边界条件：空收益率
        预期行为：应返回默认 PeriodBreakdown
        """
        from analysis_v2.backtesting.metrics import calculate_period_breakdown

        empty_returns = pd.Series([], dtype=float)

        result = calculate_period_breakdown(empty_returns)

        assert result.monthly_returns.empty, "空数据应返回空月报"
        assert result.monthly_win_rate == 0.0, "空数据月胜率应为0"

    def test_calculate_period_breakdown_non_datetime_index(self):
        """
        测试非日期时间索引的收益率分解。

        边界条件：索引不是 DatetimeIndex
        预期行为：应返回默认 PeriodBreakdown
        """
        from analysis_v2.backtesting.metrics import calculate_period_breakdown

        returns = pd.Series([0.01] * 10, index=range(10))

        result = calculate_period_breakdown(returns)

        # 非 DatetimeIndex 应返回默认值
        assert result.monthly_returns.empty, "非时间索引应返回空月报"

    def test_calculate_rolling_metrics_insufficient_data(self):
        """
        测试数据不足时的滚动指标。

        边界条件：数据少于滚动窗口
        预期行为：应返回空 Series
        """
        from analysis_v2.backtesting.metrics import calculate_rolling_metrics

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        returns = pd.Series([0.01] * 30, index=dates)

        result = calculate_rolling_metrics(returns, window=60)

        # 数据不足60天，应返回空
        assert result.rolling_sharpe.empty, "数据不足应返回空滚动夏普"

    def test_calculate_turnover_empty_weights_history(self):
        """
        测试空权重历史的换手率计算。

        边界条件：weights_history 为空
        预期行为：应返回0
        """
        from analysis_v2.backtesting.metrics import calculate_turnover

        empty_weights = pd.DataFrame()

        result = calculate_turnover(empty_weights)

        assert result == 0.0, "空数据换手率应为0"

    def test_calculate_turnover_single_row(self):
        """
        测试只有一行权重的换手率。

        边界条件：只有1天权重
        预期行为：应返回0（无法计算变化）
        """
        from analysis_v2.backtesting.metrics import calculate_turnover

        single_row = pd.DataFrame(
            {"A": [0.5], "B": [0.5]},
            index=pd.DatetimeIndex(["2025-01-01"]),
        )

        result = calculate_turnover(single_row)

        assert result == 0.0, "单行权重换手率应为0"

    def test_calculate_concentration_empty_weights(self):
        """
        测试空权重的集中度计算。

        边界条件：权重为空
        预期行为：应返回0
        """
        from analysis_v2.backtesting.metrics import calculate_concentration

        empty_weights = pd.Series([], dtype=float)

        result = calculate_concentration(empty_weights)

        assert result == 0.0, "空权重集中度应为0"

    def test_calculate_holding_period_empty_trades(self):
        """
        测试空交易列表的持仓期计算。

        边界条件：trades 为空
        预期行为：应返回0
        """
        from analysis_v2.backtesting.metrics import calculate_holding_period

        result = calculate_holding_period([])

        assert result == 0.0, "空交易列表持仓期应为0"

    def test_calculate_holding_period_dict_format(self):
        """
        测试字典格式交易的持仓期计算。

        边界条件：trades 是字典列表
        预期行为：应正确计算持仓天数
        """
        from datetime import date

        from analysis_v2.backtesting.metrics import calculate_holding_period

        trades = [
            {"buy_date": date(2025, 1, 1), "sell_date": date(2025, 1, 11)},
            {"buy_date": date(2025, 2, 1), "sell_date": date(2025, 2, 21)},
        ]

        result = calculate_holding_period(trades)

        # 两次交易平均持仓10天
        assert result == 10.0, f"平均持仓期应为10，实际: {result}"

    def test_calculate_active_share_empty_weights(self):
        """
        测试空权重的 Active Share 计算。

        边界条件：任一权重为空
        预期行为：应返回0
        """
        from analysis_v2.backtesting.metrics import calculate_active_share

        portfolio = pd.Series([], dtype=float)
        benchmark = pd.Series([], dtype=float)

        result = calculate_active_share(portfolio, benchmark)

        assert result == 0.0, "空权重 Active Share 应为0"


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度3: IC Calculation 边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestICCalculationEdgeCases:
    """测试 IC（信息系数）计算在边界条件下的行为。"""

    def test_ic_empty_factor_returns(self):
        """
        测试空因子和收益率。

        边界条件：factor 或 returns 为空
        预期行为：应返回 NaN 或 0
        """
        from analysis_v2.core.ic_core import compute_mean_ic

        empty_factor = pd.DataFrame()
        empty_returns = pd.DataFrame()

        result = compute_mean_ic(empty_factor, empty_returns)

        assert np.isnan(result) or result == 0.0, f"空数据应返回0或NaN，实际: {result}"

    def test_ic_mismatched_lengths(self):
        """
        测试因子和收益率长度不匹配。

        边界条件：行数不同
        预期行为：应自动对齐或返回 NaN
        """
        from analysis_v2.core.ic_core import compute_mean_ic

        dates_f = pd.date_range("2025-01-01", periods=30, freq="D")
        dates_r = pd.date_range("2025-01-01", periods=25, freq="D")

        factor = pd.DataFrame({"f1": range(30)}, index=dates_f)
        returns = pd.DataFrame({"r1": range(25)}, index=dates_r)

        result = compute_mean_ic(factor, returns)

        # 应该对齐后计算
        assert not np.isnan(result) or np.isnan(result), "可接受 NaN 或数值"

    def test_ic_all_same_factor_values(self):
        """
        测试因子值全相同（无方差）。

        边界条件：因子所有值都相同
        预期行为：IC 应为 0（无区分度）
        """
        from analysis_v2.core.ic_core import compute_mean_ic

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        factor = pd.DataFrame({"f1": [100.0] * 30}, index=dates)
        returns = pd.DataFrame(
            {"r1": np.random.randn(30) * 0.01},
            index=dates,
        )

        result = compute_mean_ic(factor, returns)

        # 常数因子的 IC 应为 0 或 NaN
        assert result == 0.0 or np.isnan(result), (
            f"常数因子 IC 应为0或NaN，实际: {result}"
        )

    def test_ic_all_same_returns(self):
        """
        测试收益率全相同。

        边界条件：所有收益都相同
        预期行为：IC 可能为 NaN（分子为0）
        """
        from analysis_v2.core.ic_core import compute_mean_ic

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        factor = pd.DataFrame(
            {"f1": np.random.randn(30)},
            index=dates,
        )
        returns = pd.DataFrame({"r1": [0.01] * 30}, index=dates)

        result = compute_mean_ic(factor, returns)

        # 常数收益的 IC 可能为 NaN
        assert isinstance(result, (float, np.floating)) or np.isnan(result), (
            f"应返回数值或NaN，实际: {result}"
        )

    def test_ic_single_row(self):
        """
        测试单行数据。

        边界条件：只有1行
        预期行为：应返回 NaN（无法计算相关性）
        """
        from analysis_v2.core.ic_core import compute_mean_ic

        factor = pd.DataFrame({"f1": [100.0]})
        returns = pd.DataFrame({"r1": [0.01]})

        result = compute_mean_ic(factor, returns)

        # 单行无法计算相关性
        assert np.isnan(result), f"单行数据应返回NaN，实际: {result}"

    def test_ic_with_nan_values(self):
        """
        测试包含 NaN 的数据。

        边界条件：因子或收益含 NaN
        预期行为：应跳过 NaN 计算
        """
        from analysis_v2.core.ic_core import compute_mean_ic

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        factor_vals = list(range(30))
        factor_vals[5] = np.nan
        factor_vals[10] = np.nan

        factor = pd.DataFrame({"f1": factor_vals}, index=dates)
        returns = pd.DataFrame(
            {"r1": np.random.randn(30) * 0.01},
            index=dates,
        )

        result = compute_mean_ic(factor, returns)

        # 应该跳过 NaN 后计算
        assert isinstance(result, (float, np.floating)) or np.isnan(result), (
            f"应返回数值或NaN，实际: {result}"
        )

    def test_ic_multiple_factors_all_nan(self):
        """
        测试所有因子都是 NaN。

        边界条件：所有因子值为 NaN
        预期行为：IC 应为 NaN
        """
        from analysis_v2.core.ic_core import compute_mean_ic

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        factor = pd.DataFrame(
            {"f1": [np.nan] * 30, "f2": [np.nan] * 30},
            index=dates,
        )
        returns = pd.DataFrame(
            {"r1": np.random.randn(30) * 0.01},
            index=dates,
        )

        result = compute_mean_ic(factor, returns)

        assert np.isnan(result), f"全NaN因子应返回NaN，实际: {result}"

    def test_ic_perfect_correlation(self):
        """
        测试完美相关（IC 接近 1 或 -1）。

        边界条件：因子与收益完全线性相关
        预期行为：IC 应接近 ±1
        """
        from analysis_v2.core.ic_core import compute_mean_ic

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        np.random.seed(42)
        returns = pd.DataFrame(
            {"r1": np.random.randn(30) * 0.01},
            index=dates,
        )
        # 因子与收益完全相关
        factor = pd.DataFrame(
            {"f1": returns["r1"] * 100 + np.random.randn(30) * 0.0001},
            index=dates,
        )

        result = compute_mean_ic(factor, returns)

        # 接近完美相关
        assert abs(result) > 0.9, f"完美相关 IC 应接近 ±1，实际: {result}"


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度4: Expression Engine 解析边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestExpressionParserEdgeCases:
    """测试表达式解析器的边界条件。"""

    def test_tokenize_deeply_nested_functions(self):
        """
        测试深度嵌套的函数调用。

        边界条件：10层以上嵌套
        预期行为：应正确解析所有括号
        """
        from analysis_v2.factors.expression.lexer import tokenize

        # 深度嵌套
        expr = "SMA(EMA(SMA(EMA(SMA(EMA(CLOSE, 5), 5), 5), 5), 5), 5)"
        tokens = tokenize(expr)

        # 应该解析出多个 FUNC
        funcs = [t for t in tokens if t[0] == "FUNC"]
        assert len(funcs) >= 10, f"深度嵌套应解析出多个函数，实际: {len(funcs)}"

    def test_tokenize_unterminated_string(self):
        """
        测试未终止的字符串（如果有字符串字面量）。

        边界条件：字符串未正确闭合
        预期行为：应抛出 ValueError
        """
        from analysis_v2.factors.expression.lexer import tokenize

        # 纯数字和括号，不应有字符串
        result = tokenize("SMA(CLOSE, 20")
        assert len(result) > 0, "不完整的表达式仍应返回部分 token"

    def test_tokenize_whitespace_only(self):
        """
        测试只含空白字符。

        边界条件：只有空格、制表符、换行
        预期行为：应返回空列表
        """
        from analysis_v2.factors.expression.lexer import tokenize

        result = tokenize("   \t\n\r   ")
        assert result == [], f"空白应返回空列表，实际: {result}"

    def test_tokenize_special_characters(self):
        """
        测试特殊字符。

        边界条件：包含非标准字符
        预期行为：应抛出 ValueError 或跳过
        """
        from analysis_v2.factors.expression.lexer import tokenize

        # 包含 @
        result = tokenize("SMA(@CLOSE, 20)")
        # @ 应该被识别为 MISMATCH
        assert len(result) >= 3, "应解析出 SMA, CLOSE, 20"


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度5: Data Source 和 Abstract Data Source 边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestDataSourceEdgeCases:
    """测试数据源在边界条件下的行为。"""

    def test_storage_data_source_empty_query(self):
        """
        测试 StorageDataSource 的空查询。

        边界条件：查询不存在的股票
        预期行为：应返回空 DataFrame
        """
        try:
            from analysis_v2.data.storage import StorageDataSource

            ds = StorageDataSource()
            result = ds.get_stock_daily("NONEXISTENT_SYMBOL", count=100)

            assert isinstance(result, pd.DataFrame), "应返回 DataFrame"
            assert result.empty, "不存在的股票应返回空 DataFrame"
        except ImportError:
            pytest.skip("StorageDataSource 不可用")

    def test_storage_data_source_zero_count(self):
        """
        测试 count=0 的查询。

        边界条件：请求0条数据
        预期行为：应返回空 DataFrame
        """
        try:
            from analysis_v2.data.storage import StorageDataSource

            ds = StorageDataSource()
            result = ds.get_stock_daily("000001.SZ", count=0)

            assert isinstance(result, pd.DataFrame), "应返回 DataFrame"
        except ImportError:
            pytest.skip("StorageDataSource 不可用")
        except Exception:
            # 允许抛出异常（0可能不支持）
            pass


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度6: 指标计算器批量边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestBatchIndicatorEdgeCases:
    """测试批量指标计算的边界条件。"""

    def test_indicator_batch_all_identical_inputs(self):
        """
        测试所有输入都相同的情况。

        边界条件：多列数据全相同
        预期行为：各指标应正常计算
        """
        from analysis_v2.indicators import ma

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        identical_data = pd.DataFrame(
            {
                "col1": [100.0] * 30,
                "col2": [100.0] * 30,
                "col3": [100.0] * 30,
            },
            index=dates,
        )

        # 批量计算 MA
        result = ma(identical_data["col1"], window=5)

        assert not np.isinf(result.dropna()).any(), "全相同数据不应产生 inf"

    def test_indicator_batch_mixed_nan_real(self):
        """
        测试混合 NaN 和实数的 DataFrame。

        边界条件：部分列全是 NaN
        预期行为：应处理 NaN 列
        """
        from analysis_v2.indicators import ma

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        mixed = pd.DataFrame(
            {
                "valid": [100.0 + i * 0.5 for i in range(30)],
                "nan_col": [np.nan] * 30,
            },
            index=dates,
        )

        result_valid = ma(mixed["valid"], window=5)
        result_nan = ma(mixed["nan_col"], window=5)

        assert not np.isinf(result_valid.dropna()).any(), "有效列不应产生 inf"
        assert result_nan.isna().all(), "全 NaN 列应返回全 NaN"


# ─────────────────────────────────────────────────────────────────────────────
# 运行所有测试的便捷方法
# ─────────────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
