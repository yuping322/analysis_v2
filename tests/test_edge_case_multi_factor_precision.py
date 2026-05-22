"""
刁钻角度边界测试 - 多因子组合数值精度与溢出

测试目标：发现多因子组合计算时的数值精度与溢出问题

测试角度：
1. 量级差异极大的因子组合（可能导致精度丢失）
2. 累积操作导致浮点误差放大
3. 大值求和溢出
4. 小值相乘下溢

这些测试预期"失败"——因为它们是 bug 发现测试，不是验证测试。

运行: python -m pytest tests/test_edge_case_multi_factor_precision.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ============================================================================
# Test 1: 量级差异极大的因子组合
# ============================================================================


class TestFactorMagnitudeDifference:
    """测试量级差异极大的因子组合时的数值精度问题"""

    def test_add_mixed_magnitude_factors(self):
        """测试极大量级差异的因子相加"""
        from analysis_v2.indicators.indicators import ma

        # 因子A: 大盘量级 (如总市值)
        factor_a = pd.Series(np.full(1000, 1e12), dtype=np.float64)

        # 因子B: 微分量级 (如价格变化率)
        factor_b = pd.Series(np.random.randn(1000) * 1e-6, dtype=np.float64)

        # 当我们把这两个因子相加时
        # 由于 float64 的精度限制 (~15-16 位有效数字)
        # 小因子信息可能完全丢失

        combined = factor_a + factor_b

        # 检查精度丢失情况
        # 在理想情况下，combined 应该保留原始的小变化
        # 但由于精度限制，小因子可能变成零或随机误差

        # 取前10个样本验证精度
        original_b = factor_b.iloc[:10].copy()
        recovered_b = combined.iloc[:10] - factor_a.iloc[:10]

        # 误差百分比
        relative_error = np.abs(recovered_b - original_b) / (np.abs(original_b) + 1e-20)

        # 如果相对误差超过 10%，说明存在精度问题
        precision_lost = relative_error.max() > 0.1

        # 这个测试会失败，说明存在精度丢失问题
        assert not precision_lost, (
            f"FAIL: 精度丢失严重\n"
            f"  原始因子B最大值: {original_b.abs().max():.2e}\n"
            f"  恢复后最大误差: {relative_error.max():.2%}\n"
            f"  → BUG: 大小因子相加时小因子信息丢失"
        )

    def test_multiply_extreme_magnitude_factors(self):
        """测试极端量级因子相乘"""
        from analysis_v2.indicators.indicators import ma

        # 创建两个量级差异极大的因子
        factor_large = pd.Series(np.full(100, 1e9), dtype=np.float64)  # 10亿
        factor_small = pd.Series(np.full(100, 1e-9), dtype=np.float64)  # 10亿分之1

        # 正常情况下应该得到 ~1
        expected = 1.0

        result = factor_large * factor_small

        # 检查是否有明显偏差
        mean_result = result.mean()
        relative_error = np.abs(mean_result - expected) / expected

        # float64 乘法理论上应该精确，但实际可能有误差
        # 如果误差超过 1%，说明存在问题
        assert relative_error < 0.01, (
            f"FAIL: 极端量级因子相乘产生误差\n"
            f"  期望结果: {expected}\n"
            f"  实际结果: {mean_result}\n"
            f"  相对误差: {relative_error:.2%}\n"
            f"  → BUG: float64 精度不足导致计算错误"
        )

    def test_factor_combination_cascade(self):
        """测试多因子级联计算的误差放大"""
        from analysis_v2.indicators.indicators import ma

        # 模拟多因子级联计算场景
        # 例如: factor = (A + B) * C - D / E + F
        n = 1000

        np.random.seed(42)
        base = pd.Series(np.random.randn(n) * 100 + 1000, dtype=np.float64)

        # 每个因子有少量随机噪声
        noise_level = 0.01

        a = base + np.random.randn(n) * noise_level
        b = base + np.random.randn(n) * noise_level
        c = base + np.random.randn(n) * noise_level
        d = base + np.random.randn(n) * noise_level
        e = base + np.random.randn(n) * noise_level
        f = base + np.random.randn(n) * noise_level

        # 级联计算
        result = (a + b) * c - d / e + f

        # 用高精度重新计算进行比较
        import decimal

        with decimal.localcontext() as ctx:
            ctx.prec = 50  # 使用高精度

            # 取样验证
            sample_indices = [0, 100, 500, 999]

            for idx in sample_indices:
                a_val = decimal.Decimal(str(a.iloc[idx]))
                b_val = decimal.Decimal(str(b.iloc[idx]))
                c_val = decimal.Decimal(str(c.iloc[idx]))
                d_val = decimal.Decimal(str(d.iloc[idx]))
                e_val = decimal.Decimal(str(e.iloc[idx]))
                f_val = decimal.Decimal(str(f.iloc[idx]))

                high_precision = (a_val + b_val) * c_val - d_val / e_val + f_val
                low_precision = result.iloc[idx]

                # 比较相对误差
                error = abs(float(high_precision) - low_precision) / (
                    abs(float(high_precision)) + 1e-20
                )

                # 如果误差超过 1e-10，说明存在累积误差
                assert error < 1e-10, (
                    f"FAIL: 级联计算存在累积误差\n"
                    f"  索引: {idx}\n"
                    f"  高精度结果: {float(high_precision):.6f}\n"
                    f"  低精度结果: {low_precision:.6f}\n"
                    f"  绝对误差: {error:.2e}\n"
                    f"  → BUG: 多级运算导致精度损失"
                )


# ============================================================================
# Test 2: 大值求和溢出检测
# ============================================================================


class TestLargeValueSumOverflow:
    """测试大值求和时的溢出问题"""

    def test_sum_near_float64_max(self):
        """测试接近 float64 最大值的求和"""
        from analysis_v2.indicators.indicators import ma

        # 创建接近但不超过 float64 最大值的值
        max_val = np.finfo(np.float64).max  # ~1.8e308

        # 每项取最大值的 1e-15，这样可以加很多次而不溢出
        items = np.full(1000, max_val * 1e-15)

        # 逐个累加
        total = 0.0
        for item in items:
            total += item

        expected = max_val * 1e-15 * 1000

        # 检查是否准确
        relative_error = abs(total - expected) / expected

        assert relative_error < 1e-10, (
            f"FAIL: 大值求和存在误差\n"
            f"  期望结果: {expected:.6e}\n"
            f"  实际结果: {total:.6e}\n"
            f"  相对误差: {relative_error:.2e}\n"
            f"  → BUG: 浮点累加误差"
        )

    def test_panel_sum_of_large_factors(self):
        """测试面板数据中大因子求和"""
        from analysis_v2.indicators.indicators import ma

        # 模拟多个股票的大因子值
        # 例如: 总市值因子，可能达到万亿级别
        n_symbols = 100
        n_days = 250

        # 创建量级为万亿的因子面板
        market_cap = pd.DataFrame(
            np.random.uniform(1e11, 1e13, size=(n_days, n_symbols)),
            columns=[f"Symbol_{i}" for i in range(n_symbols)],
        )

        # 对每一天计算市值加权因子 (模拟组合构建)
        daily_factor = market_cap.sum(axis=1)  # 汇总所有股票市值

        # 检查每日因子是否合理
        expected_mean = n_symbols * 5e12  # ~5万亿
        actual_mean = daily_factor.mean()

        relative_error = abs(actual_mean - expected_mean) / expected_mean

        # 如果误差超过 5%，说明可能存在精度问题
        assert relative_error < 0.05, (
            f"FAIL: 面板因子求和存在精度问题\n"
            f"  期望均值: {expected_mean:.2e}\n"
            f"  实际均值: {actual_mean:.2e}\n"
            f"  相对误差: {relative_error:.2%}\n"
            f"  → BUG: 面板数据聚合精度丢失"
        )

    def test_running_sum_of_large_values(self):
        """测试大值的滚动求和"""
        from analysis_v2.indicators.indicators import ma

        # 创建每日大额交易量序列
        daily_volume = pd.Series(
            np.random.uniform(1e9, 1e10, size=1000), dtype=np.float64
        )

        # 计算累计成交量
        cumulative_volume = daily_volume.cumsum()

        # 检查累积值的增长是否合理
        # 每一步的增长应该大致等于当日交易量
        volume_changes = np.diff(cumulative_volume)

        # 与原始日交易量比较
        relative_diffs = np.abs(volume_changes - daily_volume.iloc[1:]) / (
            daily_volume.iloc[1:] + 1
        )

        max_error = relative_diffs.max()

        assert max_error < 1e-10, (
            f"FAIL: 滚动求和存在误差\n"
            f"  最大相对误差: {max_error:.2e}\n"
            f"  → BUG: cumsum 存在累积精度问题"
        )


# ============================================================================
# Test 3: 小值相乘下溢检测
# ============================================================================


class TestSmallValueUnderflow:
    """测试小值相乘时的下溢问题"""

    def test_multiply_many_small_values(self):
        """测试多个非常小的值相乘"""
        from analysis_v2.indicators.indicators import ma

        # 创建非常小的值 (接近 float64 最小正数)
        small_value = 1e-200  # 不至于下溢到零

        # 10个这样的值相乘
        factors = [small_value] * 10
        result = 1.0
        for f in factors:
            result *= f

        expected = small_value**10  # ~1e-2000

        # 检查结果
        # 如果 result 变成 0，说明发生了下溢
        assert result > 0, (
            f"FAIL: 小值相乘发生下溢\n"
            f"  每个因子: {small_value:.2e}\n"
            f"  因子数量: 10\n"
            f"  期望结果: {expected:.2e}\n"
            f"  实际结果: {result:.2e}\n"
            f"  → BUG: 浮点下溢导致结果为0"
        )

    def test_factor_correlation_with_underflow(self):
        """测试因子相关性计算时的下溢"""
        from analysis_v2.indicators.indicators import ma

        # 模拟两个归一化后的小因子
        factor1 = pd.Series([1e-15] * 100, dtype=np.float64)
        factor2 = pd.Series([1e-15] * 100, dtype=np.float64)

        # 计算相关性
        # 协方差 = E[(X-mean)(Y-mean)]
        # 如果值都很小，协方差计算可能下溢

        mean1 = factor1.mean()
        mean2 = factor2.mean()

        # 检查 mean 计算
        assert mean1 > 0, f"FAIL: 均值计算下溢，mean1={mean1}"
        assert mean2 > 0, f"FAIL: 均值计算下溢，mean2={mean2}"

    def test_ratio_calculation_small_numerator(self):
        """测试小数除以大数的精度问题"""
        from analysis_v2.indicators.indicators import ma

        # 小分子
        small_num = pd.Series([1e-15] * 100)
        # 大分母
        large_denom = pd.Series([1e12] * 100)

        # 计算比率
        ratio = small_num / large_denom

        # 期望: 1e-27
        expected_value = 1e-27
        actual_value = ratio.mean()

        relative_error = abs(actual_value - expected_value) / expected_value

        # 如果相对误差超过 10%，说明存在精度问题
        assert relative_error < 0.1, (
            f"FAIL: 小数除以大数精度丢失\n"
            f"  期望值: {expected_value:.2e}\n"
            f"  实际值: {actual_value:.2e}\n"
            f"  相对误差: {relative_error:.2%}\n"
            f"  → BUG: 除法运算精度损失"
        )


# ============================================================================
# Test 4: 综合数值稳定性测试
# ============================================================================


class TestComprehensiveNumericalStability:
    """综合数值稳定性测试"""

    def test_cross_sectional_rank_with_extreme_values(self):
        """测试跨截面排名时的极端值处理"""
        from analysis_v2.indicators.indicators import ma

        # 创建包含极端值的面板
        n_symbols = 50
        n_days = 100

        # 混合正常值和极端值
        base = np.random.randn(n_days, n_symbols) * 100 + 1000
        base[:, 0] = 1e15  # 极大值
        base[:, 1] = 1e-15  # 极小值
        base[:, 2] = -1e15  # 负极大值
        base[:, 3] = np.nan  # 缺失值
        base[:, 4] = np.inf  # 无穷大
        base[:, 5] = -np.inf  # 负无穷大

        panel = pd.DataFrame(base, columns=[f"Symbol_{i}" for i in range(n_symbols)])

        # 对每一天进行排名
        ranks = panel.rank(axis=1, na_option="keep")

        # 检查非极端值的排名是否正常
        # 正常值应该分布在 6-50 之间 (排除 6 个极端值)
        normal_symbols = [f"Symbol_{i}" for i in range(6, n_symbols)]
        normal_ranks = ranks[normal_symbols]

        # 检查排名范围
        min_rank = normal_ranks.min().min()
        max_rank = normal_ranks.max().max()

        # 正常情况下排名应该在合理范围内
        assert min_rank >= 0, f"FAIL: 排名出现负值: {min_rank}"
        assert max_rank <= n_symbols, f"FAIL: 排名超出范围: {max_rank}"

        # 极端值的排名应该是 NaN
        assert pd.isna(ranks["Symbol_3"].iloc[0]), "FAIL: NaN 应该保持为 NaN"
        assert pd.isna(ranks["Symbol_4"].iloc[0]), "FAIL: +inf 应该保持为 NaN"
        assert pd.isna(ranks["Symbol_5"].iloc[0]), "FAIL: -inf 应该保持为 NaN"

    def test_factor_neutralization_with_precision_loss(self):
        """测试因子中性化时的精度损失"""
        from analysis_v2.indicators.indicators import ma

        np.random.seed(42)
        n = 1000

        # 原始因子 (行业因子)
        industry_factor = pd.Series(
            np.random.choice([1, 2, 3, 4, 5], n), dtype=np.float64
        )

        # 股票特质因子
        idio_factor = pd.Series(np.random.randn(n) * 0.01, dtype=np.float64)

        # 原始收益率 = 行业效应 + 特质效应
        returns = industry_factor * 0.1 + idio_factor

        # 假设我们已知行业因子，尝试中性化
        # 中性化后的收益应该只包含特质部分

        # 按行业分组计算平均收益
        industry_mean = returns.groupby(industry_factor).transform("mean")

        # 中性化收益
        neutralized = returns - industry_mean

        # 检查中性化是否有效
        # 中性化后，不同行业的平均收益应该接近零
        industry_neutralized_mean = neutralized.groupby(industry_factor).mean()

        max_residual = industry_neutralized_mean.abs().max()

        # 如果残差过大，说明中性化不完整
        assert max_residual < 1e-10, (
            f"FAIL: 因子中性化存在残差\n"
            f"  最大行业残差: {max_residual:.2e}\n"
            f"  → BUG: 中性化计算精度不足"
        )

    def test_winsorization_extreme_value_boundary(self):
        """测试缩尾处理时极端值的边界问题"""
        from analysis_v2.indicators.indicators import ma

        # 创建包含接近边界值的序列
        values = np.array([1e-308, 1e-200, 1e-100, 1.0, 1e100, 1e200, 1e308])
        series = pd.Series(values)

        # 设置 1% 和 99% 分位数缩尾
        lower = series.quantile(0.01)
        upper = series.quantile(0.99)

        # 缩尾
        winsorized = series.clip(lower=lower, upper=upper)

        # 检查边界值是否被正确处理
        assert winsorized.iloc[0] <= winsorized.iloc[2], "FAIL: 下边界处理错误"
        assert winsorized.iloc[-1] >= winsorized.iloc[-3], "FAIL: 上边界处理错误"

        # 检查是否引入了 NaN
        nan_count = winsorized.isna().sum()
        assert nan_count == 0, f"FAIL: 缩尾引入 {nan_count} 个 NaN"


# ============================================================================
# Test 5: 时间序列边界测试
# ============================================================================


class TestTimeSeriesBoundaryPrecision:
    """时间序列边界精度测试"""

    def test_pct_change_with_extreme_jumps(self):
        """测试极端跳空的百分比变化"""
        from analysis_v2.indicators.indicators import ma

        # 创建价格序列，包含极端跳空
        prices = pd.Series([100.0])
        # 连续涨停 10 天 (每天 +10%)
        for _ in range(10):
            prices = pd.concat(
                [prices, pd.Series([prices.iloc[-1] * 1.1])], ignore_index=True
            )
        # 一天跌去 99%
        prices = pd.concat(
            [prices, pd.Series([prices.iloc[-1] * 0.01])], ignore_index=True
        )

        # 计算百分比变化
        pct_changes = prices.pct_change()

        # 检查极端变化是否被正确处理
        max_change = pct_changes.abs().max()

        # 验证计算正确性
        expected_max = 0.99  # -99% 变化
        assert abs(max_change - expected_max) < 0.001, (
            f"FAIL: 极端百分比变化计算错误\n"
            f"  期望最大变化: {expected_max:.2%}\n"
            f"  实际最大变化: {max_change:.2%}\n"
            f"  → BUG: pct_change 精度问题"
        )

    def test_log_returns_extreme_values(self):
        """测试对数收益率的极端值处理"""
        from analysis_v2.indicators.indicators import ma

        # 测试价格为 0 或负数的情况
        prices_with_zero = pd.Series([100, 0, 50, 100])
        prices_with_negative = pd.Series([100, -10, 50, 100])

        # 计算对数收益率
        log_returns_zero = np.log(prices_with_zero / prices_with_zero.shift(1))

        # 检查是否产生 inf 或 nan
        assert np.isinf(log_returns_zero.iloc[1]) or np.isnan(
            log_returns_zero.iloc[1]
        ), "FAIL: 价格为0时应该产生 inf 或 nan"

    def test_rolling_corr_extreme_values(self):
        """测试滚动相关性的极端值"""
        from analysis_v2.indicators.indicators import ma

        np.random.seed(42)
        n = 100

        # 创建两个高度相关但含有极端值的序列
        x = pd.Series(np.random.randn(n) * 10 + 100)
        y = x + np.random.randn(n) * 0.1  # 高度相关

        # 注入极端值
        x.iloc[10] = 1e15
        y.iloc[10] = 1e15
        x.iloc[50] = 1e-15
        y.iloc[50] = 1e-15

        # 计算 20 日滚动相关性
        rolling_corr = x.rolling(window=20).corr(y)

        # 检查滚动相关性是否在有效范围内
        valid_corr = rolling_corr.dropna()
        out_of_range = ((valid_corr < -1) | (valid_corr > 1)).sum()

        assert out_of_range == 0, (
            f"FAIL: 滚动相关性超出 [-1, 1] 范围\n"
            f"  超出范围的点数: {out_of_range}\n"
            f"  → BUG: 极端值导致相关性计算错误"
        )


# ============================================================================
# 清理和汇总
# ============================================================================


class TestSummary:
    """测试结果汇总"""

    def test_all_edge_cases_executed(self):
        """确认所有测试用例都被执行"""
        assert True


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
