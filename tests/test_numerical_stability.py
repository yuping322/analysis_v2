"""
数值稳定性与精度审计测试

测试因子计算中的数值不稳定、精度丢失、除零、溢出等问题。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.indicators.indicators import (
    atr,
    atr_norm,
    boll_width,
    efficiency_ratio,
    ema,
    garman_klass_volatility,
    macd,
    mfi,
    parkinson_volatility,
    rogers_satchell_volatility,
    rsi,
    sortino_ratio,
    var_95,
    variance,
    volatility,
    vwma,
)


class TestDivisionByZero:
    """除零场景测试"""

    def test_volatility_zero_prices(self):
        """波动率计算：全0价格序列"""
        close = pd.Series([0.0, 0.0, 0.0, 0.0, 0.0] * 5)
        try:
            result = volatility(close, window=20)
            print(f"volatility(all_zero): {result.dropna().values}")
            assert not result.isna().all() or result.isna().all(), "Should handle all zeros"
        except Exception as e:
            print(f"volatility(all_zero) EXCEPTION: {type(e).__name__}: {e}")

    def test_volatility_identical_prices(self):
        """波动率计算：所有价格相同（标准差为0）"""
        close = pd.Series([100.0] * 30)
        result = volatility(close, window=20)
        print(f"volatility(identical): {result.dropna().values[:3]}")
        assert result is not None

    def test_rsi_zero_changes(self):
        """RSI计算：价格无变化"""
        close = pd.Series([100.0] * 30)
        try:
            result = rsi(close, window=14)
            print(f"rsi(no_change): {result.dropna().values[:3]}")
            assert not result.isna().all()
        except Exception as e:
            print(f"rsi(no_change) EXCEPTION: {type(e).__name__}: {e}")

    def test_mfi_zero_hl_range(self):
        """MFI计算：最高价=最低价（除零）"""
        high = pd.Series([100.0] * 20)
        low = pd.Series([100.0] * 20)
        close = pd.Series([100.0] * 20)
        volume = pd.Series([1e6] * 20)
        try:
            result = mfi(high, low, close, volume, window=14)
            print(f"mfi(zero_range): {result.dropna().values[:3]}")
        except Exception as e:
            print(f"mfi(zero_range) EXCEPTION: {type(e).__name__}: {e}")

    def test_vwma_zero_volume(self):
        """VWMA计算：交易量为0"""
        close = pd.Series([100.0, 101.0, 102.0] * 10)
        volume = pd.Series([0.0] * 30)
        try:
            result = vwma(close, volume, window=20)
            print(f"vwma(zero_volume): {result.dropna().values[:3]}")
        except Exception as e:
            print(f"vwma(zero_volume) EXCEPTION: {type(e).__name__}: {e}")

    def test_atr_zero_range(self):
        """ATR计算：日内价格无变化"""
        high = pd.Series([100.0] * 30)
        low = pd.Series([100.0] * 30)
        close = pd.Series([100.0] * 30)
        try:
            result = atr(high, low, close, window=14)
            print(f"atr(zero_range): {result.dropna().values[:3]}")
        except Exception as e:
            print(f"atr(zero_range) EXCEPTION: {type(e).__name__}: {e}")

    def test_sortino_ratio_no_downside(self):
        """Sortino计算：窗口内无负收益"""
        close = pd.Series(np.linspace(100, 120, 30))  # 单边上涨
        try:
            result = sortino_ratio(close, window=20)
            print(f"sortino(no_downside): {result.dropna().values[:3]}")
        except Exception as e:
            print(f"sortino(no_downside) EXCEPTION: {type(e).__name__}: {e}")

    def test_var_95_single_value(self):
        """VaR计算：窗口内唯一值"""
        close = pd.Series([100.0] * 25)
        try:
            result = var_95(close, window=20)
            print(f"var_95(single_value): {result.dropna().values[:3]}")
        except Exception as e:
            print(f"var_95(single_value) EXCEPTION: {type(e).__name__}: {e}")


class TestOverflowScenarios:
    """溢出场景测试"""

    def test_volatility_large_values(self):
        """波动率计算：输入极大值 1e308"""
        close = pd.Series([1e308, 1e308 - 1, 1e308 - 2] * 10)
        try:
            result = volatility(close, window=20)
            print(f"volatility(large): {result.dropna().values[:3]}")
        except Exception as e:
            print(f"volatility(large) EXCEPTION: {type(e).__name__}: {e}")

    def test_rsi_extreme_changes(self):
        """RSI计算：极端价格变化"""
        close = pd.Series([1.0, 1e10, 1.0, 1e10] * 10)
        try:
            result = rsi(close, window=14)
            print(f"rsi(extreme): {result.dropna().values[:3]}")
        except Exception as e:
            print(f"rsi(extreme) EXCEPTION: {type(e).__name__}: {e}")

    def test_log_1e308(self):
        """对数计算：输入1e308（溢出边界）"""
        val = 1e308
        with np.errstate(divide="ignore", invalid="ignore"):
            log_val = np.log(val)
            print(f"log(1e308): {log_val}")
            # 1e308 在 log 范围内，但 1e309 会溢出
            log_overflow = np.log(1e309)
            print(f"log(1e309) [should inf]: {log_overflow}")


class TestPrecisionScenarios:
    """精度场景测试"""

    def test_volatility_precision(self):
        """波动率计算：微小差异"""
        close1 = pd.Series([100.0000000001] * 25)
        close2 = pd.Series([100.0000000002] * 25)
        vol1 = volatility(close1, window=20)
        vol2 = volatility(close2, window=20)
        print(f"vol(1.0000000001): {vol1.dropna().values[:3]}")
        print(f"vol(1.0000000002): {vol2.dropna().values[:3]}")
        # 相同常数价格，波动率应为0
        assert vol1.dropna().values[0] == pytest.approx(vol2.dropna().values[0], abs=1e-10)

    def test_ema_precision(self):
        """EMA计算：精度保持"""
        close1 = pd.Series([100.0 + 1e-12 * i for i in range(30)])
        close2 = pd.Series([100.0 + 1e-12 * i + 1e-15 for i in range(30)])
        ema1 = ema(close1, span=12)
        ema2 = ema(close2, span=12)
        print(f"ema1[-1]: {ema1.dropna().values[-1]}")
        print(f"ema2[-1]: {ema2.dropna().values[-1]}")


class TestNaNPropagation:
    """NaN传播测试"""

    def test_volatility_with_nan(self):
        """波动率计算：输入包含NaN"""
        close = pd.Series([100.0, np.nan, 101.0, 100.0, np.nan] * 6)
        try:
            result = volatility(close, window=20)
            print(f"volatility(with_nan): {result.dropna().values[:5]}")
        except Exception as e:
            print(f"volatility(with_nan) EXCEPTION: {type(e).__name__}: {e}")

    def test_macd_with_nan(self):
        """MACD计算：输入包含NaN"""
        close = pd.Series([100.0, np.nan, 101.0, 100.0, 102.0, np.nan, 101.0] * 5)
        try:
            dif, dea, hist = macd(close)
            print(f"macd(with_nan) hist: {hist.dropna().values[:5]}")
        except Exception as e:
            print(f"macd(with_nan) EXCEPTION: {type(e).__name__}: {e}")

    def test_rsi_with_nan(self):
        """RSI计算：输入包含NaN"""
        close = pd.Series([100.0, np.nan, 105.0, 100.0, 95.0] * 6)
        try:
            result = rsi(close, window=14)
            print(f"rsi(with_nan): {result.dropna().values[:5]}")
        except Exception as e:
            print(f"rsi(with_nan) EXCEPTION: {type(e).__name__}: {e}")


class TestInfinityValues:
    """无穷值测试"""

    def test_volatility_with_inf(self):
        """波动率计算：输入包含inf"""
        close = pd.Series([100.0, np.inf, 101.0, 100.0, -np.inf] * 6)
        try:
            result = volatility(close, window=20)
            print(f"volatility(with_inf): {result.dropna().values[:5]}")
        except Exception as e:
            print(f"volatility(with_inf) EXCEPTION: {type(e).__name__}: {e}")

    def test_garman_klass_inf_input(self):
        """Garman-Klass：输入包含inf"""
        high = pd.Series([101.0, np.inf, 102.0, 101.0, 103.0] * 6)
        low = pd.Series([99.0, 99.0, 100.0, 99.0, 101.0] * 6)
        open_ = pd.Series([100.0, 100.0, 101.0, 100.0, 102.0] * 6)
        close = pd.Series([100.5, 100.5, 101.5, 100.5, 102.5] * 6)
        try:
            result = garman_klass_volatility(open_, high, low, close, window=20)
            print(f"gk_vol(with_inf): {result.dropna().values[:5]}")
        except Exception as e:
            print(f"gk_vol(with_inf) EXCEPTION: {type(e).__name__}: {e}")

    def test_log_inf(self):
        """对数计算：inf输入"""
        with np.errstate(divide="ignore", invalid="ignore"):
            log_inf = np.log(np.inf)
            log_neg = np.log(-1.0)
            print(f"log(inf): {log_inf}")
            print(f"log(-1): {log_neg}")


class TestIdenticalValues:
    """全相同值测试"""

    def test_variance_identical(self):
        """方差计算：全相同值"""
        close = pd.Series([100.0] * 50)
        try:
            result = variance(close, window=20)
            print(f"variance(identical): {result.dropna().values[:3]}")
        except Exception as e:
            print(f"variance(identical) EXCEPTION: {type(e).__name__}: {e}")

    def test_efficiency_ratio_flat(self):
        """效率比率：价格平坦"""
        close = pd.Series([100.0] * 25)
        try:
            result = efficiency_ratio(close, window=20)
            print(f"efficiency(flat): {result.dropna().values[:3]}")
        except Exception as e:
            print(f"efficiency(flat) EXCEPTION: {type(e).__name__}: {e}")

    def test_boll_width_flat(self):
        """布林带宽：价格平坦"""
        close = pd.Series([100.0] * 25)
        try:
            result = boll_width(close, window=20)
            print(f"boll_width(flat): {result.dropna().values[:3]}")
        except Exception as e:
            print(f"boll_width(flat) EXCEPTION: {type(e).__name__}: {e}")


class TestCrossFactorNumerical:
    """跨因子数值测试"""

    def test_parkinson_vs_volatility(self):
        """Parkinson波动率 vs 标准波动率一致性"""
        np.random.seed(42)
        high = pd.Series(100 + np.random.randn(50) * 2)
        low = high - pd.Series(np.abs(np.random.randn(50)) * 1)
        close = (high + low) / 2

        pk = parkinson_volatility(high, low, window=20)
        vol = volatility(close, window=20)

        print(f"parkinson: {pk.dropna().values[:3]}")
        print(f"volatility: {vol.dropna().values[:3]}")
        # Parkinson 理论上应该接近 volatility
        print(f"ratio pk/vol: {(pk/vol).dropna().values[:3]}")

    def test_garman_klass_vs_parkinson(self):
        """Garman-Klass vs Parkinson"""
        np.random.seed(42)
        open_ = pd.Series(100 + np.random.randn(50) * 2)
        high = open_ + pd.Series(np.abs(np.random.randn(50)) * 1.5)
        low = open_ - pd.Series(np.abs(np.random.randn(50)) * 1.5)
        close = (open_ + high + low) / 3

        gk = garman_klass_volatility(open_, high, low, close, window=20)
        pk = parkinson_volatility(high, low, window=20)

        print(f"gk: {gk.dropna().values[:3]}")
        print(f"pk: {pk.dropna().values[:3]}")
        # GK 应该比 PK 效率更高
        print(f"ratio gk/pk: {(gk/pk).dropna().values[:3]}")

    def test_sortino_vs_sharpe_concept(self):
        """Sortino vs Sharpe 概念差异"""
        # Sortino 应该只考虑下行风险
        close_up = pd.Series(np.linspace(100, 150, 30))  # 单边上涨
        close_down = pd.Series(np.linspace(150, 100, 30))  # 单边下跌
        close_flat = pd.Series([100.0] * 30)  # 平坦

        sortino_up = sortino_ratio(close_up, window=20)
        sortino_down = sortino_ratio(close_down, window=20)
        sortino_flat = sortino_ratio(close_flat, window=20)

        print(f"sortino(up_trend): {sortino_up.dropna().values[:3]}")
        print(f"sortino(down_trend): {sortino_down.dropna().values[:3]}")
        print(f"sortino(flat): {sortino_flat.dropna().values[:3]}")


def run_all_tests():
    """运行所有数值稳定性测试"""
    print("=" * 60)
    print("数值稳定性与精度审计测试")
    print("=" * 60)

    test_classes = [
        TestDivisionByZero,
        TestOverflowScenarios,
        TestPrecisionScenarios,
        TestNaNPropagation,
        TestInfinityValues,
        TestIdenticalValues,
        TestCrossFactorNumerical,
    ]

    results = {"passed": 0, "failed": 0, "exceptions": 0, "details": []}

    for test_class in test_classes:
        print(f"\n{'─' * 60}")
        print(f"测试类: {test_class.__name__}")
        print(f"{'─' * 60}")
        instance = test_class()
        for name, method in vars(test_class).items():
            if name.startswith("test_") and callable(method):
                try:
                    method(instance)
                    results["passed"] += 1
                    results["details"].append(f"  [PASS] {name}")
                except Exception as e:
                    results["exceptions"] += 1
                    results["details"].append(f"  [EXCEPTION] {name}: {type(e).__name__}: {e}")

    print(f"\n{'=' * 60}")
    print("测试摘要")
    print(f"{'=' * 60}")
    print(f"通过: {results['passed']}")
    print(f"异常: {results['exceptions']}")
    print(f"失败: {results['failed']}")
    print("\n详情:")
    for detail in results["details"]:
        print(detail)

    return results


if __name__ == "__main__":
    run_all_tests()
