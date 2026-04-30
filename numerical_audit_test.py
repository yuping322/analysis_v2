"""
数值稳定性与精度审计测试

对选定的因子函数进行数值边界条件测试。
"""
import numpy as np
import pandas as pd
import sys
import os

# Add path to access analysis_v2
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2')

from indicators.indicators import (
    rsi, kdj, wr, cci, atr, volatility, obv, vwma, mfi,
    macd, boll, bias, roc, adx
)
from core.utils import safe_divide

import warnings
warnings.filterwarnings('ignore')


def create_test_series(values, index=None):
    """创建测试用Series"""
    if index is None:
        index = pd.RangeIndex(start=0, stop=len(values), step=1)
    return pd.Series(values, index=index)


def test_divide_by_zero(name, func, args, expected_handling="nan_or_safe"):
    """测试除零场景"""
    print(f"\n  [除零] {name}")
    results = []

    # 分母为0
    try:
        args_zero = [np.array([1.0, 2.0, 3.0]), np.array([0.0, 1.0, 0.0])]
        result = safe_divide(*args_zero) if 'safe_divide' in name else np.divide(*args_zero)
        has_nan = np.any(np.isnan(result))
        has_inf = np.any(np.isinf(result))
        print(f"    纯0除法: nan={has_nan}, inf={has_inf}, result={result}")
        results.append(('zero_denom', has_nan or not has_inf))
    except Exception as e:
        print(f"    纯0除法: EXCEPTION {type(e).__name__}: {e}")
        results.append(('zero_denom', False))

    # 分母接近0
    try:
        args_near = [np.array([1.0, 2.0, 3.0]), np.array([1e-15, 1.0, 1e-15])]
        result = safe_divide(*args_near) if 'safe_divide' in name else np.divide(*args_near)
        has_inf = np.any(np.isinf(result))
        rel_err = abs(result[0] - 1e15) / 1e15 if result[0] != 0 else 0
        print(f"    接近0(1e-15): inf={has_inf}, rel_err={rel_err:.2e}")
        results.append(('near_zero', not has_inf and rel_err < 1e-10))
    except Exception as e:
        print(f"    接近0: EXCEPTION {type(e).__name__}: {e}")
        results.append(('near_zero', False))

    # 全0数组
    try:
        args_all_zero = [np.array([1.0, 2.0, 3.0]), np.array([0.0, 0.0, 0.0])]
        result = safe_divide(*args_all_zero) if 'safe_divide' in name else np.divide(*args_all_zero)
        all_nan = np.all(np.isnan(result))
        print(f"    全0数组: all_nan={all_nan}")
        results.append(('all_zero', all_nan))
    except Exception as e:
        print(f"    全0数组: EXCEPTION {type(e).__name__}: {e}")
        results.append(('all_zero', False))

    return results


def test_overflow(name, func, args_func):
    """测试溢出场景"""
    print(f"\n  [溢出] {name}")

    # 正溢出
    try:
        large_vals = np.array([1e308, 1e200, 1e100])
        result = safe_divide(large_vals, np.array([1e308, 1e200, 1e100]))
        has_inf = np.any(np.isinf(result))
        print(f"    1e308/1e308: inf={has_inf}, result={result}")
    except Exception as e:
        print(f"    溢出测试: EXCEPTION {type(e).__name__}: {e}")

    # 负溢出
    try:
        neg_large = np.array([-1e308, 1e308])
        result = safe_divide(neg_large, np.array([1e308, -1e308]))
        print(f"    -1e308/1e308: {result}")
    except Exception as e:
        print(f"    负溢出: EXCEPTION {type(e).__name__}: {e}")


def test_nan_propagation(name, func, args_func):
    """测试NaN传播"""
    print(f"\n  [NaN传播] {name}")

    try:
        nan_series = create_test_series([1.0, np.nan, 3.0, 4.0, 5.0])
        result = func(nan_series)
        has_nan = np.any(np.isnan(result[1:]))  # Skip first which might be NaN from diff
        print(f"    输入含NaN: 结果含NaN={has_nan}, result={result.tolist()[:5]}")
    except Exception as e:
        print(f"    NaN传播: EXCEPTION {type(e).__name__}: {e}")


def test_inf_propagation(name, func, args_func):
    """测试无穷值传播"""
    print(f"\n  [无穷值] {name}")

    try:
        inf_series = create_test_series([1.0, np.inf, 3.0, 4.0, 5.0])
        result = func(inf_series)
        has_inf = np.any(np.isinf(result[1:]))
        print(f"    输入含inf: 结果含inf={has_inf}")
    except Exception as e:
        print(f"    无穷值: EXCEPTION {type(e).__name__}: {e}")


def test_constant_input(name, func, args_func):
    """测试全相同值输入（标准差为0）"""
    print(f"\n  [全相同值] {name}")

    try:
        const_series = create_test_series([5.0, 5.0, 5.0, 5.0, 5.0] * 10)
        result = func(const_series)
        has_nan = np.any(np.isnan(result))
        print(f"    常量输入: 结果含NaN={has_nan}, std={np.nanstd(result)}")
    except Exception as e:
        print(f"    常量输入: EXCEPTION {type(e).__name__}: {e}")


def test_precision(name, func, args_func):
    """测试精度场景"""
    print(f"\n  [精度] {name}")

    try:
        series1 = create_test_series([1.0000000001] * 20)
        series2 = create_test_series([1.0000000002] * 20)
        result = safe_divide(series1, series2)
        rel_diff = abs(result.iloc[-1] - 1.0) if not np.isnan(result.iloc[-1]) else float('inf')
        print(f"    1.0000000001 / 1.0000000002: rel_diff={rel_diff:.2e}")
    except Exception as e:
        print(f"    精度测试: EXCEPTION {type(e).__name__}: {e}")


def test_indicator(name, func, *arg_funcs, has_ohlc=False):
    """对指标函数进行完整测试"""
    print(f"\n{'='*60}")
    print(f"测试: {name}")
    print('='*60)

    try:
        # 基本功能测试
        print(f"\n  [基本功能]")
        if has_ohlc:
            close = create_test_series(np.random.randn(50).cumsum() + 100)
            high = close * 1.01
            low = close * 0.99
            open_prices = close * 0.999
            result = func(high, low, close)
            print(f"    OHLC模式: shape={len(result)}")
        else:
            close = create_test_series(np.random.randn(50).cumsum() + 100)
            result = func(close)
            print(f"    单Series模式: shape={len(result)}, range=[{result.min():.4f}, {result.max():.4f}]")
    except Exception as e:
        print(f"    基本功能: EXCEPTION {type(e).__name__}: {e}")

    # NaN传播
    try:
        close_nan = create_test_series([100.0, np.nan, 101.0, 102.0, 103.0])
        if has_ohlc:
            result = func(
                close_nan * 1.01,
                close_nan * 0.99,
                close_nan
            )
        else:
            result = func(close_nan)
        print(f"    NaN传播: {np.sum(np.isnan(result.values))} NaN values")
    except Exception as e:
        print(f"    NaN传播: EXCEPTION {type(e).__name__}: {e}")

    # inf传播
    try:
        close_inf = create_test_series([100.0, np.inf, 101.0, 102.0, 103.0])
        if has_ohlc:
            result = func(
                close_inf * 1.01,
                close_inf * 0.99,
                close_inf
            )
        else:
            result = func(close_inf)
        print(f"    inf传播: {np.sum(np.isinf(result.values))} inf values")
    except Exception as e:
        print(f"    inf传播: EXCEPTION {type(e).__name__}: {e}")

    # 常量输入
    try:
        close_const = create_test_series([100.0] * 50)
        if has_ohlc:
            result = func(
                close_const * 1.01,
                close_const * 0.99,
                close_const
            )
        else:
            result = func(close_const)
        print(f"    常量输入: std={np.nanstd(result):.6f}, has_nan={np.any(np.isnan(result))}")
    except Exception as e:
        print(f"    常量输入: EXCEPTION {type(e).__name__}: {e}")

    # 接近0的输入（对于某些指标有意义）
    try:
        close_small = create_test_series([0.001] * 50)
        if has_ohlc:
            result = func(
                close_small * 1.01,
                close_small * 0.99,
                close_small
            )
        else:
            result = func(close_small)
        print(f"    接近0输入: range=[{np.nanmin(result):.6f}, {np.nanmax(result):.6f}]")
    except Exception as e:
        print(f"    接近0输入: EXCEPTION {type(e).__name__}: {e}")


def main():
    print("="*70)
    print("数值稳定性与精度审计测试")
    print("="*70)

    all_issues = []

    # 1. safe_divide 核心测试
    print("\n" + "="*70)
    print("1. safe_divide 函数测试")
    print("="*70)

    test_divide_by_zero("safe_divide", safe_divide, None)
    test_precision("safe_divide", safe_divide, None)

    # 2. RSI 测试
    print("\n" + "="*70)
    print("2. RSI 指标测试")
    print("="*70)

    test_indicator("rsi", rsi)

    # RSI 特殊场景：零波动
    print("\n  [零波动特殊场景]")
    close_zero_vol = create_test_series([100.0] * 30)
    result = rsi(close_zero_vol, 14)
    print(f"    30天零波动RSI: values={result[-5:].tolist()}")
    if np.all(result == 100):
        all_issues.append({
            'factor': 'rsi',
            'issue': '零波动时返回100（应该是中性50或其他）',
            'severity': 'high',
            'trigger': '连续30天价格不变'
        })

    # RSI 除零场景
    print("\n  [RSI除零场景]")
    try:
        close_zero = create_test_series([0.0] * 20)
        result = rsi(close_zero, 14)
        print(f"    全0输入RSI: {result.tolist()[:5]}")
    except Exception as e:
        print(f"    全0输入: EXCEPTION {type(e).__name__}: {e}")
        all_issues.append({
            'factor': 'rsi',
            'issue': f'全0输入抛出异常: {type(e).__name__}',
            'severity': 'high',
            'trigger': '全0输入'
        })

    # 3. WR (威廉指标)
    print("\n" + "="*70)
    print("3. WR 威廉指标测试")
    print("="*70)

    def wr_test(close):
        high = close * 1.05
        low = close * 0.95
        return wr(high, low, close, 14)

    test_indicator("wr", wr_test, has_ohlc=False)

    # WR 除零（高=低）
    print("\n  [WR除零场景: high==low]")
    try:
        constant = create_test_series([100.0] * 20)
        high = constant
        low = constant
        result = wr(high, low, constant, 14)
        print(f"    high==low时WR: {result.tolist()[:5]}")
        if np.all(np.isnan(result[14:])):
            print(f"    正确处理了除零")
    except Exception as e:
        print(f"    EXCEPTION {type(e).__name__}: {e}")
        all_issues.append({
            'factor': 'wr',
            'issue': f'high==low时抛出异常: {type(e).__name__}',
            'severity': 'high',
            'trigger': 'rolling窗口内高==低'
        })

    # 4. KDJ 测试
    print("\n" + "="*70)
    print("4. KDJ 指标测试")
    print("="*70)

    def kdj_test(close):
        high = close * 1.05
        low = close * 0.95
        return kdj(high, low, close)[0]  # Return K only

    test_indicator("kdj", kdj_test, has_ohlc=False)

    # 5. ATR 测试
    print("\n" + "="*70)
    print("5. ATR 指标测试")
    print("="*70)

    def atr_test(close):
        high = close * 1.02
        low = close * 0.98
        return atr(high, low, close, 14)

    test_indicator("atr", atr_test, has_ohlc=False)

    # 6. Volatility 测试
    print("\n" + "="*70)
    print("6. Volatility 波动率测试")
    print("="*70)

    test_indicator("volatility", volatility)

    # 7. MFI 测试
    print("\n" + "="*70)
    print("7. MFI 资金流量指标测试")
    print("="*70)

    def mfi_test(close):
        high = close * 1.02
        low = close * 0.98
        volume = pd.Series(np.random.rand(50) * 1e8)
        return mfi(high, low, close, volume, 14)

    test_indicator("mfi", mfi_test, has_ohlc=False)

    # MFI 除零（volume=0 或 tp不变）
    print("\n  [MFI除零场景]")
    try:
        close_const = create_test_series([100.0] * 30)
        high = close_const * 1.01
        low = close_const * 0.99
        volume_zero = create_test_series([0.0] * 30)
        result = mfi(high, low, close_const, volume_zero, 14)
        print(f"    volume=0时MFI: {result[-5:].tolist()}")
    except Exception as e:
        print(f"    volume=0: EXCEPTION {type(e).__name__}: {e}")

    # 8. Bias 测试
    print("\n" + "="*70)
    print("8. BIAS 乖离率测试")
    print("="*70)

    test_indicator("bias", lambda x: bias(x, 20))

    # Bias 除零（ma=0）
    print("\n  [BIAS除零场景]")
    try:
        close_zero = create_test_series([0.0] * 30)
        result = bias(close_zero, 20)
        print(f"    全0输入BIAS: {result.tolist()[:5]}")
    except Exception as e:
        print(f"    全0输入: EXCEPTION {type(e).__name__}: {e}")

    # 9. ROC 测试
    print("\n" + "="*70)
    print("9. ROC 变动率指标测试")
    print("="*70)

    test_indicator("roc", lambda x: roc(x, 12))

    # 10. ADX 测试
    print("\n" + "="*70)
    print("10. ADX 趋势指标测试")
    print("="*70)

    def adx_test(close):
        high = close * 1.02
        low = close * 0.98
        return adx(high, low, close, 14)

    test_indicator("adx", adx_test, has_ohlc=False)

    # 11. Bollinger Bands 测试
    print("\n" + "="*70)
    print("11. BOLL 布林带测试")
    print("="*70)

    test_indicator("boll", boll)

    # 12. MACD 测试
    print("\n" + "="*70)
    print("12. MACD 测试")
    print("="*70)

    test_indicator("macd", lambda x: macd(x)[0])

    # 13. OBV 测试
    print("\n" + "="*70)
    print("13. OBV 能量潮测试")
    print("="*70)

    def obv_test(close):
        volume = pd.Series(np.random.rand(50) * 1e8)
        return obv(close, volume)

    test_indicator("obv", obv_test, has_ohlc=False)

    # 14. VWMA 测试
    print("\n" + "="*70)
    print("14. VWMA 成交量加权移动平均测试")
    print("="*70)

    def vwma_test(close):
        volume = pd.Series(np.random.rand(50) * 1e8)
        return vwma(close, volume, 20)

    test_indicator("vwma", vwma_test, has_ohlc=False)

    # VWMA 除零（volume=0）
    print("\n  [VWMA除零场景: volume=0]")
    try:
        close_const = create_test_series(np.random.randn(30).cumsum() + 100)
        volume_zero = create_test_series([0.0] * 30)
        result = vwma(close_const, volume_zero, 20)
        print(f"    volume=0时VWMA: {result[-5:].tolist()}")
        if np.all(np.isnan(result[20:])):
            print(f"    正确处理了除零")
    except Exception as e:
        print(f"    volume=0: EXCEPTION {type(e).__name__}: {e}")

    # 15. Parkinson Volatility (from volatility_extended)
    print("\n" + "="*70)
    print("15. Parkinson 波动率测试")
    print("="*70)

    from factors.volatility_extended import ParkinsonVol20Factor

    # 创建测试数据
    class MockDataSource:
        def get_stock_daily(self, symbol, end_date=None, count=250, adjust="qfq"):
            dates = pd.date_range(end=end_date or pd.Timestamp.now(), periods=count)
            close = pd.Series(np.random.randn(count).cumsum() + 100 + count * 0.1, index=dates)
            return pd.DataFrame({
                'open': close * 0.999,
                'high': close * 1.01,
                'low': close * 0.99,
                'close': close,
                'volume': np.random.rand(count) * 1e8
            })

    try:
        factor = ParkinsonVol20Factor.__new__(ParkinsonVol20Factor)
        factor.data_source = MockDataSource()
        result = factor.compute("TEST", count=20)
        print(f"    Parkinson波动率: range=[{result.min():.4f}, {result.max():.4f}]")
    except Exception as e:
        print(f"    Parkinson波动率: EXCEPTION {type(e).__name__}: {e}")

    # 16. Garman-Klass Volatility
    print("\n" + "="*70)
    print("16. Garman-Klass 波动率测试")
    print("="*70)

    from factors.volatility_extended import GarmanKlassVol20Factor

    try:
        factor = GarmanKlassVol20Factor.__new__(GarmanKlassVol20Factor)
        factor.data_source = MockDataSource()
        result = factor.compute("TEST", count=20)
        print(f"    Garman-Klass波动率: range=[{result.min():.4f}, {result.max():.4f}]")
    except Exception as e:
        print(f"    Garman-Klass波动率: EXCEPTION {type(e).__name__}: {e}")

    # 17. Downside Risk
    print("\n" + "="*70)
    print("17. Downside Risk 下行风险测试")
    print("="*70)

    from factors.volatility_extended import DownsideRiskFactor

    try:
        factor = DownsideRiskFactor.__new__(DownsideRiskFactor)
        factor.data_source = MockDataSource()
        result = factor.compute("TEST", count=20)
        print(f"    Downside Risk: range=[{result.min():.4f}, {result.max():.4f}]")
    except Exception as e:
        print(f"    Downside Risk: EXCEPTION {type(e).__name__}: {e}")

    # 18. VaR 95
    print("\n" + "="*70)
    print("18. VaR 95% 在险价值测试")
    print("="*70)

    from factors.volatility_extended import VaR95_20Factor

    try:
        factor = VaR95_20Factor.__new__(VaR95_20Factor)
        factor.data_source = MockDataSource()
        result = factor.compute("TEST", count=20)
        print(f"    VaR 95%: range=[{result.min():.4f}, {result.max():.4f}]")
    except Exception as e:
        print(f"    VaR 95%: EXCEPTION {type(e).__name__}: {e}")

    # 汇总报告
    print("\n" + "="*70)
    print("问题汇总")
    print("="*70)

    if all_issues:
        for i, issue in enumerate(all_issues, 1):
            print(f"\n{i}. 因子: {issue['factor']}")
            print(f"   问题: {issue['issue']}")
            print(f"   严重程度: {issue['severity']}")
            print(f"   触发条件: {issue['trigger']}")
    else:
        print("\n未发现数值稳定性问题")

    return all_issues


if __name__ == "__main__":
    issues = main()