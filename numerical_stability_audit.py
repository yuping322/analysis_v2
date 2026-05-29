"""
数值稳定性与精度审计测试

发现因子计算中的数值不稳定、精度丢失、除零、溢出等问题。
"""

import numpy as np
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 添加路径
import sys
sys.path.insert(0, '/sessions/funny-keen-cerf/mnt/analysis_v2')

from analysis_v2.indicators.indicators import (
    ma, ema, wma, macd, boll, boll_width, rsi, atr,
    volatility, stoch, cci, adx, wr as willr,
    obv, vwap, cmf, mfi, roc, momentum, efficiency_ratio,
    parkinson_volatility, garman_klass_volatility, 
    downside_risk, var_95, sortino_ratio, kama,
    variance, skewness, kurtosis, dmi
)
from analysis_v2.core.utils import safe_divide

# 测试结果收集
results = []

def test_case(name, func, inputs, expected_behavior, description=""):
    """执行单个测试用例"""
    try:
        result = func(*inputs)
        issues = []
        
        # 检查 NaN 输入
        has_nan_input = any(
            isinstance(inp, (np.ndarray, pd.Series)) and np.any(np.isnan(inp))
            for inp in inputs if inp is not None and hasattr(inp, '__iter__')
        )
        
        # 检查 inf 产生
        if isinstance(result, (np.ndarray, pd.Series)):
            inf_count = np.sum(np.isinf(result))
            if inf_count > 0:
                issues.append(f"产生 inf 值: {inf_count} 个")
        
        # 检查异常 NaN
        if isinstance(result, (np.ndarray, pd.Series)):
            nan_count = np.sum(np.isnan(result))
            total = result.size
            if nan_count > total * 0.9 and not has_nan_input:
                issues.append(f"NaN 比例过高: {nan_count}/{total}")
        
        status = "PASS" if len(issues) == 0 else "WARN"
        
        results.append({
            "name": name,
            "status": status,
            "issues": issues,
            "description": description,
            "result_type": str(type(result).__name__),
        })
        
        print(f"{status}: {name}")
        if issues:
            for issue in issues:
                print(f"  -> {issue}")
                
    except Exception as e:
        results.append({
            "name": name,
            "status": "FAIL",
            "issues": [f"异常: {type(e).__name__}: {str(e)}"],
            "description": description,
        })
        print(f"FAIL: {name} - {type(e).__name__}: {str(e)[:80]}")


def run_numerical_tests():
    """运行数值稳定性测试"""
    print("=" * 60)
    print("数值稳定性与精度审计")
    print(f"执行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    # 1. ATR 测试
    print("\n--- ATR 测试 ---")
    
    high = pd.Series([100.0] * 100)
    low = pd.Series([99.0] * 100)
    close = pd.Series([99.5] * 100)
    
    test_case("atr_basic", atr, (high, low, close, 14), "正常计算", "基础 ATR")
    
    # 除零场景
    high_zero = pd.Series([100.0] * 100)
    high_zero.iloc[0] = 0.0
    test_case("atr_zero_high", atr, (high_zero, low, close, 14), "应处理零值", "High 包含零值")
    
    # 极小值
    tiny = pd.Series([1e-300] * 100)
    test_case("atr_tiny", atr, (tiny, tiny * 0.9, tiny * 0.95, 14), "应处理极小值", "极小数值")
    
    # 2. 波动率测试
    print("\n--- 波动率测试 ---")
    
    close = pd.Series(np.linspace(1, 100, 100))
    
    test_case("volatility_basic", volatility, (close, 20, True), "正常计算", "基础波动率")
    
    # 全相同值
    constant = pd.Series([100.0] * 100)
    test_case("volatility_constant", volatility, (constant, 20, True), "应返回零或NaN", "常数输入")
    
    # 溢出
    overflow = pd.Series([1e300] * 100)
    test_case("volatility_overflow", volatility, (overflow, 20, True), "应处理溢出", "溢出数值")
    
    # NaN
    nan_series = close.copy()
    nan_series.iloc[50:70] = np.nan
    test_case("volatility_with_nan", volatility, (nan_series, 20, True), "应传播NaN", "包含NaN")
    
    # 3. 布林带测试
    print("\n--- 布林带测试 ---")
    
    test_case("boll_basic", boll, (close, 20, 2.0), "正常计算", "基础布林带")
    test_case("boll_tiny", boll, (pd.Series([1e-10] * 100), 20, 2.0), "应处理极小值", "极小值")
    
    zero_series = pd.Series([100.0] * 100)
    zero_series.iloc[0] = 0.0
    test_case("boll_zero", boll, (zero_series, 20, 2.0), "应处理零值", "零值输入")
    
    # 4. RSI 测试
    print("\n--- RSI 测试 ---")
    
    test_case("rsi_basic", rsi, (close, 14), "正常计算", "基础 RSI")
    test_case("rsi_all_up", rsi, (pd.Series(np.linspace(1, 100, 100)), 14), "应返回合理值", "全上升")
    test_case("rsi_all_down", rsi, (pd.Series(np.linspace(100, 1, 100)), 14), "应返回合理值", "全下降")
    test_case("rsi_constant", rsi, (constant, 14), "应返回NaN或50", "常数输入")
    
    # 5. MACD 测试
    print("\n--- MACD 测试 ---")
    
    test_case("macd_basic", macd, (close, 12, 26, 9), "正常计算", "基础 MACD")
    test_case("macd_negative", macd, (pd.Series([-i for i in range(1, 101)]), 12, 26, 9), "应处理负值", "负值输入")
    test_case("macd_zero", macd, (pd.Series([0.0] * 100), 12, 26, 9), "应处理零值", "零值输入")
    
    # 6. 移动平均测试
    print("\n--- 移动平均测试 ---")
    
    test_case("ma_basic", ma, (close, 20), "正常计算", "基础MA")
    
    inf_series = close.copy()
    inf_series.iloc[50] = np.inf
    test_case("ma_with_inf", ma, (inf_series, 20), "应处理inf", "包含inf")
    
    # 负数
    test_case("ma_negative", ma, (pd.Series([-i for i in range(1, 101)]), 20), "应处理负数", "负数输入")
    
    # 7. WMA 测试
    print("\n--- WMA 测试 ---")
    
    test_case("wma_basic", wma, (close, 20), "正常计算", "基础WMA")
    
    inf_wma = close.copy()
    inf_wma.iloc[30] = np.inf
    test_case("wma_with_inf", wma, (inf_wma, 20), "应处理inf", "包含inf")
    
    # 8. Safe Divide 测试
    print("\n--- Safe Divide 测试 ---")
    
    a = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    b_zero = pd.Series([0.0, 1.0, 0.0, 2.0, 0.0])
    
    test_case("safe_divide_zero", lambda: safe_divide(a, b_zero), (), "应用fill_value", "除数为零")
    
    near_zero = pd.Series([1e-15, 1e-12, 1.0, 1e-15, 1.0])
    test_case("safe_divide_near_zero", lambda: safe_divide(a, near_zero), (), "应处理近零值", "近零除数")
    
    # 9. 收益率测试
    print("\n--- 收益率测试 ---")
    
    prices = pd.Series([100.0, 102.0, 98.0, 101.0, 0.0, 105.0])
    simple_return = prices.pct_change(fill_method=None)
    test_case("pct_change_zero", lambda: prices.pct_change(fill_method=None), (), "应处理零值", "零值价格")
    
    # 10. Stochastic 测试
    print("\n--- Stochastic 测试 ---")
    
    np.random.seed(42)
    high_stoch = pd.Series(np.random.randn(100) + 100)
    low_stoch = pd.Series(np.random.randn(100) + 90)
    close_stoch = pd.Series(np.random.randn(100) + 95)
    
    test_case("stoch_basic", stoch, (high_stoch, low_stoch, close_stoch, 14, 3, 3), "正常计算", "基础Stochastic")
    
    flat = pd.Series([100.0] * 100)
    test_case("stoch_flat", stoch, (flat, flat, flat, 14, 3, 3), "应处理平坦数据", "High=Low=Close")
    
    # 11. CCI 测试
    print("\n--- CCI 测试 ---")
    
    test_case("cci_basic", cci, (high_stoch, low_stoch, close_stoch, 20), "正常计算", "基础CCI")
    test_case("cci_constant", cci, (flat, flat, flat, 20), "应处理常数", "常数输入")
    
    # 12. ADX 测试
    print("\n--- ADX 测试 ---")
    
    test_case("adx_basic", adx, (high_stoch, low_stoch, close_stoch, 14), "正常计算", "基础ADX")
    
    # 13. OBV 测试
    print("\n--- OBV 测试 ---")
    
    obv_close = pd.Series([100, 102, 101, 103, 102, 105, 104, 106])
    obv_volume = pd.Series([1000, 1500, 800, 1200, 900, 1100, 700, 1300])
    
    test_case("obv_basic", obv, (obv_close, obv_volume), "正常计算", "基础OBV")
    
    # 14. MFI 测试
    print("\n--- MFI 测试 ---")
    
    mfi_close = pd.Series(np.random.randn(100) * 10 + 100)
    mfi_high = mfi_close + 2
    mfi_low = mfi_close - 2
    mfi_volume = pd.Series(np.abs(np.random.randn(100)) * 1000)
    
    test_case("mfi_basic", mfi, (mfi_close, mfi_high, mfi_low, mfi_volume, 14), "正常计算", "基础MFI")
    
    # 15. ROC 测试
    print("\n--- ROC 测试 ---")
    
    test_case("roc_basic", roc, (close, 12), "正常计算", "基础ROC")
    test_case("roc_constant", roc, (constant, 12), "应返回零或NaN", "常数输入")
    
    # 16. Momentum 测试
    print("\n--- Momentum 测试 ---")
    
    test_case("momentum_basic", momentum, (close, 10), "正常计算", "基础Momentum")
    
    # 17. Efficiency Ratio 测试
    print("\n--- Efficiency Ratio 测试 ---")
    
    test_case("efficiency_ratio_basic", efficiency_ratio, (close, 20), "正常计算", "基础ER")
    test_case("efficiency_ratio_constant", efficiency_ratio, (constant, 20), "应返回NaN或零", "常数输入")
    
    # 18. Variance 测试
    print("\n--- Variance 测试 ---")
    
    test_case("variance_basic", variance, (close, 20, True), "正常计算", "基础Variance")
    test_case("variance_constant", variance, (constant, 20, True), "应返回零或NaN", "常数输入")
    
    # 19. Skewness 测试
    print("\n--- Skewness 测试 ---")
    
    test_case("skewness_basic", skewness, (close, 20), "正常计算", "基础Skewness")
    test_case("skewness_constant", skewness, (constant, 20), "应返回零或NaN", "常数输入")
    
    # 20. Kurtosis 测试
    print("\n--- Kurtosis 测试 ---")
    
    test_case("kurtosis_basic", kurtosis, (close, 20), "正常计算", "基础Kurtosis")
    test_case("kurtosis_constant", kurtosis, (constant, 20), "应返回零或NaN", "常数输入")
    
    # 21. Sortino Ratio 测试
    print("\n--- Sortino Ratio 测试 ---")
    
    test_case("sortino_ratio_basic", sortino_ratio, (close, 20), "正常计算", "基础Sortino")
    
    # 22. KAMA 测试
    print("\n--- KAMA 测试 ---")
    
    test_case("kama_basic", kama, (close, 20), "正常计算", "基础KAMA")
    
    # 23. Downside Risk 测试
    print("\n--- Downside Risk 测试 ---")
    
    test_case("downside_risk_basic", downside_risk, (close, 20), "正常计算", "基础DownsideRisk")
    
    # 24. VaR 测试
    print("\n--- VaR 测试 ---")
    
    test_case("var_95_basic", var_95, (close, 20), "正常计算", "基础VaR")
    
    # 25. DMI 测试
    print("\n--- DMI 测试 ---")
    
    test_case("dmi_basic", dmi, (high_stoch, low_stoch, close_stoch, 14), "正常计算", "基础DMI")
    
    # 26. CMF 测试
    print("\n--- CMF 测试 ---")
    
    cmf_high = pd.Series(np.random.randn(100) + 100)
    cmf_low = pd.Series(np.random.randn(100) + 90)
    cmf_close = pd.Series(np.random.randn(100) + 95)
    cmf_volume = pd.Series(np.abs(np.random.randn(100)) * 1000)
    
    test_case("cmf_basic", cmf, (cmf_high, cmf_low, cmf_close, cmf_volume, 20), "正常计算", "基础CMF")
    
    # 27. VWMA 测试
    print("\n--- VWMA 测试 ---")
    
    from analysis_v2.indicators.indicators import vwma
    test_case("vwma_basic", vwma, (close, cmf_volume, 20), "正常计算", "基础VWMA")
    
    # 28. 滚动窗口边界测试
    print("\n--- 滚动窗口边界测试 ---")
    
    short_series = pd.Series([1, 2, 3])
    test_case("ma_short", ma, (short_series, 20), "应返回全NaN", "窗口大于序列")
    test_case("volatility_short", volatility, (short_series, 20, True), "应返回全NaN", "窗口大于序列")
    
    # 29. 精度测试
    print("\n--- 精度测试 ---")
    
    close1 = pd.Series([1.0000000001] * 100)
    close2 = pd.Series([1.0000000002] * 100)
    
    vol1 = volatility(close1, 20, True)
    vol2 = volatility(close2, 20, True)
    
    if not vol1.isna().all() and not vol2.isna().all():
        try:
            diff = abs(float(vol1.iloc[-1]) - float(vol2.iloc[-1]))
            print(f"  精度差异: {diff:.2e}")
        except:
            pass
    
    # 30. 综合极端值测试
    print("\n--- 极端值测试 ---")
    
    extreme_pos = pd.Series([1e308] * 100)
    test_case("volatility_extreme_pos", volatility, (extreme_pos, 20, True), "应处理极端正值", "极端正值")
    
    extreme_neg = pd.Series([1e-308] * 100)
    test_case("volatility_extreme_neg", volatility, (extreme_neg, 20, True), "应处理极端负值", "极端负值")
    
    mixed_inf = pd.Series([1.0] * 50 + [np.inf] * 25 + [-np.inf] * 25)
    test_case("volatility_mixed_inf", volatility, (mixed_inf, 20, True), "应处理混合inf", "混合inf")
    
    # 总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    
    pass_count = sum(1 for r in results if r["status"] == "PASS")
    warn_count = sum(1 for r in results if r["status"] == "WARN")
    fail_count = sum(1 for r in results if r["status"] == "FAIL")
    
    print(f"总计: {len(results)}")
    print(f"通过: {pass_count}")
    print(f"警告: {warn_count}")
    print(f"失败: {fail_count}")
    
    if warn_count > 0:
        print("\n警告项:")
        for r in results:
            if r["status"] == "WARN":
                print(f"  - {r['name']}: {', '.join(r['issues'])}")
    
    if fail_count > 0:
        print("\n失败项:")
        for r in results:
            if r["status"] == "FAIL":
                print(f"  - {r['name']}: {', '.join(r['issues'])}")
    
    return results


if __name__ == "__main__":
    results = run_numerical_tests()
    
    # 生成报告
    report = f"""# 数值稳定性与精度审计报告

执行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## 审计概要

| 指标 | 数量 |
|------|------|
| 总测试数 | {len(results)} |
| 通过 | {pass_count} |
| 警告 | {warn_count} |
| 失败 | {fail_count} |

## 测试结果详情

"""
    
    for r in results:
        status_icon = "✅" if r["status"] == "PASS" else ("⚠️" if r["status"] == "WARN" else "❌")
        report += f"\n### {status_icon} {r['name']}\n"
        report += f"- 状态: {r['status']}\n"
        report += f"- 描述: {r.get('description', '')}\n"
        if r['issues']:
            report += f"- 问题: {', '.join(r['issues'])}\n"
    
    # 保存报告
    with open('/sessions/funny-keen-cerf/mnt/analysis_v2/numerical_audit_report.md', 'w') as f:
        f.write(report)
    
    print("\n报告已保存到 numerical_audit_report.md")
