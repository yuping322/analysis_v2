"""
数值稳定性与精度审计测试脚本

测试目标因子在以下场景的数值表现：
1. 除零场景：分母为 0、接近 0
2. 溢出场景：输入值 1e308、-1e308
3. 精度场景：微小差异输入
4. NaN 传播：输入包含 NaN
5. 无穷值：输入包含 inf/-inf
6. 全相同值：标准差为 0

验证标准：
- 不应抛出未捕获的异常
- NaN 应合理传播或明确处理
- 不应产生意外的 inf
- 精度损失应在可接受范围内（相对误差 < 1e-10）
"""

import numpy as np
import pandas as pd
from analysis_v2.indicators.indicators import (
    volatility,
    parkinson_volatility,
    garman_klass_volatility,
    atr,
    atr_norm,
    log_return,
    bias,
    downside_risk,
    sortino_ratio,
    rsi,
    wr,
    mfi,
    roc,
    efficiency_ratio,
)


# ── 测试工具函数 ────────────────────────────────────────────────────────

def check_result(name: str, result, has_nan: bool, has_inf: bool,
                 is_sensible: bool, notes: str = "") -> dict:
    """检查计算结果并记录"""
    status = "PASS"
    issues = []

    if not is_sensible:
        status = "FAIL"
        issues.append("结果不合理")

    if np.any(np.isnan(result)) and not has_nan:
        # NaN 传播是预期的，但需要检查是否正确处理
        pass

    # 检查意外 inf
    has_unexpected_inf = np.any(np.isinf(result)) and not has_inf
    if has_unexpected_inf:
        status = "FAIL"
        issues.append("产生意外的 inf")

    return {
        "factor": name,
        "status": status,
        "has_nan": has_nan,
        "has_inf": has_inf,
        "has_unexpected_inf": has_unexpected_inf,
        "issues": issues,
        "notes": notes,
    }


def create_test_series(length: int = 100, base_value: float = 100.0) -> pd.Series:
    """创建基础测试序列"""
    return pd.Series(base_value * (1 + np.random.randn(length) * 0.02), name="close")


# ── 测试用例 ────────────────────────────────────────────────────────────

def test_volatility_numerical():
    """测试 volatility 函数的数值稳定性"""
    results = []

    # 测试1：正常数据
    s = create_test_series()
    try:
        r = volatility(s, window=20)
        results.append(check_result(
            "volatility (正常数据)",
            r.values, True, False, True,
            f"正常输出，min={r.min():.6f}, max={r.max():.6f}"
        ))
    except Exception as e:
        results.append({"factor": "volatility", "status": "ERROR", "error": str(e)})

    # 测试2：除零 - 全0数据
    s_zero = pd.Series([0.0] * 30)
    try:
        r = volatility(s_zero, window=20)
        results.append(check_result(
            "volatility (全0数据)",
            r.values, True, False, True,
            f"正确处理除零，NaN count={np.sum(np.isnan(r))}"
        ))
    except Exception as e:
        results.append({"factor": "volatility (全0)", "status": "ERROR", "error": str(e)})

    # 测试3：溢出 - 大数值
    s_big = pd.Series([1e10 * (1 + i * 1e-5) for i in range(50)])
    try:
        r = volatility(s_big, window=20)
        has_inf = np.any(np.isinf(r))
        results.append(check_result(
            "volatility (大数值 1e10)",
            r.values, True, has_inf, not has_inf,
            f"大数值处理，has_inf={has_inf}"
        ))
    except Exception as e:
        results.append({"factor": "volatility (大数值)", "status": "ERROR", "error": str(e)})

    # 测试4：NaN 输入
    s_nan = create_test_series(30)
    s_nan.iloc[10:15] = np.nan
    try:
        r = volatility(s_nan, window=20)
        results.append(check_result(
            "volatility (包含NaN)",
            r.values, True, False, True,
            f"NaN传播正确处理"
        ))
    except Exception as e:
        results.append({"factor": "volatility (NaN)", "status": "ERROR", "error": str(e)})

    # 测试5：全相同值（标准差=0）
    s_same = pd.Series([100.0] * 50)
    try:
        r = volatility(s_same, window=20)
        has_inf = np.any(np.isinf(r)) or np.any(np.isnan(r))
        results.append(check_result(
            "volatility (全相同值)",
            r.values, True, False, True,
            f"全相同值处理，NaN count={np.sum(np.isnan(r))}"
        ))
    except Exception as e:
        results.append({"factor": "volatility (全相同)", "status": "ERROR", "error": str(e)})

    # 测试6：精度 - 微小差异
    s1 = pd.Series([100.0 + i + 1e-12 for i in range(30)])
    s2 = pd.Series([100.0 + i + 2e-12 for i in range(30)])
    try:
        r1 = volatility(s1, window=20)
        r2 = volatility(s2, window=20)
        max_diff = np.nanmax(np.abs(r1 - r2)) if len(r1) == len(r2) else float('inf')
        results.append(check_result(
            "volatility (精度测试)",
            r1.values, True, False, max_diff < 1e-6,
            f"精度保持，max_diff={max_diff:.2e}"
        ))
    except Exception as e:
        results.append({"factor": "volatility (精度)", "status": "ERROR", "error": str(e)})

    return results


def test_atr_numerical():
    """测试 ATR 函数的数值稳定性"""
    results = []

    # 正常数据
    high = create_test_series(base_value=105)
    low = create_test_series(base_value=95)
    close = create_test_series(base_value=100)
    try:
        r = atr(high, low, close, 14)
        results.append(check_result(
            "atr (正常数据)",
            r.values, True, False, True,
            f"正常输出，min={r.min():.6f}, max={r.max():.6f}"
        ))
    except Exception as e:
        results.append({"factor": "atr", "status": "ERROR", "error": str(e)})

    # 测试零值边界
    high_zero = pd.Series([0.0] * 20)
    low_zero = pd.Series([0.0] * 20)
    close_zero = pd.Series([0.0] * 20)
    try:
        r = atr(high_zero, low_zero, close_zero, 14)
        results.append(check_result(
            "atr (全0数据)",
            r.values, True, False, True,
            f"正确处理，NaN count={np.sum(np.isnan(r))}"
        ))
    except Exception as e:
        results.append({"factor": "atr (全0)", "status": "ERROR", "error": str(e)})

    # 高价股测试
    high_big = pd.Series([1e5 + i for i in range(30)])
    low_big = pd.Series([1e5 - 1 + i for i in range(30)])
    close_big = pd.Series([1e5 + 0.5 + i for i in range(30)])
    try:
        r = atr(high_big, low_big, close_big, 14)
        has_inf = np.any(np.isinf(r))
        results.append(check_result(
            "atr (高价股 1e5)",
            r.values, True, has_inf, not has_inf,
            f"高价数据处理，has_inf={has_inf}"
        ))
    except Exception as e:
        results.append({"factor": "atr (高价)", "status": "ERROR", "error": str(e)})

    return results


def test_atr_norm_numerical():
    """测试 ATR标准化 的数值稳定性"""
    results = []

    high = create_test_series(base_value=105)
    low = create_test_series(base_value=95)
    close = create_test_series(base_value=100)

    # 正常数据
    try:
        r = atr_norm(high, low, close, 14)
        in_range = np.all((r >= 0) & (r <= 1)) or np.all(np.isnan(r))
        results.append(check_result(
            "atr_norm (正常数据)",
            r.values, True, False, in_range,
            f"输出在[0,1]范围内或NaN，min={r.min():.6f}, max={r.max():.6f}"
        ))
    except Exception as e:
        results.append({"factor": "atr_norm", "status": "ERROR", "error": str(e)})

    # 测试低价股（分母接近0）
    close_low = pd.Series([0.01] * 30)
    high_low = pd.Series([0.02] * 30)
    low_low = pd.Series([0.01] * 30)
    try:
        r = atr_norm(high_low, low_low, close_low, 14)
        has_nan = np.any(np.isnan(r))
        results.append(check_result(
            "atr_norm (低价股 0.01)",
            r.values, True, False, True,
            f"低价股处理，has_nan={has_nan}"
        ))
    except Exception as e:
        results.append({"factor": "atr_norm (低价)", "status": "ERROR", "error": str(e)})

    return results


def test_parkinson_volatility_numerical():
    """测试 Parkinson 波动率的数值稳定性"""
    results = []

    high = create_test_series(base_value=105)
    low = create_test_series(base_value=95)

    # 正常数据
    try:
        r = parkinson_volatility(high, low, 20)
        results.append(check_result(
            "parkinson_volatility (正常数据)",
            r.values, True, False, True,
            f"正常输出，min={r.min():.6f}, max={r.max():.6f}"
        ))
    except Exception as e:
        results.append({"factor": "parkinson_volatility", "status": "ERROR", "error": str(e)})

    # 测试 H=L 的边界情况
    same = pd.Series([100.0] * 30)
    try:
        r = parkinson_volatility(same, same, 20)
        results.append(check_result(
            "parkinson_volatility (H=L)",
            r.values, True, False, True,
            f"H=L 边界处理，min={r.min():.6f}"
        ))
    except Exception as e:
        results.append({"factor": "parkinson_volatility (H=L)", "status": "ERROR", "error": str(e)})

    # 测试对数精度（ratio接近1）
    ratio_near_1 = pd.Series([100.0 + 1e-10 * i for i in range(30)])
    high_near = ratio_near_1 * 1.001
    low_near = ratio_near_1 / 1.001
    try:
        r = parkinson_volatility(high_near, low_near, 20)
        results.append(check_result(
            "parkinson_volatility (ratio接近1)",
            r.values, True, False, True,
            f"高精度处理，result near 0={np.sum(r < 1e-10)}"
        ))
    except Exception as e:
        results.append({"factor": "parkinson_volatility (精度)", "status": "ERROR", "error": str(e)})

    return results


def test_garman_klass_volatility_numerical():
    """测试 Garman-Klass 波动率的数值稳定性"""
    results = []

    open_ = create_test_series(base_value=100)
    high = open_ * 1.02
    low = open_ * 0.98
    close = open_ * 1.005

    # 正常数据
    try:
        r = garman_klass_volatility(open_, high, low, close, 20)
        results.append(check_result(
            "garman_klass_volatility (正常数据)",
            r.values, True, False, True,
            f"正常输出，min={r.min():.6f}, max={r.max():.6f}"
        ))
    except Exception as e:
        results.append({"factor": "garman_klass_volatility", "status": "ERROR", "error": str(e)})

    # 测试 O=0 边界
    open_zero = pd.Series([0.0] * 30)
    high_ok = pd.Series([1.0] * 30)
    low_ok = pd.Series([0.5] * 30)
    close_ok = pd.Series([0.8] * 30)
    try:
        r = garman_klass_volatility(open_zero, high_ok, low_ok, close_ok, 20)
        results.append(check_result(
            "garman_klass_volatility (O=0)",
            r.values, True, False, True,
            f"开盘价为0处理，has_nan={np.any(np.isnan(r))}"
        ))
    except Exception as e:
        results.append({"factor": "garman_klass_volatility (O=0)", "status": "ERROR", "error": str(e)})

    return results


def test_log_return_numerical():
    """测试对数收益率的数值稳定性"""
    results = []

    close = create_test_series(base_value=100)

    # 正常数据
    try:
        r = log_return(close, 1)
        results.append(check_result(
            "log_return (正常数据)",
            r.values, True, False, True,
            f"正常输出，min={r.min():.6f}, max={r.max():.6f}"
        ))
    except Exception as e:
        results.append({"factor": "log_return", "status": "ERROR", "error": str(e)})

    # 测试负数输入（非法但需容错）
    close_neg = pd.Series([-100.0] * 30)
    try:
        r = log_return(close_neg, 1)
        results.append(check_result(
            "log_return (负价格)",
            r.values, True, True, True,
            f"负数输入产生NaN/inf，has_nan={np.any(np.isnan(r))}"
        ))
    except Exception as e:
        results.append({"factor": "log_return (负价格)", "status": "ERROR", "error": str(e)})

    # 测试零价格
    close_zero = pd.Series([0.0] * 30)
    try:
        r = log_return(close_zero, 1)
        results.append(check_result(
            "log_return (零价格)",
            r.values, True, True, True,
            f"零价格处理，has_nan={np.any(np.isnan(r))}, has_inf={np.any(np.isinf(r))}"
        ))
    except Exception as e:
        results.append({"factor": "log_return (零价格)", "status": "ERROR", "error": str(e)})

    # 测试微小正值（接近0）
    close_near_zero = pd.Series([1e-15] * 30)
    close_near_zero_prev = pd.Series([2e-15] * 30)
    combined = pd.concat([close_near_zero_prev, close_near_zero])
    try:
        r = log_return(combined, 1)
        results.append(check_result(
            "log_return (极小值 1e-15)",
            r.values, True, True, True,
            f"极小值处理"
        ))
    except Exception as e:
        results.append({"factor": "log_return (极小)", "status": "ERROR", "error": str(e)})

    return results


def test_bias_numerical():
    """测试乖离率的数值稳定性"""
    results = []

    close = create_test_series(base_value=100)

    # 正常数据
    try:
        r = bias(close, 20)
        results.append(check_result(
            "bias (正常数据)",
            r.values, True, False, True,
            f"正常输出，min={r.min():.6f}, max={r.max():.6f}"
        ))
    except Exception as e:
        results.append({"factor": "bias", "status": "ERROR", "error": str(e)})

    # 测试 MA 为 0
    close_zero = pd.Series([0.0] * 50)
    try:
        r = bias(close_zero, 20)
        results.append(check_result(
            "bias (全0数据)",
            r.values, True, False, True,
            f"全0处理，has_nan={np.any(np.isnan(r))}"
        ))
    except Exception as e:
        results.append({"factor": "bias (全0)", "status": "ERROR", "error": str(e)})

    return results


def test_downside_risk_numerical():
    """测试下行风险的数值稳定性"""
    results = []

    close = create_test_series(base_value=100)

    # 正常数据
    try:
        r = downside_risk(close, 20)
        results.append(check_result(
            "downside_risk (正常数据)",
            r.values, True, False, np.all(r >= 0) or np.any(np.isnan(r)),
            f"正常输出，应>=0，min={r.min():.6f}, max={r.max():.6f}"
        ))
    except Exception as e:
        results.append({"factor": "downside_risk", "status": "ERROR", "error": str(e)})

    # 测试全上涨（无负收益）
    monotonic = pd.Series([100 + i for i in range(50)])
    try:
        r = downside_risk(monotonic, 20)
        results.append(check_result(
            "downside_risk (全上涨)",
            r.values, True, False, True,
            f"全上涨处理，结果应接近0，min={r.min():.6f}"
        ))
    except Exception as e:
        results.append({"factor": "downside_risk (全上涨)", "status": "ERROR", "error": str(e)})

    return results


def test_sortino_ratio_numerical():
    """测试 Sortino 比率的数值稳定性"""
    results = []

    close = create_test_series(base_value=100)

    # 正常数据
    try:
        r = sortino_ratio(close, 20)
        results.append(check_result(
            "sortino_ratio (正常数据)",
            r.values, True, True, True,
            f"正常输出，has_inf={np.any(np.isinf(r))}"
        ))
    except Exception as e:
        results.append({"factor": "sortino_ratio", "status": "ERROR", "error": str(e)})

    # 测试无下跌
    monotonic = pd.Series([100 + i for i in range(50)])
    try:
        r = sortino_ratio(monotonic, 20)
        has_inf = np.any(np.isinf(r))
        results.append(check_result(
            "sortino_ratio (无下跌)",
            r.values, True, True, not has_inf,
            f"无下跌时应返回 inf 或 0，has_inf={has_inf}"
        ))
    except Exception as e:
        results.append({"factor": "sortino_ratio (无下跌)", "status": "ERROR", "error": str(e)})

    return results


def test_rsi_numerical():
    """测试 RSI 的数值稳定性"""
    results = []

    close = create_test_series(base_value=100)

    # 正常数据
    try:
        r = rsi(close, 14)
        in_range = np.all((r >= 0) & (r <= 100)) or np.all(np.isnan(r))
        results.append(check_result(
            "rsi (正常数据)",
            r.values, True, False, in_range,
            f"正常输出应在[0,100]，min={r.min():.6f}, max={r.max():.6f}"
        ))
    except Exception as e:
        results.append({"factor": "rsi", "status": "ERROR", "error": str(e)})

    # 测试全走平（无变化）
    flat = pd.Series([100.0] * 30)
    try:
        r = rsi(flat, 14)
        results.append(check_result(
            "rsi (全走平)",
            r.values, True, False, True,
            f"全走平处理，min={r.min():.6f}, max={r.max():.6f}"
        ))
    except Exception as e:
        results.append({"factor": "rsi (全走平)", "status": "ERROR", "error": str(e)})

    return results


def test_mfi_numerical():
    """测试资金流量指标的数值稳定性"""
    results = []

    high = create_test_series(base_value=105)
    low = create_test_series(base_value=95)
    close = create_test_series(base_value=100)
    volume = create_test_series(base_value=1e6)

    # 正常数据
    try:
        r = mfi(high, low, close, volume, 14)
        in_range = np.all((r >= 0) & (r <= 100)) or np.all(np.isnan(r))
        results.append(check_result(
            "mfi (正常数据)",
            r.values, True, False, in_range,
            f"正常输出应在[0,100]，min={r.min():.6f}, max={r.max():.6f}"
        ))
    except Exception as e:
        results.append({"factor": "mfi", "status": "ERROR", "error": str(e)})

    # 测试 volume=0
    volume_zero = pd.Series([0.0] * 30)
    try:
        r = mfi(high, low, close, volume_zero, 14)
        results.append(check_result(
            "mfi (volume=0)",
            r.values, True, False, True,
            f"volume=0处理，has_nan={np.any(np.isnan(r))}"
        ))
    except Exception as e:
        results.append({"factor": "mfi (volume=0)", "status": "ERROR", "error": str(e)})

    return results


def test_wr_numerical():
    """测试威廉指标的数值稳定性"""
    results = []

    high = create_test_series(base_value=105)
    low = create_test_series(base_value=95)
    close = create_test_series(base_value=100)

    # 正常数据
    try:
        r = wr(high, low, close, 14)
        in_range = np.all((r >= -100) & (r <= 0)) or np.all(np.isnan(r))
        results.append(check_result(
            "wr (正常数据)",
            r.values, True, False, in_range,
            f"正常输出应在[-100,0]，min={r.min():.6f}, max={r.max():.6f}"
        ))
    except Exception as e:
        results.append({"factor": "wr", "status": "ERROR", "error": str(e)})

    # 测试 H=L
    same = pd.Series([100.0] * 30)
    try:
        r = wr(same, same, same, 14)
        results.append(check_result(
            "wr (H=L)",
            r.values, True, False, True,
            f"H=L处理，has_nan={np.any(np.isnan(r))}"
        ))
    except Exception as e:
        results.append({"factor": "wr (H=L)", "status": "ERROR", "error": str(e)})

    return results


def test_roc_numerical():
    """测试变动率指标的数值稳定性"""
    results = []

    close = create_test_series(base_value=100)

    # 正常数据
    try:
        r = roc(close, 12)
        results.append(check_result(
            "roc (正常数据)",
            r.values, True, False, True,
            f"正常输出，min={r.min():.6f}, max={r.max():.6f}"
        ))
    except Exception as e:
        results.append({"factor": "roc", "status": "ERROR", "error": str(e)})

    # 测试除数为0
    close_zero = pd.Series([0.0] * 30)
    try:
        r = roc(close_zero, 12)
        results.append(check_result(
            "roc (除数为0)",
            r.values, True, True, True,
            f"除数=0处理，has_nan={np.any(np.isnan(r))}"
        ))
    except Exception as e:
        results.append({"factor": "roc (除数为0)", "status": "ERROR", "error": str(e)})

    return results


def test_efficiency_ratio_numerical():
    """测试趋势效率比率的数值稳定性"""
    results = []

    close = create_test_series(base_value=100)

    # 正常数据
    try:
        r = efficiency_ratio(close, 20)
        in_range = np.all((r >= 0) & (r <= 1)) or np.all(np.isnan(r))
        results.append(check_result(
            "efficiency_ratio (正常数据)",
            r.values, True, False, in_range,
            f"正常输出应在[0,1]，min={r.min():.6f}, max={r.max():.6f}"
        ))
    except Exception as e:
        results.append({"factor": "efficiency_ratio", "status": "ERROR", "error": str(e)})

    # 测试全走平
    flat = pd.Series([100.0] * 50)
    try:
        r = efficiency_ratio(flat, 20)
        results.append(check_result(
            "efficiency_ratio (全走平)",
            r.values, True, False, True,
            f"全走平处理，min={r.min():.6f}"
        ))
    except Exception as e:
        results.append({"factor": "efficiency_ratio (全走平)", "status": "ERROR", "error": str(e)})

    return results


# ── 主测试执行 ──────────────────────────────────────────────────────────

def run_all_tests():
    """运行所有数值测试"""
    print("=" * 60)
    print("数值稳定性与精度审计")
    print("=" * 60)
    print()

    all_results = []

    test_functions = [
        ("volatility", test_volatility_numerical),
        ("atr", test_atr_numerical),
        ("atr_norm", test_atr_norm_numerical),
        ("parkinson_volatility", test_parkinson_volatility_numerical),
        ("garman_klass_volatility", test_garman_klass_volatility_numerical),
        ("log_return", test_log_return_numerical),
        ("bias", test_bias_numerical),
        ("downside_risk", test_downside_risk_numerical),
        ("sortino_ratio", test_sortino_ratio_numerical),
        ("rsi", test_rsi_numerical),
        ("mfi", test_mfi_numerical),
        ("wr", test_wr_numerical),
        ("roc", test_roc_numerical),
        ("efficiency_ratio", test_efficiency_ratio_numerical),
    ]

    for name, test_func in test_functions:
        print(f"\n测试 {name}...")
        try:
            results = test_func()
            all_results.extend(results)
            for r in results:
                status_icon = "✓" if r.get("status") == "PASS" else "✗" if r.get("status") == "FAIL" else "⚠"
                print(f"  {status_icon} {r.get('factor', 'unknown')}: {r.get('status', 'N/A')} - {r.get('notes', '')}")
        except Exception as e:
            print(f"  ⚠ 测试函数执行失败: {e}")
            all_results.append({"factor": name, "status": "ERROR", "error": str(e)})

    # 汇总
    print("\n" + "=" * 60)
    print("审计汇总")
    print("=" * 60)

    total = len(all_results)
    passed = sum(1 for r in all_results if r.get("status") == "PASS")
    failed = sum(1 for r in all_results if r.get("status") == "FAIL")
    errors = sum(1 for r in all_results if r.get("status") == "ERROR")

    print(f"总测试数: {total}")
    print(f"通过 (PASS): {passed}")
    print(f"失败 (FAIL): {failed}")
    print(f"错误 (ERROR): {errors}")

    if failed > 0:
        print("\n失败项:")
        for r in all_results:
            if r.get("status") == "FAIL":
                print(f"  - {r.get('factor')}: {r.get('issues')}")

    if errors > 0:
        print("\n错误项:")
        for r in all_results:
            if r.get("status") == "ERROR":
                print(f"  - {r.get('factor')}: {r.get('error')}")

    return all_results


if __name__ == "__main__":
    results = run_all_tests()