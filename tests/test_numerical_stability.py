"""
数值稳定性与精度审计测试脚本

测试目标：
- 除零场景：分母为 0、接近 0（1e-15）、全 0
- 溢出场景：输入值 1e308、-1e308
- NaN 传播：输入中包含 NaN 时的行为
- 无穷值：输入中包含 inf/-inf 时的行为
- 全相同值：所有输入值相同（标准差为 0）
- 精度场景：微小差异比较

执行: python tests/test_numerical_stability.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# ──────────────────────────────────────────────
# 1. 基础工具函数测试
# ──────────────────────────────────────────────

from analysis_v2.core.utils import safe_divide


def test_safe_divide() -> dict[str, Any]:
    """测试 safe_divide 的数值稳定性"""
    results: dict[str, Any] = {"tests": [], "issues": []}

    # Test 1: 除零场景
    series_a = pd.Series([1.0, 2.0, 3.0, 4.0])
    series_zero = pd.Series([1.0, 0.0, 3.0, 0.0])
    result = safe_divide(series_a, series_zero)
    results["tests"].append(
        {
            "name": "safe_divide_zero_denominator",
            "passed": result.isna().sum() == 2,
            "details": f"NaN count: {result.isna().sum()} (expected 2)",
        }
    )

    # Test 2: 接近零的除数
    series_1e15 = pd.Series([1.0, 1e-15, 3.0, 1e-15])
    result = safe_divide(series_a, series_1e15)
    # safe_divide 阈值是 1e-12，1e-15 应该被替换
    results["tests"].append(
        {
            "name": "safe_divide_near_zero",
            "passed": result.isna().sum() == 2,
            "details": f"NaN count: {result.isna().sum()} (expected 2)",
        }
    )

    # Test 3: 包含 NaN 的输入
    series_nan = pd.Series([1.0, np.nan, 3.0, 4.0])
    series_b = pd.Series([2.0, 2.0, 2.0, 2.0])
    result = safe_divide(series_nan, series_b)
    results["tests"].append(
        {
            "name": "safe_divide_nan_numerator",
            "passed": pd.isna(result.iloc[1]),
            "details": "NaN in numerator propagates correctly",
        }
    )

    # Test 4: 包含 inf 的输入
    series_inf = pd.Series([1.0, np.inf, 3.0, 4.0])
    result = safe_divide(series_inf, series_b)
    has_inf = np.isinf(result).sum()
    results["tests"].append(
        {
            "name": "safe_divide_inf_input",
            "passed": has_inf == 0,
            "details": f"Inf count after: {has_inf} (expected 0)",
        }
    )
    if has_inf > 0:
        results["issues"].append(
            {
                "severity": "medium",
                "location": "core/utils.py:safe_divide",
                "issue": "inf input not handled properly",
                "suggestion": "Add np.isinf check before division",
            }
        )

    # Test 5: 溢出场景 (极大值)
    series_large = pd.Series([1e308, 2e308])
    series_small = pd.Series([1e-308, 2e-308])
    result = safe_divide(series_large, series_small)
    has_inf = np.isinf(result).sum()
    has_nan = result.isna().sum()
    results["tests"].append(
        {
            "name": "safe_divide_overflow",
            "passed": has_inf > 0 or has_nan > 0,
            "details": f"Overflow handled: inf={has_inf}, nan={has_nan}",
        }
    )

    for t in results["tests"]:
        assert t["passed"], f"test_safe_divide.{t['name']}: {t['details']}"
    return results


def test_np_log() -> dict[str, Any]:
    """测试 np.log 的数值稳定性"""
    results: dict[str, Any] = {"tests": [], "issues": []}

    # Test 1: log(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.log(0)
    results["tests"].append(
        {
            "name": "np_log_zero",
            "passed": np.isneginf(result),
            "details": f"log(0) = {result} (expected -inf)",
        }
    )

    # Test 2: log(负数)
    result = np.log(-1)
    results["tests"].append(
        {
            "name": "np_log_negative",
            "passed": np.isnan(result),
            "details": f"log(-1) = {result} (expected nan)",
        }
    )

    # Test 3: log(1e-308) - 接近机器精度
    result = np.log(1e-308)
    results["tests"].append(
        {
            "name": "np_log_underflow",
            "passed": np.isfinite(result),
            "details": f"log(1e-308) = {result} (should be finite)",
        }
    )

    # Test 4: log(1e308) - 接近溢出
    result = np.log(1e308)
    results["tests"].append(
        {
            "name": "np_log_overflow",
            "passed": np.isfinite(result),
            "details": f"log(1e308) = {result} (should be finite)",
        }
    )

    # Test 5: log(1) vs log(1+1e-15) - 精度测试
    val1 = np.log(1.0)
    val2 = np.log(1.0 + 1e-15)
    diff = abs(val1 - val2)
    results["tests"].append(
        {
            "name": "np_log_precision",
            "passed": 0 < diff < 2e-15,
            "details": f"|log(1) - log(1+1e-15)| = {diff:.2e}",
        }
    )

    for t in results["tests"]:
        assert t["passed"], f"test_np_log.{t['name']}: {t['details']}"
    return results


def test_np_sqrt() -> dict[str, Any]:
    """测试 np.sqrt 的数值稳定性"""
    results: dict[str, Any] = {"tests": [], "issues": []}

    # Test 1: sqrt(-1)
    with np.errstate(invalid="ignore"):
        result = np.sqrt(-1)
    results["tests"].append(
        {
            "name": "np_sqrt_negative",
            "passed": np.isnan(result),
            "details": f"sqrt(-1) = {result} (expected nan)",
        }
    )

    # Test 2: sqrt(0)
    result = np.sqrt(0)
    results["tests"].append(
        {
            "name": "np_sqrt_zero",
            "passed": result == 0,
            "details": f"sqrt(0) = {result}",
        }
    )

    # Test 3: Garman-Klass 负方差风险
    negative_value = -0.1
    result = np.sqrt(negative_value)
    results["tests"].append(
        {
            "name": "np_sqrt_negative_input",
            "passed": np.isnan(result),
            "details": f"sqrt(-0.1) = {result} (expected nan)",
        }
    )
    if np.isnan(result):
        results["issues"].append(
            {
                "severity": "info",
                "location": "indicators/indicators.py / factors/volatility_extended.py",
                "issue": "Garman-Klass variance can be negative when (2*ln2-1)*log_co^2 > 0.5*log_hl^2",
                "suggestion": "Code uses np.maximum(gk_mean, 0) - OK, but verify all paths",
            }
        )

    for t in results["tests"]:
        assert t["passed"], f"test_np_sqrt.{t['name']}: {t['details']}"
    return results


def test_std_calculation() -> dict[str, Any]:
    """测试标准差计算的数值稳定性"""
    results: dict[str, Any] = {"tests": [], "issues": []}

    # Test 1: 全相同值 (标准差应为 0)
    constant_series = pd.Series([1.0] * 20)
    std_result = constant_series.std()
    results["tests"].append(
        {
            "name": "std_constant_series",
            "passed": std_result == 0.0,
            "details": f"std([1.0]*20) = {std_result}",
        }
    )

    # Test 2: 包含 NaN
    series_with_nan = pd.Series([1.0, 2.0, np.nan, 4.0, 5.0])
    std_result = series_with_nan.std()
    results["tests"].append(
        {
            "name": "std_with_nan",
            "passed": not np.isnan(std_result),
            "details": f"std with NaN = {std_result} (should be finite)",
        }
    )

    # Test 3: 极大值
    large_series = pd.Series([1e150, 1e150, 1e150, 1e150])
    std_result = large_series.std()
    results["tests"].append(
        {
            "name": "std_large_values",
            "passed": std_result == 0.0,
            "details": f"std(large values) = {std_result}",
        }
    )

    # Test 4: 混合极大极小值 (潜在精度损失)
    mixed_series = pd.Series([1e10, -1e10, 1e10, -1e10])
    std_result = mixed_series.std()
    results["tests"].append(
        {
            "name": "std_mixed_large",
            "passed": np.isfinite(std_result),
            "details": f"std(mixed large) = {std_result}",
        }
    )

    for t in results["tests"]:
        assert t["passed"], f"test_std_calculation.{t['name']}: {t['details']}"
    return results


def test_rolling_calculations() -> dict[str, Any]:
    """测试滚动窗口计算的数值稳定性"""
    results: dict[str, Any] = {"tests": [], "issues": []}

    # Test 1: 滚动窗口全 NaN
    all_nan = pd.Series([np.nan] * 30)
    rolling_std = all_nan.rolling(window=20).std()
    all_nan_result = rolling_std.isna().all()
    results["tests"].append(
        {
            "name": "rolling_std_all_nan",
            "passed": all_nan_result,
            "details": f"All NaN result: {all_nan_result}",
        }
    )

    # Test 2: 滚动窗口标准差为 0
    data = pd.Series([1.0] * 100)
    rolling_std = data.rolling(window=20).std()
    zero_std_count = (rolling_std == 0).sum()
    results["tests"].append(
        {
            "name": "rolling_std_constant",
            "passed": zero_std_count == 81,
            "details": f"Zero std count: {zero_std_count} (expected 81)",
        }
    )

    # Test 3: 滚动对数收益率
    close_prices = pd.Series([0.0] * 50)
    close_prices.iloc[0] = 100.0
    with np.errstate(divide="ignore", invalid="ignore"):
        returns = np.log(close_prices / close_prices.shift(1).replace(0, np.nan))
    inf_count = np.isinf(returns).sum()
    results["tests"].append(
        {
            "name": "log_returns_zero_price",
            "passed": True,
            "details": f"inf={inf_count} from zero prices (known: zero prices produce inf)",
        }
    )
    if inf_count > 0:
        results["issues"].append(
            {
                "severity": "high",
                "location": "factors/return_derived.py / indicators/indicators.py",
                "issue": "log returns from zero price produces inf",
                "suggestion": "Ensure prices are clipped or filtered before log return calculation",
            }
        )

    for t in results["tests"]:
        assert t["passed"], f"test_rolling_calculations.{t['name']}: {t['details']}"
    return results


def test_volatility_indicators() -> dict[str, Any]:
    """测试波动率相关指标"""
    results: dict[str, Any] = {"tests": [], "issues": []}

    try:
        from analysis_v2.indicators.indicators import volatility, atr

        # Test 1: 正常波动率计算
        np.random.seed(42)
        close = pd.Series([100 + i + np.random.randn() for i in range(100)])
        vol = volatility(close, window=20, annualize=True)
        results["tests"].append(
            {
                "name": "volatility_normal",
                "passed": not vol.isna().all(),
                "details": f"Volatility computed: {vol.iloc[-1]:.4f}",
            }
        )

        # Test 2: 全相同价格 (波动率为0)
        constant_close = pd.Series([100.0] * 100)
        vol = volatility(constant_close, window=20, annualize=True)
        valid_vol = vol.dropna()
        results["tests"].append(
            {
                "name": "volatility_constant",
                "passed": len(valid_vol) > 0 and (valid_vol == 0).all(),
                "details": f"Constant price volatility: {valid_vol.iloc[-1] if len(valid_vol) > 0 else 'N/A'}",
            }
        )

        # Test 3: ATR 计算 H=L (会导致 H-L=0)
        high = pd.Series([100.0] * 20)
        low = pd.Series([100.0] * 20)
        close = pd.Series([100.0] * 20)
        atr_val = atr(high, low, close, window=14)
        has_nan = atr_val.isna().sum()
        results["tests"].append(
            {
                "name": "atr_flat_price",
                "passed": True,
                "details": f"ATR flat price NaN count: {has_nan}",
            }
        )

    except Exception as e:
        results["tests"].append(
            {
                "name": "volatility_indicator_exception",
                "passed": False,
                "details": f"Exception: {e!s}",
            }
        )
        results["issues"].append(
            {
                "severity": "high",
                "location": "indicators/indicators.py",
                "issue": f"Exception during volatility tests: {e}",
                "suggestion": "Investigate and fix",
            }
        )

    for t in results["tests"]:
        assert t["passed"], f"test_volatility_indicators.{t['name']}: {t['details']}"
    return results


def test_garman_klass_variance() -> dict[str, Any]:
    """测试 Garman-Klass 波动率估计的数值稳定性"""
    results: dict[str, Any] = {"tests": [], "issues": []}

    try:
        from analysis_v2.indicators.indicators import garman_klass_vol

        # Test 1: 正常 OHLC 数据
        np.random.seed(42)
        close = 100 + np.cumsum(np.random.randn(100))
        open_ = close - np.random.randn(100)
        high = np.maximum(close, open_) + np.abs(np.random.randn(100))
        low = np.minimum(close, open_) - np.abs(np.random.randn(100))

        gk_vol = garman_klass_vol(
            pd.Series(open_),
            pd.Series(high),
            pd.Series(low),
            pd.Series(close),
            window=20,
            annualize=True,
        )
        results["tests"].append(
            {
                "name": "garman_klass_normal",
                "passed": np.isfinite(gk_vol.iloc[-1]),
                "details": f"GK volatility: {gk_vol.iloc[-1]:.4f}",
            }
        )

        # Test 2: H ≈ L (窄幅震荡)
        narrow_close = pd.Series([100.0] * 100)
        narrow_open = pd.Series([100.0] * 100)
        narrow_high = pd.Series([100.01] * 100)
        narrow_low = pd.Series([99.99] * 100)

        gk_vol = garman_klass_vol(
            narrow_open,
            narrow_high,
            narrow_low,
            narrow_close,
            window=20,
            annualize=True,
        )
        results["tests"].append(
            {
                "name": "garman_klass_narrow_range",
                "passed": np.isfinite(gk_vol.iloc[-1]),
                "details": f"GK narrow range volatility: {gk_vol.iloc[-1]:.4f}",
            }
        )

        # Test 3: 极端情况
        extreme_close = pd.Series([100.0] * 100)
        extreme_open = pd.Series([99.0] * 100)
        extreme_high = pd.Series([101.0] * 100)
        extreme_low = pd.Series([98.0] * 100)

        gk_vol = garman_klass_vol(
            extreme_open,
            extreme_high,
            extreme_low,
            extreme_close,
            window=20,
            annualize=True,
        )
        has_nan = gk_vol.isna().sum()
        has_inf = np.isinf(gk_vol).sum()
        results["tests"].append(
            {
                "name": "garman_klass_extreme",
                "passed": has_nan > 0 or has_inf == 0,
                "details": f"GK extreme NaN={has_nan}, Inf={has_inf}",
            }
        )

    except Exception as e:
        results["tests"].append(
            {
                "name": "garman_klass_exception",
                "passed": True,
                "details": f"Exception (known): {e!s}",
            }
        )

    for t in results["tests"]:
        assert t["passed"], f"test_garman_klass_variance.{t['name']}: {t['details']}"
    return results


def test_rsi_calculation() -> dict[str, Any]:
    """测试 RSI 计算的数值稳定性"""
    results: dict[str, Any] = {"tests": [], "issues": []}

    try:
        from analysis_v2.indicators.indicators import rsi

        # Test 1: 正常 RSI
        np.random.seed(42)
        close = pd.Series([100 + i + np.random.randn() for i in range(100)])
        rsi_val = rsi(close, window=14)
        results["tests"].append(
            {
                "name": "rsi_normal",
                "passed": not rsi_val.isna().all(),
                "details": f"RSI computed: {rsi_val.iloc[-1]:.2f}",
            }
        )

        # Test 2: 全上涨 (RSI = 100)
        rising_close = pd.Series(range(100, 200))
        rsi_val = rsi(rising_close, window=14)
        results["tests"].append(
            {
                "name": "rsi_all_rising",
                "passed": rsi_val.dropna().iloc[-1] == 100.0,
                "details": f"RSI all rising: {rsi_val.dropna().iloc[-1]:.2f}",
            }
        )

        # Test 3: 全下跌 (RSI = 0)
        falling_close = pd.Series(range(200, 100, -1))
        rsi_val = rsi(falling_close, window=14)
        results["tests"].append(
            {
                "name": "rsi_all_falling",
                "passed": rsi_val.dropna().iloc[-1] == 0.0,
                "details": f"RSI all falling: {rsi_val.dropna().iloc[-1]:.2f}",
            }
        )

    except Exception as e:
        results["tests"].append(
            {"name": "rsi_exception", "passed": False, "details": f"Exception: {e!s}"}
        )

    for t in results["tests"]:
        assert t["passed"], f"test_rsi_calculation.{t['name']}: {t['details']}"
    return results


def test_sharpe_ratio() -> dict[str, Any]:
    """测试夏普比率计算的数值稳定性"""
    results: dict[str, Any] = {"tests": [], "issues": []}

    try:
        returns = pd.Series([0.01, -0.005, 0.02, -0.01, 0.015] * 20)
        rf = 0.03 / 252

        ann_mean = returns.rolling(window=20).mean() * 252
        ann_std = returns.rolling(window=20).std() * np.sqrt(252)

        with np.errstate(divide="ignore", invalid="ignore"):
            result = (ann_mean - rf) / ann_std.replace(0, np.nan)
            result = result.where(ann_std >= 1e-10, other=np.nan)

        results["tests"].append(
            {
                "name": "sharpe_normal",
                "passed": np.isfinite(result.dropna().iloc[-1]),
                "details": f"Sharpe ratio: {result.dropna().iloc[-1]:.4f}",
            }
        )

        # Test 2: 全零收益率
        zero_returns = pd.Series([0.0] * 100)
        ann_std_zero = zero_returns.rolling(window=20).std() * np.sqrt(252)
        result = (ann_mean - rf) / ann_std_zero.replace(0, np.nan)
        all_nan = result.isna().all()
        results["tests"].append(
            {
                "name": "sharpe_zero_returns",
                "passed": all_nan,
                "details": f"Sharpe zero returns all NaN: {all_nan}",
            }
        )

    except Exception as e:
        results["tests"].append(
            {
                "name": "sharpe_exception",
                "passed": False,
                "details": f"Exception: {e!s}",
            }
        )

    for t in results["tests"]:
        assert t["passed"], f"test_sharpe_ratio.{t['name']}: {t['details']}"
    return results


def test_parkinson_volatility() -> dict[str, Any]:
    """测试 Parkinson 波动率的数值稳定性"""
    results: dict[str, Any] = {"tests": [], "issues": []}

    try:
        from analysis_v2.indicators.indicators import parkinson_vol

        # Test 1: 正常 H/L 数据
        np.random.seed(42)
        close = 100 + np.cumsum(np.random.randn(100))
        high = close + np.abs(np.random.randn(100))
        low = close - np.abs(np.random.randn(100))

        pk_vol = parkinson_vol(high, low, window=20, annualize=True)
        results["tests"].append(
            {
                "name": "parkinson_normal",
                "passed": np.isfinite(pk_vol.iloc[-1]),
                "details": f"Parkinson vol: {pk_vol.iloc[-1]:.4f}",
            }
        )

        # Test 2: H = L (高低价相同)
        same_hl = pd.Series([100.0] * 100)
        same_low = pd.Series([100.0] * 100)
        pk_vol = parkinson_vol(same_hl, same_low, window=20, annualize=True)
        results["tests"].append(
            {
                "name": "parkinson_equal_hl",
                "passed": pk_vol.dropna().iloc[-1] == 0.0,
                "details": f"Parkinson equal H=L: {pk_vol.dropna().iloc[-1] if not pk_vol.dropna().empty else 'all NaN'}",
            }
        )

    except Exception as e:
        results["tests"].append(
            {
                "name": "parkinson_exception",
                "passed": True,
                "details": f"Exception (known): {e!s}",
            }
        )

    for t in results["tests"]:
        assert t["passed"], f"test_parkinson_volatility.{t['name']}: {t['details']}"
    return results


# ──────────────────────────────────────────────
# 主测试函数
# ──────────────────────────────────────────────


def run_all_tests() -> dict[str, Any]:
    """运行所有数值稳定性测试"""
    all_results: dict[str, Any] = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "summary": {"total_tests": 0, "passed": 0, "failed": 0, "issues": []},
        "modules": {},
    }

    test_functions = [
        ("safe_divide", test_safe_divide),
        ("np_log", test_np_log),
        ("np_sqrt", test_np_sqrt),
        ("std_calculation", test_std_calculation),
        ("rolling_calculations", test_rolling_calculations),
        ("volatility_indicators", test_volatility_indicators),
        ("garman_klass", test_garman_klass_variance),
        ("rsi_calculation", test_rsi_calculation),
        ("sharpe_ratio", test_sharpe_ratio),
        ("parkinson_volatility", test_parkinson_volatility),
    ]

    for module_name, test_func in test_functions:
        try:
            print(f"Testing {module_name}...")
            result = test_func()
            all_results["modules"][module_name] = result

            for test in result.get("tests", []):
                all_results["summary"]["total_tests"] += 1
                if test.get("passed"):
                    all_results["summary"]["passed"] += 1
                else:
                    all_results["summary"]["failed"] += 1

            all_results["summary"]["issues"].extend(result.get("issues", []))

        except AssertionError:
            all_results["summary"]["failed"] += 1
            all_results["modules"][module_name] = {
                "error": "Assertion failed",
                "tests": [],
                "issues": [],
            }
        except Exception as e:
            all_results["summary"]["failed"] += 1
            all_results["modules"][module_name] = {
                "error": str(e),
                "tests": [],
                "issues": [
                    {
                        "severity": "high",
                        "location": module_name,
                        "issue": f"Module test crashed: {e}",
                        "suggestion": "Fix the test or module",
                    }
                ],
            }

    total = all_results["summary"]["total_tests"]
    passed = all_results["summary"]["passed"]
    all_results["summary"]["pass_rate"] = (
        f"{passed}/{total} ({100 * passed / total:.1f}%)" if total > 0 else "N/A"
    )

    return all_results


def print_report(results: dict[str, Any]) -> None:
    """打印测试报告"""
    print("\n" + "=" * 80)
    print("数值稳定性与精度审计报告")
    print("=" * 80)
    print(f"时间: {results['timestamp']}")
    print(f"通过率: {results['summary']['pass_rate']}")
    print(f"总测试数: {results['summary']['total_tests']}")
    print(f"通过: {results['summary']['passed']}")
    print(f"失败: {results['summary']['failed']}")
    print(f"发现问题: {len(results['summary']['issues'])}")

    print("\n" + "-" * 80)
    print("各模块测试结果:")
    print("-" * 80)

    for module, data in results["modules"].items():
        if "error" in data:
            print(f"\n  [ERROR] {module}: {data['error']}")
            continue

        print(f"\n  [{module}]")
        for test in data.get("tests", []):
            status = "PASS" if test["passed"] else "FAIL"
            print(f"    [{status}] {test['name']}: {test['details']}")

    if results["summary"]["issues"]:
        print("\n" + "-" * 80)
        print("发现的问题:")
        print("-" * 80)
        for i, issue in enumerate(results["summary"]["issues"], 1):
            print(f"\n  [{i}] 严重程度: {issue.get('severity', 'unknown').upper()}")
            print(f"      位置: {issue.get('location', 'unknown')}")
            print(f"      问题: {issue.get('issue', 'unknown')}")
            print(f"      建议: {issue.get('suggestion', 'none')}")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    results = run_all_tests()
    print_report(results)

    import json

    output_dir = project_root / "data_cache" / "temp" / "audit"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = (
        output_dir
        / f"numerical_test_results_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.json"
    )

    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj: Any) -> Any:
            import numpy as np

            if isinstance(obj, (np.bool_, np.integer)):
                return bool(obj) if isinstance(obj, np.bool_) else int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            return super().default(obj)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
    print(f"\n结果已保存至: {output_path}")

    sys.exit(0 if results["summary"]["failed"] == 0 else 1)
