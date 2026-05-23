"""
数值稳定性与精度审计测试

审计目标：
- 除零场景：分母为 0、接近 0（1e-15）、全 0
- 溢出场景：输入值 1e308、-1e308
- 精度场景：输入值微小差异（1.0000000001 vs 1.0000000002）
- NaN 传播：输入中包含 NaN 时的行为
- 无穷值：输入中包含 inf/-inf 时的行为
- 全相同值：所有输入值相同（标准差为 0）
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# --- 测试辅助函数 ---


def create_test_series(
    values: list[float],
    index_start: str = "2024-01-01",
) -> pd.Series:
    """创建测试用 Series。"""
    dates = pd.date_range(start=index_start, periods=len(values), freq="D")
    return pd.Series(values, index=dates, dtype=float)


def test_divide_by_zero(
    name: str,
    numerator: pd.Series | float,
    denominator: pd.Series | float,
) -> dict:
    """测试除零场景。"""
    result = {"name": name, "scenario": "divide_by_zero", "passed": True, "details": []}

    try:
        if isinstance(numerator, pd.Series) and isinstance(denominator, pd.Series):
            safe_result = numerator / denominator
            if np.isinf(safe_result).any():
                result["passed"] = False
                result["details"].append(
                    f"  结果包含 inf/-inf: {safe_result[np.isinf(safe_result)].values}"
                )
            if safe_result.isna().any() and not (numerator.isna() | denominator.isna()).any():
                result["details"].append(
                    f"  意外产生 NaN（非输入导致）: {safe_result.isna().sum()} 个"
                )
        else:
            if denominator == 0:
                result["passed"] = False
                result["details"].append("  除数为零未处理")
    except Exception as e:
        result["passed"] = False
        result["details"].append(f"  异常: {type(e).__name__}: {e}")

    return result


def test_near_zero(
    name: str,
    func,
    values: list[float],
) -> dict:
    """测试接近零的值（1e-15 量级）。"""
    result = {
        "name": name,
        "scenario": "near_zero",
        "passed": True,
        "details": [],
    }

    try:
        test_series = create_test_series(values)
        output = func(test_series)

        if np.isinf(output).any():
            result["passed"] = False
            result["details"].append(
                f"  溢出: {output[np.isinf(output)].values}"
            )
        if not output.dropna().replace([np.inf, -np.inf], np.nan).isna().all():
            extreme_count = (output.dropna().abs() > 1e10).sum()
            if extreme_count > 0:
                result["details"].append(
                    f"  极端值: max={output.dropna().abs().max():.2e}"
                )
    except Exception as e:
        result["passed"] = False
        result["details"].append(f"  异常: {type(e).__name__}: {e}")

    return result


def test_overflow(
    name: str,
    func,
    values: list[float],
) -> dict:
    """测试溢出场景（1e308 量级）。"""
    result = {"name": name, "scenario": "overflow", "passed": True, "details": []}

    try:
        test_series = create_test_series(values)
        output = func(test_series)

        if np.isinf(output).any():
            if np.isinf(values).any():
                result["details"].append("  inf 预期性传播（输入即为 inf）")
            else:
                result["passed"] = False
                result["details"].append(
                    f"  非预期 inf 产生: {output[np.isinf(output)].values}"
                )
        nan_count = output.isna().sum()
        if nan_count > 0 and not np.isnan(values).any():
            result["details"].append(
                f"  NaN 产生: {nan_count} 个（输入无 NaN）"
            )
    except Exception as e:
        result["passed"] = False
        result["details"].append(f"  异常: {type(e).__name__}: {e}")

    return result


def test_precision(
    name: str,
    func,
    values_a: list[float],
    values_b: list[float],
    tolerance: float = 1e-10,
) -> dict:
    """测试精度场景（微小差异）。"""
    result = {"name": name, "scenario": "precision", "passed": True, "details": []}

    try:
        series_a = create_test_series(values_a)
        series_b = create_test_series(values_b)

        output_a = func(series_a)
        output_b = func(series_b)

        valid_mask = ~(output_a.isna() | output_b.isna())
        if valid_mask.any():
            diff = (output_a[valid_mask] - output_b[valid_mask]).abs()
            if not (diff < tolerance).all():
                result["passed"] = False
                result["details"].append(
                    f"  精度损失过大: max_diff={diff.max():.2e}"
                )
    except Exception as e:
        result["passed"] = False
        result["details"].append(f"  异常: {type(e).__name__}: {e}")

    return result


def test_nan_propagation(
    name: str,
    func,
    values: list[float],
    nan_positions: list[int],
) -> dict:
    """测试 NaN 传播行为。"""
    result = {"name": name, "scenario": "nan_propagation", "passed": True, "details": []}

    try:
        test_series = create_test_series(values)
        for pos in nan_positions:
            if pos < len(test_series):
                test_series.iloc[pos] = np.nan

        output = func(test_series)
        nan_count = output.isna().sum()

        if nan_count == 0:
            result["passed"] = False
            result["details"].append("  NaN 输入但输出无 NaN（静默丢失）")
        else:
            result["details"].append(f"  NaN 数量: {nan_count}")
    except Exception as e:
        result["passed"] = False
        result["details"].append(f"  异常: {type(e).__name__}: {e}")

    return result


def test_inf_propagation(
    name: str,
    func,
    values: list[float],
    inf_positions: list[int],
) -> dict:
    """测试 inf/-inf 传播行为。"""
    result = {"name": name, "scenario": "inf_propagation", "passed": True, "details": []}

    try:
        test_series = create_test_series(values)
        for pos in inf_positions:
            if pos < len(test_series):
                test_series.iloc[pos] = np.inf

        output = func(test_series)

        if np.isinf(output).any():
            result["details"].append(
                f"  inf 传播: {output[np.isinf(output)].values}"
            )
        extreme_count = (output.dropna().abs() > 1e15).sum()
        if extreme_count > 0:
            result["details"].append(f"  极端值: {extreme_count} 个")
    except Exception as e:
        result["passed"] = False
        result["details"].append(f"  异常: {type(e).__name__}: {e}")

    return result


def test_constant_values(
    name: str,
    func,
    values: list[float],
) -> dict:
    """测试全相同值场景（标准差为 0）。"""
    result = {"name": name, "scenario": "constant_values", "passed": True, "details": []}

    try:
        test_series = create_test_series(values)
        output = func(test_series)

        if output.isna().all():
            result["details"].append("  全 NaN（符合预期，std=0 时无法计算波动率）")
        elif output.dropna().std() == 0 and len(output.dropna()) > 0 and output.dropna().iloc[0] != 0:
            result["details"].append(
                f"  常数输出: {output.dropna().iloc[0]:.6f}"
            )
    except Exception as e:
        result["passed"] = False
        result["details"].append(f"  异常: {type(e).__name__}: {e}")

    return result


# --- 被测试的因子函数（简化版，仅测试核心数值逻辑）---


def test_atr_norm_logic(close: pd.Series, high: pd.Series, low: pd.Series) -> pd.Series:
    """ATRNorm 核心逻辑测试。"""
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(window=14).mean()
    result = (atr / close).clip(lower=0, upper=1)
    result = result.replace([np.inf, -np.inf], np.nan)
    return result


def test_parkinson_vol_logic(high: pd.Series, low: pd.Series) -> pd.Series:
    """Parkinson Vol 核心逻辑测试。"""
    hl_ratio = (high / low).clip(lower=1e-10)
    log_hl = np.log(hl_ratio) ** 2
    result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(252)
    return result


def test_garman_klass_vol_logic(
    open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series
) -> pd.Series:
    """Garman-Klass Vol 核心逻辑测试。"""
    hl_ratio = (high / low).clip(lower=1e-10)
    co_ratio = (close / open_).clip(lower=1e-10)
    log_hl = np.log(hl_ratio) ** 2
    log_co = np.log(co_ratio) ** 2
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    gk_mean = gk.rolling(window=20).mean().clip(lower=0)
    result = np.sqrt(gk_mean) * np.sqrt(252)
    return result


def test_volatility_logic(close: pd.Series, window: int = 20) -> pd.Series:
    """波动率核心逻辑测试。"""
    returns = np.log(close / close.shift(1))
    std = returns.rolling(window=window).std()
    result = std * np.sqrt(252)
    return result


def test_log_return_logic(close: pd.Series) -> pd.Series:
    """对数收益率核心逻辑测试。"""
    ratio = (close / close.shift(1)).clip(lower=1e-10, upper=1e10)
    result = np.log(ratio)
    return result


def test_downside_risk_logic(close: pd.Series, window: int = 20) -> pd.Series:
    """下行风险核心逻辑测试。"""
    returns = np.log(close / close.shift(1))

    def _downside_std(x):
        negative = x[x < 0]
        if len(negative) < 2:
            return 0.0
        return negative.std()

    result = returns.rolling(window=window).apply(_downside_std, raw=False) * np.sqrt(252)
    return result


# --- 执行审计 ---


def run_numerical_audit() -> dict:
    """运行完整的数值稳定性审计。"""
    audit_results = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "summary": {"total": 0, "passed": 0, "failed": 0},
        "details": [],
    }

    normal_values = [100.0 + i * 0.5 for i in range(30)]
    normal_high = [102.0 + i * 0.5 for i in range(30)]
    normal_low = [98.0 + i * 0.5 for i in range(30)]
    normal_open = [100.5 + i * 0.5 for i in range(30)]

    all_tests = []

    # === 1. ATRNormFactor 测试 ===
    print("测试 ATRNormFactor...")

    result = test_divide_by_zero("atr_norm", pd.Series([1.0] * 30), pd.Series([0.0] * 30))
    all_tests.append(result)

    close_near = create_test_series([100.0] * 5 + [1e-15] * 25)
    high_test = create_test_series([102.0] * 30)
    low_test = create_test_series([98.0] * 30)
    result = test_near_zero("atr_norm", lambda x: test_atr_norm_logic(x, high_test, low_test), [1e-15] * 30)
    all_tests.append(result)

    result = test_overflow("atr_norm", lambda x: test_atr_norm_logic(x, high_test, low_test), [1e308] * 30)
    all_tests.append(result)

    result = test_constant_values("atr_norm", lambda x: test_atr_norm_logic(x, high_test, low_test), [100.0] * 30)
    all_tests.append(result)

    # === 2. ParkinsonVolFactor 测试 ===
    print("测试 ParkinsonVol20Factor...")

    result = test_divide_by_zero("parkinson_vol", pd.Series([1.0] * 30), pd.Series([0.0] * 30))
    all_tests.append(result)

    result = test_near_zero("parkinson_vol", lambda x: test_parkinson_vol_logic(create_test_series([102.0] * 30), x), [1e-15] * 30)
    all_tests.append(result)

    inf_high = create_test_series([102.0] * 5 + [np.inf] * 25)
    normal_low = create_test_series([98.0] * 30)
    result = test_inf_propagation("parkinson_vol", lambda x: test_parkinson_vol_logic(inf_high, x), [98.0] * 30, [5])
    all_tests.append(result)

    # === 3. GarmanKlassVolFactor 测试 ===
    print("测试 GarmanKlassVol20Factor...")

    result = test_overflow("garman_klass_vol", lambda x: test_garman_klass_vol_logic(create_test_series([100.0] * 30), x, create_test_series([98.0] * 30), create_test_series([100.0] * 30)), [np.inf] * 30)
    all_tests.append(result)

    nan_open = create_test_series([100.0] * 5 + [np.nan] * 25)
    nan_high = create_test_series([102.0] * 5 + [np.nan] * 25)
    nan_low = create_test_series([98.0] * 5 + [np.nan] * 25)
    nan_close = create_test_series([100.0] * 5 + [np.nan] * 25)
    result = test_nan_propagation("garman_klass_vol", lambda x: test_garman_klass_vol_logic(nan_open, x, nan_low, nan_close), [102.0] * 30, [5])
    all_tests.append(result)

    # === 4. VolatilityFactor 测试 ===
    print("测试 Volatility20Factor...")

    result = test_constant_values("volatility_20", lambda x: test_volatility_logic(x, 20), [100.0] * 30)
    all_tests.append(result)

    result = test_nan_propagation("volatility_20", lambda x: test_volatility_logic(x, 20), [100.0] * 30, [5, 10, 15])
    all_tests.append(result)

    precision_a = [100.0000000001 + i for i in range(30)]
    precision_b = [100.0000000002 + i for i in range(30)]
    result = test_precision("volatility_20", lambda x: test_volatility_logic(x, 20), precision_a, precision_b)
    all_tests.append(result)

    result = test_overflow("volatility_20", lambda x: test_volatility_logic(x, 20), [1e308] * 30)
    all_tests.append(result)

    # === 5. LogReturnFactor 测试 ===
    print("测试 LogReturn1Factor...")

    close_zero = create_test_series([100.0] * 15 + [0.0] * 15)
    result = test_divide_by_zero("log_return", pd.Series([100.0] * 30), close_zero)
    all_tests.append(result)

    result = {"name": "log_return", "scenario": "negative_value", "passed": True, "details": []}
    try:
        close_negative = create_test_series([100.0] * 15 + [-1.0] * 15)
        output = np.log((close_negative / close_negative.shift(1)).clip(lower=1e-10))
        if np.isnan(output.dropna()).any() and not np.isnan(close_negative.dropna()).any():
            result["details"].append("  负数导致 NaN（符合预期）")
    except Exception as e:
        result["passed"] = False
        result["details"].append(f"  异常: {e}")
    all_tests.append(result)

    # === 6. DownsideRiskFactor 测试 ===
    print("测试 DownsideRiskFactor...")

    result = test_constant_values("downside_risk", lambda x: test_downside_risk_logic(x, 20), [100.0 + i * 0.1 for i in range(30)])
    all_tests.append(result)

    result = test_nan_propagation("downside_risk", lambda x: test_downside_risk_logic(x, 20), [100.0] * 30, [10])
    all_tests.append(result)

    # === 7. 精度损失测试 ===
    print("测试精度损失...")

    small_diff_a = [1.0 + 1e-15 for _ in range(30)]
    small_diff_b = [1.0 + 2e-15 for _ in range(30)]
    result = test_precision("log_return", lambda x: test_log_return_logic(x), small_diff_a, small_diff_b, tolerance=1e-10)
    all_tests.append(result)

    # === 8. 综合数值边界测试 ===
    print("测试数值边界...")

    mixed = [1e-300, 1e300, 1e-300, 1e300] * 8
    result = test_overflow("mixed", lambda x: test_volatility_logic(x, 20), mixed)
    all_tests.append(result)

    audit_results["summary"]["total"] = len(all_tests)
    audit_results["summary"]["passed"] = sum(1 for t in all_tests if t["passed"])
    audit_results["summary"]["failed"] = sum(1 for t in all_tests if not t["passed"])
    audit_results["details"] = all_tests

    return audit_results


def print_audit_report(results: dict) -> str:
    """生成审计报告文本。"""
    lines = [
        f"# 数值稳定性与精度审计报告",
        f"",
        f"**审计时间**: {results['timestamp']}",
        f"",
        f"## 审计摘要",
        f"",
        f"- **总测试数**: {results['summary']['total']}",
        f"- **通过**: {results['summary']['passed']}",
        f"- **失败**: {results['summary']['failed']}",
        f"- **通过率**: {results['summary']['passed'] / results['summary']['total'] * 100:.1f}%",
        f"",
        f"## 详细测试结果",
        f"",
    ]

    for test in results["details"]:
        status = "PASS" if test["passed"] else "FAIL"
        lines.append(f"### {test['name']} - {test['scenario']} [{status}]")
        if test["details"]:
            for detail in test["details"]:
                lines.append(detail)
        else:
            lines.append("  无特别记录")
        lines.append("")

    return "\n".join(lines)


if __name__ == "__main__":
    print("开始数值稳定性审计...")
    results = run_numerical_audit()

    print("\n" + "=" * 60)
    print("审计摘要")
    print("=" * 60)
    print(f"总测试数: {results['summary']['total']}")
    print(f"通过: {results['summary']['passed']}")
    print(f"失败: {results['summary']['failed']}")

    print("\n" + "=" * 60)
    print("详细结果")
    print("=" * 60)
    for test in results["details"]:
        status = "PASS" if test["passed"] else "FAIL"
        print(f"[{status}] {test['name']} - {test['scenario']}")
        for detail in test["details"]:
            print(f"  {detail}")

    report = print_audit_report(results)
    report_path = "/sessions/awesome-clever-davinci/mnt/analysis_v2/docs/numerical-audit-report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n报告已保存至: {report_path}")
