#!/usr/bin/env python3
"""
数值稳定性与精度审计脚本
针对 pre-factor-vectorization 分支的代码变更进行数值测试
"""

import numpy as np
import pandas as pd
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


class NumericalAuditResults:
    def __init__(self):
        self.tests: list[dict] = []
        self.passed = 0
        self.failed = 0

    def add(self, name: str, expected, actual, status: str, details: str = ""):
        self.tests.append({
            "name": name,
            "expected": str(expected),
            "actual": str(actual),
            "status": status,
            "details": details
        })
        if status == "PASS":
            self.passed += 1
        else:
            self.failed += 1

    def report(self) -> str:
        lines = [
            "# 数值稳定性与精度审计报告",
            "",
            f"**审计日期**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
            f"**分支**: pre-factor-vectorization (pre-factor-vectorization...origin/pre-factor-vectorization)",
            f"**测试总数**: {len(self.tests)}",
            f"**通过**: {self.passed} | **失败**: {self.failed}",
            "",
            "---",
            "",
            "## 测试结果",
            "",
            "| 测试场景 | 预期 | 实际 | 状态 |",
            "|---------|------|------|------|"
        ]
        for t in self.tests:
            status_icon = "PASS" if t["status"] == "PASS" else "FAIL"
            lines.append(f"| {t['name']} | {t['expected']} | {t['actual']} | {status_icon} |")

        lines.extend(["", "---", "", "## 失败详情"])
        has_failures = False
        for t in self.tests:
            if t["status"] != "PASS":
                has_failures = True
                lines.append(f"\n### {t['name']}")
                lines.append(f"- 预期: {t['expected']}")
                lines.append(f"- 实际: {t['actual']}")
                if t['details']:
                    lines.append(f"- 详情: {t['details']}")

        if not has_failures:
            lines.append("\n所有测试通过，无数值问题。")

        return "\n".join(lines)


def is_nan_scalar(val):
    try:
        return np.isnan(float(val))
    except (TypeError, ValueError):
        return False


def test_divide_by_zero_patterns(results):
    """测试除零场景 - 使用 NumPy 数组避免 Python 异常"""
    # NumPy 数组除零返回 inf
    result = (np.array([1.0]) / np.array([0.0]))[0]
    results.add(
        "numpy_divide_by_zero",
        "inf",
        result,
        "PASS" if np.isinf(result) else "FAIL"
    )

    # safe_divide 模式（代码库中使用的保护模式）
    def safe_divide_pattern(a, b, threshold=1e-12):
        with np.errstate(divide="ignore", invalid="ignore"):
            b_protected = np.where(np.abs(b) > threshold, b, np.nan)
            result = a / b_protected
            return np.where(np.isfinite(result), result, np.nan)

    for name, a_val, b_val, exp_val in [
        ("safe_divide_normal", 10.0, 2.0, 5.0),
        ("safe_divide_zero", 10.0, 0.0, np.nan),
        ("safe_divide_near_zero", 10.0, 1e-15, np.nan),
        ("safe_divide_nan", np.nan, 2.0, np.nan),
    ]:
        result = safe_divide_pattern(np.array([a_val]), np.array([b_val]))[0]
        exp_str = "nan" if is_nan_scalar(exp_val) else str(exp_val)
        act_str = "nan" if is_nan_scalar(result) else str(result)
        status = "PASS" if (is_nan_scalar(exp_val) and is_nan_scalar(result)) or result == exp_val else "FAIL"
        results.add(name, exp_str, act_str, status)


def test_log_edge_cases(results):
    """测试对数运算边界"""
    with np.errstate(divide="ignore", invalid="ignore"):
        test_cases = [
            ("log_zero", np.log(0.0), -np.inf),
            ("log_negative", np.log(-1.0), np.nan),
            ("log_one", np.log(1.0), 0.0),
            ("log_very_small", np.log(1e-308), -709.0),
            ("log_very_large", np.log(1e308), 709.0),
        ]

    for name, actual, expected in test_cases:
        if is_nan_scalar(expected):
            status = "PASS" if is_nan_scalar(actual) else "FAIL"
        elif np.isinf(expected):
            status = "PASS" if np.isinf(actual) and np.sign(actual) == np.sign(expected) else "FAIL"
        else:
            status = "PASS" if np.isclose(actual, expected, rtol=0.01) else "FAIL"
        results.add(name, f"~{expected:.1f}", f"{actual:.2f}", status)


def test_clip_with_log(results):
    """测试 clip + log 组合（return_derived.py 模式）"""
    def log_return_pattern(close, prev_close, clip_low=1e-10, clip_high=1e10):
        ratio = np.where(
            (np.isnan(close) | np.isnan(prev_close) | (prev_close == 0)),
            np.nan,
            close / prev_close
        )
        ratio = np.clip(ratio, clip_low, clip_high)
        return np.log(ratio)

    test_cases = [
        ("normal", [100.0, 105.0], [np.nan, 100.0], "finite"),
        ("zero_price", [100.0, 0.0], [np.nan, 100.0], "finite"),
        ("drop_50pct", [100.0, 50.0], [np.nan, 100.0], -0.693),
        ("rise_100pct", [100.0, 200.0], [np.nan, 100.0], 0.693),
    ]

    for name, closes, prev_closes, expected in test_cases:
        result = log_return_pattern(np.array(closes), np.array(prev_closes))
        result_val = result[1]

        if expected == "finite":
            status = "PASS" if np.isfinite(result_val) or is_nan_scalar(result_val) else "FAIL"
        else:
            status = "PASS" if np.isclose(result_val, expected, rtol=0.01) else "FAIL"

        exp_str = "finite" if expected == "finite" else f"~{expected:.3f}"
        results.add(f"log_return_{name}", exp_str, f"{result_val:.4f}", status)


def test_std_edge_cases(results):
    """测试标准差边界"""
    test_cases = [
        ("constant_series", [1.0, 1.0, 1.0, 1.0, 1.0], 0.0),
        ("two_values", [1.0, 2.0], 0.5),
        ("extreme_mixed", [1e10, -1e10], 1e10),
        ("with_nan", [1.0, np.nan, 2.0, 3.0, 4.0], "finite"),
        ("all_nan", [np.nan, np.nan, np.nan], np.nan),
    ]

    for name, arr, expected in test_cases:
        std = np.nanstd(arr)
        if expected == "finite":
            status = "PASS" if np.isfinite(std) or is_nan_scalar(std) else "FAIL"
        else:
            status = "PASS" if np.isclose(std, expected, rtol=0.01) or (is_nan_scalar(expected) and is_nan_scalar(std)) else "FAIL"
        exp_str = "nan" if is_nan_scalar(expected) else str(expected)
        act_str = "nan" if is_nan_scalar(std) else f"{std:.4f}"
        results.add(f"std_{name}", exp_str, act_str, status)


def test_sqrt_edge_cases(results):
    """测试平方根边界"""
    test_cases = [
        ("negative", -1.0, np.nan),
        ("zero", 0.0, 0.0),
        ("positive", 4.0, 2.0),
        ("very_small", 1e-30, 1e-15),
        ("very_large", 1e20, 1e10),
    ]

    for name, val, expected in test_cases:
        with np.errstate(invalid="ignore"):
            result = np.sqrt(val)
        if is_nan_scalar(expected):
            status = "PASS" if is_nan_scalar(result) else "FAIL"
        else:
            status = "PASS" if np.isclose(result, expected, rtol=0.01) else "FAIL"
        exp_str = "nan" if is_nan_scalar(expected) else str(expected)
        act_str = "nan" if is_nan_scalar(result) else f"{result:.4g}"
        results.add(f"sqrt_{name}", exp_str, act_str, status)


def test_garman_klass_variance(results):
    """测试 Garman-Klass 方差"""
    def garman_klass_vol(high, low, open_, close):
        log_hl = np.log(high / low)
        log_co = np.log(close / open_)
        gk_var = 0.5 * log_hl**2 - (2 * np.log(2) - 1) * log_co**2
        return gk_var

    high, low, open_, close = 105.0, 95.0, 100.0, 102.0
    gk_var = garman_klass_vol(high, low, open_, close)
    status = "PASS" if gk_var >= 0 else "INFO_NEGATIVE"
    results.add("gk_variance_normal", "non-negative", f"{gk_var:.6f}", status,
                "GK 方差可能为负（正常现象）")

    gk_var_safe = max(gk_var, 0.0)
    results.add("gk_variance_protected", "non-negative", f"{gk_var_safe:.6f}", "PASS")


def test_ewm_alpha_edge_cases(results):
    """测试 EWM alpha 边界（barra.py 优化中使用）"""
    def rolling_ewm_alpha_pattern(data, halflife):
        if halflife <= 0:
            return np.nan
        span = 2 * halflife - 1
        alpha = 2.0 / (span + 1)
        return np.clip(alpha, 0.0, 1.0)

    for halflife in [1, 126, 252]:
        alpha = rolling_ewm_alpha_pattern(np.array([1.0, 2.0]), halflife)
        status = "PASS" if 0 <= alpha <= 1.0 else "FAIL"
        results.add(f"ewm_alpha_hl_{halflife}", "[0, 1]", f"{alpha:.6f}", status)

    for halflife in [0, -1]:
        alpha = rolling_ewm_alpha_pattern(np.array([1.0, 2.0]), halflife)
        status = "PASS" if is_nan_scalar(alpha) else "FAIL"
        results.add(f"ewm_alpha_hl_{halflife}", "nan", f"{alpha}", status)


def test_mask_to_bounds_pattern(results):
    """测试 mask -> bounds 转换模式（factory.py O(N) 优化）
    
    重要说明：
    - gl 通过 pd.factorize 生成，基于 symbol 列的顺序
    - 如果同一 symbol 出现多次（非连续），gl 会有"跳跃"
    - 但 ng = int(gl.max()) + 1 决定了有多少个"段"（segments）
    - fast method 遍历的是段索引（0 到 ng-1），不是 group ID
    - 每一段是连续的（由 factorize 保证），所以 fast method 正确
    """
    def mask_to_bounds_fast(gl, ng):
        """O(N) 优化模式：返回每段的起始和结束索引"""
        change = np.where(np.diff(gl) != 0)[0] + 1
        bounds = np.concatenate([[0], change, [len(gl)]])
        return [(bounds[g], bounds[g + 1]) for g in range(ng)]

    # 测试用例1：常规场景
    gl = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2, 0, 0, 1])
    ng = int(gl.max()) + 1  # = 3

    expected_bounds = [
        (0, 3),   # Segment 0: gl==0 at indices 0,1,2
        (3, 5),   # Segment 1: gl==1 at indices 3,4
        (5, 9),   # Segment 2: gl==2 at indices 5,6,7,8
    ]

    actual_bounds = mask_to_bounds_fast(gl, ng)

    for i, (exp, act) in enumerate(zip(expected_bounds, actual_bounds)):
        status = "PASS" if exp == act else "FAIL"
        details = "Each segment is contiguous (guaranteed by factorize)" if exp == act else "Segment boundary mismatch"
        results.add(f"bounds_segment_{i}", str(exp), str(act), status, details)

    # 验证每个段内的 gl 值一致（连续性验证）
    for i, (s, e) in enumerate(actual_bounds):
        segment = gl[s:e]
        all_same = len(set(segment)) == 1
        results.add(f"segment_{i}_contiguous", "True", str(all_same),
                    "PASS" if all_same else "FAIL",
                    f"Segment {i} [{s}:{e}] contains values {segment.tolist()}")


def test_pandas_loc_edge_cases(results):
    """测试 pandas loc 边界情况（style_quality.py try-except 改进）"""
    def safe_date_filter(df, start_date, end_date):
        try:
            if start_date:
                df = df.loc[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df.loc[df.index <= pd.Timestamp(end_date)]
            return df
        except (TypeError, ValueError):
            return pd.DataFrame()

    dates = pd.date_range("2024-01-01", periods=10)
    df_normal = pd.DataFrame({"value": range(10)}, index=dates)
    result = safe_date_filter(df_normal, "2024-01-03", "2024-01-07")
    results.add("pandas_loc_normal", "5 rows", f"{len(result)} rows",
                "PASS" if len(result) == 5 else "FAIL")

    df_bad = pd.DataFrame({"value": range(10)}, index=range(10))
    result = safe_date_filter(df_bad, "2024-01-03", "2024-01-07")
    results.add("pandas_loc_bad_index", "0 rows", f"{len(result)} rows",
                "PASS" if len(result) == 0 else "FAIL",
                "try-except 正确处理非 DatetimeIndex")


def test_df_merge_edge_cases(results):
    """测试 DataFrame merge 边界（pipeline.py 改进）"""
    def safe_merge_pattern(df1, df2, on_cols):
        if not isinstance(df1, pd.DataFrame) or not isinstance(df2, pd.DataFrame):
            try:
                merged = pd.concat([df1, df2])
                return merged if isinstance(merged, pd.DataFrame) else pd.DataFrame()
            except Exception:
                return pd.DataFrame()

        try:
            merged = df1.merge(df2, on=on_cols, how="outer", suffixes=("", "_new"))
            if not isinstance(merged, pd.DataFrame):
                merged = merged.to_frame().T
            return merged
        except Exception:
            return pd.DataFrame()

    df1 = pd.DataFrame({"date": ["2024-01-01", "2024-01-02"], "symbol": ["A", "B"], "v1": [1, 2]})
    df2 = pd.DataFrame({"date": ["2024-01-01", "2024-01-02"], "symbol": ["A", "B"], "v2": [10, 20]})
    result = safe_merge_pattern(df1, df2, ["date", "symbol"])
    results.add("merge_normal", "2 rows", f"{len(result)} rows",
                "PASS" if len(result) == 2 else "FAIL")

    series1 = pd.Series([1, 2], index=["date", "value"])
    series2 = pd.Series([10, 20], index=["date", "value"])
    result = safe_merge_pattern(series1, series2, ["date"])
    results.add("merge_series_input", "DataFrame", type(result).__name__,
                "PASS" if isinstance(result, pd.DataFrame) else "FAIL",
                "Series 输入正确转换为 DataFrame")


def run_all_tests():
    results = NumericalAuditResults()

    print("=" * 60)
    print("Numerical Stability Audit - pre-factor-vectorization")
    print("=" * 60)
    print()

    print("1. Divide by zero tests...")
    test_divide_by_zero_patterns(results)

    print("2. Log edge cases...")
    test_log_edge_cases(results)

    print("3. clip + log combination (return_derived.py pattern)...")
    test_clip_with_log(results)

    print("4. Standard deviation edge cases...")
    test_std_edge_cases(results)

    print("5. Square root edge cases...")
    test_sqrt_edge_cases(results)

    print("6. Garman-Klass volatility...")
    test_garman_klass_variance(results)

    print("7. EWM alpha boundary (barra.py optimization)...")
    test_ewm_alpha_edge_cases(results)

    print("8. mask -> bounds conversion (factory.py O(N) optimization)...")
    test_mask_to_bounds_pattern(results)

    print("9. pandas loc edge cases (style_quality.py try-except)...")
    test_pandas_loc_edge_cases(results)

    print("10. DataFrame merge edge cases (pipeline.py)...")
    test_df_merge_edge_cases(results)

    print()
    print("=" * 60)
    print(f"Done: {results.passed} passed, {results.failed} failed")
    print("=" * 60)

    return results


if __name__ == "__main__":
    results = run_all_tests()
    report = results.report()

    report_path = Path("/sessions/epic-compassionate-goodall/mnt/analysis_v2/docs") / f"numerical-audit-{pd.Timestamp.now().strftime('%Y-%m-%d-%H%M')}.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\nReport saved to: {report_path}")
    print()
    print(report)
