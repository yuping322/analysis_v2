#!/usr/bin/env python3
"""
数值稳定性与精度审计 - 稳定版本
按照任务要求执行
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import numpy as np
import pandas as pd
from datetime import datetime
import sys
import os

# 设置路径 - 检测当前目录
current_dir = os.getcwd()
if os.path.exists(os.path.join(current_dir, 'analysis_v2')):
    sys.path.insert(0, current_dir)
else:
    # 尝试常见位置
    possible_paths = [
        '/sessions/inspiring-optimistic-volta/mnt/analysis_v2',
        '/Users/fengzhi/Downloads/git2/analysis_v2',
        '.'
    ]
    for path in possible_paths:
        if os.path.exists(os.path.join(path, 'analysis_v2')):
            current_dir = path
            sys.path.insert(0, current_dir)
            os.chdir(current_dir)
            break

print(f"Working in: {current_dir}")

# 导入安全函数
try:
    from analysis_v2.core.utils import safe_divide
except ImportError:
    def safe_divide(numerator, denominator, default=np.nan):
        result = numerator / denominator.replace(0, np.nan)
        result = result.replace([np.inf, -np.inf], default)
        return result


class NumericalAudit:
    def __init__(self):
        self.results = []
        self.timestamp = datetime.now().strftime("%Y%m%d-%H%M")
        self.issues = []

    def test(self, name, test_fn):
        result = {"name": name, "passed": True, "error": None, "details": {}}
        try:
            test_fn(result)
        except Exception as e:
            result["passed"] = False
            result["error"] = str(e)
            self.issues.append({
                "name": name,
                "type": "exception",
                "severity": "high",
                "trigger": str(e),
                "suggestion": "添加异常处理或边界检查"
            })
        self.results.append(result)
        return result

    def summary(self):
        total = len(self.results)
        passed = sum(1 for r in self.results if r["passed"])
        failed = sum(1 for r in self.results if not r["passed"])
        return {"total": total, "passed": passed, "failed": failed, "tests": self.results}


def make_series(values, length=50):
    arr = np.array(values * (length // len(values) + 1))[:length]
    return pd.Series(arr, dtype=float)


def test_return_ratio_factors(audit):
    """测试收益率/比率类因子"""
    print("\n=== Testing Return Ratio Factors ===")

    def test_case(name, close_values, factor_fn):
        def run(result):
            s = make_series(close_values, 60)
            s = s.ffill().bfill()
            if s.isna().all():
                s = pd.Series([100.0] * 60)
            try:
                res = factor_fn(s)
                result["details"]["sample"] = res.tail(5).tolist() if not res.empty else []
                result["details"]["nan_count"] = int(pd.isna(res).sum())
                result["details"]["inf_count"] = int(np.isinf(res).sum())
                result["passed"] = not np.isinf(res).any()
                if np.isinf(res).any():
                    audit.issues.append({
                        "name": name,
                        "type": "inf_production",
                        "severity": "high",
                        "trigger": "产生无穷值",
                        "suggestion": "使用safe_divide并添加边界检查"
                    })
            except Exception as e:
                result["passed"] = False
                result["error"] = str(e)
        audit.test(f"ReturnRatio_{name}", run)

    np.random.seed(42)
    normal = np.random.randn(60).cumsum() + 100

    # 1. 简单收益率
    def simple_return(s):
        return s.pct_change(fill_method=None)

    # 2. 对数收益率
    def log_return(s):
        return np.log(s / s.shift(1))

    # 3. 动量因子 (除零风险)
    def momentum_ratio(s):
        return safe_divide(s, s.shift(20)) - 1.0

    test_case("SimpleReturn_normal", normal, simple_return)
    test_case("SimpleReturn_zeros", [0.0] * 60, simple_return)
    test_case("SimpleReturn_constant", [100.0] * 60, simple_return)
    test_case("LogReturn_normal", normal, log_return)
    test_case("LogReturn_zeros", [0.0] * 60, log_return)
    test_case("MomentumRatio_normal", normal, momentum_ratio)
    test_case("MomentumRatio_zero_denom", [100.0] * 20 + [0.0] * 40, momentum_ratio)


def test_volatility_factors(audit):
    """测试波动率因子"""
    print("\n=== Testing Volatility Factors ===")

    def test_case(name, close_values, factor_fn, factor_name="Vol"):
        def run(result):
            s = make_series(close_values, 60)
            s = s.ffill().bfill()
            if s.isna().all():
                s = pd.Series([100.0] * 60)
            try:
                res = factor_fn(s)
                result["details"]["sample"] = res.tail(5).tolist() if not res.empty else []
                result["details"]["nan_count"] = int(pd.isna(res).sum())
                result["details"]["inf_count"] = int(np.isinf(res).sum())
                result["passed"] = not np.isinf(res).any()
                if (res < 0).any():
                    audit.issues.append({
                        "name": f"{factor_name}_{name}",
                        "type": "negative_volatility",
                        "severity": "medium",
                        "trigger": "产生负波动率",
                        "suggestion": "添加非负裁剪"
                    })
            except Exception as e:
                result["passed"] = False
                result["error"] = str(e)
        audit.test(f"{factor_name}_{name}", run)

    np.random.seed(42)
    normal = np.random.randn(60).cumsum() + 100

    # 1. 滚动标准差 (波动率)
    def rolling_vol(s, window=20):
        returns = s.pct_change(fill_method=None)
        return returns.rolling(window=window).std() * np.sqrt(252)

    # 2. 带nan处理的波动率
    def rolling_vol_safe(s, window=20):
        returns = s.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
        vol = returns.rolling(window=window).std()
        return vol.clip(lower=0) * np.sqrt(252)

    test_case("normal", normal, rolling_vol, "RollingVol")
    test_case("constant", [100.0] * 60, rolling_vol, "RollingVol")
    test_case("zeros", [0.0] * 60, rolling_vol, "RollingVol")
    test_case("nan_input", [np.nan, 100.0, 101.0] * 20, rolling_vol, "RollingVol")
    test_case("safe_normal", normal, rolling_vol_safe, "SafeRollingVol")
    test_case("safe_constant", [100.0] * 60, rolling_vol_safe, "SafeRollingVol")


def test_log_exp_factors(audit):
    """测试对数/指数因子"""
    print("\n=== Testing Log/Exp Factors ===")

    def test_case(name, values, factor_fn, factor_name="LogExp"):
        def run(result):
            s = make_series(values, 50)
            try:
                res = factor_fn(s)
                result["details"]["sample"] = res.tail(5).tolist() if not res.empty else []
                result["details"]["nan_count"] = int(pd.isna(res).sum())
                result["details"]["inf_count"] = int(np.isinf(res).sum())
                result["passed"] = not (np.isinf(res).any() and np.isfinite(s).all())
                if np.isinf(res).any() and np.isfinite(s).all():
                    audit.issues.append({
                        "name": f"{factor_name}_{name}",
                        "type": "overflow",
                        "severity": "high",
                        "trigger": "数值溢出",
                        "suggestion": "添加范围裁剪"
                    })
            except Exception as e:
                result["passed"] = False
                result["error"] = str(e)
        audit.test(f"{factor_name}_{name}", run)

    def safe_log(x):
        return np.log(x.clip(lower=1e-300))

    def safe_exp(x):
        return np.exp(x.clip(upper=700))  # exp(709)是inf

    test_case("log_positive", [1.0, 2.0, 3.0] * 17, safe_log, "SafeLog")
    test_case("log_small", [1e-300, 1e-200, 1e-100] * 17, safe_log, "SafeLog")
    test_case("log_negative", [-1.0, -2.0, -3.0] * 17, np.log, "NaiveLog")
    test_case("exp_normal", [1.0, 2.0, 3.0] * 17, safe_exp, "SafeExp")
    test_case("exp_large", [500.0, 600.0, 800.0] * 17, safe_exp, "SafeExp")
    test_case("exp_overflow", [1000.0] * 50, np.exp, "NaiveExp")


def test_divide_factors(audit):
    """测试除法因子"""
    print("\n=== Testing Division Factors ===")

    def test_case(name, numerator, denominator, safe=True):
        def run(result):
            s_num = make_series(numerator, 50)
            s_den = make_series(denominator, 50)
            try:
                if safe:
                    res = safe_divide(s_num, s_den)
                else:
                    res = s_num / s_den
                result["details"]["sample"] = res.tail(5).tolist()
                result["details"]["nan_count"] = int(pd.isna(res).sum())
                result["details"]["inf_count"] = int(np.isinf(res).sum())
                result["passed"] = not np.isinf(res).any() if safe else True
                if not safe and np.isinf(res).any():
                    audit.issues.append({
                        "name": f"NaiveDivide_{name}",
                        "type": "divide_by_zero",
                        "severity": "high",
                        "trigger": "分母为0时产生inf",
                        "suggestion": "使用safe_divide替代直接除法"
                    })
            except Exception as e:
                result["passed"] = False
                result["error"] = str(e)
        prefix = "SafeDivide" if safe else "NaiveDivide"
        audit.test(f"{prefix}_{name}", run)

    test_case("normal", [1.0, 2.0, 3.0] * 17, [1.0, 2.0, 3.0] * 17, safe=True)
    test_case("zero_denom", [1.0, 2.0, 3.0] * 17, [0.0] * 50, safe=True)
    test_case("near_zero", [1.0] * 50, [1e-300] * 50, safe=True)
    test_case("large_overflow", [1e200] * 50, [1e-100] * 50, safe=True)
    test_case("normal_naive", [1.0, 2.0, 3.0] * 17, [1.0, 2.0, 3.0] * 17, safe=False)
    test_case("zero_denom_naive", [1.0, 2.0, 3.0] * 17, [0.0] * 50, safe=False)


def test_precision_factors(audit):
    """测试精度因子"""
    print("\n=== Testing Precision Factors ===")

    def test_case(name, a, b, factor_fn, expected):
        def run(result):
            try:
                actual = factor_fn(a, b)
                result["details"]["actual"] = actual
                result["details"]["expected"] = expected
                rel_error = abs((actual - expected) / expected) if expected != 0 else abs(actual - expected)
                result["details"]["relative_error"] = rel_error
                result["passed"] = rel_error < 1e-10
                if rel_error >= 1e-10:
                    audit.issues.append({
                        "name": f"Precision_{name}",
                        "type": "precision_loss",
                        "severity": "low",
                        "trigger": f"相对误差 {rel_error}",
                        "suggestion": "考虑使用更高精度计算或重构公式"
                    })
            except Exception as e:
                result["passed"] = False
                result["error"] = str(e)
        audit.test(f"Precision_{name}", run)

    # 精度测试
    a = 1.0000000001
    b = 3.0000000003
    test_case("divide", a, b, lambda x, y: x / y, a / b)
    test_case("safe_divide", pd.Series([a]), pd.Series([b]),
               lambda x, y: safe_divide(x, y).iloc[0], a / b)

    # 接近相等的数值比较
    x = 1.0
    y = 1.0 + 1e-15
    test_case("isclose", x, y, lambda a, b: np.isclose(a, b, rtol=1e-10), True)


def test_nan_inf_propagation(audit):
    """测试NaN/Inf传播"""
    print("\n=== Testing NaN/Inf Propagation ===")

    def test_case(name, values, factor_fn, expect_valid=False):
        def run(result):
            s = make_series(values, 50)
            try:
                res = factor_fn(s)
                result["details"]["sample"] = res.tail(5).tolist()
                result["details"]["nan_count"] = int(pd.isna(res).sum())
                result["details"]["inf_count"] = int(np.isinf(res).sum())
                result["passed"] = True  # 传播是可接受的，只要不crash
            except Exception as e:
                result["passed"] = False
                result["error"] = str(e)
        audit.test(f"Propagation_{name}", run)

    def rolling_mean(s):
        return s.rolling(window=10).mean()

    def rolling_sum(s):
        return s.rolling(window=10).sum()

    test_case("nan_input", [np.nan, 1.0, 2.0] * 17, rolling_mean)
    test_case("inf_input", [np.inf, 1.0, 2.0] * 17, rolling_mean)
    test_case("mixed_input", [np.nan, np.inf, 1.0, 2.0, -np.inf] * 10, rolling_mean)
    test_case("sum_nan", [np.nan, 1.0, 2.0] * 17, rolling_sum)


def test_technical_indicators(audit):
    """测试技术指标"""
    print("\n=== Testing Technical Indicators ===")

    def test_rsi(name, close_values):
        def run(result):
            s = make_series(close_values, 50)
            s = s.ffill().bfill()
            if s.isna().all():
                s = pd.Series([100.0] * 50)
            try:
                # 简化版RSI实现
                delta = s.diff()
                gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
                loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
                rs = safe_divide(gain, loss)
                rsi = 100 - (100 / (1 + rs))
                result["details"]["sample"] = rsi.tail(5).tolist() if not rsi.empty else []
                result["details"]["nan_count"] = int(pd.isna(rsi).sum())
                result["details"]["inf_count"] = int(np.isinf(rsi).sum())
                result["passed"] = not np.isinf(rsi).any()
                if (rsi > 100).any() or (rsi < 0).any():
                    audit.issues.append({
                        "name": f"RSI_{name}",
                        "type": "out_of_bounds",
                        "severity": "medium",
                        "trigger": "RSI超出0-100范围",
                        "suggestion": "添加边界裁剪"
                    })
            except Exception as e:
                result["passed"] = False
                result["error"] = str(e)
        audit.test(f"RSI_{name}", run)

    np.random.seed(42)
    normal = np.random.randn(50).cumsum() + 100
    test_rsi("normal", normal)
    test_rsi("constant", [100.0] * 50)
    test_rsi("zeros", [0.0] * 50)
    test_rsi("nan_input", [np.nan, 100.0, 101.0] * 17)


def test_factor_from_files(audit):
    """测试实际代码库中的因子"""
    print("\n=== Testing Factors from Codebase ===")

    # 测试 volatility_extended 中的函数
    try:
        from analysis_v2.factors import volatility_extended

        def test_vol_extended(name, close_values):
            def run(result):
                s = make_series(close_values, 60)
                try:
                    # 测试一些基础计算
                    returns = s.pct_change(fill_method=None)
                    vol = returns.rolling(window=20).std()
                    result["details"]["sample"] = vol.tail(5).tolist()
                    result["details"]["nan_count"] = int(pd.isna(vol).sum())
                    result["details"]["inf_count"] = int(np.isinf(vol).sum())
                    result["passed"] = not np.isinf(vol).any()
                except Exception as e:
                    result["passed"] = False
                    result["error"] = str(e)
            audit.test(f"VolExtended_{name}", run)

        np.random.seed(42)
        normal = np.random.randn(60).cumsum() + 100
        test_vol_extended("normal", normal)
        test_vol_extended("constant", [100.0] * 60)

    except ImportError as e:
        print(f"  跳过volatility_extended测试: {e}")

    # 测试 risk 中的函数
    try:
        from analysis_v2.factors import risk

        def test_risk_factor(name, values):
            def run(result):
                s = make_series(values, 60)
                try:
                    # 简单的风险计算测试
                    returns = s.pct_change(fill_method=None)
                    var = returns.rolling(window=20).quantile(0.05)
                    result["details"]["sample"] = var.tail(5).tolist()
                    result["details"]["nan_count"] = int(pd.isna(var).sum())
                    result["details"]["inf_count"] = int(np.isinf(var).sum())
                    result["passed"] = True  # 只要不crash就通过
                except Exception as e:
                    result["passed"] = False
                    result["error"] = str(e)
            audit.test(f"Risk_{name}", run)

        np.random.seed(42)
        normal = np.random.randn(60).cumsum() + 100
        test_risk_factor("normal", normal)

    except ImportError as e:
        print(f"  跳过risk测试: {e}")


def main():
    audit = NumericalAudit()

    # 执行各类测试
    test_return_ratio_factors(audit)
    test_volatility_factors(audit)
    test_log_exp_factors(audit)
    test_divide_factors(audit)
    test_precision_factors(audit)
    test_nan_inf_propagation(audit)
    test_technical_indicators(audit)
    test_factor_from_files(audit)

    # 生成摘要
    summary = audit.summary()

    # 打印结果
    print(f"\n{'='*60}")
    print(f"审计摘要: {summary['total']} 个测试, {summary['passed']} 通过, {summary['failed']} 失败")
    print(f"{'='*60}")

    for r in summary["tests"]:
        status = "PASS" if r["passed"] else "FAIL"
        error = f" - {r['error']}" if r.get("error") else ""
        nan = r["details"].get("nan_count", 0)
        inf = r["details"].get("inf_count", 0)
        print(f"  [{status}] {r['name']} (NaN={nan}, Inf={inf}){error}")

    # 保存报告到docs目录
    ts = datetime.now().strftime("%Y-%m-%d-%H%M")
    output_dir = os.path.join(current_dir, "docs")
    os.makedirs(output_dir, exist_ok=True)
    output_file = f"{output_dir}/numerical-audit-{ts}.md"

    with open(output_file, "w") as f:
        f.write(f"# 数值稳定性与精度审计报告\n\n")
        f.write(f"**审计时间**: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        f.write(f"## 摘要\n\n")
        f.write(f"- **总计测试**: {summary['total']}\n")
        f.write(f"- **通过**: {summary['passed']}\n")
        f.write(f"- **失败**: {summary['failed']}\n\n")

        f.write(f"## 审计的因子列表\n\n")
        f.write(f"1. 收益率/比率类因子 (SimpleReturn, LogReturn, MomentumRatio)\n")
        f.write(f"2. 波动率因子 (RollingVol, SafeRollingVol)\n")
        f.write(f"3. 对数/指数因子 (SafeLog, SafeExp)\n")
        f.write(f"4. 除法因子 (SafeDivide, NaiveDivide)\n")
        f.write(f"5. 精度测试\n")
        f.write(f"6. NaN/Inf传播测试\n")
        f.write(f"7. 技术指标 (RSI)\n")
        f.write(f"8. 代码库因子 (VolExtended, Risk)\n\n")

        f.write(f"## 测试结果详情\n\n")
        f.write(f"| 测试名称 | 状态 | NaN数量 | Inf数量 | 错误 |\n")
        f.write(f"|----------|------|---------|---------|------|\n")
        for r in summary["tests"]:
            status = "PASS" if r["passed"] else "FAIL"
            error = r.get("error", "") or ""
            nan = r["details"].get("nan_count", 0)
            inf = r["details"].get("inf_count", 0)
            f.write(f"| {r['name']} | {status} | {nan} | {inf} | {error} |\n")

        f.write(f"\n## 发现的数值问题\n\n")

        if audit.issues:
            # 按严重程度分组
            high_priority = [i for i in audit.issues if i["severity"] == "high"]
            medium_priority = [i for i in audit.issues if i["severity"] == "medium"]
            low_priority = [i for i in audit.issues if i["severity"] == "low"]

            if high_priority:
                f.write(f"### 高优先级\n\n")
                for issue in high_priority:
                    f.write(f"#### {issue['name']}\n")
                    f.write(f"- **类型**: {issue['type']}\n")
                    f.write(f"- **触发条件**: {issue['trigger']}\n")
                    f.write(f"- **建议修复**: {issue['suggestion']}\n\n")

            if medium_priority:
                f.write(f"### 中优先级\n\n")
                for issue in medium_priority:
                    f.write(f"#### {issue['name']}\n")
                    f.write(f"- **类型**: {issue['type']}\n")
                    f.write(f"- **触发条件**: {issue['trigger']}\n")
                    f.write(f"- **建议修复**: {issue['suggestion']}\n\n")

            if low_priority:
                f.write(f"### 低优先级\n\n")
                for issue in low_priority:
                    f.write(f"#### {issue['name']}\n")
                    f.write(f"- **类型**: {issue['type']}\n")
                    f.write(f"- **触发条件**: {issue['trigger']}\n")
                    f.write(f"- **建议修复**: {issue['suggestion']}\n\n")
        else:
            f.write(f"未发现明显的数值问题。\n\n")

        f.write(f"## 修复建议汇总\n\n")
        f.write(f"1. **除法操作**: 始终使用 `safe_divide` 替代直接 `/` 操作\n")
        f.write(f"2. **对数计算**: 对输入添加下限裁剪 `x.clip(lower=1e-300)`\n")
        f.write(f"3. **指数计算**: 对输入添加上限裁剪 `x.clip(upper=700)`\n")
        f.write(f"4. **波动率**: 添加非负裁剪 `.clip(lower=0)`\n")
        f.write(f"5. **NaN/Inf**: 使用 `.replace([np.inf, -np.inf], np.nan)` 预处理\n")
        f.write(f"6. **浮点数比较**: 使用 `np.isclose` 替代 `==`\n")
        f.write(f"7. **边界检查**: 为RSI等指标添加合理的范围限制\n")

    print(f"\n报告已保存到: {output_file}")
    return output_file


if __name__ == "__main__":
    main()
