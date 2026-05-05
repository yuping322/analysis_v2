"""
数值稳定性与精度审计测试 - 针对选定因子
"""
import numpy as np
import pandas as pd
import json
from datetime import datetime
import sys
import os

sys.path.insert(0, '/sessions/modest-inspiring-dirac/mnt/analysis_v2')
os.chdir('/sessions/modest-inspiring-dirac/mnt/analysis_v2')

from analysis_v2.core.utils import safe_divide

class NumericalAudit:
    def __init__(self):
        self.results = []
        self.timestamp = datetime.now().strftime("%Y%m%d-%H%M")

    def test(self, name, test_fn):
        result = {"name": name, "passed": True, "error": None, "details": {}}
        try:
            test_fn(result)
        except Exception as e:
            result["passed"] = False
            result["error"] = str(e)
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


def test_safe_divide_edge_cases(audit):
    print("\n=== Testing safe_divide ===")

    def test_case(name, a, b, expect_nan=False, expect_inf=False):
        def run(result):
            s_a = make_series(a) if not isinstance(a, pd.Series) else a
            s_b = make_series(b) if not isinstance(b, pd.Series) else b
            res = safe_divide(s_a, s_b)
            result["details"]["sample"] = res.tail(5).tolist()
            result["details"]["nan_count"] = int(pd.isna(res).sum())
            result["details"]["inf_count"] = int(np.isinf(res).sum())
            if expect_nan:
                result["passed"] = pd.isna(res).all()
            elif expect_inf:
                result["passed"] = np.isinf(res).any()
            else:
                result["passed"] = not (np.isnan(res).any() or np.isinf(res).any())
        audit.test(f"safe_divide_{name}", run)

    test_case("normal", [1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    test_case("by_zero", [1.0, 2.0, 3.0], [0.0, 0.0, 0.0], expect_nan=True)
    test_case("by_near_zero", [1.0, 2.0, 3.0], [1e-15, 1e-16, 1e-17])
    test_case("large_num", [1e308], [1.0])
    test_case("large_denom", [1.0], [1e308])
    test_case("overflow", [1e200], [1e-100])
    test_case("nan_num", [np.nan, 1.0, 2.0], [1.0, 1.0, 1.0], expect_nan=True)
    test_case("inf_num", [np.inf, 1.0, 2.0], [1.0, 1.0, 1.0])

    a = make_series([1.0000000001])
    b = make_series([3.0000000003])
    res = safe_divide(a, b)
    expected = 1.0000000001 / 3.0000000003
    def test_precision(result):
        result["passed"] = np.isclose(res.iloc[0], expected, rtol=1e-10)
        result["details"]["actual"] = res.iloc[0]
        result["details"]["expected"] = expected
    audit.test("safe_divide_precision", test_precision)


def test_rsi_edge_cases(audit):
    print("\n=== Testing RSI ===")
    from analysis_v2.indicators import rsi

    def test_case(name, close_values, expect_nan=False):
        def run(result):
            s = make_series(close_values, 50)
            s = s.ffill().bfill()
            if s.isna().all():
                s = pd.Series([100.0] * 50)
            res = rsi(s, 14)
            result["details"]["sample"] = res.tail(5).tolist()
            result["details"]["nan_count"] = int(pd.isna(res).sum())
            result["details"]["inf_count"] = int(np.isinf(res).sum())
            if expect_nan:
                result["passed"] = pd.isna(res).sum() > 0
            else:
                result["passed"] = not np.isinf(res).any()
        audit.test(f"RSI_{name}", run)

    np.random.seed(42)
    normal = np.random.randn(50).cumsum() + 100
    test_case("normal", normal)
    test_case("all_zeros", [0.0] * 50)
    test_case("constant", [100.0] * 50)
    arr = np.array([np.nan, 1.0, 2.0] * 20)[:50]
    test_case("nan_input", arr)
    arr = np.array([np.inf, 1.0, 2.0] * 20)[:50]
    test_case("inf_input", arr)
    test_case("large_overflow", [1e308] * 50)


def test_volatility_edge_cases(audit):
    print("\n=== Testing Volatility ===")

    def vol_test_case(name, close_values, factor_fn, expect_nan=False):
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
                if expect_nan:
                    result["passed"] = pd.isna(res).sum() > 0
                else:
                    result["passed"] = not np.isinf(res).any()
            except Exception as e:
                result["passed"] = False
                result["error"] = str(e)
        audit.test(f"Volatility_{name}", run)

    np.random.seed(42)
    normal = np.random.randn(60).cumsum() + 100

    def vol_20(s):
        returns = s.pct_change(fill_method=None).clip(-10, 10)
        return returns.rolling(window=20).std() * np.sqrt(252)

    def vol_60(s):
        returns = s.pct_change(fill_method=None)
        return returns.rolling(window=60).std() * np.sqrt(252)

    vol_test_case("normal", normal, vol_20)
    vol_test_case("all_zeros", [0.0] * 60, vol_20)
    vol_test_case("constant", [100.0] * 60, vol_20)
    vol_test_case("nan_input", [np.nan, 1.0, 2.0] * 20, vol_20)
    vol_test_case("inf_input", [np.inf, 1.0, 2.0] * 20, vol_20)
    vol_test_case("large_overflow", [1e308] * 60, vol_20)
    vol_test_case("negative", [-100.0 + i for i in range(60)], vol_20)
    vol_test_case("normal_60", normal, vol_60)


def test_atr_edge_cases(audit):
    print("\n=== Testing ATR ===")
    from analysis_v2.indicators import atr

    def test_case(name, high, low, close, window=14):
        def run(result):
            s_high = make_series(high, 50)
            s_low = make_series(low, 50)
            s_close = make_series(close, 50)
            s_high = s_high.ffill().bfill()
            s_low = s_low.ffill().bfill()
            s_close = s_close.ffill().bfill()
            if s_high.isna().all():
                s_high = pd.Series([100.0] * 50)
                s_low = pd.Series([99.0] * 50)
                s_close = pd.Series([100.0] * 50)
            try:
                res = atr(s_high, s_low, s_close, window)
                result["details"]["sample"] = res.tail(5).tolist() if not res.empty else []
                result["details"]["nan_count"] = int(pd.isna(res).sum())
                result["details"]["inf_count"] = int(np.isinf(res).sum())
                result["passed"] = not np.isinf(res).any()
            except Exception as e:
                result["passed"] = False
                result["error"] = str(e)
        audit.test(f"ATR_{name}", run)

    test_case("normal", [105, 106, 107, 106, 108] * 10, [100, 101, 102, 101, 103] * 10, [102, 103, 104, 103, 105] * 10)
    test_case("flat", [100.0] * 50, [99.0] * 50, [100.0] * 50)
    test_case("zeros", [0.0] * 50, [0.0] * 50, [0.0] * 50)
    test_case("nan_input", [np.nan, 100, 101] * 17, [np.nan, 99, 100] * 17, [np.nan, 100, 101] * 17)
    test_case("inf_input", [np.inf, 100, 101] * 17, [np.inf, 99, 100] * 17, [np.inf, 100, 101] * 17)
    test_case("large_overflow", [1e308] * 50, [1e308 - 1] * 50, [1e308 - 2] * 50)


def test_parkinson_garman_klass(audit):
    print("\n=== Testing Parkinson / Garman-Klass ===")

    def test_case(name, high, low, open_, close, factor_fn):
        def run(result):
            s_high = make_series(high, 50)
            s_low = make_series(low, 50)
            s_open = make_series(open_, 50)
            s_close = make_series(close, 50)
            s_high = s_high.ffill().bfill()
            s_low = s_low.ffill().bfill()
            s_open = s_open.ffill().bfill()
            s_close = s_close.ffill().bfill()
            if s_high.isna().all():
                s_high = pd.Series([105.0] * 50)
                s_low = pd.Series([95.0] * 50)
                s_open = pd.Series([100.0] * 50)
                s_close = pd.Series([100.0] * 50)
            try:
                res = factor_fn(s_high, s_low, s_open, s_close)
                result["details"]["sample"] = res.tail(5).tolist() if not res.empty else []
                result["details"]["nan_count"] = int(pd.isna(res).sum())
                result["details"]["inf_count"] = int(np.isinf(res).sum())
                result["passed"] = not np.isinf(res).any()
            except Exception as e:
                result["passed"] = False
                result["error"] = str(e)
        audit.test(name, run)

    def parkinson(high, low, close, window=20):
        hl_ratio = safe_divide(high, low).clip(lower=1e-10)
        log_hl = np.log(hl_ratio) ** 2
        result = np.sqrt(log_hl.rolling(window=window).mean() / (4 * np.log(2))) * np.sqrt(252)
        return result

    def garman_klass(high, low, open_, close, window=20):
        hl_ratio = safe_divide(high, low).clip(lower=1e-10)
        co_ratio = safe_divide(close, open_).clip(lower=1e-10)
        log_hl = np.log(hl_ratio) ** 2
        log_co = np.log(co_ratio) ** 2
        gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
        gk_mean = gk.rolling(window=window).mean()
        gk_mean = gk_mean.clip(lower=0)
        result = np.sqrt(gk_mean) * np.sqrt(252)
        return result

    high_n = [105.0, 106.0, 107.0] * 17
    low_n = [100.0, 101.0, 102.0] * 17
    open_n = [102.0, 103.0, 104.0] * 17
    close_n = [103.0, 104.0, 105.0] * 17

    test_case("Parkinson_normal", high_n, low_n, open_n, close_n, lambda h, l, o, c: parkinson(h, l, c, 20))
    test_case("Parkinson_flat", [100.0] * 50, [99.0] * 50, [100.0] * 50, [100.0] * 50, lambda h, l, o, c: parkinson(h, l, c, 20))
    test_case("Parkinson_zeros", [0.0] * 50, [0.0] * 50, [0.0] * 50, [0.0] * 50, lambda h, l, o, c: parkinson(h, l, c, 20))
    test_case("Parkinson_tiny_values", [1e-10] * 50, [1e-11] * 50, [1e-10] * 50, [1e-10] * 50, lambda h, l, o, c: parkinson(h, l, c, 20))
    test_case("Parkinson_large_overflow", [1e308] * 50, [1e308 - 1] * 50, [1e308 - 2] * 50, [1e308 - 3] * 50, lambda h, l, o, c: parkinson(h, l, c, 20))

    test_case("GarmanKlass_normal", high_n, low_n, open_n, close_n, lambda h, l, o, c: garman_klass(h, l, o, c, 20))
    test_case("GarmanKlass_flat", [100.0] * 50, [99.0] * 50, [100.0] * 50, [100.0] * 50, lambda h, l, o, c: garman_klass(h, l, o, c, 20))
    test_case("GarmanKlass_zeros", [0.0] * 50, [0.0] * 50, [0.0] * 50, [0.0] * 50, lambda h, l, o, c: garman_klass(h, l, o, c, 20))
    test_case("GarmanKlass_large_overflow", [1e308] * 50, [1e308 - 1] * 50, [1e308 - 2] * 50, [1e308 - 3] * 50, lambda h, l, o, c: garman_klass(h, l, o, c, 20))
    test_case("GarmanKlass_neg_ratio", [99.0] * 50, [100.0] * 50, [100.0] * 50, [99.0] * 50, lambda h, l, o, c: garman_klass(h, l, o, c, 20))


def test_macd_edge_cases(audit):
    print("\n=== Testing MACD ===")
    from analysis_v2.indicators import macd

    def test_case(name, close_values):
        def run(result):
            s = make_series(close_values, 50)
            s = s.ffill().bfill()
            if s.isna().all():
                s = pd.Series([100.0] * 50)
            try:
                res = macd(s)
                if isinstance(res, pd.DataFrame):
                    res = res.iloc[:, 0]
                result["details"]["sample"] = res.tail(5).tolist() if not res.empty else []
                result["details"]["nan_count"] = int(pd.isna(res).sum())
                result["details"]["inf_count"] = int(np.isinf(res).sum())
                result["passed"] = not np.isinf(res).any()
            except Exception as e:
                result["passed"] = False
                result["error"] = str(e)
        audit.test(f"MACD_{name}", run)

    np.random.seed(42)
    normal = np.random.randn(50).cumsum() + 100
    test_case("normal", normal)
    test_case("zeros", [0.0] * 50)
    test_case("constant", [100.0] * 50)
    test_case("nan_input", [np.nan, 1.0, 2.0] * 17)
    test_case("inf_input", [np.inf, 1.0, 2.0] * 17)
    test_case("large_overflow", [1e308] * 50)
    test_case("small_diff_precision", [100.0000000001, 100.0000000002] * 25)
    test_case("negative", [-100.0 + i for i in range(50)])


def test_downside_risk_var(audit):
    print("\n=== Testing DownsideRisk / VaR ===")

    def downside_risk(returns, window=20):
        def _downside_std(x):
            negative = x[x < 0]
            if len(negative) < 2:
                return 0.0
            return negative.std()
        return returns.rolling(window=window).apply(_downside_std, raw=False) * np.sqrt(252)

    def var_factor(returns, window=20):
        return returns.rolling(window=window).quantile(0.05)

    def test_case(name, close_values, factor_fn):
        def run(result):
            s = make_series(close_values, 60)
            s = s.ffill().bfill()
            if s.isna().all():
                s = pd.Series([100.0] * 60)
            try:
                returns = np.where(s > 0, np.log(s / s.shift(1)), np.nan)
                returns = pd.Series(returns, index=s.index)
                res = factor_fn(returns)
                result["details"]["sample"] = res.tail(5).tolist() if not res.empty else []
                result["details"]["nan_count"] = int(pd.isna(res).sum())
                result["details"]["inf_count"] = int(np.isinf(res).sum())
                result["passed"] = not np.isinf(res).any()
            except Exception as e:
                result["passed"] = False
                result["error"] = str(e)
        audit.test(name, run)

    np.random.seed(42)
    normal = np.random.randn(60).cumsum() + 100

    test_case("DownsideRisk_normal", normal, lambda r: downside_risk(r, 20))
    test_case("DownsideRisk_constant", [100.0] * 60, lambda r: downside_risk(r, 20))
    test_case("DownsideRisk_zeros", [0.0] * 60, lambda r: downside_risk(r, 20))
    test_case("DownsideRisk_nan", [np.nan, 100.0, 101.0] * 20, lambda r: downside_risk(r, 20))

    test_case("VaR_normal", normal, lambda r: var_factor(r, 20))
    test_case("VaR_constant", [100.0] * 60, lambda r: var_factor(r, 20))
    test_case("VaR_zeros", [0.0] * 60, lambda r: var_factor(r, 20))
    test_case("VaR_nan", [np.nan, 100.0, 101.0] * 20, lambda r: var_factor(r, 20))


def test_momentum_divide_edge_cases(audit):
    print("\n=== Testing Momentum Division Cases ===")

    def test_case(name, numerator, denominator, expect_inf=False):
        def run(result):
            s_num = make_series(numerator, 50)
            s_den = make_series(denominator, 50)
            res = safe_divide(s_num, s_den)
            result["details"]["sample"] = res.tail(5).tolist()
            result["details"]["nan_count"] = int(pd.isna(res).sum())
            result["details"]["inf_count"] = int(np.isinf(res).sum())
            if expect_inf:
                result["passed"] = np.isinf(res).any()
            else:
                result["passed"] = not np.isinf(res).any()
        audit.test(f"Momentum_{name}", run)

    test_case("normal", [1.0, 2.0, 3.0] * 17, [1.0, 2.0, 3.0] * 17)
    test_case("by_zero", [1.0, 2.0, 3.0] * 17, [0.0] * 50)
    test_case("large_overflow", [1e200] * 50, [1e-100] * 50)
    test_case("tiny_denom", [1.0] * 50, [1e-300] * 50)
    test_case("near_zero_num", [1e-300] * 50, [1.0] * 50)


if __name__ == "__main__":
    audit = NumericalAudit()

    test_safe_divide_edge_cases(audit)
    test_rsi_edge_cases(audit)
    test_volatility_edge_cases(audit)
    test_atr_edge_cases(audit)
    test_parkinson_garman_klass(audit)
    test_macd_edge_cases(audit)
    test_downside_risk_var(audit)
    test_momentum_divide_edge_cases(audit)

    summary = audit.summary()

    print(f"\n{'='*60}")
    print(f"审计摘要: {summary['total']} 个测试, {summary['passed']} 通过, {summary['failed']} 失败")
    print(f"{'='*60}")

    for r in summary["tests"]:
        status = "PASS" if r["passed"] else "FAIL"
        error = f" - {r['error']}" if r.get("error") else ""
        nan = r["details"].get("nan_count", 0)
        inf = r["details"].get("inf_count", 0)
        print(f"  [{status}] {r['name']} (NaN={nan}, Inf={inf}){error}")

    ts = datetime.now().strftime("%Y-%m-%d-%H%M")
    output_dir = "/sessions/modest-inspiring-dirac/mnt/analysis_v2/analysis_v2/docs"
    os.makedirs(output_dir, exist_ok=True)
    output_file = f"{output_dir}/numerical-audit-{ts}.md"

    with open(output_file, "w") as f:
        f.write(f"# 数值稳定性与精度审计报告\n\n")
        f.write(f"**审计时间**: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        f.write(f"## 摘要\n\n")
        f.write(f"- **总计测试**: {summary['total']}\n")
        f.write(f"- **通过**: {summary['passed']}\n")
        f.write(f"- **失败**: {summary['failed']}\n\n")
        f.write(f"## 测试结果详情\n\n")
        f.write(f"| 测试名称 | 状态 | NaN数量 | Inf数量 | 错误 |\n")
        f.write(f"|----------|------|---------|---------|------|\n")
        for r in summary["tests"]:
            status = "PASS" if r["passed"] else "FAIL"
            error = r.get("error", "") or ""
            nan = r["details"].get("nan_count", 0)
            inf = r["details"].get("inf_count", 0)
            f.write(f"| {r['name']} | {status} | {nan} | {inf} | {error} |\n")

        f.write(f"\n## 发现的问题\n\n")
        f.write(f"### 高优先级\n\n")
        for r in summary["tests"]:
            if not r["passed"]:
                f.write(f"#### {r['name']}\n")
                f.write(f"- 错误: {r.get('error', 'Unknown')}\n")
                f.write(f"- 详情: {r['details']}\n\n")

    print(f"\n报告已保存到: {output_file}")
