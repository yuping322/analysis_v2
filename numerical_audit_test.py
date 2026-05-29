"""
Numerical Stability & Precision Audit

Tests 8 factors + indicator functions for:
- Division by zero / near-zero
- Overflow (1e308)
- NaN / inf propagation
- Precision loss (1e-10 scale)
- All-identical inputs (std=0)
"""

import numpy as np
import pandas as pd
import sys

sys.path.insert(0, "/sessions/practical-ecstatic-cray/mnt/analysis_v2")

from analysis_v2.indicators.indicators import (
    volatility, rsi, kdj, wr, boll, macd, cci, atr
)
from analysis_v2.core.utils import safe_divide


# ── helpers ──────────────────────────────────────────────────────────────────

def series(values, index=None):
    if index is None:
        index = pd.date_range("2020-01-01", periods=len(values), freq="B")
    return pd.Series(values, index=index, dtype=float)


def close_20(vals=None):
    base = np.array([100.0] * 20) if vals is None else np.array(vals, dtype=float)
    return series(base)


def hloc_20():
    h = series([105.0, 103.0] * 10)
    l = series([97.0,  99.0]  * 10)
    c = series([100.0]* 20)
    return h, l, c


# ── test runners ─────────────────────────────────────────────────────────────

def test_div_zero(f, has_close, has_hlc, name):
    issues = []
    if has_close:
        # denom = 0
        s = series([100.0] * 19 + [0.0])
        try:
            result = f(s)
            if result.iloc[-1] is not np.nan and not pd.isna(result.iloc[-1]) and not np.isinf(result.iloc[-1]):
                issues.append(("UNEXPECTED inf", name, "denom=0 gave finite result"))
        except Exception as e:
            issues.append(("RAISES", name, f"denom=0: {e}"))
        # denom near-zero
        s2 = series([100.0] * 19 + [1e-15])
        try:
            result = f(s2)
        except Exception as e:
            issues.append(("RAISES", name, f"denom~0: {e}"))

    if has_hlc:
        h, l, c = hloc_20()
        c_eq = series([100.0] * 20)
        try:
            _ = f(h, l, c_eq)
        except Exception as e:
            issues.append(("RAISES", name, f"high==low: {e}"))

    return issues


def test_overflow(f, has_close, has_hlc, name):
    issues = []
    if has_close:
        s_big = series([1e308] * 20)
        try:
            f(s_big)
        except Exception as e:
            issues.append(("RAISES", name, f"overflow close: {e}"))
        s_negbig = series([-1e308] + [100.0] * 19)
        try:
            f(s_negbig)
        except Exception as e:
            issues.append(("RAISES", name, f"neg_overflow: {e}"))
    if has_hlc:
        h, l, c = hloc_20()
        c_big = series([1e308] * 20)
        try:
            _ = f(h, l, c_big)
        except Exception as e:
            issues.append(("RAISES", name, f"overflow hlc: {e}"))
    return issues


def test_nan_inf(f, has_close, has_hlc, name):
    issues = []
    if has_close:
        s_nan = series([100.0] * 10 + [np.nan] + [100.0] * 9)
        try:
            f(s_nan)
        except Exception as e:
            issues.append(("RAISES", name, f"NaN input: {e}"))
        s_inf = series([100.0] * 10 + [np.inf] + [100.0] * 9)
        try:
            f(s_inf)
        except Exception as e:
            issues.append(("RAISES", name, f"inf input: {e}"))
    if has_hlc:
        h, l, c = hloc_20()
        c_nan = series([100.0] * 10 + [np.nan] + [100.0] * 9)
        try:
            _ = f(h, l, c_nan)
        except Exception as e:
            issues.append(("RAISES", name, f"NaN hlc: {e}"))
    return issues


def test_precision(f, has_close, name):
    issues = []
    if has_close:
        s_a = series([1.0000000001] * 20)
        s_b = series([1.0000000002] * 20)
        try:
            r_a = f(s_a)
            r_b = f(s_b)
            valid_a = r_a.dropna()
            valid_b = r_b.dropna()
            if len(valid_a) > 0 and len(valid_b) > 0:
                diff = abs(float(valid_a.iloc[-1]) - float(valid_b.iloc[-1]))
                if diff > 1e-6:
                    issues.append(("PRECISION_LOSS", name, f"diff={diff:.2e}"))
        except Exception as e:
            issues.append(("RAISES", name, f"precision: {e}"))
    return issues


def test_all_same(f, has_close, has_hlc, name):
    issues = []
    if has_close:
        s = series([100.0] * 20)
        try:
            f(s)
        except Exception as e:
            issues.append(("RAISES", name, f"flat input: {e}"))
    if has_hlc:
        h = series([100.0] * 20)
        try:
            _ = f(h, h, h)
        except Exception as e:
            issues.append(("RAISES", name, f"flat hlc: {e}"))
    return issues


# ── wrappers for factor-like computations ──────────────────────────────────

def _parkinson(close):
    high = series([close.iloc[i] * 1.02 for i in range(len(close))])
    low  = series([close.iloc[i] * 0.98 for i in range(len(close))])
    ratio = safe_divide(high, low).clip(lower=1e-10)
    log_hl = np.log(ratio) ** 2
    result = np.sqrt(log_hl.rolling(20).mean() / (4 * np.log(2))) * np.sqrt(252)
    return result


def _garman_klass(close):
    high  = series([close.iloc[i] * 1.02 for i in range(len(close))])
    low   = series([close.iloc[i] * 0.98 for i in range(len(close))])
    open_ = series([close.iloc[i] * 1.01 for i in range(len(close))])
    hl_ratio = safe_divide(high, low).clip(lower=1e-10)
    co_ratio = safe_divide(close, open_).clip(lower=1e-10)
    log_hl = np.log(hl_ratio) ** 2
    log_co = np.log(co_ratio) ** 2
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    gk_mean = gk.rolling(20).mean()
    gk_mean = np.maximum(gk_mean, 0)
    result = np.sqrt(gk_mean) * np.sqrt(252)
    return result


def _downside_risk(close):
    returns = safe_divide(close, close.shift(1))
    with np.errstate(divide="ignore", invalid="ignore"):
        log_returns = np.log(returns)
    returns = pd.Series(log_returns.values, index=close.index)
    def _downside_std(x):
        negative = x[x < 0]
        if len(negative) < 2:
            return 0.0
        return negative.std()
    result = returns.rolling(20).apply(_downside_std, raw=False) * np.sqrt(252)
    return result


def _sharpe_ratio(close):
    returns = close.pct_change(fill_method=None)
    rf = 0.03
    ann_mean = returns.rolling(20, min_periods=20).mean() * 252
    ann_std  = returns.rolling(20, min_periods=20).std() * np.sqrt(252)
    ann_std_safe = ann_std.replace(0, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (ann_mean - rf) / ann_std_safe
        result = result.where(ann_std_safe >= 1e-10, other=np.nan)
    return result


def _var95(close):
    returns = safe_divide(close, close.shift(1))
    with np.errstate(divide="ignore", invalid="ignore"):
        log_returns = np.log(returns)
    returns = pd.Series(log_returns.values, index=close.index)
    def _safe_quantile(x):
        valid = x[~pd.isna(x)]
        if len(valid) < 2:
            return np.nan
        if valid.nunique() <= 1:
            return np.nan
        return pd.Series(valid).quantile(0.05)
    result = returns.rolling(20, min_periods=20).apply(_safe_quantile, raw=False)
    return result


# ── test cases ─────────────────────────────────────────────────────────────

test_cases = [
    # (name, func, has_close, has_hlc)
    ("volatility_20",        lambda c: volatility(c, window=20, annualize=True), True, False),
    ("volatility_60",        lambda c: volatility(c, window=60, annualize=True), True, False),
    ("atr_norm",             lambda c: atr(c, c, c, 14),                           True, False),
    ("parkinson_vol_20",     _parkinson,                                          True, False),
    ("garman_klass_vol_20",  _garman_klass,                                       True, False),
    ("downside_risk",        _downside_risk,                                      True, False),
    ("sharpe_ratio_20",      _sharpe_ratio,                                       True, False),
    ("var_95_20",           _var95,                                              True, False),
    ("rsi_14",              lambda c: rsi(c, 14),                                 True, False),
    ("kdj_9",               lambda c: kdj(c, c, c, 9),                            False, True),
    ("wr_14",               lambda c: wr(c, c, c, 14),                             False, True),
    ("boll_20",             lambda c: boll(c, 20),                                 True, False),
    ("macd_12_26_9",        lambda c: macd(c),                                     True, False),
    ("cci_14",              lambda c: cci(c, c, c, 14),                           False, True),
    ("safe_divide_direct",   lambda c: safe_divide(c, c.shift(1)),                 True, False),
]


# ── run all tests ─────────────────────────────────────────────────────────────

def run_all():
    total_issues = []
    for name, f, has_close, has_hlc in test_cases:
        print(f"\n{'='*60}")
        print(f"Testing: {name}")
        print("-" * 60)

        for scenario, tester in [
            ("DIV_ZERO",  lambda: test_div_zero(f, has_close, has_hlc, name)),
            ("OVERFLOW",  lambda: test_overflow(f, has_close, has_hlc, name)),
            ("NAN_INF",   lambda: test_nan_inf(f, has_close, has_hlc, name)),
            ("PRECISION", lambda: test_precision(f, has_close, name)),
            ("ALL_SAME",  lambda: test_all_same(f, has_close, has_hlc, name)),
        ]:
            issues = tester()
            if issues:
                for issue in issues:
                    print(f"  [{scenario}] {issue[0]}: {issue[1]} -- {issue[2]}")
                    total_issues.append((name, scenario) + issue)
            else:
                print(f"  [{scenario}] OK")

    print(f"\n{'='*60}")
    print(f"SUMMARY: {len(total_issues)} issue(s) found")
    for item in total_issues:
        print(f"  {item}")
    return total_issues


if __name__ == "__main__":
    run_all()
