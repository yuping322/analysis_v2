"""
Numerical stability audit tests for factor computation.

Tests core numerical operations extracted from the factor modules:
- Parkinson volatility
- Garman-Klass volatility
- CCI (Commodity Channel Index)
- Sharpe ratio
- CR20 (动量指标)
- Intermittency index
- Jump ratio
- ROC (rate of change)
- BIAS (乖离率)
- Rank1M percentile

This script does NOT require live data — it tests the numerical functions
in isolation using synthetic inputs.
"""

import sys
import numpy as np
import pandas as pd
from typing import List, Dict, Any

# ── Test helper ──────────────────────────────────────────────────────────────

class TestResult:
    def __init__(self, name: str):
        self.name = name
        self.scenarios: List[Dict[str, Any]] = []

    def add(self, scenario: str, passed: bool, detail: str = ""):
        self.scenarios.append({
            "scenario": scenario,
            "passed": passed,
            "detail": detail,
        })

    @property
    def all_passed(self) -> bool:
        return all(s["passed"] for s in self.scenarios)

    @property
    def issues(self) -> List[Dict[str, Any]]:
        return [s for s in self.scenarios if not s["passed"]]

    def summary(self) -> str:
        p = sum(1 for s in self.scenarios if s["passed"])
        f = len(self.scenarios) - p
        return f"{p}/{len(self.scenarios)} passed, {f} failed"


# ── Extracted numerical functions (from factor source code) ──────────────────

def _parkinson_vol(high: pd.Series, low: pd.Series, window: int = 20) -> pd.Series:
    """Parkinson volatility — from volatility_extended.py."""
    hl_ratio = high / low
    hl_ratio = hl_ratio.replace(0, np.nan)
    log_hl = np.log(hl_ratio) ** 2
    result = np.sqrt(log_hl.rolling(window=window).mean() / (4 * np.log(2))) * np.sqrt(252)
    return result


def _garman_klass_vol(high: pd.Series, low: pd.Series, open_: pd.Series,
                      close: pd.Series, window: int = 20) -> pd.Series:
    """Garman-Klass volatility — from volatility_extended.py."""
    hl_ratio = high / low
    co_ratio = close / open_
    hl_ratio = hl_ratio.replace(0, np.nan)
    co_ratio = co_ratio.replace(0, np.nan)
    log_hl = np.log(hl_ratio) ** 2
    log_co = np.log(co_ratio) ** 2
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    gk_mean = gk.rolling(window=window).mean()
    gk_mean = gk_mean.clip(lower=0)
    result = np.sqrt(gk_mean) * np.sqrt(252)
    return result


def _cci(high: pd.Series, low: pd.Series, close: pd.Series,
         window: int = 14) -> pd.Series:
    """CCI — from momentum.py."""
    tp = (high + low + close) / 3
    tp_mean = tp.rolling(window=window).mean()
    tp_mad = tp.rolling(window=window).apply(
        lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (tp - tp_mean) / (0.015 * tp_mad.replace(0, np.nan))


def _sharpe_ratio(close: pd.Series, window: int = 20,
                  rf: float = 0.03) -> pd.Series:
    """Sharpe ratio — from risk.py."""
    returns = close.pct_change()
    ann_mean = returns.rolling(window=window).mean() * 252
    ann_std = returns.rolling(window=window).std() * np.sqrt(252)
    ann_std_safe = ann_std.replace(0, np.nan)
    result = (ann_mean - rf) / ann_std_safe
    return result


def _cr_20(high: pd.Series, low: pd.Series, window: int = 20) -> pd.Series:
    """CR指标 — from momentum.py."""
    prev_mid = (high + low).shift(1) / 2
    rise = (high - prev_mid).clip(lower=0)
    fall = (prev_mid - low).clip(lower=0)
    result = rise.rolling(window=window).sum() / fall.rolling(window=window).sum().replace(0, np.nan) * 100
    return result


def _intermittency(returns: pd.Series) -> float:
    """Intermittency index — from intraday_volatility.py."""
    r2_sum = float(np.sum(returns**2))
    r4_sum = float(np.sum(returns**4))
    if r4_sum == 0.0:
        return float('nan')
    return (r2_sum**2) / r4_sum


def _jump_ratio(returns: pd.Series) -> float:
    """Jump ratio — from intraday_volatility.py."""
    if len(returns) < 3:
        return float('nan')
    rv = float(np.sum(returns**2))
    if rv == 0.0:
        return 0.0
    abs_returns = returns.abs()
    bv = float(np.sqrt(np.pi / 2) * np.sum(abs_returns.iloc[1:].values * abs_returns.iloc[:-1].values))
    jump = max(rv - bv, 0.0)
    return jump / rv


def _roc(close: pd.Series, window: int = 12) -> pd.Series:
    """Rate of change — from indicators.py."""
    return (close - close.shift(window)) / close.shift(window) * 100


def _bias(close: pd.Series, window: int = 10) -> pd.Series:
    """BIAS 乖离率 — from technical.py."""
    ma_val = close.rolling(window=window).mean()
    return (close - ma_val) / ma_val * 100


def _rank_percentile(close: pd.Series, window: int = 20) -> pd.Series:
    """Rank1M percentile — from momentum.py."""
    returns = close.pct_change()

    def _rank(x):
        if len(x) < 2:
            return np.nan
        current = x[-1]
        rank = (x <= current).sum()
        return 1 - rank / len(x)

    return returns.rolling(window=window).apply(_rank, raw=True)


def _downside_risk(close: pd.Series, window: int = 20) -> pd.Series:
    """Downside risk — from volatility_extended.py."""
    returns = np.log(close / close.shift(1))

    def _downside_std(x):
        negative = x[x < 0]
        if len(negative) < 2:
            return np.nan
        return negative.std()

    return returns.rolling(window=window).apply(_downside_std, raw=False) * np.sqrt(252)


def _triex(close: pd.Series, span: int = 5) -> pd.Series:
    """TRIX — from momentum.py."""
    tr1 = close.ewm(span=span, adjust=False).mean()
    tr2 = tr1.ewm(span=span, adjust=False).mean()
    tr3 = tr2.ewm(span=span, adjust=False).mean()
    return (tr3 - tr3.shift(1)) / tr3.shift(1) * 100


# ── Test functions ───────────────────────────────────────────────────────────

def test_parkinson_vol() -> TestResult:
    r = TestResult("parkinson_vol_20")

    # Normal case
    dates = pd.date_range("2025-01-01", periods=60, freq="B")
    h = pd.Series(np.linspace(10, 12, 60), index=dates)
    l = pd.Series(np.linspace(9, 11, 60), index=dates)
    res = _parkinson_vol(h, l, 20)
    r.add("normal prices", res.notna().sum() > 0 and res.max() < 100,
          f"max={res.max():.4f}, valid={res.notna().sum()}")

    # All same values (hl_ratio = 1.0, log = 0, std = 0)
    h2 = pd.Series(np.full(60, 10.0), index=dates)
    l2 = pd.Series(np.full(60, 10.0), index=dates)
    res2 = _parkinson_vol(h2, l2, 20)
    r.add("all same (zero volatility)", res2.dropna().nunique() <= 1,
          f"unique values after dropna={res2.dropna().nunique()}")

    # Very close high/low (near-zero log)
    h3 = pd.Series(np.full(60, 10.0), index=dates)
    l3 = pd.Series(np.full(60, 10.0) + 1e-15, index=dates)
    try:
        res3 = _parkinson_vol(h3, l3, 20)
        has_inf = np.isinf(res3.dropna()).any()
        r.add("near-identical prices (1e-15 diff)", not has_inf,
              f"has_inf={has_inf}")
    except Exception as e:
        r.add("near-identical prices (1e-15 diff)", False, f"exception: {e}")

    # Zero low prices
    l4 = pd.Series(np.full(60, 0.0), index=dates)
    try:
        res4 = _parkinson_vol(h, l4, 20)
        nan_count = res4.isna().sum()
        r.add("zero low prices (replace 0 with nan)", nan_count > 0,
              f"NaN count={nan_count}, expected>0")
    except Exception as e:
        r.add("zero low prices (replace 0 with nan)", False, f"exception: {e}")

    # Extreme values
    h5 = pd.Series(np.full(60, 1e300), index=dates)
    l5 = pd.Series(np.full(60, 1e299), index=dates)
    try:
        res5 = _parkinson_vol(h5, l5, 20)
        has_nan = res5.isna().any()
        r.add("extreme large prices (1e300)", not has_nan,
              f"has_nan={has_nan}")
    except Exception as e:
        r.add("extreme large prices (1e300)", False, f"exception: {e}")

    # NaN in input
    h6 = h.copy()
    h6.iloc[10] = np.nan
    try:
        res6 = _parkinson_vol(h6, l, 20)
        r.add("NaN in high prices", True,
              f"handled gracefully, valid={res6.notna().sum()}")
    except Exception as e:
        r.add("NaN in high prices", False, f"exception: {e}")

    return r


def test_garman_klass_vol() -> TestResult:
    r = TestResult("garman_klass_vol_20")

    dates = pd.date_range("2025-01-01", periods=60, freq="B")
    h = pd.Series(np.linspace(10, 12, 60), index=dates)
    l = pd.Series(np.linspace(9, 11, 60), index=dates)
    o = pd.Series(np.linspace(9.5, 11.5, 60), index=dates)
    c = pd.Series(np.linspace(9.8, 11.8, 60), index=dates)

    # Normal
    res = _garman_klass_vol(h, l, o, c, 20)
    r.add("normal prices", res.notna().sum() > 0 and res.max() < 100,
          f"max={res.max():.4f}, valid={res.notna().sum()}")

    # Zero open (co_ratio would inf, replaced with nan)
    o2 = o.copy()
    o2.iloc[:20] = 0.0
    try:
        res2 = _garman_klass_vol(h, l, o2, c, 20)
        r.add("zero open price", True,
              f"valid={res2.notna().sum()}, no exception")
    except Exception as e:
        r.add("zero open price", False, f"exception: {e}")

    # All identical prices
    h2 = pd.Series(np.full(60, 10.0), index=dates)
    try:
        res3 = _garman_klass_vol(h2, h2, h2, h2, 20)
        is_zero = (res3.dropna() == 0).all()
        r.add("all identical prices", is_zero,
              f"all zero={is_zero}")
    except Exception as e:
        r.add("all identical prices", False, f"exception: {e}")

    # Negative GK before clip (potential sqrt of negative)
    # GK formula: 0.5 * log_hl - (2*ln(2)-1) * log_co
    # If log_co is very large and log_hl is small, gk can be negative
    h3 = pd.Series(np.full(60, 10.001), index=dates)
    l3 = pd.Series(np.full(60, 9.999), index=dates)
    o3 = pd.Series(np.full(60, 50.0), index=dates)  # huge open
    c3 = pd.Series(np.full(60, 1.0), index=dates)   # tiny close
    try:
        res4 = _garman_klass_vol(h3, l3, o3, c3, 20)
        has_neg_before_clip = False  # clip handles it
        r.add("extreme open/close ratio (clip protects)", not np.isnan(res4.dropna()).all(),
              f"has valid values")
    except Exception as e:
        r.add("extreme open/close ratio", False, f"exception: {e}")

    # NaN input
    h4 = h.copy()
    h4.iloc[5] = np.nan
    try:
        res5 = _garman_klass_vol(h4, l, o, c, 20)
        r.add("NaN in high", True, f"handled gracefully")
    except Exception as e:
        r.add("NaN in high", False, f"exception: {e}")

    return r


def test_cci() -> TestResult:
    r = TestResult("cci")

    dates = pd.date_range("2025-01-01", periods=60, freq="B")
    h = pd.Series(np.linspace(10, 12, 60), index=dates)
    l = pd.Series(np.linspace(9, 11, 60), index=dates)
    c = pd.Series(np.linspace(9.5, 11.5, 60), index=dates)

    # Normal
    res = _cci(h, l, c, 14)
    r.add("normal prices", res.notna().sum() > 0,
          f"valid={res.notna().sum()}")

    # Constant prices (tp_mad = 0, division by zero)
    h2 = pd.Series(np.full(60, 10.0), index=dates)
    l2 = pd.Series(np.full(60, 10.0), index=dates)
    c2 = pd.Series(np.full(60, 10.0), index=dates)
    try:
        res2 = _cci(h2, l2, c2, 14)
        nan_after_window = res2.iloc[14:].isna().all()
        r.add("constant prices (tp_mad=0)", nan_after_window,
              f"post-window all NaN={nan_after_window}")
    except Exception as e:
        r.add("constant prices (tp_mad=0)", False, f"exception: {e}")

    # Near-constant (MAD extremely small)
    h3 = pd.Series(np.full(60, 10.0) + np.linspace(0, 1e-14, 60), index=dates)
    l3 = pd.Series(np.full(60, 10.0), index=dates)
    c3 = pd.Series(np.full(60, 10.0), index=dates)
    try:
        res3 = _cci(h3, l3, c3, 14)
        has_inf = np.isinf(res3.dropna()).any()
        r.add("near-constant (MAD ~1e-14)", not has_inf,
              f"has_inf={has_inf}")
    except Exception as e:
        r.add("near-constant (MAD ~1e-14)", False, f"exception: {e}")

    # NaN input
    h4 = h.copy()
    h4.iloc[10] = np.nan
    try:
        res4 = _cci(h4, l, c, 14)
        r.add("NaN in high", True, f"handled gracefully")
    except Exception as e:
        r.add("NaN in high", False, f"exception: {e}")

    return r


def test_sharpe_ratio() -> TestResult:
    r = TestResult("sharpe_ratio_20")

    dates = pd.date_range("2025-01-01", periods=60, freq="B")

    # Normal
    c = pd.Series(np.linspace(10, 12, 60), index=dates)
    res = _sharpe_ratio(c, 20)
    r.add("normal prices", res.notna().sum() > 0,
          f"valid={res.notna().sum()}")

    # Constant prices (std = 0, ann_std_safe = nan)
    c2 = pd.Series(np.full(60, 10.0), index=dates)
    try:
        res2 = _sharpe_ratio(c2, 20)
        nan_after_window = res2.iloc[20:].isna().all()
        r.add("constant prices (std=0)", nan_after_window,
              f"post-window all NaN={nan_after_window}")
    except Exception as e:
        r.add("constant prices (std=0)", False, f"exception: {e}")

    # Near-constant std
    c3 = pd.Series(np.full(60, 10.0) + np.linspace(0, 1e-14, 60), index=dates)
    try:
        res3 = _sharpe_ratio(c3, 20)
        has_inf = np.isinf(res3.dropna()).any()
        r.add("near-constant prices (std ~1e-14)", not has_inf,
              f"has_inf={has_inf}")
    except Exception as e:
        r.add("near-constant prices (std ~1e-14)", False, f"exception: {e}")

    # Very short series
    c4 = pd.Series([10.0, 10.1], index=dates[:2])
    try:
        res4 = _sharpe_ratio(c4, 20)
        r.add("short series (2 points)", True,
              f"no exception, valid={res4.notna().sum()}")
    except Exception as e:
        r.add("short series (2 points)", False, f"exception: {e}")

    return r


def test_cr_20() -> TestResult:
    r = TestResult("cr_20")

    dates = pd.date_range("2025-01-01", periods=60, freq="B")
    h = pd.Series(np.linspace(10, 12, 60), index=dates)
    l = pd.Series(np.linspace(9, 11, 60), index=dates)

    # Normal
    res = _cr_20(h, l, 20)
    r.add("normal prices", res.notna().sum() > 0,
          f"valid={res.notna().sum()}")

    # Constant prices (fall = 0, division by zero)
    h2 = pd.Series(np.full(60, 10.0), index=dates)
    l2 = pd.Series(np.full(60, 10.0), index=dates)
    try:
        res2 = _cr_20(h2, l2, 20)
        nan_count = res2.isna().sum()
        r.add("constant prices (fall=0)", nan_count > 0,
              f"NaN count={nan_count}, protected by replace(0, nan)")
    except Exception as e:
        r.add("constant prices (fall=0)", False, f"exception: {e}")

    return r


def test_intermittency() -> TestResult:
    r = TestResult("intermittency")

    # Normal
    returns = pd.Series(np.random.RandomState(42).normal(0, 0.01, 50))
    res = _intermittency(returns)
    r.add("normal returns", 0 < res < 100, f"result={res:.4f}")

    # All zeros
    ret_zero = pd.Series(np.zeros(50))
    res_zero = _intermittency(ret_zero)
    r.add("all zero returns", np.isnan(res_zero),
          f"result={res_zero} (should be NaN)")

    # All same small value
    ret_same = pd.Series(np.full(50, 0.001))
    res_same = _intermittency(ret_same)
    r.add("all same small returns", res_same > 0, f"result={res_same:.4f}")

    # Mixed with NaN
    ret_nan = returns.copy()
    ret_nan.iloc[5] = np.nan
    try:
        res_nan = _intermittency(ret_nan)
        r.add("NaN in returns", True, f"result={res_nan}")
    except Exception as e:
        r.add("NaN in returns", False, f"exception: {e}")

    # Large values
    ret_large = pd.Series(np.random.RandomState(42).normal(0, 100, 50))
    try:
        res_large = _intermittency(ret_large)
        r.add("large variance returns", np.isfinite(res_large),
              f"is_finite={np.isfinite(res_large)}, result={res_large:.4e}")
    except Exception as e:
        r.add("large variance returns", False, f"exception: {e}")

    return r


def test_jump_ratio() -> TestResult:
    r = TestResult("jump_ratio")

    # Normal
    returns = pd.Series(np.random.RandomState(42).normal(0, 0.01, 50))
    res = _jump_ratio(returns)
    r.add("normal returns", 0 <= res <= 1, f"result={res:.4f}")

    # All zeros
    ret_zero = pd.Series(np.zeros(50))
    res_zero = _jump_ratio(ret_zero)
    r.add("all zero returns", res_zero == 0.0, f"result={res_zero}")

    # Short series
    ret_short = pd.Series([0.01, 0.02])
    res_short = _jump_ratio(ret_short)
    r.add("too short series (2 points)", np.isnan(res_short),
          f"result={res_short} (should be NaN)")

    return r


def test_roc() -> TestResult:
    r = TestResult("roc")

    dates = pd.date_range("2025-01-01", periods=60, freq="B")
    c = pd.Series(np.linspace(10, 12, 60), index=dates)

    # Normal
    res = _roc(c, 12)
    r.add("normal prices", res.notna().sum() > 12,
          f"valid={res.notna().sum()}")

    # Zero price at shift position
    c2 = c.copy()
    c2.iloc[10] = 0.0
    try:
        res2 = _roc(c2, 12)
        has_inf = np.isinf(res2.dropna()).any()
        r.add("zero price (division by zero)", not has_inf,
              f"has_inf={has_inf}")
    except Exception as e:
        r.add("zero price (division by zero)", False, f"exception: {e}")

    return r


def test_bias() -> TestResult:
    r = TestResult("bias")

    dates = pd.date_range("2025-01-01", periods=60, freq="B")

    # Normal
    c = pd.Series(np.linspace(10, 12, 60), index=dates)
    res = _bias(c, 10)
    r.add("normal prices", res.notna().sum() > 10,
          f"valid={res.notna().sum()}")

    # Zero prices
    c2 = pd.Series(np.full(60, 0.0), index=dates)
    try:
        res2 = _bias(c2, 10)
        has_inf = np.isinf(res2.dropna()).any()
        r.add("all zero prices (MA=0)", not has_inf,
              f"has_inf={has_inf}")
    except Exception as e:
        r.add("all zero prices (MA=0)", False, f"exception: {e}")

    return r


def test_rank_percentile() -> TestResult:
    r = TestResult("rank_1m")

    dates = pd.date_range("2025-01-01", periods=60, freq="B")
    c = pd.Series(np.linspace(10, 12, 60), index=dates)

    # Normal
    res = _rank_percentile(c, 20)
    r.add("normal prices", res.notna().sum() > 20,
          f"valid={res.notna().sum()}")

    # All same
    c2 = pd.Series(np.full(60, 10.0), index=dates)
    try:
        res2 = _rank_percentile(c2, 20)
        valid = res2.dropna()
        all_in_range = ((valid >= 0) & (valid <= 1)).all() if len(valid) > 0 else True
        r.add("all same returns", all_in_range,
              f"all in [0,1]={all_in_range}")
    except Exception as e:
        r.add("all same returns", False, f"exception: {e}")

    return r


def test_downside_risk() -> TestResult:
    r = TestResult("downside_risk")

    dates = pd.date_range("2025-01-01", periods=60, freq="B")

    # Normal
    c = pd.Series(np.linspace(10, 12, 60), index=dates)
    c.iloc[10] = 15  # introduce a drop
    c.iloc[20] = 8
    res = _downside_risk(c, 20)
    r.add("normal prices with drops", res.notna().sum() > 20,
          f"valid={res.notna().sum()}")

    # Constant prices (no negative returns)
    c2 = pd.Series(np.full(60, 10.0), index=dates)
    try:
        res2 = _downside_risk(c2, 20)
        all_nan = res2.iloc[20:].isna().all()
        r.add("constant prices (no negatives)", all_nan,
              f"post-window all NaN={all_nan}")
    except Exception as e:
        r.add("constant prices (no negatives)", False, f"exception: {e}")

    # Only positive returns
    c3 = pd.Series(np.linspace(10, 12, 60), index=dates)
    try:
        res3 = _downside_risk(c3, 20)
        r.add("only positive returns", True,
              f"handled gracefully")
    except Exception as e:
        r.add("only positive returns", False, f"exception: {e}")

    return r


def test_triex() -> TestResult:
    r = TestResult("trix_5")

    dates = pd.date_range("2025-01-01", periods=60, freq="B")
    c = pd.Series(np.linspace(10, 12, 60), index=dates)

    # Normal
    res = _triex(c, 5)
    r.add("normal prices", res.notna().sum() > 1,
          f"valid={res.notna().sum()}")

    # Constant prices (tr3.shift(1) != 0, so no div-by-zero)
    c2 = pd.Series(np.full(60, 10.0), index=dates)
    try:
        res2 = _triex(c2, 5)
        # tr3 is constant 10, tr3.shift(1) = 10, (10-10)/10 = 0
        is_zero = (res2.dropna() == 0).all() if res2.dropna().shape[0] > 0 else True
        r.add("constant prices", is_zero,
              f"all zero={is_zero}")
    except Exception as e:
        r.add("constant prices", False, f"exception: {e}")

    # Zero prices (tr3.shift(1) = 0, div-by-zero)
    c3 = pd.Series(np.full(60, 0.0), index=dates)
    try:
        res3 = _triex(c3, 5)
        has_inf = np.isinf(res3.dropna()).any()
        r.add("all zero prices", not has_inf,
              f"has_inf={has_inf}")
    except Exception as e:
        r.add("all zero prices", False, f"exception: {e}")

    return r


# ── Main ─────────────────────────────────────────────────────────────────────

def run_all() -> List[TestResult]:
    tests = [
        test_parkinson_vol,
        test_garman_klass_vol,
        test_cci,
        test_sharpe_ratio,
        test_cr_20,
        test_intermittency,
        test_jump_ratio,
        test_roc,
        test_bias,
        test_rank_percentile,
        test_downside_risk,
        test_triex,
    ]
    results = []
    for fn in tests:
        try:
            r = fn()
            results.append(r)
        except Exception as e:
            r = TestResult(fn.__name__)
            r.add("setup", False, f"test setup failed: {e}")
            results.append(r)
    return results


if __name__ == "__main__":
    results = run_all()
    print("=" * 80)
    print("NUMERICAL STABILITY AUDIT — Test Results")
    print("=" * 80)
    for r in results:
        status = "PASS" if r.all_passed else "ISSUES"
        print(f"\n[{status}] {r.name}: {r.summary()}")
        for s in r.scenarios:
            mark = "OK" if s["passed"] else "FAIL"
            print(f"  [{mark}] {s['scenario']}: {s['detail']}")
