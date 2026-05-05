"""
数值稳定性与精度审计脚本
测试选定因子的数值行为：除零、溢出、精度、NaN、无穷
"""
import numpy as np
import pandas as pd
from unittest.mock import MagicMock

BASE_PRICE = 100.0


def make_df(high, low, close, open_=None, volume=None):
    if open_ is None:
        open_ = close * 0.99
    if volume is None:
        volume = pd.Series(1_000_000, index=range(len(close)))
    date = pd.date_range("2024-01-01", periods=len(close), freq="B")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=date)


class MockDataSource:
    def __init__(self, df):
        self._df = df

    def get_stock_daily(self, symbol, end_date=None, count=None, adjust="qfq"):
        return self._df.copy()


def safe_divide(a, b, fill=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        r = a / b
        return pd.Series(np.where(np.isfinite(r), r, fill), index=a.index)


def trim_result(s, count):
    return s.tail(count) if count else s


SCENARIOS = {
    "div_zero": {
        "desc": "分母为 0（全部相等价格）",
        "high": pd.Series([100.0] * 300),
        "low": pd.Series([100.0] * 300),
        "close": pd.Series([100.0] * 300),
    },
    "near_zero_denom": {
        "desc": "分母接近 0（1e-15）",
        "high": pd.Series([100.0 + 1e-15] * 300),
        "low": pd.Series([100.0 - 1e-15] * 300),
        "close": pd.Series([100.0] * 300),
    },
    "all_same": {
        "desc": "全相同值（标准差=0）",
        "high": pd.Series([100.0] * 300),
        "low": pd.Series([100.0] * 300),
        "close": pd.Series([100.0] * 300),
    },
    "overflow_pos": {
        "desc": "溢出（1e308）",
        "high": pd.Series([1e308] * 300),
        "low": pd.Series([1e308 - 1.0] * 300),
        "close": pd.Series([1e308 - 0.5] * 300),
    },
    "overflow_neg": {
        "desc": "溢出（-1e308）",
        "high": pd.Series([-1e308 + 0.5] * 300),
        "low": pd.Series([-1e308] * 300),
        "close": pd.Series([-1e308 + 0.5] * 300),
    },
    "nan_input": {
        "desc": "NaN 输入",
        "high": pd.Series([100.0] * 50 + [np.nan] * 250),
        "low": pd.Series([100.0] * 50 + [np.nan] * 250),
        "close": pd.Series([100.0] * 50 + [np.nan] * 250),
    },
    "inf_input": {
        "desc": "inf 输入",
        "high": pd.Series([np.inf] * 300),
        "low": pd.Series([1.0] * 300),
        "close": pd.Series([2.0] * 300),
    },
    "precision_diff": {
        "desc": "微小精度差异（1.0000000001 vs 1.0000000002）",
        "high": pd.Series([100.0000000001] * 300),
        "low": pd.Series([99.9999999999] * 300),
        "close": pd.Series([100.0000000002] * 300),
    },
}


def run_scenario(factor_fn, scenario_name, scenario):
    try:
        df = make_df(scenario["high"], scenario["low"], scenario["close"])
        ds = MockDataSource(df)

        class _Mock:
            data_source = ds

        result = factor_fn(_Mock(), None, count=20)

        issues = []
        nans = result.isna().sum()
        infs = np.isinf(result.dropna()).sum()

        if nans == len(result) and scenario_name not in ("nan_input",):
            issues.append(f"全部 NaN（{nans}/{len(result)}）")
        elif nans > 0 and scenario_name not in ("nan_input",):
            issues.append(f"含 NaN（{nans}/{len(result)}）")
        if infs > 0:
            issues.append(f"含 inf（{infs}个）")

        ok = len(issues) == 0 or (scenario_name in ("nan_input", "inf_input") and nans > 0)
        msg = "PASS" if ok else f"ISSUE: {', '.join(issues)}"
        return ok, msg, result
    except Exception as e:
        return False, f"EXCEPTION: {type(e).__name__}: {e}", None


# ═══════════════════════════════════════════════════════════════
# 因子计算逻辑（内联，不依赖 FactorBase）
# ═══════════════════════════════════════════════════════════════

def atrnorm_factor(mock, end_date, count):
    from analysis_v2.indicators import atr
    df = mock.data_source.get_stock_daily("TEST", end_date=end_date, count=count + 250)
    atr_val = atr(df['high'], df['low'], df['close'], 14)
    return trim_result(safe_divide(atr_val, df['close']), count)


def parkinson_factor(mock, end_date, count):
    df = mock.data_source.get_stock_daily("TEST", end_date=end_date, count=count + 250)
    hl_ratio = safe_divide(df['high'], df['low'])
    log_hl = np.log(hl_ratio) ** 2
    result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(252)
    return trim_result(result, count)


def garman_klass_factor(mock, end_date, count):
    df = mock.data_source.get_stock_daily("TEST", end_date=end_date, count=count + 250)
    hl_ratio = safe_divide(df['high'], df['low'])
    co_ratio = safe_divide(df['close'], df['open'])
    log_hl = np.log(hl_ratio) ** 2
    log_co = np.log(co_ratio) ** 2
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    gk_mean = gk.rolling(window=20).mean().clip(lower=0)
    result = np.sqrt(gk_mean) * np.sqrt(252)
    return trim_result(result, count)


def downside_risk_factor(mock, end_date, count):
    df = mock.data_source.get_stock_daily("TEST", end_date=end_date, count=count + 250)
    returns = safe_divide(df['close'], df['close'].shift(1))
    returns = returns.replace(0, np.nan)
    returns = np.log(returns)

    def _downside_std(x):
        neg = x[x < 0]
        return neg.std() if len(neg) >= 2 else 0.0

    result = returns.rolling(window=20).apply(_downside_std, raw=False) * np.sqrt(252)
    return trim_result(result, count)


def sharpe_factor(mock, end_date, count):
    df = mock.data_source.get_stock_daily("TEST", end_date=end_date, count=count + 250)
    returns = df['close'].pct_change(fill_method=None)
    rf = 0.03
    ann_mean = returns.rolling(window=20).mean() * 252
    ann_std = returns.rolling(window=20).std() * np.sqrt(252)
    ann_std_safe = ann_std.replace(0, np.nan)
    result = (ann_mean - rf) / ann_std_safe
    return trim_result(result, count)


def variance_factor(mock, end_date, count):
    df = mock.data_source.get_stock_daily("TEST", end_date=end_date, count=count + 250)
    returns = df['close'].pct_change(fill_method=None)
    result = returns.rolling(window=20).var() * 252
    return trim_result(result, count)


def bbic_factor(mock, end_date, count):
    df = mock.data_source.get_stock_daily("TEST", end_date=end_date, count=count + 250)
    ma3 = df['close'].rolling(window=3).mean()
    ma6 = df['close'].rolling(window=6).mean()
    ma12 = df['close'].rolling(window=12).mean()
    ma24 = df['close'].rolling(window=24).mean()
    bbi = (ma3 + ma6 + ma12 + ma24) / 4
    result = safe_divide(bbi, df['close'])
    return trim_result(result, count)


FACTORS = [
    ("ATRNorm", atrnorm_factor),
    ("ParkinsonVol", parkinson_factor),
    ("GarmanKlassVol", garman_klass_factor),
    ("DownsideRisk", downside_risk_factor),
    ("SharpeRatio20", sharpe_factor),
    ("Variance20", variance_factor),
    ("BBIC", bbic_factor),
]


if __name__ == "__main__":
    print("=" * 70)
    print("数值稳定性与精度审计")
    print("=" * 70)
    all_results = {}

    for fname, fcompute in FACTORS:
        print(f"\n-- {fname} --")
        all_results[fname] = {}
        for scen_name, scen in SCENARIOS.items():
            ok, msg, res = run_scenario(fcompute, scen_name, scen)
            flag = "OK" if ok else "FAIL"
            print(f"  [{flag}] {scen_name:25s} | {scen['desc'][:40]:40s} | {msg}")
            all_results[fname][scen_name] = (ok, msg)

    print("\n" + "=" * 70)
    print("汇总")
    print("=" * 70)
    for fname, fres in all_results.items():
        fails = [s for s, (ok, _) in fres.items() if not ok]
        print(f"  {fname:20s}: {len(fails)} 个失败 → {fails if fails else '全部通过'}")