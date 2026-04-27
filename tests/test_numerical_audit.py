"""
Numerical Stability Audit Test Suite - FIXED
"""

import sys
import json
import warnings
import importlib.util
from collections import defaultdict

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location('indicators', '/tmp/analysis_repo/analysis_v2/indicators/indicators.py')
indicators = importlib.util.module_from_spec(spec)
spec.loader.exec_module(indicators)

rsi = indicators.rsi
kdj = indicators.kdj
atr = indicators.atr
macd = indicators.macd
boll = indicators.boll


def make_ohlcv(n=100, open=None, high=None, low=None, close=None, volume=None):
    idx = pd.date_range("2025-01-01", periods=n, freq="B")
    if close is None:
        close = 10 + np.cumsum(np.random.RandomState(42).normal(0, 0.1, n))
        close = np.abs(close) + 0.01
    if high is None:
        high = close * 1.02
    if low is None:
        low = close * 0.98
    if open is None:
        open = (high + low) / 2
    if volume is None:
        volume = np.ones(n) * 1e6
    return pd.DataFrame({
        "open": np.asarray(open, dtype=float),
        "high": np.asarray(high, dtype=float),
        "low": np.asarray(low, dtype=float),
        "close": np.asarray(close, dtype=float),
        "volume": np.asarray(volume, dtype=float),
    }, index=idx)


def run_test(label, func):
    caught_warnings = []
    caught_errors = []
    output = None
    output_dtype = None
    has_nan = False
    has_inf = False
    output_stats = {}

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            output = func()
        except Exception as e:
            caught_errors.append(f"{type(e).__name__}: {e}")

    for warning in w:
        caught_warnings.append(f"{warning.category.__name__}: {warning.message}")

    if output is not None:
        if isinstance(output, pd.Series):
            has_nan = output.isna().any()
            # Properly separate NaN from inf
            is_nan_mask = output.isna()
            is_inf_mask = ~np.isfinite(output) & ~is_nan_mask
            has_inf = is_inf_mask.any()
            output_dtype = str(output.dtype)
            finite_vals = output[np.isfinite(output)]
            output_stats = {
                "min": float(finite_vals.min()) if len(finite_vals) > 0 else None,
                "max": float(finite_vals.max()) if len(finite_vals) > 0 else None,
                "mean": float(finite_vals.mean()) if len(finite_vals) > 0 else None,
                "nan_count": int(output.isna().sum()),
                "inf_count": int(is_inf_mask.sum()),
                "length": len(output),
            }
        elif isinstance(output, pd.DataFrame):
            numeric_cols = output.select_dtypes(include=[np.number])
            has_nan = numeric_cols.isna().any().any()
            vals = numeric_cols.values
            is_nan = np.isnan(vals)
            is_inf = np.isinf(vals)
            has_inf = is_inf.any()
            output_dtype = str(numeric_cols.dtypes.to_dict())
            output_stats = {
                "nan_count": int(is_nan.sum()),
                "inf_count": int(is_inf.sum()),
                "shape": list(output.shape),
            }
        elif isinstance(output, np.ndarray):
            has_nan = bool(np.isnan(output).any())
            has_inf = bool(np.isinf(output).any())
            output_dtype = str(output.dtype)
            finite_mask = np.isfinite(output)
            output_stats = {
                "min": float(np.nanmin(output)) if finite_mask.any() else None,
                "max": float(np.nanmax(output)) if finite_mask.any() else None,
                "nan_count": int(np.isnan(output).sum()),
                "inf_count": int(np.isinf(output).sum()),
            }
        else:
            output_dtype = type(output).__name__

    return {
        "label": label,
        "error": caught_errors[0] if caught_errors else None,
        "errors": caught_errors,
        "warnings": caught_warnings[:5],
        "has_nan": has_nan,
        "has_inf": has_inf,
        "dtype": output_dtype,
        "stats": output_stats,
    }


def _atr_norm(high, low, close, window=14):
    atr_val = atr(high, low, close, window)
    return atr_val / close


def _parkinson_vol(high, low, window=20):
    hl_ratio = high / low
    hl_ratio = hl_ratio.replace(0, np.nan)
    log_hl = np.log(hl_ratio) ** 2
    return np.sqrt(log_hl.rolling(window=window).mean() / (4 * np.log(2))) * np.sqrt(252)


def _garman_klass_vol(ohlc, window=20):
    hl_ratio = ohlc['high'] / ohlc['low']
    co_ratio = ohlc['close'] / ohlc['open']
    hl_ratio = hl_ratio.replace(0, np.nan)
    co_ratio = co_ratio.replace(0, np.nan)
    log_hl = np.log(hl_ratio) ** 2
    log_co = np.log(co_ratio) ** 2
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    gk_mean = gk.rolling(window=window).mean()
    gk_mean = gk_mean.clip(lower=0)
    return np.sqrt(gk_mean) * np.sqrt(252)


def _cci_func(high, low, close, window=10):
    tp = (high + low + close) / 3
    tp_mean = tp.rolling(window=window).mean()
    tp_mad = tp.rolling(window=window).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (tp - tp_mean) / (0.015 * tp_mad.replace(0, np.nan))


def _mass_func(high, low, n1=9, n2=25, m=6):
    def _safe_ema(s, span):
        return s.ewm(span=span, adjust=False).mean()
    def _safe_divide(num, denom, default=np.nan):
        return num / denom.replace(0, np.nan)
    ema1 = _safe_ema(high - low, n1)
    ema2 = _safe_ema(ema1, n2)
    ratio = _safe_divide(ema1, ema2)
    return ratio.rolling(window=m).sum()


def _log_return(close, shift=1):
    return np.log(close / close.shift(shift))


def _volatility(close, window=20):
    returns = close.pct_change()
    return returns.rolling(window=window).std() * np.sqrt(252)


def _downside_risk(close, window=20):
    returns = np.log(close / close.shift(1))
    def _downside_std(x):
        negative = x[x < 0]
        if len(negative) < 2:
            return np.nan
        return negative.std()
    return returns.rolling(window=window).apply(_downside_std, raw=False) * np.sqrt(252)


def _reversal_10(close, window=10):
    ret = close / close.shift(window) - 1
    return -ret


# Build scenarios
N = 100
rng = np.random.RandomState(42)
base_close = 10 + np.cumsum(rng.normal(0, 0.05, N))
base_close = np.abs(base_close) + 0.1
base_high = base_close * 1.02
base_low = base_close * 0.98
base_open = (base_high + base_low) / 2
base_volume = np.ones(N) * 1e6

scenarios = {
    "normal": make_ohlcv(N, base_open, base_high, base_low, base_close, base_volume),
    "zero_close": make_ohlcv(N,
        open=np.ones(N) * 10, high=np.ones(N) * 10.5, low=np.ones(N) * 9.5,
        close=np.zeros(N), volume=np.ones(N) * 1e6),
    "near_zero_close": make_ohlcv(N,
        open=np.ones(N) * 1e-10, high=np.ones(N) * 1.1e-10, low=np.ones(N) * 0.9e-10,
        close=np.ones(N) * 1e-15, volume=np.ones(N) * 1e6),
    "all_same_values": make_ohlcv(N,
        open=np.ones(N) * 10, high=np.ones(N) * 10, low=np.ones(N) * 10,
        close=np.ones(N) * 10, volume=np.ones(N) * 1e6),
    "contains_nan": make_ohlcv(N, base_open.copy(), base_high.copy(), base_low.copy(), base_close.copy(), base_volume.copy()),
    "contains_inf": make_ohlcv(N, base_open.copy(), base_high.copy(), base_low.copy(), base_close.copy(), base_volume.copy()),
    "large_values": make_ohlcv(N,
        open=np.ones(N) * 1e300, high=np.ones(N) * 1.02e300, low=np.ones(N) * 0.98e300,
        close=np.ones(N) * 1e300, volume=np.ones(N) * 1e6),
    "tiny_differences": make_ohlcv(N,
        open=np.ones(N) * 1.0000000001, high=np.ones(N) * 1.0000000002, low=np.ones(N) * 1.00000000005,
        close=np.array([1.0000000001 + i * 1e-12 for i in range(N)]),
        volume=np.ones(N) * 1e6),
}

# Use .loc to avoid chained assignment warnings
scenarios["contains_nan"].loc[scenarios["contains_nan"].index[10], "close"] = np.nan
scenarios["contains_nan"].loc[scenarios["contains_nan"].index[20], "high"] = np.nan
scenarios["contains_nan"].loc[scenarios["contains_nan"].index[30], "low"] = np.nan
scenarios["contains_inf"].loc[scenarios["contains_inf"].index[15], "close"] = np.inf
scenarios["contains_inf"].loc[scenarios["contains_inf"].index[25], "high"] = -np.inf


def run_audit():
    results = defaultdict(list)

    tests = [
        # RSI
        ("rsi_14", "normal", lambda: rsi(scenarios["normal"]["close"], 14)),
        ("rsi_14", "all_same_values", lambda: rsi(scenarios["all_same_values"]["close"], 14)),
        ("rsi_14", "contains_nan", lambda: rsi(scenarios["contains_nan"]["close"], 14)),
        ("rsi_14", "contains_inf", lambda: rsi(scenarios["contains_inf"]["close"], 14)),

        # ATRNorm
        ("atr_norm", "normal", lambda: _atr_norm(scenarios["normal"]["high"], scenarios["normal"]["low"], scenarios["normal"]["close"])),
        ("atr_norm", "zero_close", lambda: _atr_norm(scenarios["zero_close"]["high"], scenarios["zero_close"]["low"], scenarios["zero_close"]["close"])),
        ("atr_norm", "near_zero_close", lambda: _atr_norm(scenarios["near_zero_close"]["high"], scenarios["near_zero_close"]["low"], scenarios["near_zero_close"]["close"])),
        ("atr_norm", "contains_nan", lambda: _atr_norm(scenarios["contains_nan"]["high"], scenarios["contains_nan"]["low"], scenarios["contains_nan"]["close"])),

        # Parkinson Vol
        ("parkinson_vol_20", "normal", lambda: _parkinson_vol(scenarios["normal"]["high"], scenarios["normal"]["low"])),
        ("parkinson_vol_20", "all_same_values", lambda: _parkinson_vol(scenarios["all_same_values"]["high"], scenarios["all_same_values"]["low"])),
        ("parkinson_vol_20", "zero_close", lambda: _parkinson_vol(scenarios["zero_close"]["high"], scenarios["zero_close"]["low"])),
        ("parkinson_vol_20", "contains_nan", lambda: _parkinson_vol(scenarios["contains_nan"]["high"], scenarios["contains_nan"]["low"])),

        # Garman-Klass Vol
        ("garman_klass_vol_20", "normal", lambda: _garman_klass_vol(scenarios["normal"])),
        ("garman_klass_vol_20", "all_same_values", lambda: _garman_klass_vol(scenarios["all_same_values"])),
        ("garman_klass_vol_20", "zero_close", lambda: _garman_klass_vol(scenarios["zero_close"])),
        ("garman_klass_vol_20", "contains_nan", lambda: _garman_klass_vol(scenarios["contains_nan"])),

        # CCI
        ("cci_10", "normal", lambda: _cci_func(scenarios["normal"]["high"], scenarios["normal"]["low"], scenarios["normal"]["close"], 10)),
        ("cci_10", "all_same_values", lambda: _cci_func(scenarios["all_same_values"]["high"], scenarios["all_same_values"]["low"], scenarios["all_same_values"]["close"], 10)),
        ("cci_10", "contains_nan", lambda: _cci_func(scenarios["contains_nan"]["high"], scenarios["contains_nan"]["low"], scenarios["contains_nan"]["close"], 10)),

        # MASS
        ("mass", "normal", lambda: _mass_func(scenarios["normal"]["high"], scenarios["normal"]["low"])),
        ("mass", "all_same_values", lambda: _mass_func(scenarios["all_same_values"]["high"], scenarios["all_same_values"]["low"])),
        ("mass", "contains_nan", lambda: _mass_func(scenarios["contains_nan"]["high"], scenarios["contains_nan"]["low"])),

        # Log Return
        ("log_return_1", "normal", lambda: _log_return(scenarios["normal"]["close"], 1)),
        ("log_return_1", "zero_close", lambda: _log_return(scenarios["zero_close"]["close"], 1)),
        ("log_return_1", "contains_nan", lambda: _log_return(scenarios["contains_nan"]["close"], 1)),
        ("log_return_1", "contains_inf", lambda: _log_return(scenarios["contains_inf"]["close"], 1)),

        # Volatility 20
        ("volatility_20", "normal", lambda: _volatility(scenarios["normal"]["close"], 20)),
        ("volatility_20", "all_same_values", lambda: _volatility(scenarios["all_same_values"]["close"], 20)),
        ("volatility_20", "contains_nan", lambda: _volatility(scenarios["contains_nan"]["close"], 20)),

        # Downside Risk
        ("downside_risk", "normal", lambda: _downside_risk(scenarios["normal"]["close"], 20)),
        ("downside_risk", "all_same_values", lambda: _downside_risk(scenarios["all_same_values"]["close"], 20)),
        ("downside_risk", "contains_nan", lambda: _downside_risk(scenarios["contains_nan"]["close"], 20)),

        # Reversal 10
        ("reversal_10", "normal", lambda: _reversal_10(scenarios["normal"]["close"], 10)),
        ("reversal_10", "zero_close", lambda: _reversal_10(scenarios["zero_close"]["close"], 10)),
        ("reversal_10", "contains_nan", lambda: _reversal_10(scenarios["contains_nan"]["close"], 10)),

        # KDJ
        ("kdj", "normal", lambda: kdj(scenarios["normal"]["high"], scenarios["normal"]["low"], scenarios["normal"]["close"])),
        ("kdj", "all_same_values", lambda: kdj(scenarios["all_same_values"]["high"], scenarios["all_same_values"]["low"], scenarios["all_same_values"]["close"])),

        # BOLL
        ("boll", "normal", lambda: boll(scenarios["normal"]["close"])),
        ("boll", "all_same_values", lambda: boll(scenarios["all_same_values"]["close"])),

        # Large values
        ("atr_norm", "large_values", lambda: _atr_norm(scenarios["large_values"]["high"], scenarios["large_values"]["low"], scenarios["large_values"]["close"])),
        ("log_return_1", "large_values", lambda: _log_return(scenarios["large_values"]["close"], 1)),
        ("volatility_20", "large_values", lambda: _volatility(scenarios["large_values"]["close"], 20)),

        # Tiny differences
        ("log_return_1", "tiny_differences", lambda: _log_return(scenarios["tiny_differences"]["close"], 1)),
        ("volatility_20", "tiny_differences", lambda: _volatility(scenarios["tiny_differences"]["close"], 20)),
    ]

    for factor_name, scenario_name, func in tests:
        label = f"{factor_name} [{scenario_name}]"
        result = run_test(label, func)
        results[factor_name].append(result)

    return dict(results)


def analyze_results(results):
    issues = []

    for factor_name, tests in results.items():
        for t in tests:
            scenario = t["label"].split(" [")[1].rstrip("]") if " [" in t["label"] else "unknown"

            # Uncaught exceptions
            if t["error"]:
                severity = "CRITICAL" if "RuntimeError" in t["error"] or "MemoryError" in t["error"] else "HIGH"
                issues.append({
                    "factor": factor_name,
                    "scenario": scenario,
                    "type": "UNCAUGHT_EXCEPTION",
                    "severity": severity,
                    "detail": t["error"],
                    "test_label": t["label"],
                })

            # True inf (not NaN) in normal scenarios
            if scenario in ("normal",) and t["has_inf"]:
                issues.append({
                    "factor": factor_name,
                    "scenario": scenario,
                    "type": "UNEXPECTED_INF",
                    "severity": "HIGH",
                    "detail": "Output contains inf/-inf with normal inputs",
                    "test_label": t["label"],
                })

            # NaN on zero_close
            if scenario == "zero_close" and t["has_nan"]:
                nan_count = t["stats"].get("nan_count", 0)
                issues.append({
                    "factor": factor_name,
                    "scenario": scenario,
                    "type": "DIVISION_BY_ZERO_NAN",
                    "severity": "HIGH",
                    "detail": f"NaN count: {nan_count} (division by zero)",
                    "test_label": t["label"],
                })

            # inf with near-zero close
            if scenario == "near_zero_close" and t["has_inf"]:
                issues.append({
                    "factor": factor_name,
                    "scenario": scenario,
                    "type": "DIVISION_NEAR_ZERO_INF",
                    "severity": "HIGH",
                    "detail": "Output contains inf with near-zero denominator",
                    "test_label": t["label"],
                })

            # NaN on all-same values
            if scenario == "all_same_values" and t["has_nan"]:
                nan_count = t["stats"].get("nan_count", 0)
                issues.append({
                    "factor": factor_name,
                    "scenario": scenario,
                    "type": "ZERO_VOLATILITY_NAN",
                    "severity": "MEDIUM",
                    "detail": f"NaN count: {nan_count} (zero std/variance)",
                    "test_label": t["label"],
                })

            # RSI = 100 on all-same
            if factor_name == "rsi_14" and scenario == "all_same_values":
                max_val = t["stats"].get("max")
                if max_val is not None and max_val >= 99:
                    issues.append({
                        "factor": factor_name,
                        "scenario": scenario,
                        "type": "KNOWN_ISSUE_CONFIRMED",
                        "severity": "HIGH",
                        "detail": f"RSI = {max_val} on zero-volatility data (incorrectly mapped to 100)",
                        "test_label": t["label"],
                    })

            # Overflow with large values
            if scenario == "large_values":
                has_inf = t["has_inf"]
                if has_inf:
                    issues.append({
                        "factor": factor_name,
                        "scenario": scenario,
                        "type": "OVERFLOW",
                        "severity": "CRITICAL",
                        "detail": "Overflow to inf with 1e300 inputs",
                        "test_label": t["label"],
                    })

            # NaN propagation from NaN input
            if scenario == "contains_nan":
                nan_count = t["stats"].get("nan_count", 0)
                length = t["stats"].get("length", 0)
                if nan_count > 3:
                    issues.append({
                        "factor": factor_name,
                        "scenario": scenario,
                        "type": "NAN_PROPAGATION",
                        "severity": "LOW",
                        "detail": f"NaN count: {nan_count}/{length} (3 injected)",
                        "test_label": t["label"],
                    })

            # inf propagation from inf input
            if scenario == "contains_inf" and t["has_inf"]:
                inf_count = t["stats"].get("inf_count", 0)
                issues.append({
                    "factor": factor_name,
                    "scenario": scenario,
                    "type": "INF_PROPAGATION",
                    "severity": "LOW",
                    "detail": f"inf count: {inf_count} (2 injected)",
                    "test_label": t["label"],
                })

    return issues


if __name__ == "__main__":
    print("=" * 70)
    print("Numerical Stability Audit - Running Tests")
    print("=" * 70)

    results = run_audit()

    print("\n--- Per-Factor Test Results ---\n")
    for factor_name, tests in sorted(results.items()):
        print(f"\n## {factor_name}")
        for t in tests:
            status = "FAIL" if t["error"] else "PASS"
            flags = []
            if t["has_nan"]:
                flags.append(f"NaN={t['stats'].get('nan_count', '?')}")
            if t["has_inf"]:
                flags.append(f"inf={t['stats'].get('inf_count', '?')}")
            if t["warnings"]:
                flags.append(f"WARN={len(t['warnings'])}")
            flag_str = f" [{', '.join(flags)}]" if flags else ""
            print(f"  [{status}] {t['label']}{flag_str}")
            if t["error"]:
                print(f"         Error: {t['error']}")
            if t["warnings"]:
                for w in t["warnings"][:2]:
                    print(f"         Warning: {w}")

    issues = analyze_results(results)

    print("\n" + "=" * 70)
    print("Issues Found")
    print("=" * 70)

    severity_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    issues.sort(key=lambda x: severity_order.get(x["severity"], 99))

    for i, issue in enumerate(issues, 1):
        print(f"\n  [{issue['severity']}] #{i}: {issue['factor']} ({issue['scenario']})")
        print(f"       Type: {issue['type']}")
        print(f"       Detail: {issue['detail']}")

    severity_counts = defaultdict(int)
    for issue in issues:
        severity_counts[issue["severity"]] += 1

    print(f"\n{'=' * 70}")
    print(f"Summary: {len(issues)} issues total")
    for sev in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
        if severity_counts[sev]:
            print(f"  {sev}: {severity_counts[sev]}")

    output_data = {
        "results": results,
        "issues": issues,
        "summary": dict(severity_counts),
        "total_issues": len(issues),
    }
    with open("/sessions/focused-compassionate-lovelace/mnt/outputs/audit_results.json", "w") as f:
        json.dump(output_data, f, indent=2, default=str)

    print(f"\nResults saved to audit_results.json")
