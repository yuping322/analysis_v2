"""
数值稳定性审计测试脚本 (v2 - 修复多输出函数)
"""
import sys
import os
import numpy as np
import pandas as pd
import warnings
from typing import Dict, List, Any, Optional

sys.path.insert(0, "/sessions/zen-tender-ritchie/mnt/analysis_v2")

import importlib.util
spec = importlib.util.spec_from_file_location("indicators", "/sessions/zen-tender-ritchie/mnt/analysis_v2/analysis_v2/indicators/indicators.py")
indicators = importlib.util.module_from_spec(spec)
spec.loader.exec_module(indicators)

warnings.filterwarnings('ignore')

# ============================================================
# 测试场景工厂
# ============================================================

def make_normal_ohlcv(n=300, seed=42):
    rng = np.random.RandomState(seed)
    close = 10.0 * np.exp(np.cumsum(rng.randn(n) * 0.02))
    high = close * (1 + rng.uniform(0.001, 0.03, n))
    low = close * (1 - rng.uniform(0.001, 0.03, n))
    open_ = close * (1 + rng.randn(n) * 0.005)
    volume = rng.uniform(1e6, 1e8, n)
    return pd.DataFrame({'open': open_, 'high': high, 'low': low, 'close': close, 'volume': volume})


def make_zero_ohlcv(n=300):
    return pd.DataFrame({'open': np.zeros(n), 'high': np.zeros(n), 'low': np.zeros(n), 'close': np.zeros(n), 'volume': np.zeros(n)})


def make_near_zero_ohlcv(n=300, eps=1e-15):
    rng = np.random.RandomState(42)
    close = eps * (1 + rng.randn(n) * 0.001)
    high = close * (1 + rng.uniform(0.001, 0.003, n))
    low = close * (1 - rng.uniform(0.001, 0.003, n))
    open_ = close * (1 + rng.randn(n) * 0.001)
    volume = rng.uniform(1e6, 1e8, n)
    return pd.DataFrame({'open': open_, 'high': high, 'low': low, 'close': close, 'volume': volume})


def make_extreme_ohlcv(n=300):
    rng = np.random.RandomState(42)
    close = 10.0 * np.exp(np.cumsum(rng.randn(n) * 0.02))
    close[50] = 1e308
    close[150] = -1e308
    close[250] = 1e308
    high = close * (1 + rng.uniform(0.001, 0.03, n))
    low = close * (1 - rng.uniform(0.001, 0.03, n))
    open_ = close * (1 + rng.randn(n) * 0.005)
    volume = rng.uniform(1e6, 1e8, n)
    return pd.DataFrame({'open': open_, 'high': high, 'low': low, 'close': close, 'volume': volume})


def make_nan_ohlcv(n=300):
    df = make_normal_ohlcv(n)
    df.loc[df.index[10:15], 'close'] = np.nan
    df.loc[df.index[100], 'high'] = np.nan
    df.loc[df.index[200], 'volume'] = np.nan
    return df


def make_inf_ohlcv(n=300):
    df = make_normal_ohlcv(n)
    df.loc[df.index[50], 'close'] = np.inf
    df.loc[df.index[150], 'close'] = -np.inf
    df.loc[df.index[250], 'high'] = np.inf
    return df


def make_same_prices_ohlcv(n=300, price=10.0):
    return pd.DataFrame({'open': np.full(n, price), 'high': np.full(n, price), 'low': np.full(n, price), 'close': np.full(n, price), 'volume': np.full(n, 1e7)})


def make_near_same_prices_ohlcv(n=300, price=10.0):
    rng = np.random.RandomState(42)
    close = price + rng.randn(n) * 1e-12
    high = close + abs(rng.randn(n) * 1e-13)
    low = close - abs(rng.randn(n) * 1e-13)
    open_ = price + rng.randn(n) * 1e-12
    volume = rng.uniform(1e6, 1e8, n)
    return pd.DataFrame({'open': open_, 'high': high, 'low': low, 'close': close, 'volume': volume})


def make_zero_volume_ohlcv(n=300):
    df = make_normal_ohlcv(n)
    df['volume'] = 0
    return df


def make_very_small_data(n=5):
    rng = np.random.RandomState(42)
    close = 10.0 * np.exp(np.cumsum(rng.randn(n) * 0.02))
    high = close * (1 + rng.uniform(0.001, 0.03, n))
    low = close * (1 - rng.uniform(0.001, 0.03, n))
    open_ = close * (1 + rng.randn(n) * 0.005)
    volume = rng.uniform(1e6, 1e8, n)
    return pd.DataFrame({'open': open_, 'high': high, 'low': low, 'close': close, 'volume': volume})


SCENARIOS = {
    'normal_market': make_normal_ohlcv,
    'zero_prices': make_zero_ohlcv,
    'near_zero_prices': make_near_zero_ohlcv,
    'extreme_prices': make_extreme_ohlcv,
    'nan_injection': make_nan_ohlcv,
    'inf_injection': make_inf_ohlcv,
    'all_same_prices': make_same_prices_ohlcv,
    'near_same_prices': make_near_same_prices_ohlcv,
    'zero_volume': make_zero_volume_ohlcv,
    'very_small_data': make_very_small_data,
}


# ============================================================
# 分析函数
# ============================================================

def analyze_series(name: str, series: pd.Series, scenario: str) -> Dict:
    result = {
        'name': name, 'scenario': scenario, 'total_count': len(series),
        'nan_count': int(series.isna().sum()), 'nan_ratio': float(series.isna().mean()),
        'inf_count': int(np.isinf(series).sum()), 'finite_count': int(np.isfinite(series).sum()),
        'min': None, 'max': None, 'mean': None, 'std': None,
        'has_exception': False, 'exception_msg': '',
    }
    finite_vals = series[series.notna() & np.isfinite(series)]
    if len(finite_vals) > 0:
        result['min'] = float(finite_vals.min())
        result['max'] = float(finite_vals.max())
        result['mean'] = float(finite_vals.mean())
        result['std'] = float(finite_vals.std())
    return result


# ============================================================
# 因子计算（直接调用 indicators）
# ============================================================

def run_single_factor(factor_name, compute_fn, df):
    """Run a single factor computation, handling tuple outputs"""
    results = []
    try:
        output = compute_fn(df)
        if isinstance(output, tuple):
            for i, series in enumerate(output):
                prefix = factor_name.split('_')[0]
                sub_names = {
                    'macd': ['dif', 'dea', 'hist'],
                    'boll': ['upper', 'mid', 'lower'],
                    'kdj': ['k', 'd', 'j'],
                    'adx': ['adx', 'plus_di', 'minus_di'],
                }
                names = sub_names.get(prefix, [f'out_{i}'])
                name = f"{factor_name}_{names[i] if i < len(names) else i}"
                results.append(analyze_series(name, series, ''))
        else:
            results.append(analyze_series(factor_name, output, ''))
    except Exception as e:
        results.append({'name': factor_name, 'has_exception': True, 'exception_msg': f"{type(e).__name__}: {e}"})
    return results


def compute_all_factors(df, scenario_name):
    """Compute all factors for a given scenario"""
    all_results = []
    factors = [
        ('rsi_14', lambda d: indicators.rsi(d['close'], 14)),
        ('rsi_6', lambda d: indicators.rsi(d['close'], 6)),
        ('volatility_20', lambda d: indicators.volatility(d['close'], 20)),
        ('volatility_60', lambda d: indicators.volatility(d['close'], 60)),
        ('atr_14', lambda d: indicators.atr(d['high'], d['low'], d['close'], 14)),
        ('macd', lambda d: indicators.macd(d['close'])),
        ('boll', lambda d: indicators.boll(d['close'], 20)),
        ('kdj', lambda d: indicators.kdj(d['high'], d['low'], d['close'])),
        ('cci_20', lambda d: indicators.cci(d['high'], d['low'], d['close'], 20)),
        ('wr_14', lambda d: indicators.wr(d['high'], d['low'], d['close'], 14)),
        ('roc_12', lambda d: indicators.roc(d['close'], 12)),
        ('bias_20', lambda d: indicators.bias(d['close'], 20)),
        ('adx_14', lambda d: indicators.adx(d['high'], d['low'], d['close'], 14)),
        ('vwma_20', lambda d: indicators.vwma(d['close'], d['volume'], 20)),
        ('obv', lambda d: indicators.obv(d['close'], d['volume'])),
        ('momentum_10', lambda d: indicators.momentum(d['close'], 10)),
        ('mfi_14', lambda d: indicators.mfi(d['high'], d['low'], d['close'], d['volume'], 14)),
        ('sar', lambda d: indicators.sar(d['high'], d['low'])),
    ]

    for factor_name, compute_fn in factors:
        factor_results = compute_all_factors_for_scenario(factor_name, compute_fn, df, scenario_name)
        all_results.extend(factor_results)

    return all_results


def compute_all_factors_for_scenario(factor_name, compute_fn, df, scenario_name):
    all_results = []
    try:
        output = compute_fn(df)
        if isinstance(output, tuple):
            sub_names_map = {
                'macd': ['dif', 'dea', 'hist'],
                'boll': ['upper', 'mid', 'lower'],
                'kdj': ['k', 'd', 'j'],
                'adx': ['adx', 'plus_di', 'minus_di'],
            }
            prefix = factor_name.split('_')[0]
            names = sub_names_map.get(prefix, [f'out_{i}' for i in range(len(output))])
            for i, series in enumerate(output):
                name = f"{factor_name}_{names[i] if i < len(names) else i}"
                analysis = analyze_series(name, series, scenario_name)
                all_results.append(analysis)
        else:
            analysis = analyze_series(factor_name, output, scenario_name)
            all_results.append(analysis)
    except Exception as e:
        all_results.append({
            'name': factor_name, 'scenario': scenario_name,
            'has_exception': True, 'exception_msg': f"{type(e).__name__}: {e}",
        })
    return all_results


# ============================================================
# 除法模式隔离测试
# ============================================================

def test_division_patterns():
    results = []

    # 1. Parkinson: log(high/low)
    print("\n1. Parkinson: log(high/low)")
    for label, h, l in [
        ('normal', 10.5, 9.8), ('zero_low', 10.5, 0),
        ('near_zero_low', 10.5, 1e-15), ('same', 10.0, 10.0), ('both_zero', 0, 0),
    ]:
        ratio = h / l if l != 0 else np.nan
        ratio = np.nan if ratio == 0 else ratio
        log_val = np.log(ratio) ** 2
        results.append({'pattern': 'parkinson_log', 'label': label, 'ratio': ratio, 'log_sq': log_val, 'ok': np.isfinite(log_val) or np.isnan(log_val)})
        print(f"   {label:20s} ratio={ratio}, log^2={log_val}")

    # 2. Garman-Klass: log(high/low)^2, log(close/open)^2
    print("\n2. Garman-Klass: log(H/L)^2, log(C/O)^2")
    for label, h, l, c, o in [
        ('normal', 10.5, 9.8, 10.2, 10.0), ('zero_low', 10.5, 0, 10.2, 10.0),
        ('zero_open', 10.5, 9.8, 10.2, 0), ('all_same', 10.0, 10.0, 10.0, 10.0),
    ]:
        hl = h/l if l != 0 else np.nan
        co = c/o if o != 0 else np.nan
        hl = np.nan if hl == 0 else hl
        co = np.nan if co == 0 else co
        log_hl = np.log(hl) ** 2
        log_co = np.log(co) ** 2
        gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
        results.append({'pattern': 'garman_klass', 'label': label, 'gk': gk, 'ok': np.isfinite(gk) or np.isnan(gk)})
        print(f"   {label:20s} log(HL)^2={log_hl:.4e}, log(CO)^2={log_co:.4e}, GK={gk}")

    # 3. CCI: division by MAD
    print("\n3. CCI: division by MAD")
    for label, tp_vals in [
        ('normal', [10.1, 10.2, 10.0, 10.3, 10.1]),
        ('all_same', [10.0, 10.0, 10.0, 10.0, 10.0]),
        ('near_same', [10.0, 10.0+1e-15, 10.0-1e-15, 10.0+2e-15, 10.0-2e-15]),
    ]:
        tp = pd.Series(tp_vals)
        tp_mean = tp.mean()
        tp_mad = np.abs(tp - tp_mean).mean()
        denom = 0.015 * tp_mad
        cci_val = np.nan if denom == 0 else (tp.iloc[-1] - tp_mean) / denom
        results.append({'pattern': 'cci_div', 'label': label, 'tp_mad': tp_mad, 'denom': denom, 'cci_val': cci_val, 'ok': np.isfinite(cci_val) or np.isnan(cci_val)})
        print(f"   {label:20s} MAD={tp_mad:.6e}, denom={denom:.6e}, CCI={cci_val}")

    # 4. Sharpe: (mean - rf) / std
    print("\n4. Sharpe: (mean - rf) / std")
    for label, ret_vals in [
        ('normal', [0.01, -0.02, 0.015, -0.01, 0.02]),
        ('all_zero', [0.0, 0.0, 0.0, 0.0, 0.0]),
        ('near_zero', [1e-15, -1e-15, 2e-15, -2e-15, 0]),
    ]:
        rets = pd.Series(ret_vals)
        rf = 0.03
        mean = rets.mean()
        std = rets.std()
        sharpe = np.nan if std == 0 else (mean - rf) / std
        results.append({'pattern': 'sharpe_div', 'label': label, 'mean': mean, 'std': std, 'sharpe': sharpe, 'ok': np.isfinite(sharpe) or np.isnan(sharpe)})
        print(f"   {label:20s} mean={mean:.6e}, std={std:.6e}, sharpe={sharpe}")

    # 5. CR: rise_sum / fall_sum
    print("\n5. CR: rise_sum / fall_sum")
    for label, high, low in [
        ('normal', 10.5, 9.8), ('same', 10.0, 10.0), ('near_same', 10.0+1e-15, 10.0-1e-15),
    ]:
        prev_mid = (high + low) / 2
        rise = max(0, high - prev_mid)
        fall = max(0, prev_mid - low)
        cr = np.nan if fall == 0 else rise / fall * 100
        results.append({'pattern': 'cr_div', 'label': label, 'rise': rise, 'fall': fall, 'cr': cr, 'ok': np.isfinite(cr) or np.isnan(cr)})
        print(f"   {label:20s} rise={rise:.6e}, fall={fall:.6e}, CR={cr}")

    # 6. TRIX: (tr3 - tr3.shift(1)) / tr3.shift(1)
    print("\n6. TRIX: (tr3 - tr3.shift(1)) / tr3.shift(1)")
    for label, close_vals in [
        ('normal', [10.0, 10.1, 10.2, 10.15, 10.3]), ('all_zero', [0, 0, 0, 0, 0]),
        ('near_zero', [1e-15, 1.001e-15, 1.002e-15, 1.0015e-15, 1.003e-15]), ('all_same', [10.0, 10.0, 10.0, 10.0, 10.0]),
    ]:
        close = pd.Series(close_vals)
        tr1 = close.ewm(span=5, adjust=False).mean()
        tr2 = tr1.ewm(span=5, adjust=False).mean()
        tr3 = tr2.ewm(span=5, adjust=False).mean()
        denom = tr3.shift(1)
        with np.errstate(divide='ignore', invalid='ignore'):
            trix = (tr3 - denom) / denom * 100
        trix_finite = trix[trix.notna() & np.isfinite(trix)]
        results.append({'pattern': 'trix_div', 'label': label, 'denom_zero': int((denom == 0).sum()), 'trix_inf': int(np.isinf(trix).sum()), 'trix_range': f"[{trix_finite.min():.4e}, {trix_finite.max():.4e}]" if len(trix_finite) > 0 else "none", 'ok': np.isinf(trix).sum() == 0})
        print(f"   {label:20s} denom_zero={int((denom==0).sum())}, trix NaN={int(trix.isna().sum())}, inf={int(np.isinf(trix).sum())}")

    # 7. BIAS: (close - ma) / ma
    print("\n7. BIAS: (close - ma) / ma")
    for label, close_vals in [
        ('normal', [10.0, 10.1, 10.2, 10.15, 10.3]), ('all_zero', [0, 0, 0, 0, 0]),
        ('near_zero', [1e-15, 1.001e-15, 1.002e-15, 1.0015e-15, 1.003e-15]),
    ]:
        close = pd.Series(close_vals)
        ma_val = close.rolling(window=5).mean()
        with np.errstate(divide='ignore', invalid='ignore'):
            bias_val = (close - ma_val) / ma_val * 100
        bias_finite = bias_val[bias_val.notna() & np.isfinite(bias_val)]
        results.append({'pattern': 'bias_div', 'label': label, 'ma_zero': int((ma_val == 0).sum()), 'bias_inf': int(np.isinf(bias_val).sum()), 'ok': np.isinf(bias_val).sum() == 0})
        print(f"   {label:20s} ma_zero={int((ma_val==0).sum())}, bias inf={int(np.isinf(bias_val).sum())}")

    # 8. VWMA: pv_sum / vol_sum
    print("\n8. VWMA: pv_sum / vol_sum")
    for label, close_v, vol_v in [
        ('normal', [10.0, 10.1, 10.2], [1e7, 1.1e7, 0.9e7]),
        ('zero_vol', [10.0, 10.1, 10.2], [0, 0, 0]),
        ('near_zero_vol', [10.0, 10.1, 10.2], [1e-15, 1.1e-15, 0.9e-15]),
    ]:
        close = pd.Series(close_v)
        vol = pd.Series(vol_v)
        pv = close * vol
        vol_sum = vol.rolling(window=3).sum()
        vol_sum_safe = vol_sum.replace(0, np.nan)
        vwma_val = pv.rolling(window=3).sum() / vol_sum_safe
        vwma_finite = vwma_val[vwma_val.notna() & np.isfinite(vwma_val)]
        results.append({'pattern': 'vwma_div', 'label': label, 'vol_sum_zero': int((vol_sum == 0).sum()), 'vwma_inf': int(np.isinf(vwma_val).sum()), 'ok': np.isinf(vwma_val).sum() == 0})
        print(f"   {label:20s} vol_sum_zero={int((vol_sum==0).sum())}, vwma NaN={int(vwma_val.isna().sum())}, inf={int(np.isinf(vwma_val).sum())}")

    # 9. WR: (high_n - close) / (high_n - low_n)
    print("\n9. WR: (high_n - close) / (high_n - low_n)")
    for label, high, low, close in [
        ('normal', 10.5, 9.5, 10.0), ('same_range', 10.0, 10.0, 10.0),
        ('near_same_range', 10.0+1e-15, 10.0-1e-15, 10.0),
    ]:
        denom = high - low
        wr_val = np.nan if denom == 0 else (high - close) / denom * -100
        results.append({'pattern': 'wr_div', 'label': label, 'denom': denom, 'wr': wr_val, 'ok': np.isfinite(wr_val) or np.isnan(wr_val)})
        print(f"   {label:20s} denom={denom:.6e}, WR={wr_val}")

    # 10. KDJ: RSV = (close - low_n) / (high_n - low_n)
    print("\n10. KDJ RSV: (close - low_n) / (high_n - low_n)")
    for label, high, low, close in [
        ('normal', 10.5, 9.5, 10.0), ('same_range', 10.0, 10.0, 10.0),
    ]:
        denom = high - low
        rsv = np.nan if denom == 0 else (close - low) / denom * 100
        results.append({'pattern': 'kdj_rsv', 'label': label, 'denom': denom, 'rsv': rsv, 'ok': np.isfinite(rsv) or np.isnan(rsv)})
        print(f"   {label:20s} denom={denom:.6e}, RSV={rsv}")

    # 11. ROC: (close - close.shift(n)) / close.shift(n)
    print("\n11. ROC: (close - close.shift(n)) / close.shift(n)")
    for label, close_vals in [
        ('normal', [10.0, 10.1, 10.2, 10.15, 10.3]), ('zero', [0, 0, 0, 0, 0]),
        ('near_zero', [1e-15, 1.001e-15, 1.002e-15, 1.0015e-15, 1.003e-15]),
    ]:
        close = pd.Series(close_vals)
        shift = close.shift(12)
        with np.errstate(divide='ignore', invalid='ignore'):
            roc_val = (close - shift) / shift * 100
        roc_finite = roc_val[roc_val.notna() & np.isfinite(roc_val)]
        results.append({'pattern': 'roc_div', 'label': label, 'shift_zero': int((shift == 0).sum()), 'roc_inf': int(np.isinf(roc_val).sum()), 'ok': np.isinf(roc_val).sum() == 0})
        print(f"   {label:20s} shift_zero={int((shift==0).sum())}, ROC inf={int(np.isinf(roc_val).sum())}")

    # 12. BOLL width: (upper - lower) / mid
    print("\n12. BOLL width: (upper - lower) / mid")
    for label, close_vals in [
        ('normal', [10.0, 10.1, 10.2, 10.15, 10.3, 10.25, 10.35, 10.2, 10.4, 10.3, 10.1, 10.5, 10.2, 10.6, 10.3, 10.4, 10.2, 10.5, 10.3, 10.4]),
        ('all_zero', [0]*20), ('all_same', [10.0]*20),
    ]:
        close = pd.Series(close_vals)
        mid = close.rolling(window=20).mean()
        std = close.rolling(window=20).std()
        upper = mid + 2 * std
        lower = mid - 2 * std
        with np.errstate(divide='ignore', invalid='ignore'):
            width = (upper - lower) / mid.replace(0, np.nan)
        width_finite = width[width.notna() & np.isfinite(width)]
        results.append({'pattern': 'boll_width', 'label': label, 'mid_zero': int((mid == 0).sum()), 'width_inf': int(np.isinf(width).sum()), 'ok': np.isinf(width).sum() == 0})
        print(f"   {label:20s} mid_zero={int((mid==0).sum())}, width NaN={int(width.isna().sum())}, inf={int(np.isinf(width).sum())}")

    return results


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 60)
    print("NUMERICAL STABILITY AUDIT v2")
    print("=" * 60)

    all_results = []

    for scenario_name, scenario_fn in SCENARIOS.items():
        print(f"\n{'='*60}")
        print(f"Scenario: {scenario_name}")
        print(f"{'='*60}")
        try:
            df = scenario_fn()
        except Exception as e:
            print(f"  ERROR: {e}")
            continue

        factor_results = compute_all_factors(df, scenario_name)
        for r in factor_results:
            r['scenario'] = scenario_name
            flag = ""
            if r.get('has_exception'):
                print(f"  {r['name']:25s} EXCEPTION: {r.get('exception_msg', 'unknown')}")
                flag = " [EXC]"
            else:
                if r.get('inf_count', 0) > 0:
                    flag = " [INF!]"
                if r.get('nan_ratio', 0) > 0.9 and scenario_name not in ('very_small_data',):
                    flag += " [ALL-NAN]"
                print(f"  {r['name']:25s} NaN={r.get('nan_count', 0):3d}/{r['total_count']:3d} inf={r.get('inf_count', 0)} range=[{r.get('min')}, {r.get('max')}]{flag}")

        all_results.extend(factor_results)

    # Division pattern tests
    div_results = test_division_patterns()

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    total = len(all_results)
    with_inf = sum(1 for r in all_results if r.get('inf_count', 0) > 0)
    all_nan = sum(1 for r in all_results if r.get('nan_ratio', 0) > 0.9)
    with_exception = sum(1 for r in all_results if r.get('has_exception', False))

    print(f"Total factor-scenario combos tested: {total}")
    print(f"With inf values: {with_inf}")
    print(f"With >90% NaN (excluding very_small_data): {all_nan}")
    print(f"With exceptions: {with_exception}")

    # Print issues
    print(f"\n--- Issues Found ---")
    for r in all_results:
        if r.get('has_exception'):
            print(f"  EXCEPTION: {r['name']} in {r['scenario']}: {r.get('exception_msg', 'unknown')}")
        elif r.get('inf_count', 0) > 0:
            print(f"  INF: {r['name']} in {r['scenario']}: {r['inf_count']} inf values, max={r.get('max')}")
        elif r.get('nan_ratio', 0) > 0.9 and r.get('scenario') not in ('very_small_data',):
            print(f"  ALL-NAN: {r['name']} in {r['scenario']}: {r['nan_ratio']:.0%} NaN")

    print(f"\n--- Division Pattern Issues ---")
    for r in div_results:
        if not r.get('ok', True):
            print(f"  FAIL: {r['pattern']} ({r['label']}): {r.get('exception', 'unexpected behavior')}")

    # Export
    import json
    output = {'factor_results': all_results, 'division_results': div_results}
    with open('/sessions/zen-tender-ritchie/mnt/analysis_v2/outputs/audit_results.json', 'w') as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to outputs/audit_results.json")


if __name__ == '__main__':
    main()
