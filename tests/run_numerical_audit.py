"""
数值稳定性审计测试脚本

对选定的因子进行数值稳定性测试，包括：
- 除零场景
- 溢出场景
- 精度场景
- NaN 传播
- 无穷值
- 全相同值
- 极小值
- 极少数据点
"""
import sys
import os
import numpy as np
import pandas as pd
import warnings
from typing import Dict, List, Any, Optional

# Add the analysis_v2 directory to the path
sys.path.insert(0, "/sessions/zen-tender-ritchie/mnt/analysis_v2")

# Import indicators directly, bypassing the package __init__ which tries to import akshare
indicators_path = "/sessions/zen-tender-ritchie/mnt/analysis_v2/analysis_v2/indicators"
import importlib.util

# Load the indicators module directly
spec = importlib.util.spec_from_file_location("indicators", f"{indicators_path}/indicators.py")
indicators_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(indicators_module)

# Extract the functions we need
rsi = indicators_module.rsi
kdj = indicators_module.kdj
boll = indicators_module.boll
atr = indicators_module.atr
volatility = indicators_module.volatility
obv = indicators_module.obv
vwma = indicators_module.vwma
mfi = indicators_module.mfi
adx = indicators_module.adx
macd = indicators_module.macd
roc = indicators_module.roc
momentum = indicators_module.momentum
bias = indicators_module.bias
wr = indicators_module.wr
cci_indicator = indicators_module.cci
sar = indicators_module.sar

warnings.filterwarnings('ignore')

# ============================================================
# 测试场景工厂
# ============================================================

def make_normal_ohlcv(n=300, seed=42):
    """正常市场数据"""
    rng = np.random.RandomState(seed)
    close = 10.0 * np.exp(np.cumsum(rng.randn(n) * 0.02))
    high = close * (1 + rng.uniform(0.001, 0.03, n))
    low = close * (1 - rng.uniform(0.001, 0.03, n))
    open_ = close * (1 + rng.randn(n) * 0.005)
    volume = rng.uniform(1e6, 1e8, n)
    return pd.DataFrame({
        'open': open_, 'high': high, 'low': low,
        'close': close, 'volume': volume
    })


def make_zero_ohlcv(n=300):
    """全零价格"""
    return pd.DataFrame({
        'open': np.zeros(n), 'high': np.zeros(n), 'low': np.zeros(n),
        'close': np.zeros(n), 'volume': np.zeros(n)
    })


def make_near_zero_ohlcv(n=300, eps=1e-15):
    """接近零价格"""
    rng = np.random.RandomState(42)
    close = eps * (1 + rng.randn(n) * 0.001)
    high = close * (1 + rng.uniform(0.001, 0.003, n))
    low = close * (1 - rng.uniform(0.001, 0.003, n))
    open_ = close * (1 + rng.randn(n) * 0.001)
    volume = rng.uniform(1e6, 1e8, n)
    return pd.DataFrame({
        'open': open_, 'high': high, 'low': low,
        'close': close, 'volume': volume
    })


def make_extreme_ohlcv(n=300):
    """极端价格（含 1e308, -1e308）"""
    rng = np.random.RandomState(42)
    close = 10.0 * np.exp(np.cumsum(rng.randn(n) * 0.02))
    # 在几个位置插入极端值
    extreme_positions = [50, 150, 250]
    close[50] = 1e308
    close[150] = -1e308
    close[250] = 1e308
    high = close * (1 + rng.uniform(0.001, 0.03, n))
    low = close * (1 - rng.uniform(0.001, 0.03, n))
    open_ = close * (1 + rng.randn(n) * 0.005)
    volume = rng.uniform(1e6, 1e8, n)
    return pd.DataFrame({
        'open': open_, 'high': high, 'low': low,
        'close': close, 'volume': volume
    })


def make_nan_ohlcv(n=300):
    """含 NaN 的数据"""
    df = make_normal_ohlcv(n)
    # 注入 NaN
    df.loc[df.index[10:15], 'close'] = np.nan
    df.loc[df.index[100], 'high'] = np.nan
    df.loc[df.index[200], 'volume'] = np.nan
    return df


def make_inf_ohlcv(n=300):
    """含 Infinity 的数据"""
    df = make_normal_ohlcv(n)
    df.loc[df.index[50], 'close'] = np.inf
    df.loc[df.index[150], 'close'] = -np.inf
    df.loc[df.index[250], 'high'] = np.inf
    return df


def make_same_prices_ohlcv(n=300, price=10.0):
    """完全相同价格"""
    return pd.DataFrame({
        'open': np.full(n, price), 'high': np.full(n, price),
        'low': np.full(n, price), 'close': np.full(n, price),
        'volume': np.full(n, 1e7)
    })


def make_near_same_prices_ohlcv(n=300, price=10.0):
    """近似相同价格（微小差异）"""
    rng = np.random.RandomState(42)
    close = price + rng.randn(n) * 1e-12
    high = close + abs(rng.randn(n) * 1e-13)
    low = close - abs(rng.randn(n) * 1e-13)
    open_ = price + rng.randn(n) * 1e-12
    volume = rng.uniform(1e6, 1e8, n)
    return pd.DataFrame({
        'open': open_, 'high': high, 'low': low,
        'close': close, 'volume': volume
    })


def make_zero_volume_ohlcv(n=300):
    """零成交量"""
    df = make_normal_ohlcv(n)
    df['volume'] = 0
    return df


def make_very_small_data(n=5):
    """极少数据点"""
    rng = np.random.RandomState(42)
    close = 10.0 * np.exp(np.cumsum(rng.randn(n) * 0.02))
    high = close * (1 + rng.uniform(0.001, 0.03, n))
    low = close * (1 - rng.uniform(0.001, 0.03, n))
    open_ = close * (1 + rng.randn(n) * 0.005)
    volume = rng.uniform(1e6, 1e8, n)
    return pd.DataFrame({
        'open': open_, 'high': high, 'low': low,
        'close': close, 'volume': volume
    })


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
# 测试的因子
# ============================================================

FACTOR_TESTS = []


def test_rsi_14(df):
    return ('rsi_14', rsi(df['close'], 14))


def test_rsi_6(df):
    return ('rsi_6', rsi(df['close'], 6))


def test_volatility_20(df):
    return ('volatility_20', volatility(df['close'], 20))


def test_volatility_60(df):
    return ('volatility_60', volatility(df['close'], 60))


def test_atr_14(df):
    return ('atr_14', atr(df['high'], df['low'], df['close'], 14))


def test_macd(df):
    dif, dea, hist = macd(df['close'])
    return ('macd_dif', dif), ('macd_dea', dea), ('macd_hist', hist)


def test_boll(df):
    upper, mid, lower = boll(df['close'], 20)
    return ('boll_upper', upper), ('boll_mid', mid), ('boll_lower', lower)


def test_kdj(df):
    k, d, j = kdj(df['high'], df['low'], df['close'])
    return ('kdj_k', k), ('kdj_d', d), ('kdj_j', j)


def test_cci_20(df):
    return ('cci_20', cci_indicator(df['high'], df['low'], df['close'], 20))


def test_wr_14(df):
    return ('wr_14', wr(df['high'], df['low'], df['close'], 14))


def test_roc_12(df):
    return ('roc_12', roc(df['close'], 12))


def test_bias_20(df):
    return ('bias_20', bias(df['close'], 20))


def test_adx_14(df):
    adx_val, plus_di, minus_di = adx(df['high'], df['low'], df['close'], 14)
    return ('adx_14', adx_val), ('plus_di', plus_di), ('minus_di', minus_di)


def test_vwma_20(df):
    return ('vwma_20', vwma(df['close'], df['volume'], 20))


def test_obv(df):
    return ('obv', obv(df['close'], df['volume']))


def test_momentum_10(df):
    return ('momentum_10', momentum(df['close'], 10))


# 因子计算函数列表
FACTOR_COMPUTERS = [
    test_rsi_14,
    test_rsi_6,
    test_volatility_20,
    test_volatility_60,
    test_atr_14,
    test_macd,
    test_boll,
    test_kdj,
    test_cci_20,
    test_wr_14,
    test_roc_12,
    test_bias_20,
    test_adx_14,
    test_vwma_20,
    test_obv,
    test_momentum_10,
]


# ============================================================
# 数值分析
# ============================================================

def analyze_series(name: str, series: pd.Series, scenario: str) -> Dict:
    """分析一个 Series 的数值行为"""
    result = {
        'name': name,
        'scenario': scenario,
        'total_count': len(series),
        'nan_count': int(series.isna().sum()),
        'nan_ratio': float(series.isna().mean()),
        'inf_count': int(np.isinf(series).sum()),
        'finite_count': int(np.isfinite(series).sum()),
        'min': None,
        'max': None,
        'mean': None,
        'std': None,
        'has_exception': False,
        'exception_msg': '',
    }

    finite_vals = series[series.notna() & np.isfinite(series)]
    if len(finite_vals) > 0:
        result['min'] = float(finite_vals.min())
        result['max'] = float(finite_vals.max())
        result['mean'] = float(finite_vals.mean())
        result['std'] = float(finite_vals.std())

    return result


# ============================================================
# 运行审计
# ============================================================

def run_audit() -> List[Dict]:
    """运行所有测试场景 x 所有因子"""
    all_results = []

    for scenario_name, scenario_fn in SCENARIOS.items():
        print(f"\n{'='*60}")
        print(f"Scenario: {scenario_name}")
        print(f"{'='*60}")

        try:
            df = scenario_fn()
        except Exception as e:
            print(f"  ERROR creating scenario data: {e}")
            continue

        for computer in FACTOR_COMPUTERS:
            try:
                outputs = computer(df)
                if not isinstance(outputs, list):
                    outputs = [outputs]

                for name, series in outputs:
                    analysis = analyze_series(name, series, scenario_name)
                    all_results.append(analysis)

                    # 输出关键统计
                    flag = ""
                    if analysis['inf_count'] > 0:
                        flag = " [INF!]"
                    if analysis['nan_ratio'] > 0.9:
                        flag += " [ALL-NAN]"

                    print(f"  {name:20s} NaN={analysis['nan_count']:3d}/{analysis['total_count']:3d} "
                          f"inf={analysis['inf_count']} "
                          f"range=[{analysis['min']}, {analysis['max']}]{flag}")

            except Exception as e:
                print(f"  {computer.__name__:20s} EXCEPTION: {type(e).__name__}: {e}")
                all_results.append({
                    'name': computer.__name__,
                    'scenario': scenario_name,
                    'has_exception': True,
                    'exception_msg': f"{type(e).__name__}: {e}",
                })

    return all_results


# ============================================================
# 额外测试：直接对因子源码中的除法进行隔离测试
# ============================================================

def test_division_patterns():
    """隔离测试因子中的典型除法模式"""
    print(f"\n{'='*60}")
    print("Division Pattern Tests")
    print(f"{'='*60}")

    results = []

    # 1. Parkinson: log(high/low)
    print("\n1. Parkinson: log(high/low)")
    for label, h, l in [
        ('normal', 10.5, 9.8),
        ('zero_low', 10.5, 0),
        ('near_zero_low', 10.5, 1e-15),
        ('same', 10.0, 10.0),
        ('both_zero', 0, 0),
    ]:
        try:
            ratio = h / l if l != 0 else np.nan
            ratio = np.nan if ratio == 0 else ratio  # replace 0 with nan
            log_val = np.log(ratio) ** 2
            results.append({
                'pattern': 'parkinson_log',
                'label': label,
                'ratio': ratio,
                'log_sq': log_val,
                'ok': np.isfinite(log_val) or np.isnan(log_val),
            })
            print(f"   {label:20s} ratio={ratio}, log^2={log_val}")
        except Exception as e:
            results.append({'pattern': 'parkinson_log', 'label': label, 'exception': str(e), 'ok': False})
            print(f"   {label:20s} EXCEPTION: {e}")

    # 2. CCI: (tp - mean) / (0.015 * MAD)
    print("\n2. CCI: division by MAD")
    for label, tp_vals in [
        ('normal', [10.1, 10.2, 10.0, 10.3, 10.1]),
        ('all_same', [10.0, 10.0, 10.0, 10.0, 10.0]),
        ('near_same', [10.0, 10.0+1e-15, 10.0-1e-15, 10.0+2e-15, 10.0-2e-15]),
    ]:
        tp = pd.Series(tp_vals)
        tp_mean = tp.mean()
        tp_mad = np.abs(tp - tp_mean).mean()
        denom = 0.015 * tp_mad
        if denom == 0:
            cci_val = np.nan
        else:
            cci_val = (tp.iloc[-1] - tp_mean) / denom
        results.append({
            'pattern': 'cci_div',
            'label': label,
            'tp_mad': tp_mad,
            'denom': denom,
            'cci_val': cci_val,
            'ok': np.isfinite(cci_val) or np.isnan(cci_val),
        })
        print(f"   {label:20s} MAD={tp_mad:.6e}, denom={denom:.6e}, CCI={cci_val}")

    # 3. Sharpe: (mean - rf) / std
    print("\n3. Sharpe: (mean - rf) / std")
    for label, ret_vals in [
        ('normal', [0.01, -0.02, 0.015, -0.01, 0.02]),
        ('all_zero', [0.0, 0.0, 0.0, 0.0, 0.0]),
        ('near_zero', [1e-15, -1e-15, 2e-15, -2e-15, 0]),
    ]:
        rets = pd.Series(ret_vals)
        rf = 0.03
        mean = rets.mean()
        std = rets.std()
        std_safe = np.nan if std == 0 else std
        sharpe = (mean - rf) / std_safe if std_safe != 0 else np.nan
        results.append({
            'pattern': 'sharpe_div',
            'label': label,
            'mean': mean,
            'std': std,
            'sharpe': sharpe,
            'ok': np.isfinite(sharpe) or np.isnan(sharpe),
        })
        print(f"   {label:20s} mean={mean:.6e}, std={std:.6e}, sharpe={sharpe}")

    # 4. CR: rise_sum / fall_sum
    print("\n4. CR: rise_sum / fall_sum")
    for label, high, low in [
        ('normal', 10.5, 9.8),
        ('same', 10.0, 10.0),
        ('near_same', 10.0+1e-15, 10.0-1e-15),
    ]:
        prev_mid = (high + low) / 2  # simplified single-point
        rise = max(0, high - prev_mid)
        fall = max(0, prev_mid - low)
        if fall == 0:
            cr = np.nan
        else:
            cr = rise / fall * 100
        results.append({
            'pattern': 'cr_div',
            'label': label,
            'rise': rise,
            'fall': fall,
            'cr': cr,
            'ok': np.isfinite(cr) or np.isnan(cr),
        })
        print(f"   {label:20s} rise={rise:.6e}, fall={fall:.6e}, CR={cr}")

    # 5. TRIX: (tr3 - tr3.shift) / tr3.shift
    print("\n5. TRIX: (tr3 - tr3.shift(1)) / tr3.shift(1)")
    for label, close_vals in [
        ('normal', [10.0, 10.1, 10.2, 10.15, 10.3]),
        ('all_zero', [0, 0, 0, 0, 0]),
        ('near_zero', [1e-15, 1.001e-15, 1.002e-15, 1.0015e-15, 1.003e-15]),
        ('all_same', [10.0, 10.0, 10.0, 10.0, 10.0]),
    ]:
        close = pd.Series(close_vals)
        tr1 = close.ewm(span=5, adjust=False).mean()
        tr2 = tr1.ewm(span=5, adjust=False).mean()
        tr3 = tr2.ewm(span=5, adjust=False).mean()
        denom = tr3.shift(1)
        with np.errstate(divide='ignore', invalid='ignore'):
            trix = (tr3 - denom) / denom * 100
        trix_finite = trix[trix.notna() & np.isfinite(trix)]
        results.append({
            'pattern': 'trix_div',
            'label': label,
            'denom_zero': int((denom == 0).sum()),
            'trix_nan': int(trix.isna().sum()),
            'trix_inf': int(np.isinf(trix).sum()),
            'trix_finite_range': f"[{trix_finite.min()}, {trix_finite.max()}]" if len(trix_finite) > 0 else "none",
            'ok': np.isinf(trix).sum() == 0,
        })
        print(f"   {label:20s} denom_zero={int((denom==0).sum())}, trix NaN={int(trix.isna().sum())}, inf={int(np.isinf(trix).sum())}, range={trix_finite.min() if len(trix_finite)>0 else 'N/A'}")

    # 6. BIAS: (close - ma) / ma
    print("\n6. BIAS: (close - ma) / ma")
    for label, close_vals in [
        ('normal', [10.0, 10.1, 10.2, 10.15, 10.3]),
        ('all_zero', [0, 0, 0, 0, 0]),
        ('near_zero', [1e-15, 1.001e-15, 1.002e-15, 1.0015e-15, 1.003e-15]),
    ]:
        close = pd.Series(close_vals)
        ma_val = close.rolling(window=5).mean()
        with np.errstate(divide='ignore', invalid='ignore'):
            bias_val = (close - ma_val) / ma_val * 100
        bias_finite = bias_val[bias_val.notna() & np.isfinite(bias_val)]
        results.append({
            'pattern': 'bias_div',
            'label': label,
            'ma_zero': int((ma_val == 0).sum()),
            'bias_inf': int(np.isinf(bias_val).sum()),
            'bias_finite_range': f"[{bias_finite.min()}, {bias_finite.max()}]" if len(bias_finite) > 0 else "none",
            'ok': np.isinf(bias_val).sum() == 0,
        })
        print(f"   {label:20s} ma_zero={int((ma_val==0).sum())}, bias inf={int(np.isinf(bias_val).sum())}")

    # 7. VWMA: pv_sum / vol_sum
    print("\n7. VWMA: (close*volume).sum / volume.sum")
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
        results.append({
            'pattern': 'vwma_div',
            'label': label,
            'vol_sum_zero': int((vol_sum == 0).sum()),
            'vwma_nan': int(vwma_val.isna().sum()),
            'vwma_inf': int(np.isinf(vwma_val).sum()),
            'vwma_finite_range': f"[{vwma_finite.min()}, {vwma_finite.max()}]" if len(vwma_finite) > 0 else "none",
            'ok': np.isinf(vwma_val).sum() == 0,
        })
        print(f"   {label:20s} vol_sum_zero={int((vol_sum==0).sum())}, vwma NaN={int(vwma_val.isna().sum())}, inf={int(np.isinf(vwma_val).sum())}")

    # 8. ADX: plus_di / smoothed_tr (potential div by zero)
    print("\n8. ADX: DI division")
    for label, high_v, low_v, close_v in [
        ('normal', [10.5, 10.6, 10.7, 10.8, 10.9, 11.0],
                   [9.5, 9.6, 9.7, 9.8, 9.9, 10.0],
                   [10.0, 10.1, 10.2, 10.3, 10.4, 10.5]),
        ('all_same', [10.0]*6, [10.0]*6, [10.0]*6),
        ('zero_prices', [0]*6, [0]*6, [0]*6),
    ]:
        high = pd.Series(high_v)
        low = pd.Series(low_v)
        close = pd.Series(close_v)
        try:
            adx_val, plus_di, minus_di = adx(high, low, close, 14)
            adx_inf = int(np.isinf(adx_val).sum())
            adx_nan = int(adx_val.isna().sum())
            results.append({
                'pattern': 'adx_div',
                'label': label,
                'adx_inf': adx_inf,
                'adx_nan': adx_nan,
                'adx_range': f"[{adx_val.min()}, {adx_val.max()}]",
                'ok': adx_inf == 0,
            })
            print(f"   {label:20s} ADX inf={adx_inf}, NaN={adx_nan}, range=[{adx_val.min()}, {adx_val.max()}]")
        except Exception as e:
            results.append({
                'pattern': 'adx_div',
                'label': label,
                'exception': str(e),
                'ok': False,
            })
            print(f"   {label:20s} EXCEPTION: {e}")

    return results


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 60)
    print("NUMERICAL STABILITY AUDIT")
    print("=" * 60)

    # Part 1: Full factor tests across scenarios
    all_results = run_audit()

    # Part 2: Division pattern tests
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
    print(f"With >90% NaN: {all_nan}")
    print(f"With exceptions: {with_exception}")

    # Print issues
    print(f"\n--- Issues Found ---")
    for r in all_results:
        if r.get('has_exception'):
            print(f"  EXCEPTION: {r['name']} in {r['scenario']}: {r.get('exception_msg', 'unknown')}")
        elif r.get('inf_count', 0) > 0:
            print(f"  INF: {r['name']} in {r['scenario']}: {r['inf_count']} inf values")
        elif r.get('nan_ratio', 0) > 0.9 and r.get('scenario') not in ('very_small_data',):
            print(f"  ALL-NAN: {r['name']} in {r['scenario']}: {r['nan_ratio']:.0%} NaN")

    # Division pattern issues
    print(f"\n--- Division Pattern Issues ---")
    for r in div_results:
        if not r.get('ok', True):
            print(f"  FAIL: {r['pattern']} ({r['label']}): {r.get('exception', 'unexpected behavior')}")

    # Export results for report generation
    import json
    output = {
        'factor_results': all_results,
        'division_results': div_results,
    }
    with open('/sessions/zen-tender-ritchie/mnt/analysis_v2/outputs/audit_results.json', 'w') as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to outputs/audit_results.json")


if __name__ == '__main__':
    main()
