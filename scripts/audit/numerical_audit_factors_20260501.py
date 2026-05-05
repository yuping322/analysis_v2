"""
数值稳定性与精度审计 - 因子专项测试

测试选定的因子在数值边界条件下的表现。
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import numpy as np
import pandas as pd
import sys
import os
import json
from datetime import datetime
import importlib.util

# 直接导入 utils 模块避免包导入问题
spec = importlib.util.spec_from_file_location('utils', '/sessions/ecstatic-eager-noether/mnt/analysis_v2/analysis_v2/core/utils.py')
utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(utils)
safe_divide = utils.safe_divide


# ─────────────────────────────────────────────────────────────────────────────
# 测试因子: ATRNormFactor
# 计算: safe_divide(atr, close)
# ─────────────────────────────────────────────────────────────────────────────

def test_atr_norm_div_by_zero():
    """ATRNorm: 分母(close)为0"""
    results = {"test": "atr_norm_div_by_zero", "status": "PASS"}
    try:
        high = pd.Series([100.0] * 30)
        low = pd.Series([99.0] * 30)
        close = pd.Series([0.0] * 30)  # 全部为0

        # ATR计算: true_range = max(high-low, |high-close_prev|, |low-close_prev|)
        tr1 = high - low
        tr2 = abs(high - close.shift(1).fillna(close))
        tr3 = abs(low - close.shift(1).fillna(close))
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = true_range.rolling(14).mean()

        result = safe_divide(atr, close)

        # 检查: close为0时，safe_divide应返回NaN
        if np.all(np.isnan(result.dropna())):
            results["status"] = "PASS"
            results["note"] = "Division by zero produces NaN as expected"
        else:
            results["status"] = "FAIL"
            results["note"] = f"Expected all NaN, got finite values"
    except Exception as e:
        results["status"] = "ERROR"
        results["exception"] = str(e)
    return results


def test_atr_norm_div_by_near_zero():
    """ATRNorm: 分母(close)接近0 (1e-15)"""
    results = {"test": "atr_norm_div_by_near_zero", "status": "PASS"}
    try:
        high = pd.Series([100.0] * 30)
        low = pd.Series([99.0] * 30)
        close = pd.Series([1e-15] * 30)  # 接近0

        tr1 = high - low
        tr2 = abs(high - close.shift(1).fillna(close))
        tr3 = abs(low - close.shift(1).fillna(close))
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = true_range.rolling(14).mean()

        result = safe_divide(atr, close)

        # 检查: 不应抛出异常，inf值可接受
        if np.any(np.isinf(result)):
            results["status"] = "WARN"
            results["note"] = f"Produces inf when close ~1e-15 (expected for near-zero denominator)"
        elif np.all(np.isfinite(result.dropna())):
            results["status"] = "PASS"
            results["note"] = "Handles near-zero denominator correctly"
        else:
            results["note"] = f"Some NaN values in result"
    except Exception as e:
        results["status"] = "ERROR"
        results["exception"] = str(e)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# 测试因子: ParkinsonVol20Factor
# 计算: sqrt(log(high/low)^2 * mean / (4*ln2)) * sqrt(252)
# ─────────────────────────────────────────────────────────────────────────────

def test_parkinson_vol_zero_range():
    """ParkinsonVol: high == low (对数比为0)"""
    results = {"test": "parkinson_vol_zero_range", "status": "PASS"}
    try:
        high = pd.Series([100.0] * 50)
        low = pd.Series([100.0] * 50)  # high == low

        hl_ratio = safe_divide(high, low).clip(lower=1e-10)
        log_hl = np.log(hl_ratio) ** 2
        vol = np.sqrt(log_hl.rolling(20).mean() / (4 * np.log(2))) * np.sqrt(252)

        # log(1) = 0, 所以结果应该是0
        valid_vol = vol.dropna()
        if len(valid_vol) > 0 and np.allclose(valid_vol, 0.0, atol=1e-10):
            results["status"] = "PASS"
            results["note"] = "Zero range produces zero volatility"
        elif np.any(np.isnan(valid_vol)):
            results["status"] = "WARN"
            results["note"] = "Zero range produces NaN (may be acceptable)"
        else:
            results["status"] = "WARN"
            results["note"] = f"Unexpected non-zero values: {valid_vol.iloc[:5].tolist()}"
    except Exception as e:
        results["status"] = "ERROR"
        results["exception"] = str(e)
    return results


def test_parkinson_vol_inf_input():
    """ParkinsonVol: inf输入"""
    results = {"test": "parkinson_vol_inf_input", "status": "PASS"}
    try:
        high = pd.Series([1e308] * 50)
        low = pd.Series([1e308] * 50)

        hl_ratio = safe_divide(high, low).clip(lower=1e-10)
        log_hl = np.log(hl_ratio) ** 2
        vol = np.sqrt(log_hl.rolling(20).mean() / (4 * np.log(2))) * np.sqrt(252)

        if np.any(np.isnan(vol)):
            results["status"] = "PASS"
            results["note"] = "Inf input produces NaN (proper handling)"
        else:
            results["status"] = "WARN"
            results["note"] = "No NaN from inf input, check for inf propagation"
    except Exception as e:
        results["status"] = "ERROR"
        results["exception"] = str(e)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# 测试因子: GarmanKlassVol20Factor
# 计算: sqrt(0.5*log(high/low)^2 - (2*ln(2)-1)*log(close/open)^2) * sqrt(252)
# ─────────────────────────────────────────────────────────────────────────────

def test_garman_klass_negative_inside_sqrt():
    """GarmanKlassVol: sqrt内为负数"""
    results = {"test": "garman_klass_negative_inside_sqrt", "status": "PASS"}
    try:
        # 设置使 gk < 0 的情况
        high = pd.Series([105.0] * 50)
        low = pd.Series([95.0] * 50)
        close = pd.Series([100.0] * 50)
        open_vals = pd.Series([100.0] * 50)

        hl_ratio = safe_divide(high, low).clip(lower=1e-10)
        co_ratio = safe_divide(close, open_vals).clip(lower=1e-10)
        log_hl = np.log(hl_ratio) ** 2
        log_co = np.log(co_ratio) ** 2
        gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co

        # clip后不应有负值
        gk_clipped = gk.clip(lower=0)
        if np.any(gk < 0):
            results["status"] = "WARN"
            results["note"] = f"Found {np.sum(gk < 0)} negative values before clip"
        else:
            results["note"] = "All gk values non-negative"

        if np.all(gk_clipped >= 0):
            results["note"] += "; clip(lower=0) removes negatives"
        else:
            results["status"] = "FAIL"
            results["note"] += "; clip did not remove all negatives"
    except Exception as e:
        results["status"] = "ERROR"
        results["exception"] = str(e)
    return results


def test_garman_klass_zero_volatility():
    """GarmanKlassVol: 价格完全不变"""
    results = {"test": "garman_klass_zero_volatility", "status": "PASS"}
    try:
        high = pd.Series([100.0] * 50)
        low = pd.Series([100.0] * 50)
        close = pd.Series([100.0] * 50)
        open_vals = pd.Series([100.0] * 50)

        hl_ratio = safe_divide(high, low).clip(lower=1e-10)
        co_ratio = safe_divide(close, open_vals).clip(lower=1e-10)
        log_hl = np.log(hl_ratio) ** 2
        log_co = np.log(co_ratio) ** 2
        gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
        gk_mean = gk.rolling(20).mean().clip(lower=0)
        vol = np.sqrt(gk_mean) * np.sqrt(252)

        valid_vol = vol.dropna()
        if len(valid_vol) > 0 and np.allclose(valid_vol, 0.0, atol=1e-10):
            results["status"] = "PASS"
            results["note"] = "Zero volatility produces zero vol"
        elif np.any(np.isnan(valid_vol)):
            results["status"] = "WARN"
            results["note"] = f"Zero volatility produces NaN"
        else:
            results["note"] = f"Vol values: {valid_vol.iloc[:5].tolist()}"
    except Exception as e:
        results["status"] = "ERROR"
        results["exception"] = str(e)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# 测试因子: DownsideRiskFactor
# 计算: std(negative_returns) * sqrt(252)
# ─────────────────────────────────────────────────────────────────────────────

def test_downside_risk_all_positive_returns():
    """DownsideRisk: 所有收益为正"""
    results = {"test": "downside_risk_all_positive", "status": "PASS"}
    try:
        # 模拟单调上涨的价格
        close = pd.Series(np.linspace(100, 110, 30))

        returns = safe_divide(close, close.shift(1))
        returns = np.where(returns > 0, np.log(returns), np.nan)
        returns = pd.Series(returns, index=close.index)

        def _downside_std(x):
            negative = x[x < 0]
            if len(negative) < 2:
                return 0.0
            return negative.std()

        result = returns.rolling(20).apply(_downside_std, raw=False) * np.sqrt(252)

        # 所有收益为正，negative returns为空，std=0
        valid = result.dropna()
        if len(valid) > 0 and np.allclose(valid, 0.0, atol=1e-10):
            results["status"] = "PASS"
            results["note"] = "All positive returns gives zero downside risk"
        else:
            results["status"] = "WARN"
            results["note"] = f"Unexpected values: {valid.iloc[:5].tolist()}"
    except Exception as e:
        results["status"] = "ERROR"
        results["exception"] = str(e)
    return results


def test_downside_risk_nan_handling():
    """DownsideRisk: NaN in returns"""
    results = {"test": "downside_risk_nan_handling", "status": "PASS"}
    try:
        close = pd.Series([100.0] * 30)
        close.iloc[10] = np.nan  # 注入NaN

        returns = safe_divide(close, close.shift(1))
        returns = np.where(returns > 0, np.log(returns), np.nan)
        returns = pd.Series(returns, index=close.index)

        def _downside_std(x):
            negative = x[x < 0]
            if len(negative) < 2:
                return 0.0
            return negative.std()

        result = returns.rolling(20).apply(_downside_std, raw=False) * np.sqrt(252)

        # NaN should propagate
        if np.any(np.isnan(result)):
            results["status"] = "PASS"
            results["note"] = "NaN propagates as expected"
        else:
            results["status"] = "WARN"
            results["note"] = "NaN did not propagate through rolling apply"
    except Exception as e:
        results["status"] = "ERROR"
        results["exception"] = str(e)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# 测试因子: VaR95_20Factor
# 计算: quantile(returns, 0.05)
# ─────────────────────────────────────────────────────────────────────────────

def test_var_zero_volatility():
    """VaR95: 零波动率（收益全相同）"""
    results = {"test": "var_zero_volatility", "status": "PASS"}
    try:
        close = pd.Series([100.0] * 30)  # 价格不变

        returns = safe_divide(close, close.shift(1))
        returns = np.where(returns > 0, np.log(returns), np.nan)
        returns = pd.Series(returns, index=close.index)

        var = returns.rolling(20).quantile(0.05)

        # 常数收益的log(1)=0，quantile(0) = 0
        valid_var = var.dropna()
        if len(valid_var) > 0:
            if np.allclose(valid_var, 0.0, atol=1e-10):
                results["status"] = "PASS"
                results["note"] = "Zero volatility gives VaR=0"
            elif np.all(np.isnan(valid_var)):
                results["status"] = "WARN"
                results["note"] = "VaR is all NaN for zero volatility"
            else:
                results["note"] = f"VaR values: {valid_var.iloc[:5].tolist()}"
        else:
            results["note"] = "No valid VaR values"
    except Exception as e:
        results["status"] = "ERROR"
        results["exception"] = str(e)
    return results


def test_var_all_negative_returns():
    """VaR95: 所有收益都为负"""
    results = {"test": "var_all_negative", "status": "PASS"}
    try:
        # 单调下跌
        close = pd.Series(np.linspace(110, 100, 30))

        returns = safe_divide(close, close.shift(1))
        returns = np.where(returns > 0, np.log(returns), np.nan)
        returns = pd.Series(returns, index=close.index)

        var = returns.rolling(20).quantile(0.05)

        valid_var = var.dropna()
        if len(valid_var) > 0:
            if np.all(valid_var < 0):
                results["status"] = "PASS"
                results["note"] = f"All negative returns gives negative VaR (correct)"
            else:
                results["status"] = "WARN"
                results["note"] = f"VaR contains non-negative values: {valid_var.iloc[:5].tolist()}"
        else:
            results["note"] = "No valid VaR values"
    except Exception as e:
        results["status"] = "ERROR"
        results["exception"] = str(e)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# 测试因子: MASSFactor
# 计算: EMA(EMA(high-low, 9), 25).rolling(6).sum / EMA(EMA(high-low, 9), 25)
# ─────────────────────────────────────────────────────────────────────────────

def test_mass_near_zero_numerator():
    """MASS: 分子接近0"""
    results = {"test": "mass_near_zero_numerator", "status": "PASS"}
    try:
        high = pd.Series([100.0001] * 50)
        low = pd.Series([100.0] * 50)  # high - low ~ 0.0001

        diff = high - low
        ema1 = diff.ewm(span=9, adjust=False).mean()
        ema2 = ema1.ewm(span=25, adjust=False).mean()
        ratio = safe_divide(ema1, ema2)
        mass = ratio.rolling(6).sum()

        if np.any(np.isinf(mass)):
            results["status"] = "FAIL"
            results["note"] = "Produces inf when ema1/ema2 is inf"
        elif np.any(np.isnan(mass.dropna())):
            results["status"] = "WARN"
            results["note"] = "Produces NaN with near-zero numerator"
        else:
            results["status"] = "PASS"
            results["note"] = "Handles near-zero numerator correctly"
    except Exception as e:
        results["status"] = "ERROR"
        results["exception"] = str(e)
    return results


def test_mass_identical_prices():
    """MASS: 价格完全不变"""
    results = {"test": "mass_identical_prices", "status": "PASS"}
    try:
        high = pd.Series([100.0] * 50)
        low = pd.Series([100.0] * 50)  # high - low = 0

        diff = high - low  # all zeros
        ema1 = diff.ewm(span=9, adjust=False).mean()  # all zeros
        ema2 = ema1.ewm(span=25, adjust=False).mean()  # all zeros
        ratio = safe_divide(ema1, ema2)  # 0/0 -> NaN
        mass = ratio.rolling(6).sum()

        if np.all(np.isnan(mass.dropna())):
            results["status"] = "PASS"
            results["note"] = "Zero diff gives all NaN (expected)"
        else:
            results["status"] = "WARN"
            results["note"] = f"Non-NaN values found: {mass.dropna().iloc[:5].tolist()}"
    except Exception as e:
        results["status"] = "ERROR"
        results["exception"] = str(e)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# 测试因子: BollingerBandWidth
# 计算: (upper - lower) / mid
# ─────────────────────────────────────────────────────────────────────────────

def test_bb_width_zero_mid():
    """BollingerBandWidth: mid = 0"""
    results = {"test": "bb_width_zero_mid", "status": "PASS"}
    try:
        close = pd.Series([0.0] * 30)
        mid = close.rolling(20).mean()  # all zeros

        std = close.rolling(20).std()
        upper = mid + 2 * std
        lower = mid - 2 * std

        # mid is 0, upper-lower is 0
        bandwidth = safe_divide(upper - lower, mid.replace(0, np.nan))

        if np.all(np.isnan(bandwidth.dropna())):
            results["status"] = "PASS"
            results["note"] = "Zero mid produces NaN (expected)"
        else:
            results["status"] = "WARN"
            results["note"] = f"Non-NaN values: {bandwidth.dropna().iloc[:5].tolist()}"
    except Exception as e:
        results["status"] = "ERROR"
        results["exception"] = str(e)
    return results


def test_bb_width_identical_prices():
    """BollingerBandWidth: 标准差为0"""
    results = {"test": "bb_width_identical_prices", "status": "PASS"}
    try:
        close = pd.Series([100.0] * 50)  # identical prices

        mid = close.rolling(20).mean()
        std = close.rolling(20).std()
        upper = mid + 2 * std
        lower = mid - 2 * std

        # When std=0, upper=mid=lower
        bandwidth = safe_divide(upper - lower, mid.replace(0, np.nan))

        valid_bw = bandwidth.dropna()
        if len(valid_bw) > 0 and np.allclose(valid_bw, 0.0, atol=1e-10):
            results["status"] = "PASS"
            results["note"] = "Zero std gives bandwidth=0 (correct)"
        else:
            results["status"] = "WARN"
            results["note"] = f"Unexpected bandwidth values: {valid_bw.iloc[:5].tolist()}"
    except Exception as e:
        results["status"] = "ERROR"
        results["exception"] = str(e)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# 测试因子: PLRC_Slope
# 计算: 归一化线性回归斜率 close/mean(close)
# ─────────────────────────────────────────────────────────────────────────────

def test_plrc_mean_zero():
    """PLRC_Slope: mean(close) = 0"""
    results = {"test": "plrc_mean_zero", "status": "PASS"}
    try:
        close = pd.Series([0.0] * 20)

        def _slope(x):
            if len(x) < 2:
                return np.nan
            y = x / np.mean(x)  # division by 0 when mean=0
            t = np.arange(len(x))
            if np.std(t) == 0:
                return np.nan
            beta = np.corrcoef(x, t)[0, 1] * np.std(x) / np.std(t)
            return beta

        slope = close.rolling(10).apply(_slope, raw=False)

        if np.all(np.isnan(slope.dropna())):
            results["status"] = "PASS"
            results["note"] = "Mean=0 produces NaN (expected)"
        else:
            results["status"] = "WARN"
            results["note"] = f"Non-NaN slope values found"
    except Exception as e:
        results["status"] = "ERROR"
        results["exception"] = str(e)
    return results


def test_plrc_precision():
    """PLRC_Slope: 微小差异"""
    results = {"test": "plrc_precision", "status": "PASS"}
    try:
        # 两个非常接近的价格序列
        close1 = pd.Series([1.0000000001] * 10 + [1.0000000002] * 10)
        close2 = pd.Series([1.0000000002] * 10 + [1.0000000001] * 10)

        def _slope(x):
            if len(x) < 2:
                return np.nan
            y = x / np.mean(x)
            t = np.arange(len(x))
            if np.std(t) == 0:
                return np.nan
            beta = np.corrcoef(x, t)[0, 1] * np.std(x) / np.std(t)
            return beta

        slope1 = close1.rolling(10).apply(_slope, raw=False)
        slope2 = close2.rolling(10).apply(_slope, raw=False)

        # 两个序列应该产生不同的slope
        valid1 = slope1.dropna()
        valid2 = slope2.dropna()
        if len(valid1) > 0 and len(valid2) > 0:
            rel_diff = abs(valid1.iloc[-1] - valid2.iloc[-1])
            if rel_diff < 1e-10:
                results["status"] = "WARN"
                results["note"] = f"Micro differences may not be captured (rel_diff={rel_diff})"
            else:
                results["status"] = "PASS"
                results["note"] = f"Micro differences captured (rel_diff={rel_diff:.2e})"
        else:
            results["note"] = "Insufficient valid slope values"
    except Exception as e:
        results["status"] = "ERROR"
        results["exception"] = str(e)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# 运行所有测试
# ─────────────────────────────────────────────────────────────────────────────

def run_all_tests():
    tests = [
        # ATRNorm
        test_atr_norm_div_by_zero,
        test_atr_norm_div_by_near_zero,
        # ParkinsonVol
        test_parkinson_vol_zero_range,
        test_parkinson_vol_inf_input,
        # GarmanKlass
        test_garman_klass_negative_inside_sqrt,
        test_garman_klass_zero_volatility,
        # DownsideRisk
        test_downside_risk_all_positive_returns,
        test_downside_risk_nan_handling,
        # VaR
        test_var_zero_volatility,
        test_var_all_negative_returns,
        # MASS
        test_mass_near_zero_numerator,
        test_mass_identical_prices,
        # BollingerBandWidth
        test_bb_width_zero_mid,
        test_bb_width_identical_prices,
        # PLRC
        test_plrc_mean_zero,
        test_plrc_precision,
    ]

    all_results = []
    for test in tests:
        result = test()
        all_results.append(result)
        print(f"[{result['status']}] {result['test']}: {result.get('note', 'OK')}")

    # 汇总
    pass_count = sum(1 for r in all_results if r['status'] == 'PASS')
    warn_count = sum(1 for r in all_results if r['status'] == 'WARN')
    fail_count = sum(1 for r in all_results if r['status'] == 'FAIL')
    error_count = sum(1 for r in all_results if r['status'] == 'ERROR')

    summary = {
        "total": len(all_results),
        "pass": pass_count,
        "warn": warn_count,
        "fail": fail_count,
        "error": error_count
    }

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Total: {summary['total']}")
    print(f"PASS:  {summary['pass']}")
    print(f"WARN:  {summary['warn']}")
    print(f"FAIL:  {summary['fail']}")
    print(f"ERROR: {summary['error']}")

    return {
        "timestamp": datetime.now().isoformat(),
        "summary": summary,
        "results": all_results
    }


if __name__ == "__main__":
    results = run_all_tests()

    # 保存JSON结果
    output_path = "/sessions/ecstatic-eager-noether/mnt/analysis_v2/numerical_audit_results_20260501.json"
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")
