"""
数值稳定性与精度审计 - 使用实际实现逻辑

使用与 indicators.py 中完全一致的实现逻辑进行测试
"""

import numpy as np
import pandas as pd
import warnings
from datetime import datetime


# ========== 使用 indicators.py 中的实际实现 ==========

def volatility(close: pd.Series, window: int = 20, annualize: bool = True, clip: float = None) -> pd.Series:
    """历史波动率 - 来自 indicators.py"""
    close = close.replace([np.inf, -np.inf], np.nan)
    returns = close.pct_change(fill_method=None)
    if clip is not None:
        returns = returns.clip(-clip, clip)
    vol = returns.rolling(window=window).std()
    if annualize:
        vol = vol * np.sqrt(252)
    return vol


def parkinson_volatility(high: pd.Series, low: pd.Series, window: int = 20, annualize: bool = True) -> pd.Series:
    """Parkinson波动率 - 来自 indicators.py"""
    hl_ratio = high / low.replace(0, np.nan)
    hl_ratio = hl_ratio.clip(lower=1e-10)
    log_hl = np.log(hl_ratio) ** 2
    result = np.sqrt(log_hl.rolling(window=window).mean() / (4 * np.log(2)))
    if annualize:
        result = result * np.sqrt(252)
    return result


def garman_klass_volatility(open_: pd.Series, high: pd.Series, low: pd.Series, 
                            close: pd.Series, window: int = 20, annualize: bool = True) -> pd.Series:
    """Garman-Klass波动率 - 来自 indicators.py"""
    hl_ratio = high / low.replace(0, np.nan)
    hl_ratio = hl_ratio.clip(lower=1e-10)
    co_ratio = close / open_.replace(0, np.nan)
    co_ratio = co_ratio.clip(lower=1e-10)
    log_hl = np.log(hl_ratio) ** 2
    log_co = np.log(co_ratio) ** 2
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    gk_mean = gk.rolling(window=window).mean()
    gk_mean = np.maximum(gk_mean, 0)
    result = np.sqrt(gk_mean)
    if annualize:
        result = result * np.sqrt(252)
    return result


def rogers_satchell_volatility(open_: pd.Series, high: pd.Series, low: pd.Series,
                               close: pd.Series, window: int = 20, annualize: bool = True) -> pd.Series:
    """Rogers-Satchell波动率 - 来自 indicators.py"""
    safe = 1e-12
    h_div_c = (high / close.replace(0, np.nan)).clip(lower=safe)
    h_div_o = (high / open_.replace(0, np.nan)).clip(lower=safe)
    l_div_c = (low / close.replace(0, np.nan)).clip(lower=safe)
    l_div_o = (low / open_.replace(0, np.nan)).clip(lower=safe)
    rs = np.log(h_div_c) * np.log(h_div_o) + np.log(l_div_c) * np.log(l_div_o)
    rs_mean = rs.rolling(window=window).mean()
    rs_mean = np.maximum(rs_mean, 0)
    result = np.sqrt(rs_mean)
    if annualize:
        result = result * np.sqrt(252)
    return result


def downside_risk(close: pd.Series, window: int = 20, annualize: bool = True) -> pd.Series:
    """下行风险 - 来自 indicators.py"""
    returns = close.pct_change(fill_method=None)
    neg = returns.clip(upper=0)
    out = neg.rolling(window, min_periods=1).std()
    if annualize:
        out = out * np.sqrt(252)
    return out


def var_95(close: pd.Series, window: int = 20) -> pd.Series:
    """95% VaR - 来自 indicators.py"""
    returns = np.log(close / close.shift(1).replace(0, np.nan))
    returns = returns.replace([np.inf, -np.inf], np.nan)
    return returns.rolling(window=window, min_periods=window).quantile(0.05)


def efficiency_ratio(close: pd.Series, window: int = 20) -> pd.Series:
    """效率比率 - 来自 indicators.py"""
    price_change = (close - close.shift(window)).abs()
    total_movement = close.diff().abs().rolling(window=window).sum()
    return price_change / (total_movement + 1e-12)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    """ATR - 来自 indicators.py"""
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    alpha = 1.0 / window
    tr_mod = tr.copy()
    tr_mod.iloc[: window - 1] = np.nan
    if len(tr) > window:
        tr_mod.iloc[window - 1] = tr.iloc[:window].mean()
    atr_val = tr_mod.ewm(alpha=alpha, adjust=False, min_periods=1).mean()
    atr_val.iloc[: window - 1] = np.nan
    return atr_val


# ========== safe_divide from core/utils.py ==========

def safe_divide(
    a: pd.Series | np.ndarray | float,
    b: pd.Series | np.ndarray | float,
    fill_value: float = np.nan,
    near_zero_threshold: float = 1e-12,
) -> pd.Series | np.ndarray | float:
    """安全除法 - 来自 core/utils.py"""
    with np.errstate(divide="ignore", invalid="ignore"):
        if isinstance(a, pd.Series) and isinstance(b, pd.Series):
            b_protected = b.where(np.abs(b) > near_zero_threshold, np.nan)
            result = a / b_protected
            result = result.where(np.isfinite(result), fill_value)
        elif isinstance(a, pd.Series) and not isinstance(b, pd.Series):
            if np.abs(b) <= near_zero_threshold:
                return pd.Series(fill_value, index=a.index, dtype=float)
            result = a / b
            result = result.where(np.isfinite(result), fill_value)
        elif isinstance(b, pd.Series) and not isinstance(a, pd.Series):
            b_protected = b.where(np.abs(b) > near_zero_threshold, np.nan)
            result = a / b_protected
            result = result.where(np.isfinite(result), fill_value)
        elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            a_np = np.asarray(a) if not isinstance(a, np.ndarray) else a
            b_np = np.asarray(b) if not isinstance(b, np.ndarray) else b
            b_protected = np.where(np.abs(b_np) > near_zero_threshold, b_np, np.nan)
            result = np.divide(a_np, b_np)
            result = np.where(np.isfinite(result), result, fill_value)
        else:
            if np.abs(b) <= near_zero_threshold:
                result = fill_value
            else:
                result = a / b
                if not np.isfinite(result):
                    result = fill_value
    return result


# ========== 测试运行器 ==========

def run_test(func, func_name: str, test_cases: list, skip_warmup: int = 20) -> dict:
    """运行单个函数的测试"""
    result = {
        'name': func_name,
        'tests': {},
        'issues': [],
        'warnings_list': []
    }
    
    for test_name, test_desc, args, expected in test_cases:
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always", RuntimeWarning)
                
                output = func(*args)
                
                # 获取有效数据（跳过 warmup）
                if hasattr(output, 'iloc'):
                    valid_output = output.iloc[skip_warmup:]
                else:
                    valid_output = output
                
                if isinstance(valid_output, pd.Series):
                    valid_values = valid_output.dropna()
                else:
                    valid_values = valid_output[~np.isnan(valid_output)] if isinstance(valid_output, np.ndarray) else np.array([valid_output])
                
                has_nan = False
                has_inf = False
                warnings_found = len(w) > 0
                
                if len(valid_values) > 0:
                    if isinstance(valid_values, pd.Series):
                        has_nan = valid_values.isna().any()
                        has_inf = np.isinf(valid_values.values).any()
                    else:
                        has_nan = np.any(np.isnan(valid_values))
                        has_inf = np.any(np.isinf(valid_values))
                
                issue_type = None
                test_passed = True
                
                # 检查 inf
                if has_inf:
                    test_passed = False
                    issue_type = 'UNEXPECTED_INF'
                
                # 检查非预期的 NaN
                if expected == 'no_nan' and has_nan and not has_inf:
                    issue_type = 'UNEXPECTED_NAN'
                
                result['tests'][test_name] = {
                    'description': test_desc,
                    'passed': test_passed,
                    'has_nan': has_nan,
                    'has_inf': has_inf,
                    'warnings': warnings_found,
                    'issue_type': issue_type
                }
                
                if warnings_found:
                    result['warnings_list'].extend([{
                        'func': func_name,
                        'test': test_name,
                        'w': str(warning.message)
                    } for warning in w])
                
                if issue_type:
                    result['issues'].append({
                        'test': test_name,
                        'type': issue_type,
                        'description': test_desc
                    })
                    
        except Exception as e:
            result['tests'][test_name] = {
                'description': test_desc,
                'passed': False,
                'exception': str(e),
                'issue_type': 'EXCEPTION'
            }
            result['issues'].append({
                'test': test_name,
                'type': 'EXCEPTION',
                'description': test_desc,
                'error': str(e)
            })
    
    return result


def main():
    """主函数"""
    print("=" * 60)
    print("数值稳定性与精度审计")
    print("使用 indicators.py 中的实际实现")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    all_results = []
    n = 100
    
    # 基础测试数据
    base_close = pd.Series(np.linspace(10, 11, n), name='close')
    base_high = pd.Series(np.linspace(10.5, 11.5, n), name='high')
    base_low = pd.Series(np.linspace(9.5, 10.5, n), name='low')
    base_open = pd.Series(np.linspace(10, 11, n), name='open')
    
    # ===== 测试 volatility =====
    print("\n[1] volatility (历史波动率)")
    test_cases = [
        ('normal', '正常数据', (base_close,), 'no_nan'),
        ('all_same', '全相同值 (std=0)', (pd.Series([10.0]*n),), 'no_nan'),
        ('overflow', '溢出值 1e308', (pd.Series([1e308]*n),), 'no_nan'),
        ('nan_input', 'NaN输入', (pd.Series([np.nan]*n),), 'allow_nan'),
        ('inf_input', 'Inf输入', (pd.Series([np.inf]*n),), 'no_nan'),
        ('neg_inf_input', '-Inf输入', (pd.Series([-np.inf]*n),), 'no_nan'),
        ('tiny_diffs', '微小差异 (1e-10 vs 2e-10)', (pd.Series([1e-10]*50 + [2e-10]*50),), 'no_nan'),
    ]
    result = run_test(lambda c: volatility(c, 20), 'volatility', test_cases)
    all_results.append(result)
    print(f"  测试: {len(result['tests'])}, 问题: {len(result['issues'])}, 警告: {len(result['warnings_list'])}")
    
    # ===== 测试 parkinson_volatility =====
    print("\n[2] parkinson_volatility")
    test_cases = [
        ('normal', '正常数据', (base_high, base_low), 'no_nan'),
        ('zero_prices', '全零价格 (已处理)', (pd.Series([0.0]*n), pd.Series([0.0]*n)), 'no_nan'),
        ('nan_input', 'NaN输入', (base_high, pd.Series([np.nan]*n)), 'allow_nan'),
        ('inf_input', 'Inf输入', (base_high, pd.Series([np.inf]*n)), 'no_nan'),
    ]
    result = run_test(lambda h, l: parkinson_volatility(h, l, 20), 'parkinson_volatility', test_cases)
    all_results.append(result)
    print(f"  测试: {len(result['tests'])}, 问题: {len(result['issues'])}, 警告: {len(result['warnings_list'])}")
    
    # ===== 测试 garman_klass_volatility =====
    print("\n[3] garman_klass_volatility")
    test_cases = [
        ('normal', '正常数据', (base_open, base_high, base_low, base_close), 'no_nan'),
        ('zero_prices', '全零价格 (已处理)', (pd.Series([0.0]*n), pd.Series([0.0]*n), pd.Series([0.0]*n), pd.Series([0.0]*n)), 'no_nan'),
        ('nan_input', 'NaN输入', (base_open, base_high, base_low, pd.Series([np.nan]*n)), 'allow_nan'),
        ('inf_input', 'Inf输入', (base_open, base_high, base_low, pd.Series([np.inf]*n)), 'no_nan'),
    ]
    result = run_test(lambda o, h, l, c: garman_klass_volatility(o, h, l, c, 20), 'garman_klass_volatility', test_cases)
    all_results.append(result)
    print(f"  测试: {len(result['tests'])}, 问题: {len(result['issues'])}, 警告: {len(result['warnings_list'])}")
    
    # ===== 测试 rogers_satchell_volatility =====
    print("\n[4] rogers_satchell_volatility")
    test_cases = [
        ('normal', '正常数据', (base_open, base_high, base_low, base_close), 'no_nan'),
        ('zero_prices', '全零价格 (已处理)', (pd.Series([0.0]*n), pd.Series([0.0]*n), pd.Series([0.0]*n), pd.Series([0.0]*n)), 'no_nan'),
        ('nan_input', 'NaN输入', (base_open, base_high, base_low, pd.Series([np.nan]*n)), 'allow_nan'),
        ('inf_input', 'Inf输入', (base_open, base_high, base_low, pd.Series([np.inf]*n)), 'no_nan'),
    ]
    result = run_test(lambda o, h, l, c: rogers_satchell_volatility(o, h, l, c, 20), 'rogers_satchell_volatility', test_cases)
    all_results.append(result)
    print(f"  测试: {len(result['tests'])}, 问题: {len(result['issues'])}, 警告: {len(result['warnings_list'])}")
    
    # ===== 测试 downside_risk =====
    print("\n[5] downside_risk")
    test_cases = [
        ('normal', '正常数据', (base_close,), 'no_nan'),
        ('all_same', '全相同值', (pd.Series([10.0]*n),), 'no_nan'),
        ('nan_input', 'NaN输入', (pd.Series([np.nan]*n),), 'allow_nan'),
        ('inf_input', 'Inf输入', (pd.Series([np.inf]*n),), 'no_nan'),
    ]
    result = run_test(lambda c: downside_risk(c, 20), 'downside_risk', test_cases)
    all_results.append(result)
    print(f"  测试: {len(result['tests'])}, 问题: {len(result['issues'])}, 警告: {len(result['warnings_list'])}")
    
    # ===== 测试 var_95 =====
    print("\n[6] var_95 (Value at Risk)")
    test_cases = [
        ('normal', '正常数据', (base_close,), 'no_nan'),
        ('all_same', '全相同值', (pd.Series([10.0]*n),), 'no_nan'),
        ('overflow', '溢出值', (pd.Series([1e308]*n),), 'no_nan'),
        ('nan_input', 'NaN输入', (pd.Series([np.nan]*n),), 'allow_nan'),
        ('inf_input', 'Inf输入', (pd.Series([np.inf]*n),), 'no_nan'),
    ]
    result = run_test(lambda c: var_95(c, 20), 'var_95', test_cases)
    all_results.append(result)
    print(f"  测试: {len(result['tests'])}, 问题: {len(result['issues'])}, 警告: {len(result['warnings_list'])}")
    
    # ===== 测试 efficiency_ratio =====
    print("\n[7] efficiency_ratio")
    test_cases = [
        ('normal', '正常数据', (base_close,), 'no_nan'),
        ('all_same', '全相同值', (pd.Series([10.0]*n),), 'no_nan'),
        ('overflow', '溢出值', (pd.Series([1e308]*n),), 'no_nan'),
        ('nan_input', 'NaN输入', (pd.Series([np.nan]*n),), 'allow_nan'),
        ('inf_input', 'Inf输入', (pd.Series([np.inf]*n),), 'no_nan'),
    ]
    result = run_test(lambda c: efficiency_ratio(c, 20), 'efficiency_ratio', test_cases)
    all_results.append(result)
    print(f"  测试: {len(result['tests'])}, 问题: {len(result['issues'])}, 警告: {len(result['warnings_list'])}")
    
    # ===== 测试 atr =====
    print("\n[8] atr (Average True Range)")
    test_cases = [
        ('normal', '正常数据', (base_high, base_low, base_close), 'no_nan'),
        ('zero_prices', '全零价格', (pd.Series([0.0]*n), pd.Series([0.0]*n), pd.Series([0.0]*n)), 'allow_nan'),
        ('nan_input', 'NaN输入', (base_high, base_low, pd.Series([np.nan]*n)), 'allow_nan'),
        ('inf_input', 'Inf输入', (base_high, base_low, pd.Series([np.inf]*n)), 'no_nan'),
    ]
    result = run_test(lambda h, l, c: atr(h, l, c, 20), 'atr', test_cases)
    all_results.append(result)
    print(f"  测试: {len(result['tests'])}, 问题: {len(result['issues'])}, 警告: {len(result['warnings_list'])}")
    
    # ===== 测试 safe_divide =====
    print("\n[9] safe_divide")
    test_cases = [
        ('normal', '正常除法', (pd.Series([10.0]*n), pd.Series([2.0]*n)), 'no_nan'),
        ('zero_divisor', '除数为零 (预期NaN)', (pd.Series([10.0]*n), pd.Series([0.0]*n)), 'allow_nan'),
        ('near_zero', '接近零 1e-15 (预期NaN)', (pd.Series([10.0]*n), pd.Series([1e-15]*n)), 'allow_nan'),
        ('overflow_divisor', '溢出除数', (pd.Series([10.0]*n), pd.Series([1e308]*n)), 'no_nan'),
        ('nan_divisor', 'NaN除数', (pd.Series([10.0]*n), pd.Series([np.nan]*n)), 'allow_nan'),
        ('inf_divisor', 'Inf除数 (预期NaN)', (pd.Series([10.0]*n), pd.Series([np.inf]*n)), 'allow_nan'),
        ('inf_numerator', 'Inf被除数 (预期NaN)', (pd.Series([np.inf]*n), pd.Series([2.0]*n)), 'allow_nan'),
        ('zero_zero', '0/0 (预期NaN)', (pd.Series([0.0]*n), pd.Series([0.0]*n)), 'allow_nan'),
        ('inf_inf', 'Inf/Inf (预期NaN)', (pd.Series([np.inf]*n), pd.Series([np.inf]*n)), 'allow_nan'),
    ]
    result = run_test(lambda a, b: safe_divide(a, b), 'safe_divide', test_cases)
    all_results.append(result)
    print(f"  测试: {len(result['tests'])}, 问题: {len(result['issues'])}, 警告: {len(result['warnings_list'])}")
    
    # ===== 汇总报告 =====
    print("\n" + "=" * 60)
    print("汇总报告")
    print("=" * 60)
    
    total_tests = sum(len(r['tests']) for r in all_results)
    total_issues = sum(len(r['issues']) for r in all_results)
    total_warnings = sum(len(r['warnings_list']) for r in all_results)
    
    print(f"总测试数: {total_tests}")
    print(f"总问题数: {total_issues}")
    print(f"总警告数: {total_warnings}")
    print(f"涉及指标: {len(all_results)}")
    
    # 按问题类型分类
    issue_types = {}
    for result in all_results:
        for issue in result['issues']:
            itype = issue['type']
            issue_types[itype] = issue_types.get(itype, 0) + 1
    
    if issue_types:
        print("\n问题类型分布:")
        for itype, count in sorted(issue_types.items(), key=lambda x: -x[1]):
            print(f"  - {itype}: {count}")
    
    # 打印每个指标的问题
    if total_issues > 0:
        print("\n各指标问题详情:")
        for result in all_results:
            if result['issues']:
                print(f"\n  {result['name']}:")
                for issue in result['issues']:
                    print(f"    * [{issue['type']}] {issue['test']} - {issue['description']}")
    
    # 打印警告
    if total_warnings > 0:
        print("\n警告详情:")
        for result in all_results:
            if result['warnings_list']:
                print(f"\n  {result['name']}:")
                for w in result['warnings_list']:
                    print(f"    * [{w['test']}] {w['w']}")
    
    return all_results


if __name__ == '__main__':
    results = main()
