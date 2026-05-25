#!/usr/bin/env python3
"""
因子随机抽样验证脚本
"""

import logging
import random
import sys
import traceback
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('logs/factor_validation.log', mode='w')
    ]
)
logger = logging.getLogger(__name__)

def setup_factor_modules():
    """延迟加载因子模块"""
    for mod_name in list(sys.modules.keys()):
        if 'analysis_v2' in mod_name:
            del sys.modules[mod_name]
    
    sys.path.insert(0, str(Path(__file__).parent))
    import os
    os.environ.setdefault('ANALYSIS_DATA_DIR', str(Path(__file__).parent / 'data_cache'))
    return True

def get_factor_registry():
    from analysis_v2.factors.base import FactorRegistry
    return FactorRegistry

def discover_factors():
    registry = get_factor_registry()
    
    # 手动导入因子模块
    factor_modules = [
        'analysis_v2.factors.technical',
        'analysis_v2.factors.momentum', 
        'analysis_v2.factors.volatility_extended',
        'analysis_v2.factors.volume',
        'analysis_v2.factors.style_value',
        'analysis_v2.factors.style_quality',
        'analysis_v2.factors.style_growth',
        'analysis_v2.factors.financials',
        'analysis_v2.factors.commercial',
    ]
    
    for mod_name in factor_modules:
        try:
            __import__(mod_name)
        except Exception as e:
            logger.warning(f"Failed to import {mod_name}: {e}")
    
    all_factors = registry.list_factors()
    
    categorized = {}
    for name in all_factors:
        try:
            factor = registry.get(name)
            if factor:
                cat = getattr(factor, 'category', 'unknown')
                categorized.setdefault(cat, []).append(name)
        except:
            categorized.setdefault('unknown', []).append(name)
    
    return all_factors, categorized

def sample_factors(all_factors, categorized, n=20, seed=42):
    random.seed(seed)
    samples = []
    
    if len(all_factors) <= n:
        return all_factors
    
    total = len(all_factors)
    for cat, names in categorized.items():
        cat_n = max(1, int(n * len(names) / total))
        cat_n = min(cat_n, len(names))
        sampled = random.sample(names, cat_n)
        samples.extend(sampled)
    
    if len(samples) < n:
        remaining = [f for f in all_factors if f not in samples]
        additional = random.sample(remaining, min(n - len(samples), len(remaining)))
        samples.extend(additional)
    
    return samples[:n]

def get_test_dates(n=3):
    end_date = datetime.now()
    dates = []
    current = end_date
    while len(dates) < n:
        if current.weekday() < 5:
            dates.append(current.strftime('%Y-%m-%d'))
        current -= timedelta(days=1)
    return dates

def validate_factor(factor_name, symbol, end_date, timeout=30):
    result = {
        'factor': factor_name,
        'symbol': symbol,
        'end_date': end_date,
        'status': 'pending',
        'errors': [],
        'warnings': [],
        'nan_ratio': None,
        'value_range': None,
        'index_type': None,
        'execution_time': None,
    }
    
    import time
    start_time = time.time()
    
    try:
        registry = get_factor_registry()
        factor = registry.get(factor_name)
        
        if factor is None:
            result['status'] = 'P0'
            result['errors'].append('Factor not found in registry')
            return result
        
        series = factor.compute(symbol, end_date=end_date)
        result['execution_time'] = time.time() - start_time
        
        if not isinstance(series, (pd.Series, pd.DataFrame)):
            result['status'] = 'P1'
            result['errors'].append(f'Invalid return type: {type(series)}')
            return result
        
        if isinstance(series, pd.DataFrame):
            if len(series.columns) == 1:
                series = series.iloc[:, 0]
            else:
                result['warnings'].append(f'DataFrame with {len(series.columns)} columns')
        
        if hasattr(series, 'index') and series.index is not None:
            index_types = [type(i).__name__ for i in series.index[:5]]
            result['index_type'] = index_types[0] if index_types else 'unknown'
            
            if not isinstance(series.index, pd.DatetimeIndex):
                result['warnings'].append(f'Index is not DatetimeIndex: {type(series.index).__name__}')
        
        if len(series) > 0:
            nan_ratio = series.isna().sum() / len(series)
            result['nan_ratio'] = nan_ratio
            
            is_financial = getattr(factor, 'category', '') in ['financial', 'valuation']
            if nan_ratio > 0.5 and not is_financial:
                result['status'] = 'P2'
                result['warnings'].append(f'High NaN ratio: {nan_ratio:.2%}')
        
        if len(series.dropna()) > 0:
            valid_series = series.dropna()
            min_val = valid_series.min()
            max_val = valid_series.max()
            result['value_range'] = (float(min_val), float(max_val))
            
            if 'rsi' in factor_name.lower():
                if min_val < -1 or max_val > 101:
                    result['warnings'].append(f'RSI value out of range [0,100]: [{min_val}, {max_val}]')
            
            if (valid_series.abs() == float('inf')).any():
                result['status'] = 'P1'
                result['errors'].append('Contains infinity values')
        
        result['status'] = 'PASS'
        
    except Exception as e:
        result['execution_time'] = time.time() - start_time
        result['status'] = 'P0'
        result['errors'].append(f'{type(e).__name__}: {str(e)}')
        result['traceback'] = traceback.format_exc()
    
    return result

def generate_report(results, output_path):
    timestamp = datetime.now().strftime('%Y-%m-%d_%H%M')
    
    total = len(results)
    passed = sum(1 for r in results if r['status'] == 'PASS')
    p0_issues = [r for r in results if r['status'] == 'P0']
    p1_issues = [r for r in results if r['status'] == 'P1']
    p2_issues = [r for r in results if r['status'] == 'P2']
    
    report = f"""# 因子随机抽样验证报告

生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
随机种子: 42

## 执行摘要

| 指标 | 值 |
|------|-----|
| 总验证数 | {total} |
| 通过 | {passed} ({passed/total*100:.1f}%) |
| P0 问题 (崩溃) | {len(p0_issues)} |
| P1 问题 (错误) | {len(p1_issues)} |
| P2 问题 (警告) | {len(p2_issues)} |

## 抽样计划

- 测试标的: 000001.XSHE (平安银行)
- 测试日期: {test_dates[0] if 'test_dates' in dir() else 'N/A'}
- 抽样方法: 分层随机抽样，覆盖不同因子类别

## 详细结果

### 通过的因子 ({passed})

"""
    
    for r in results:
        if r['status'] == 'PASS':
            nan_info = f"NaN: {r['nan_ratio']:.1%}" if r['nan_ratio'] is not None else "NaN: N/A"
            range_info = f"Range: [{r['value_range'][0]:.2f}, {r['value_range'][1]:.2f}]" if r['value_range'] else ""
            exec_time = f"{r['execution_time']:.2f}s" if r['execution_time'] else "N/A"
            report += f"- **{r['factor']}** — {nan_info}, {range_info}, Time: {exec_time}\n"
    
    if p0_issues:
        report += f"\n### P0 问题 (崩溃/异常) - {len(p0_issues)} 个\n\n"
        report += "| 因子 | 错误 |\n|------|------|\n"
        for r in p0_issues:
            error_msg = r['errors'][0][:80] if r['errors'] else 'Unknown error'
            report += f"| {r['factor']} | {error_msg} |\n"
    
    if p1_issues:
        report += f"\n### P1 问题 (数值/类型错误) - {len(p1_issues)} 个\n\n"
        report += "| 因子 | 问题 |\n|------|------|\n"
        for r in p1_issues:
            error_msg = r['errors'][0][:80] if r['errors'] else 'Unknown error'
            report += f"| {r['factor']} | {error_msg} |\n"
    
    if p2_issues:
        report += f"\n### P2 问题 (边界条件) - {len(p2_issues)} 个\n\n"
        report += "| 因子 | 警告 |\n|------|------|\n"
        for r in p2_issues:
            warning_msg = r['warnings'][0][:80] if r['warnings'] else 'Unknown warning'
            report += f"| {r['factor']} | {warning_msg} |\n"
    
    report += """
## 覆盖率分析

| 类别 | 通过/总数 |
|------|-----------|
"""
    
    category_stats = {}
    for r in results:
        try:
            registry = get_factor_registry()
            factor = registry.get(r['factor'])
            if factor:
                cat = getattr(factor, 'category', 'unknown')
                category_stats.setdefault(cat, {'total': 0, 'passed': 0})
                category_stats[cat]['total'] += 1
                if r['status'] == 'PASS':
                    category_stats[cat]['passed'] += 1
        except:
            pass
    
    for cat, stats in sorted(category_stats.items()):
        pct = stats['passed'] / stats['total'] * 100 if stats['total'] > 0 else 0
        report += f"| {cat} | {stats['passed']}/{stats['total']} ({pct:.0f}%) |\n"
    
    output_file = Path(output_path) / f'factor-validation-{timestamp}.md'
    output_file.write_text(report)
    
    csv_file = Path(output_path) / f'factor-validation-{timestamp}.csv'
    df = pd.DataFrame(results)
    df.to_csv(csv_file, index=False)
    
    logger.info(f"Report saved to {output_file}")
    logger.info(f"CSV saved to {csv_file}")
    
    return report

def main():
    logger.info("Starting factor validation...")
    
    setup_factor_modules()
    
    logger.info("Discovering factors...")
    all_factors, categorized = discover_factors()
    logger.info(f"Total factors found: {len(all_factors)}")
    logger.info(f"Categories: {list(categorized.keys())}")
    
    logger.info("Sampling factors...")
    samples = sample_factors(all_factors, categorized, n=20, seed=42)
    logger.info(f"Sampled {len(samples)} factors: {samples[:5]}...")
    
    global test_dates
    test_dates = get_test_dates(3)
    test_symbol = '000001.XSHE'
    
    logger.info(f"Validating {len(samples)} factors across {len(test_dates)} dates...")
    results = []
    
    for factor_name in samples:
        for date in test_dates:
            result = validate_factor(factor_name, test_symbol, date)
            results.append(result)
            status_icon = {'PASS': 'OK', 'P0': 'FAIL', 'P1': 'WARN', 'P2': 'INFO'}.get(result['status'], '?')
            logger.info(f"  {status_icon} {factor_name} ({date}): {result['status']}")
    
    logger.info("Generating report...")
    output_path = Path(__file__).parent / 'docs'
    output_path.mkdir(exist_ok=True)
    
    report = generate_report(results, output_path)
    print("\n" + "="*60)
    print(report)
    
    return 0 if all(r['status'] == 'PASS' for r in results) else 1

if __name__ == '__main__':
    sys.exit(main())
