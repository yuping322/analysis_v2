#!/usr/bin/env python3
"""
因子随机抽样验证脚本
从已注册的因子中随机抽样，验证其计算是否正常
"""

import sys
import os
import random
import logging
from datetime import datetime
from pathlib import Path

# 设置路径
sys.path.insert(0, '/sessions/trusting-zen-allen/mnt/analysis_v2')
os.chdir('/sessions/trusting-zen-allen/mnt/analysis_v2')

# 超时控制
import signal
signal.alarm(120)

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 随机种子
SEED = 42
random.seed(SEED)

# 测试参数
SAMPLE_SIZE = 20
TEST_SYMBOL = "000001.XSHE"
TEST_DATES = ["2024-11-15", "2024-11-20", "2024-11-25"]

# 提取因子列表（避免延迟加载问题）
import re
from pathlib import Path

def extract_factors():
    """从源代码提取因子列表"""
    factors_dir = Path('/sessions/trusting-zen-allen/mnt/analysis_v2/analysis_v2/factors')
    factors = []
    
    for py_file in factors_dir.rglob('*.py'):
        if py_file.name.startswith('_') or 'test' in py_file.name:
            continue
        content = py_file.read_text()
        pattern = r'@FactorRegistry\.register\s*\(\s*["\']([^"\']+)["\']'
        matches = re.findall(pattern, content)
        for name in matches:
            if name not in factors:
                factors.append(name)
    
    return factors

def extract_categories():
    """提取因子类别"""
    factors_dir = Path('/sessions/trusting-zen-allen/mnt/analysis_v2/analysis_v2/factors')
    categories = {}
    
    for py_file in factors_dir.rglob('*.py'):
        if py_file.name.startswith('_') or 'test' in py_file.name:
            continue
        content = py_file.read_text()
        
        cat_match = re.search(r"category\s*=\s*['\"]([^'\"]+)['\"]", content)
        category = cat_match.group(1) if cat_match else 'unknown'
        
        pattern = r'@FactorRegistry\.register\s*\(\s*["\']([^"\']+)["\']'
        matches = re.findall(pattern, content)
        
        for name in matches:
            if category not in categories:
                categories[category] = []
            if name not in categories[category]:
                categories[category].append(name)
    
    return categories

def get_factor_info(factor_name):
    """获取因子信息（名称、类别）"""
    # 从因子名称推断类别
    if factor_name.startswith('alpha'):
        return 'alpha101'
    elif any(x in factor_name for x in ['zscore', 'slope', 'score', 'ar']):
        return 'risk_factors'
    elif any(x in factor_name for x in ['yoy_', 'eps_', 'bps', 'roe', 'roa']):
        return 'financial'
    elif any(x in factor_name for x in ['pe_', 'pb_', 'ps_', 'pcf']):
        return 'valuation'
    elif any(x in factor_name for x in ['rsi', 'macd', 'ma_', 'kdj', 'boll']):
        return 'technical'
    elif any(x in factor_name for x in ['vol', 'var', 'std', 'iv']):
        return 'volatility'
    elif any(x in factor_name for x in ['mom', 'ret_', 'return', 'reversal']):
        return 'momentum'
    elif any(x in factor_name for x in ['turnover', 'vol_', 'amount']):
        return 'volume'
    elif any(x in factor_name for x in ['illiq', 'liquidity']):
        return 'guosheng'
    else:
        return 'unknown'

def validate_factor(factor_name, test_date):
    """验证单个因子"""
    import pandas as pd
    
    result = {
        "factor_name": factor_name,
        "test_date": test_date,
        "status": "PASS",
        "errors": [],
        "warnings": [],
        "nan_ratio": None,
        "value_range": None,
        "return_type": None,
    }
    
    try:
        # 动态导入因子
        from analysis_v2.factors import FactorAPI
        
        api = FactorAPI()
        
        # 调用 get_factors
        try:
            df = api.get_factors(
                securities=[TEST_SYMBOL],
                factors=[factor_name],
                start_date=test_date,
                end_date=test_date,
                count=120,
            )
        except Exception as e:
            result["status"] = "P0"
            result["errors"].append(f"compute() crashed: {type(e).__name__}: {str(e)[:100]}")
            return result
        
        # 检查返回类型
        if df is None or (isinstance(df, pd.DataFrame) and df.empty):
            result["status"] = "P2"
            result["warnings"].append("Empty result returned")
            return result
        
        if isinstance(df, pd.DataFrame):
            result["return_type"] = "pd.DataFrame"
            result["shape"] = df.shape
            
            # 检查列
            if factor_name not in df.columns:
                result["status"] = "P1"
                result["errors"].append(f"Factor column not in result: {list(df.columns)[:5]}")
                return result
            
            # 获取因子值
            series = df[factor_name]
        else:
            series = df
        
        # 计算 NaN 比例
        nan_count = series.isna().sum()
        total_count = len(series)
        nan_ratio = nan_count / total_count if total_count > 0 else 1.0
        result["nan_ratio"] = f"{nan_ratio:.2%}"
        
        # 财务因子允许更高 NaN 比例
        category = get_factor_info(factor_name)
        is_financial = category in ("financial", "growth", "quality", "valuation", "guosheng")
        nan_threshold = 0.95 if is_financial else 0.50
        
        if nan_ratio > nan_threshold:
            result["status"] = "P2"
            result["warnings"].append(f"High NaN ratio: {result['nan_ratio']}")
        
        # 检查值域
        valid_values = series.dropna()
        if len(valid_values) > 0:
            min_val = valid_values.min()
            max_val = valid_values.max()
            result["value_range"] = f"[{min_val:.4f}, {max_val:.4f}]"
            
            # 特定因子检查
            fn_lower = factor_name.lower()
            if "rsi" in fn_lower:
                if max_val > 100 or min_val < 0:
                    result["status"] = "P1"
                    result["errors"].append(f"RSI out of range: {result['value_range']}")
            elif "volume" in fn_lower or "turnover" in fn_lower:
                if min_val < 0:
                    result["status"] = "P1"
                    result["errors"].append(f"Negative volume/turnover: {result['value_range']}")
        
        # 检查日期索引
        if hasattr(series, 'index') and not series.index.empty:
            index_sample = series.index[:3].tolist()
            result["date_sample"] = [str(d)[:10] for d in index_sample]
        
    except Exception as e:
        result["status"] = "P0"
        result["errors"].append(f"Unexpected error: {type(e).__name__}: {str(e)[:100]}")
    
    return result

def main():
    print("=" * 60)
    print("因子随机抽样验证")
    print("=" * 60)
    
    # 获取所有因子
    print("\n[1] 提取因子注册表...")
    try:
        all_factors = extract_factors()
        categories = extract_categories()
        print(f"    总因子数: {len(all_factors)}")
    except Exception as e:
        print(f"    ERROR: 无法获取因子列表: {e}")
        return 1
    
    print(f"\n    因子类别分布:")
    for cat, factors in sorted(categories.items(), key=lambda x: -len(x[1])):
        print(f"      - {cat}: {len(factors)} 个")
    
    # 随机抽样
    print(f"\n[2] 随机抽样 (seed={SEED})...")
    if len(all_factors) > SAMPLE_SIZE:
        sampled = random.sample(all_factors, SAMPLE_SIZE)
    else:
        sampled = all_factors
        print(f"    因子总数({len(all_factors)}) < 抽样数({SAMPLE_SIZE})，使用全部因子")
    
    print(f"    抽样数量: {len(sampled)}")
    print("\n    抽样因子列表:")
    for f in sampled:
        print(f"      - {f}")
    
    # 执行验证
    print(f"\n[3] 执行因子计算验证...")
    print(f"    测试标的: {TEST_SYMBOL}")
    print(f"    测试日期: {TEST_DATES}")
    
    all_results = []
    for factor_name in sampled:
        for test_date in TEST_DATES:
            print(f"    验证: {factor_name} ({test_date})...")
            result = validate_factor(factor_name, test_date)
            all_results.append(result)
            if result["status"] != "PASS":
                print(f"      -> {result['status']}: {result['errors'] or result['warnings']}")
    
    # 统计结果
    print("\n[4] 验证结果统计:")
    stats = {"PASS": 0, "P0": 0, "P1": 0, "P2": 0}
    for r in all_results:
        stats[r["status"]] += 1
    
    print(f"    PASS:  {stats['PASS']}")
    print(f"    P0:    {stats['P0']} (崩溃/异常)")
    print(f"    P1:    {stats['P1']} (数值错误)")
    print(f"    P2:    {stats['P2']} (边界条件)")
    
    # 列出问题因子
    print("\n[5] 发现的问题:")
    issues = [r for r in all_results if r["status"] != "PASS"]
    if not issues:
        print("    无问题发现!")
    else:
        for issue in issues:
            print(f"\n    [{issue['status']}] {issue['factor_name']} ({issue['test_date']})")
            for err in issue['errors']:
                print(f"      ERROR: {err}")
            for warn in issue['warnings']:
                print(f"      WARN: {warn}")
    
    # 生成报告
    print("\n[6] 生成报告...")
    report_path = Path('/sessions/trusting-zen-allen/mnt/analysis_v2/docs/factor-validation-2026-05-23-1630.md')
    
    # 按因子汇总结果
    factor_summary = {}
    for r in all_results:
        fn = r['factor_name']
        if fn not in factor_summary:
            factor_summary[fn] = {"PASS": 0, "P0": 0, "P1": 0, "P2": 0, "category": get_factor_info(fn)}
        factor_summary[fn][r["status"]] += 1
    
    # 统计
    total_checks = len(all_results)
    pass_checks = sum(1 for r in all_results if r["status"] == "PASS")
    pass_rate = pass_checks / total_checks * 100 if total_checks > 0 else 0
    
    report_content = f"""# 因子随机抽样验证报告

生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## 执行环境

- 工作目录: /sessions/trusting-zen-allen/mnt/analysis_v2
- Python: {sys.version.split()[0]}
- 随机种子: {SEED}
- 测试标的: {TEST_SYMBOL}
- 测试日期: {TEST_DATES}

## 抽样计划

- 抽样方法: 随机抽样
- 抽样数量: {len(sampled)} / {len(all_factors)} 因子
- 每个因子测试: {len(TEST_DATES)} 个历史交易日

## 因子类别分布

| 类别 | 数量 | 占比 |
|------|------|------|
"""
    for cat, factors in sorted(categories.items(), key=lambda x: -len(x[1])):
        report_content += f"| {cat} | {len(factors)} | {len(factors)/len(all_factors)*100:.1f}% |\n"

    report_content += f"""
## 验证结果统计

总检查次数: {total_checks}
通过: {pass_checks} ({pass_rate:.1f}%)
失败: {total_checks - pass_checks}

| 状态 | 数量 | 说明 |
|------|------|------|
| PASS | {stats['PASS']} | 正常 |
| P0 | {stats['P0']} | 崩溃/异常 |
| P1 | {stats['P1']} | 数值错误或类型错误 |
| P2 | {stats['P2']} | 边界条件问题(高NaN等) |

## 抽样因子详情

| 因子名称 | 类别 | PASS | P0 | P1 | P2 | 状态 |
|----------|------|------|----|----|----|------|
"""
    for fn, summary in sorted(factor_summary.items(), key=lambda x: (x[1]['P0'], x[1]['P1'], x[1]['P2'], -x[1]['PASS'])):
        status = "PASS" if summary['P0'] == 0 and summary['P1'] == 0 and summary['P2'] == 0 else "FAIL"
        report_content += f"| {fn} | {summary['category']} | {summary['PASS']} | {summary['P0']} | {summary['P1']} | {summary['P2']} | {status} |\n"

    report_content += """
## 发现的问题

"""
    if issues:
        current_factor = None
        for issue in issues:
            if issue['factor_name'] != current_factor:
                current_factor = issue['factor_name']
                report_content += f"\n### {issue['factor_name']}\n\n"
                report_content += f"- 类别: {get_factor_info(issue['factor_name'])}\n"
                report_content += f"- 测试日期: {issue['test_date']}\n"
                if issue['nan_ratio']:
                    report_content += f"- NaN比例: {issue['nan_ratio']}\n"
                if issue['value_range']:
                    report_content += f"- 值域: {issue['value_range']}\n"
            for err in issue['errors']:
                report_content += f"- **{issue['status']}** ERROR: {err}\n"
            for warn in issue['warnings']:
                report_content += f"- **{issue['status']}** WARN: {warn}\n"
    else:
        report_content += "无问题发现。\n"

    report_content += f"""
## 覆盖率分析

- 已测试因子数: {len(factor_summary)} / {len(all_factors)} ({len(factor_summary)/len(all_factors)*100:.1f}%)
- 已测试类别数: {len(set(f['category'] for f in factor_summary.values()))} / {len(categories)}

"""
    
    # 按类别分析覆盖率
    report_content += "### 类别覆盖率\n\n"
    tested_cats = set(f['category'] for f in factor_summary.values())
    for cat in sorted(categories.keys()):
        tested = sum(1 for fn, s in factor_summary.items() if s['category'] == cat)
        total = len(categories[cat])
        rate = tested / total * 100 if total > 0 else 0
        status = "OK" if rate >= 50 else "LOW"
        in_report = "✓" if cat in tested_cats else "✗"
        report_content += f"- {in_report} {cat}: {tested}/{total} ({rate:.0f}%) [{status}]\n"
    
    report_content += f"""

---
*此报告由 validate_factors.py 自动生成*
"""

    # 写入报告
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print(f"    报告已写入: {report_path}")
    
    return 0 if stats['P0'] == 0 and stats['P1'] == 0 else 1

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(1)
