#!/usr/bin/env python3
"""
生成因子随机抽样验证报告
"""
import json
import os
from datetime import datetime
from collections import defaultdict

# 加载数据
with open('sampled_factors.json', 'r') as f:
    sampled_data = json.load(f)
with open('validation_results.json', 'r') as f:
    validation_results = json.load(f)

sampled_factors = sampled_data['factors']
test_dates = sampled_data['test_dates']

# 重新分析代码以获取更多信息
FACTORS_DIR = 'analysis_v2/factors'
import re

def analyze_file(factor_name, cat):
    filepath = os.path.join(FACTORS_DIR, f"{cat}.py")
    if not os.path.exists(filepath):
        return {'file_exists': False, 'lines': 0, 'has_talib': False, 'has_numba': False}
    
    with open(filepath, encoding='utf-8') as f:
        content = f.read()
    
    return {
        'file_exists': True,
        'lines': len(content.split('\n')),
        'has_talib': 'import talib' in content,
        'has_numba': 'numba' in content.lower(),
        'has_compute': bool(re.search(r'def\s+compute\s*\(', content)),
    }

# 生成报告
now = datetime.now()
report_name = f"factor-validation-{now.strftime('%Y-%m-%d-%H%M')}.md"
report_path = os.path.join('docs', report_name)

# 统计
p0 = [r for r in validation_results if r['status'] == 'P0']
p1 = [r for r in validation_results if r['status'] == 'P1']
p2 = [r for r in validation_results if r['status'] == 'P2']
passed = [r for r in validation_results if r['status'] == 'PASS']

with open(report_path, 'w', encoding='utf-8') as f:
    f.write("# 因子随机抽样验证报告\n\n")
    f.write(f"**执行时间:** {now.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    f.write(f"**随机种子:** 42\n\n")
    f.write(f"**执行环境:** 代码静态分析 + 轻量级验证\n\n")
    f.write("> 注意：由于磁盘空间限制，无法执行实际的因子计算。\n")
    f.write("> 本报告基于代码静态分析和注册表检查。\n\n")
    
    f.write("## 执行摘要\n\n")
    f.write(f"- **抽样因子数:** {len(sampled_factors)}\n")
    f.write(f"- **测试标的:** 000001.XSHE\n")
    f.write(f"- **测试日期:** {', '.join(test_dates)}\n")
    f.write(f"- **通过:** {len(passed)}\n")
    f.write(f"- **P0 (崩溃/异常):** {len(p0)}\n")
    f.write(f"- **P1 (数值/类型错误):** {len(p1)}\n")
    f.write(f"- **P2 (边界条件):** {len(p2)}\n\n")
    
    f.write("## 抽样计划\n\n")
    f.write("| # | 因子名称 | 分类 |\n")
    f.write("|---|----------|------|\n")
    for i, (name, cat) in enumerate(sampled_factors, 1):
        f.write(f"| {i} | {name} | {cat} |\n")
    f.write("\n")
    
    f.write("## 验证结果\n\n")
    f.write("| # | 因子名称 | 分类 | 状态 | 说明 |\n")
    f.write("|---|----------|------|------|------|\n")
    for i, r in enumerate(validation_results, 1):
        status_icon = {"PASS": "✓", "P0": "🔴", "P1": "🟠", "P2": "🟡"}.get(r['status'], "?")
        error_info = r.get('error', '-')
        f.write(f"| {i} | {r['factor']} | {r['category']} | {status_icon} {r['status']} | {error_info} |\n")
    f.write("\n")
    
    f.write("## 发现的问题\n\n")
    
    if p0:
        f.write("### P0 - 崩溃/异常\n\n")
        for r in p0:
            f.write(f"**{r['factor']}** ({r['category']}): {r.get('error', '未知错误')}\n\n")
    else:
        f.write("### P0 - 崩溃/异常\n\n")
        f.write("未发现 P0 问题。\n\n")
    
    if p1:
        f.write("### P1 - 数值错误或类型错误\n\n")
        for r in p1:
            f.write(f"**{r['factor']}** ({r['category']}): {r.get('error', '未知错误')}\n\n")
    else:
        f.write("### P1 - 数值错误或类型错误\n\n")
        f.write("未发现 P1 问题。\n\n")
    
    if p2:
        f.write("### P2 - 边界条件问题\n\n")
        for r in p2:
            f.write(f"**{r['factor']}** ({r['category']}): {r.get('error', '未知错误')}\n\n")
    else:
        f.write("### P2 - 边界条件问题\n\n")
        f.write("未发现 P2 问题。\n\n")
    
    f.write("## 按分类覆盖率\n\n")
    by_cat = defaultdict(list)
    for name, cat in sampled_factors:
        by_cat[cat].append(name)
    
    f.write("| 分类 | 抽样数 | 因子 |\n")
    f.write("|------|--------|------|\n")
    for cat, names in sorted(by_cat.items()):
        f.write(f"| {cat} | {len(names)} | {', '.join(names)} |\n")
    f.write("\n")
    
    f.write("## 总体统计\n\n")
    f.write("| 指标 | 值 |\n")
    f.write("|------|-----|\n")
    f.write(f"| 总因子数 | 601 |\n")
    f.write(f"| 总模块数 | 49 |\n")
    f.write(f"| 抽样覆盖率 | {len(sampled_factors)/601*100:.1f}% |\n")
    f.write(f"| 通过率 | {len(passed)/len(sampled_factors)*100:.1f}% |\n")
    f.write("\n")
    
    f.write("---\n\n")
    f.write(f"*报告自动生成于 {now.strftime('%Y-%m-%d %H:%M:%S')}*\n")

print(f"报告已保存到: {report_path}")
print(f"\n报告摘要:")
print(f"  总抽样因子: {len(sampled_factors)}")
print(f"  PASS: {len(passed)}")
print(f"  P0: {len(p0)}")
print(f"  P1: {len(p1)}")
print(f"  P2: {len(p2)}")
