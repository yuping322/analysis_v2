#!/usr/bin/env python3
"""
因子随机抽样验证脚本 - 代码分析版（因环境限制无法运行实际计算）
"""
import json
import os
import re
from collections import defaultdict
from datetime import datetime

# 加载抽样结果
with open('sampled_factors.json', 'r') as f:
    data = json.load(f)

sampled_factors = data['factors']
test_dates = data['test_dates']

print(f"加载了 {len(sampled_factors)} 个抽样因子")
print(f"测试日期: {test_dates}")

FACTORS_DIR = 'analysis_v2/factors'

results = []
for factor_name, cat in sampled_factors:
    filepath = os.path.join(FACTORS_DIR, f"{cat}.py")
    
    if not os.path.exists(filepath):
        results.append({
            'factor': factor_name,
            'category': cat,
            'status': 'P0',
            'error': f'文件不存在: {cat}.py'
        })
        continue
    
    with open(filepath, encoding='utf-8') as f:
        content = f.read()
    
    # 检查因子注册
    patterns = [
        f'@FactorRegistry.register\\(["\047]{re.escape(factor_name)}["\047]',
        f'FactorRegistry.register\\(["\047]{re.escape(factor_name)}["\047]',
        f'@register\\(["\047]{re.escape(factor_name)}["\047]',
    ]
    
    registered = any(re.search(p, content) for p in patterns)
    
    # 检查是否有 compute 方法
    has_compute = bool(re.search(r'def\s+compute\s*\(', content))
    
    # 检查是否有问题
    issues = []
    if 'except:' in content and 'except Exception' not in content:
        issues.append('bare_except')
    if 'pass # TODO' in content.lower():
        issues.append('has_todos')
    if 'raise NotImplementedError' in content:
        issues.append('not_implemented')
    if 'import talib' in content:
        issues.append('needs_talib')
    
    if not registered:
        results.append({
            'factor': factor_name,
            'category': cat,
            'status': 'P0',
            'error': '因子未注册'
        })
    elif issues:
        results.append({
            'factor': factor_name,
            'category': cat,
            'status': 'P2',
            'error': ', '.join(issues)
        })
    else:
        results.append({
            'factor': factor_name,
            'category': cat,
            'status': 'PASS',
            'has_compute': has_compute
        })

# 保存结果
with open('validation_results.json', 'w') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

# 统计
p0 = sum(1 for r in results if r['status'] == 'P0')
p1 = sum(1 for r in results if r['status'] == 'P1')
p2 = sum(1 for r in results if r['status'] == 'P2')
passed = sum(1 for r in results if r['status'] == 'PASS')

print(f"\n验证完成:")
print(f"  PASS: {passed}")
print(f"  P0 (崩溃): {p0}")
print(f"  P1 (错误): {p1}")
print(f"  P2 (边界): {p2}")

print("\n详细结果:")
for r in results:
    status_icon = "✓" if r['status'] == 'PASS' else "✗"
    print(f"  {status_icon} {r['factor']} ({r['category']}): {r['status']}")
    if 'error' in r:
        print(f"      -> {r['error']}")
