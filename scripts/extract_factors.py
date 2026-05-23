#!/usr/bin/env python3
"""从源代码提取因子列表"""
import re
import os
from pathlib import Path

FACTORS_DIR = '/sessions/trusting-zen-allen/mnt/analysis_v2/analysis_v2/factors'

factors = []
categories = {}

for py_file in Path(FACTORS_DIR).rglob('*.py'):
    if py_file.name.startswith('_') or 'test' in py_file.name:
        continue
    
    content = py_file.read_text()
    
    # 提取 category
    cat_match = re.search(r"category\s*=\s*['\"]([^'\"]+)['\"]", content)
    category = cat_match.group(1) if cat_match else 'unknown'
    
    # 提取 @FactorRegistry.register 装饰的因子
    pattern = r'@FactorRegistry\.register\s*\(\s*["\']([^"\']+)["\']'
    matches = re.findall(pattern, content)
    
    for name in matches:
        if name not in factors:
            factors.append(name)
            if category not in categories:
                categories[category] = []
            categories[category].append(name)

print(f"TOTAL_FACTORS={len(factors)}")
print("CATEGORIES:")
for cat, facs in sorted(categories.items()):
    print(f"  {cat}: {len(facs)}")

print("\nFACTOR_LIST:")
for f in factors:
    print(f)
