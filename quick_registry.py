#!/usr/bin/env python3
"""快速获取因子列表"""
import sys
sys.path.insert(0, '/sessions/trusting-zen-allen/mnt/analysis_v2')

# 直接读取注册表
from analysis_v2.factors.base import FactorRegistry

# 强制列出所有因子
registry = FactorRegistry()
factors = registry.list_factors()
print(f"Total: {len(factors)}")
for f in factors:
    print(f)
