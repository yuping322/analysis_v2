#!/usr/bin/env python3
"""因子注册表快速探索"""
import sys, os
sys.path.insert(0, '/sessions/trusting-zen-allen/mnt/analysis_v2')
os.chdir('/sessions/trusting-zen-allen/mnt/analysis_v2')

import signal
signal.alarm(30)

print("Importing...")
try:
    from analysis_v2.factors import base
    print("base imported")
except Exception as e:
    print(f"Error importing base: {e}")
    sys.exit(1)

# 直接读取模块变量（绕过延迟加载）
print("Reading registry...")
registry = base.FactorRegistry
print(f"Registry class: {registry}")

# 使用更底层的方式获取因子
print("Attempting to list factors...")
try:
    # 这个调用会触发 _ensure_loaded
    factors = registry.list_factors()
    print(f"Success! Total: {len(factors)}")
    for i, f in enumerate(factors[:10]):
        print(f"  {i+1}. {f}")
except Exception as e:
    print(f"Error: {type(e).__name__}: {e}")
