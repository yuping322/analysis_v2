#!/usr/bin/env python3
"""快速因子验证"""
import sys, os, random
from datetime import datetime

# 设置路径
sys.path.insert(0, '/sessions/trusting-zen-allen/mnt/analysis_v2')
os.chdir('/sessions/trusting-zen-allen/mnt/analysis_v2')

# 超时
import signal
def handler(signum, frame):
    print("TIMEOUT!")
    sys.exit(1)
signal.signal(signal.SIGALRM, lambda *a: sys.exit(1))
signal.alarm(35)

random.seed(42)

print("Loading FactorRegistry...")
from analysis_v2.factors.base import FactorRegistry

print("Getting factors...")
factors = FactorRegistry.list_factors()
print(f"Total factors: {len(factors)}")

# 抽样
SAMPLE_SIZE = 20
if len(factors) > SAMPLE_SIZE:
    sampled = random.sample(factors, SAMPLE_SIZE)
else:
    sampled = factors

print(f"Sampled: {len(sampled)}")
print("\nSampled factors:")
for f in sampled:
    print(f"  - {f}")
