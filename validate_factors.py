#!/usr/bin/env python3
"""因子随机抽样验证脚本"""

import sys
import random
from datetime import datetime, timedelta

# 设置超时
import signal
def timeout_handler(signum, frame):
    print("TIMEOUT: Script execution exceeded 30 seconds")
    sys.exit(1)
signal.signal(signal.SIGALRM, timeout_handler)
signal.alarm(30)

# 导入因子注册表
from analysis_v2.factors.base import FactorRegistry

# 获取所有因子
registry = FactorRegistry()
all_factors = registry.list_factors()

print(f"Total factors registered: {len(all_factors)}")
print("\nFirst 30 factors:")
for f in all_factors[:30]:
    print(f"  - {f}")
