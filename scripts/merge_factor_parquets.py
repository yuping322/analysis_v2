#!/usr/bin/env python3
"""因子 Parquet 合并工具（兼容旧入口）—— 委托给 analysis_v2.factor_batch.consolidation

用法（新入口）:
    uv run python -m analysis_v2.factor_batch.consolidation.merge \
        --factor-root data_cache/factors \
        --output-dir data_cache/factors/consolidated \
        --start-date 2024-01-01 --end-date 2024-12-31

注意: 此脚本保留仅做向后兼容，新代码请直接用模块入口。
"""

import sys
from pathlib import Path

# 确保项目在 sys.path 中
_here = Path(__file__).resolve().parent.parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from analysis_v2.factor_batch.consolidation import merge_factors

if __name__ == "__main__":
    sys.exit(merge_factors(sys.argv[1:] if len(sys.argv) > 1 else None))
