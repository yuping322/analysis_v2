"""标准化转发壳 —— 实现已下沉到 ``factors/combine/standardize.py``（ADR-0014）。

保留本模块只为不打断存量 import。新代码请直接用
``analysis_v2.factors.combine.standardize``。
"""

from __future__ import annotations

from analysis_v2.factors.combine.standardize import (
    apply_standardize,
    rank_pct_transform,
    raw_transform,
    zscore_transform,
)

__all__ = [
    "apply_standardize",
    "rank_pct_transform",
    "raw_transform",
    "zscore_transform",
]
