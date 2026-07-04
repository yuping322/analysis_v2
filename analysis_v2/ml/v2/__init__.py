"""
DEPRECATED — 功能已迁移到 analysis_v2.ml.platform。

v2_FMT 代码保留以供现有的运行脚本引用，但不再开发。
所有新开发应使用 analysis_v2.ml.platform 组件框架。
"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.ml.v2 is deprecated. Use analysis_v2.ml.platform instead.",
    DeprecationWarning,  # 截止 2026-08 迭代删除
    stacklevel=2,
)


