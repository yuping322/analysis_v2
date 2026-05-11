"""
v3 因子配置模块

因子列表已迁移到 core.config。本文件保持向后兼容。
"""

from __future__ import annotations

from analysis_v2.core.config import (  # noqa: F401
    FACTOR_FAMILY_MAP,
    get_all_factors,
    get_factors_by_family,
    get_family_names,
)
