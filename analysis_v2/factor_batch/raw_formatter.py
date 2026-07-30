"""向后兼容存根 — 实际实现在 ``analysis_v2.factors.batch_compute.raw_formatter``。

保留此模块以便 ``from analysis_v2.factor_batch.raw_formatter import ...`` 仍可用。
下游脚本与测试可平滑过渡到新路径。
"""

from __future__ import annotations

from analysis_v2.factors.batch_compute.raw_formatter import (  # noqa: F401
    batch_format_raw_data,
    format_raw_data,
)

__all__ = ["batch_format_raw_data", "format_raw_data"]
