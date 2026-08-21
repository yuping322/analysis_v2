"""PIT（point-in-time）Provider 层（T5）。

实现 `analysis_v2/strategies/context.py` 声明的四个 PIT 协议
（`UniverseProvider` / `SecurityStatusProvider` / `IndustryProvider` /
`BenchmarkProvider`）。三条不可违反的语义规则见
`docs/plans/backend_tasks/T5_pit_providers.md` §3.2：as-of、缺失即失败、
只读——详见各实现模块的 docstring。

本包是 Layer 0（`core`/`data`/`data_download`），不 import
`analysis_v2.strategies`；Provider 类通过结构化匹配（`@runtime_checkable`
Protocol）满足策略层协议，不需要显式继承。
"""

from __future__ import annotations

from .benchmark import IndexWeights
from .industry import MultiIndustry
from .status import AShareStatus, SecurityStatus
from .universe import AShareUniverse, UniverseExclusions

__all__ = [
    "AShareStatus",
    "AShareUniverse",
    "IndexWeights",
    "MultiIndustry",
    "SecurityStatus",
    "UniverseExclusions",
]
