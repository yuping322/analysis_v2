"""numba 计算内核 — 纯计算原语，无业务逻辑。

从 factor_batch/ 下沉至此（Layer 2 → Layer 1），消除 factors/ → factor_batch/ 的反向依赖。
"""

from __future__ import annotations

from .cross_sectional import *
from .financial_ops import *
from .group_rolling import *

__all__ = []
# __all__ populated by the wildcard imports above
