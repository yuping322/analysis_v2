"""data_v2：唯一导出冻结公共 API。

见 docs/design/data_v2_and_data_download_v2_20260803.md。
"""

from __future__ import annotations

from .mixin import DomainMixin, LiveSource, View, build_view
from .production import build_production_view

__all__ = [
    "DomainMixin",
    "LiveSource",
    "View",
    "build_production_view",
    "build_view",
]
