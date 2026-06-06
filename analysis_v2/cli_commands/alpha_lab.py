"""alpha_lab CLI domain — 注册到 `analysis-v2 alpha-lab ...` 命令。

入口由 cli_commands/__init__.py 动态加载。
"""

from __future__ import annotations

import logging
from typing import Any

from analysis_v2.ml.alpha_lab.cli import register as _register

logger = logging.getLogger(__name__)


def register(subparsers: Any) -> None:
    _register(subparsers)


__all__ = ["register"]
