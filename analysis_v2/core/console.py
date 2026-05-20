"""CLI 输出统一入口 — 替代散落的 print() 调用。

使用 rich.console 控制格式化输出，logger.info 控制日志级别。
--verbose 时 logger 输出到控制台，非 verbose 时仅 console 输出可见信息。

Moved from cli_commands/_console.py (L3) to core (L0) — these helpers
only depend on rich and logging, no internal analysis_v2 imports.
"""

from __future__ import annotations

import logging

try:
    from rich.console import Console

    console = Console(stderr=False)
    err_console = Console(stderr=True)
except ImportError:
    console = None
    err_console = None


logger = logging.getLogger("analysis_v2.cli")


def out(*args: object, **kwargs: object) -> None:
    """标准输出 — 替代 print()，走 rich.console 或 fallback print。"""
    if console is not None:
        console.print(*args, **kwargs)
    else:
        print(*args)


def err(*args: object, **kwargs: object) -> None:
    """错误输出 — 替代 print(..., file=sys.stderr)，走 rich.console(stderr=True) 或 fallback。"""
    if err_console is not None:
        err_console.print(*args, **kwargs)
    else:
        import sys

        print(*args, file=sys.stderr, **kwargs)


def info(msg: str, *args: object, **kwargs: object) -> None:
    """logger.info + console.out 双通道输出。"""
    logger.info(msg, *args)
    out(msg % args if args else msg, **kwargs)


def error(msg: str, *args: object, **kwargs: object) -> None:
    """logger.error + console.err 双通道输出。"""
    logger.error(msg, *args)
    err(msg % args if args else msg, **kwargs)
