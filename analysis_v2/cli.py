#!/usr/bin/env python3
"""analysis_v2 CLI - Main entry point

域清单见 cli_commands/__init__.py::_DOMAIN_SPECS（唯一数据源，勿在此重复列举）。

Each run auto-generates a unique run_id and writes logs to logs/<run_id>/.
"""

from __future__ import annotations

import argparse
import logging
import sys

import analysis_v2.core.logging_config as _log_cfg

from .core.logging_config import setup_logging
from .core.run_context import get_run_context, init_run_context

# CLI 模式下控制台只显示 WARNING+，INFO/DEBUG 只写文件
_log_cfg._CLI_MODE = True

logger = logging.getLogger(__name__)


def _extract_command(argv: list[str]) -> str:
    """Extract "domain subcommand" string from raw argv for run_id generation."""
    parts: list[str] = []
    for a in argv[1:]:
        if a.startswith("-"):
            break
        parts.append(a)
    return " ".join(parts) if parts else "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="analysis-v2",
        description="量化分析与因子研究命令行工具 | 4层架构: data→factor→signal→backtest/timing→research→viz",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default=None,
        help="per-run 日志目录（默认自动 logs/<run_id>/）",
    )
    parser.add_argument("--verbose", action="store_true", help="DEBUG 级别日志")
    sub = parser.add_subparsers(dest="domain", required=True)

    # Eagerly load lazy domains (factor_batch, factor, alpha_lab, evaluation, external, cli_test)
    from .cli_commands import (
        DOMAINS as _domains,  # lazy domains loaded on demand via __getattr__
    )

    for mod in _domains:
        mod.register(sub)

    args = parser.parse_args()

    # Resolve domain + command for run_id
    domain = args.domain
    cmd_str = _extract_command(sys.argv)
    command = (
        cmd_str[len(domain) + 1 :] if cmd_str.startswith(domain + " ") else cmd_str
    )

    # Initialize RunContext (generates unique run_id)
    # domain 内的 "-" 替换为 "_" 以满足 _DOMAIN_RE `^[a-z][a-z0-9_]*$`
    safe_domain = domain.replace("-", "_")
    init_run_context(safe_domain, command, log_dir_override=args.log_dir)
    ctx = get_run_context()

    # Setup logging: console always, file logs to logs/<run_id>/ by default
    level = "DEBUG" if args.verbose else "INFO"
    log_dir_arg = args.log_dir or None
    if log_dir_arg:
        setup_logging(log_dir=log_dir_arg, level=level)
    else:
        setup_logging(run_id=ctx.run_id, level=level)

    logger.info("CMD: %s", " ".join(sys.argv))
    logger.info(
        "run_id=%s domain=%s command=%s log_dir=%s",
        ctx.run_id,
        domain,
        command,
        ctx.log_dir,
    )

    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 1

    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
