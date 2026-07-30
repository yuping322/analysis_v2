"""统一日志配置 — 因子计算、CLI、独立脚本的统一入口。

特性:
  - per-run 日志目录，互不干扰
  - 精确噪音抑制（按模块/类别屏蔽已知 DeprecationWarning）
  - raw_formatter "no data" 自动降级为 DEBUG
  - duckdb / urllib3 等外部库静默

 使用方式:
    from analysis_v2.core.logging_config import setup_logging

    logger = setup_logging()                              # 仅控制台
    logger = setup_logging(log_dir="logs/runs/my_run")    # 控制台 + per-run 文件
    logger = setup_logging(log_dir="...", level="DEBUG")  # DEBUG 级别
    logger = setup_logging(run_id="backtest_run_xxx")     # 用 run_id 自动 log_dir
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .config import (
    LOG_BACKUP_COUNT,
    LOG_DATE_FORMAT,
    LOG_DIR,
    LOG_FORMAT,
    LOG_MAX_BYTES,
)

_LOG_FORMAT_FILE = LOG_FORMAT
_LOG_FORMAT_CONSOLE = "%(levelname)-5s %(message)s"
_LOG_DATE_FORMAT = LOG_DATE_FORMAT or "%Y-%m-%d %H:%M:%S"

_initialized = False
_CLI_MODE = False


def setup_logging(
    log_dir: str | Path | None = None,
    level: str = "INFO",
    single_file: str | None = None,
    run_id: str | None = None,
) -> logging.Logger:
    """配置全局日志。

    幂等性：同一进程内重复调用无副作用（handler 不清空、不重复添加）。
    不同入口可通过参数定制 per-run 日志目录。

    Args:
        log_dir: per-run 日志目录路径。如果为 None 且 run_id 也为 None，
                 不创建文件 handler。推荐格式: "logs/runs/2025-03-03_221623"
        level: 日志级别 ("DEBUG" / "INFO" / "WARNING" / "ERROR")
        single_file: 单一日志文件名（相对于 log_dir）。如果指定，只创建一个
                     FileHandler 写入该文件，不拆分 compute.log / errors.log。
        run_id: 运行 ID。如果提供且 log_dir 为 None，自动使用 LOG_DIR / run_id。

    Returns:
        root logger
    """
    global _initialized

    _suppress_noise()

    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    if not _initialized:
        _add_console_handler(root, level)
        _initialized = True

    if single_file is not None:
        _add_single_file_handler(root, log_dir, single_file, level)
    elif log_dir is not None:
        _add_file_handlers(root, log_dir, level)
    elif run_id is not None:
        _add_file_handlers(root, LOG_DIR / run_id, level)
    return logging.getLogger("analysis_v2")


# ── internal helpers ──────────────────────────────────────────────


def _suppress_noise() -> None:
    """按类别/模块精确抑制已知噪音源。

    不做全局 filterwarnings('ignore')，避免吞掉有意义的新增 DeprecationWarning。
    """
    # 1. signals 模块的 DeprecationWarning（已移除，直接使用 DataSourceContext）

    # 2. 外部库噪音
    logging.getLogger("duckdb").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)

    # 3. 数据适配器初始化噪音（CLI 模式下不显示 "JoinQuant" / "THSQuant" 等）
    logging.getLogger("analysis_v2.data.joinquant_adapter").setLevel(logging.ERROR)
    logging.getLogger("analysis_v2.data.thsquant_adapter").setLevel(logging.CRITICAL)
    logging.getLogger("analysis_v2.data.mootdx_adapter").setLevel(logging.CRITICAL)

    logging.getLogger("botocore").setLevel(logging.WARNING)

    # 4. raw_formatter "no data" 是预期行为 → DEBUG（非 ERROR 场景不进文件）
    logging.getLogger("analysis_v2.factors.batch_compute.raw_formatter").setLevel(logging.DEBUG)


def _add_console_handler(root: logging.Logger, level: str) -> None:
    ch = logging.StreamHandler(sys.stderr)
    if _CLI_MODE:
        ch.setLevel(logging.WARNING)
    elif level.upper() == "DEBUG":
        ch.setLevel(logging.DEBUG)
    else:
        ch.setLevel(logging.INFO)
    ch.setFormatter(
        logging.Formatter(
            fmt=_LOG_FORMAT_CONSOLE,
            datefmt=_LOG_DATE_FORMAT,
        )
    )
    root.addHandler(ch)


def _add_single_file_handler(
    root: logging.Logger,
    log_dir: str | Path | None,
    single_file: str,
    level: str,
) -> None:
    """单一文件日志 handler — 所有日志写入一个文件。

    用于 factor-batch 等需要 per-task 完整日志归集的场景。
    """
    log_path = Path(log_dir) if log_dir is not None else Path("logs")
    log_path.mkdir(parents=True, exist_ok=True)

    log_file = log_path / single_file
    log_level = getattr(logging, level.upper(), logging.INFO)

    fh = logging.FileHandler(str(log_file), encoding="utf-8")
    fh.setLevel(log_level)
    fh.setFormatter(
        logging.Formatter(
            fmt=_LOG_FORMAT_FILE,
            datefmt=_LOG_DATE_FORMAT,
        )
    )
    root.addHandler(fh)

    # .error.log handler — 仅 ERROR 级别
    base_name = single_file.rsplit(".", 1)[0]
    error_file = log_path / f"{base_name}.error.log"
    eh = logging.FileHandler(str(error_file), encoding="utf-8")
    eh.setLevel(logging.ERROR)
    eh.setFormatter(
        logging.Formatter(
            fmt=_LOG_FORMAT_FILE,
            datefmt=_LOG_DATE_FORMAT,
        )
    )
    root.addHandler(eh)


def _add_file_handlers(root: logging.Logger, log_dir: str | Path, level: str) -> None:
    """创建 per-run 日志目录下的两个文件 handler。

    - compute.log: RotatingFileHandler，10 MB × 5，写入所有 INFO+
    - errors.log: RotatingFileHandler，5 MB × 3，仅 ERROR
    """
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    log_level = getattr(logging, level.upper(), logging.INFO)

    # compute.log: 完整日志，按大小轮转
    compute_file = log_path / "compute.log"
    fh = RotatingFileHandler(
        str(compute_file),
        maxBytes=LOG_MAX_BYTES,
        backupCount=LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    fh.setLevel(log_level)
    fh.setFormatter(
        logging.Formatter(
            fmt=_LOG_FORMAT_FILE,
            datefmt=_LOG_DATE_FORMAT,
        )
    )
    root.addHandler(fh)

    # errors.log: 仅 ERROR，按大小轮转（体积小，保留更多份）
    errors_file = log_path / "errors.log"
    eh = RotatingFileHandler(
        str(errors_file),
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    eh.setLevel(logging.ERROR)
    eh.setFormatter(
        logging.Formatter(
            fmt=_LOG_FORMAT_FILE,
            datefmt=_LOG_DATE_FORMAT,
        )
    )
    root.addHandler(eh)
