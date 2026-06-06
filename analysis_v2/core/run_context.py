"""全局 RunContext — 每次 CLI 调用的唯一标识与输出目录管理。

用法:
    from analysis_v2.core.run_context import init_run_context, get_run_context

    # cli.py 启动时初始化一次
    ctx = init_run_context(domain="backtest", command="run")
    # 任意命令中读取
    ctx = get_run_context()
    out = ctx.output_dir(TEMP_BACKTEST_DIR)  # data_cache/temp/backtest/<run_id>/
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .config import LOG_DIR

_RUN_CONTEXT: RunContext | None = None


@dataclass
class RunContext:
    run_id: str
    started_at: float
    log_dir: Path
    domain: str
    command: str
    _output_dirs: dict[str, Path] = field(default_factory=dict)

    def output_dir(self, category_dir: Path) -> Path:
        """返回 data_cache/temp/<category>/<run_id>/，自动创建目录。

        以 Path key 做缓存，同一 category_dir 多次调用返回同一路径。
        """
        key = str(category_dir)
        if key not in self._output_dirs:
            d = category_dir / self.run_id
            d.mkdir(parents=True, exist_ok=True)
            self._output_dirs[key] = d
        return self._output_dirs[key]


def init_run_context(
    domain: str,
    command: str,
    *,
    log_dir_override: str | Path | None = None,
) -> RunContext:
    """初始化全局 RunContext（进程内只应调用一次）。

    Args:
        domain: CLI 域（如 "backtest", "factor"）
        command: 子命令（如 "run", "eval ic"）
        log_dir_override: 覆盖默认 logs/<run_id>/ 目录；传 None 可用作禁用文件日志
    """
    global _RUN_CONTEXT

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:6]
    safe_cmd = command.replace(" ", "-").replace("_", "-")
    run_id = f"{domain}_{safe_cmd}_{ts}_{uid}"

    log_dir = Path(log_dir_override) if log_dir_override else LOG_DIR / domain / run_id

    _RUN_CONTEXT = RunContext(
        run_id=run_id,
        started_at=__import__("time").time(),
        log_dir=log_dir,
        domain=domain,
        command=command,
    )
    return _RUN_CONTEXT


def get_run_context() -> RunContext:
    """获取当前 RunContext；未初始化时抛 RuntimeError。"""
    if _RUN_CONTEXT is None:
        raise RuntimeError(
            "RunContext not initialized — call init_run_context() at CLI startup first"
        )
    return _RUN_CONTEXT


def has_run_context() -> bool:
    """是否已初始化 RunContext（用于兼容独立脚本入口）。"""
    return _RUN_CONTEXT is not None
