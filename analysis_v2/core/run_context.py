"""全局 RunContext — 每次 CLI 调用的唯一标识与输出目录管理。

用法:
    from analysis_v2.core.run_context import init_run_context, get_run_context, run_scope

    # cli.py 启动时初始化一次
    ctx = init_run_context(domain="backtest", command="run")
    # 任意命令中读取
    ctx = get_run_context()
    out = ctx.output_dir(TEMP_BACKTEST_DIR)  # data_cache/temp/backtest/<run_id>/

    # 用 contextmanager 保证三件套落盘
    with run_scope("backtest", "run", TEMP_BACKTEST_DIR) as ctx:
        ctx.set_result({"sharpe": 1.5})
        ctx.set_report("# Backtest Report\n...")
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import tempfile
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import LOG_DIR

logger = logging.getLogger(__name__)

_RUN_CONTEXT: RunContext | None = None

# Domain name must match: starts with lowercase letter, then lowercase/numbers/underscores only
_DOMAIN_RE = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass
class RunContext:
    run_id: str
    started_at: float
    log_dir: Path
    domain: str
    command: str
    _output_dirs: dict[str, Path] = field(default_factory=dict)
    _result_data: dict | None = None
    _report_text: str | None = None
    _manifest_extras: dict | None = None
    _exit_code: int = 0
    _elapsed: float = 0.0
    _category_dir: Path | None = None
    _closed: bool = False
    _tmp_dir: Path | None = None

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

    def set_result(self, data: dict | None) -> None:
        """设置结构化结果数据，供 write_result 写入。"""
        self._result_data = data

    def set_report(self, text: str | None) -> None:
        """设置人类可读报告文本，供 write_report 写入。"""
        self._report_text = text

    def set_exit_code(self, code: int) -> None:
        """设置退出码，供 manifest 记录。"""
        self._exit_code = code

    def write_result(self, category_dir: Path) -> None:
        """写入 result.json — 供 __exit__ 或手动调用。"""
        if self._result_data is None:
            return
        out = self.output_dir(category_dir)
        (out / "result.json").write_text(
            json.dumps(self._result_data, indent=2, default=str, ensure_ascii=False),
            encoding="utf-8",
        )

    def write_report(self, category_dir: Path) -> None:
        """写入 report.md + report.html — 供 __exit__ 或手动调用。"""
        if self._report_text is None:
            return
        from .md2html import write_md_and_html

        out = self.output_dir(category_dir)
        write_md_and_html(out / "report.md", self._report_text, title=self.command)

    def write_manifest(
        self,
        category_dir: Path,
        *,
        exit_code: int | None = None,
        elapsed: float | None = None,
        extras: dict | None = None,
    ) -> None:
        """写入 manifest.json — 供 __exit__ 或手动调用。

        Bug C3: 多次调用 write_manifest 时，前次的 extras 会被后次无声覆盖。
        需要把每次 extras 合并到 _manifest_extras 缓存，每次写入都全量合并。
        """
        out = self.output_dir(category_dir)
        now = datetime.now().isoformat()
        ec = exit_code if exit_code is not None else self._exit_code
        el = elapsed if elapsed is not None else self._elapsed
        # Bug C3: 缓存 extras，让多次调用不丢失
        if extras:
            # Bug C4: outputs 是保留字段，禁止 extras 覆盖（防误用）
            safe_extras = {k: v for k, v in extras.items() if k != "outputs"}
            self._manifest_extras = {**(self._manifest_extras or {}), **safe_extras}
        # 默认 outputs 4 件套；如果 result_data 里有完整 outputs 列表则复用（避免漏列 csv/html）
        default_outputs = ["report.md", "report.html", "result.json", "manifest.json"]
        if (
            self._result_data
            and isinstance(self._result_data.get("outputs"), list)
            and self._result_data["outputs"]
        ):
            default_outputs = list(self._result_data["outputs"])
        manifest = {
            "run_id": self.run_id,
            "domain": self.domain,
            "command": self.command,
            "started_at": datetime.fromtimestamp(self.started_at).isoformat(),
            "finished_at": now,
            "exit_code": ec,
            "elapsed_seconds": round(el, 3),
            "outputs": default_outputs,
        }
        if self._manifest_extras:
            manifest.update(self._manifest_extras)
        (out / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str, ensure_ascii=False),
            encoding="utf-8",
        )

    @staticmethod
    def read_result(category_dir: Path) -> dict | None:
        """读取 result.json — 兼容历史 results.json。"""
        for name in ("result.json", "results.json"):
            p = category_dir / name
            if p.exists():
                return json.loads(p.read_text(encoding="utf-8"))
        return None

    def __enter__(self) -> "RunContext":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self._closed or self._category_dir is None:
            return False
        self._elapsed = __import__("time").time() - self.started_at
        if exc_type is not None:
            self._exit_code = 1
        try:
            self.write_result(self._category_dir)
        except Exception:
            logger.exception("Failed to write result.json")
        try:
            self.write_report(self._category_dir)
        except Exception:
            logger.exception("Failed to write report.md")
        try:
            self.write_manifest(self._category_dir)
        except Exception:
            logger.exception("Failed to write manifest.json")
        self._closed = True
        return False  # Don't suppress exceptions


def init_run_context(
    domain: str,
    command: str,
    *,
    log_dir_override: str | Path | None = None,
) -> RunContext:
    """初始化全局 RunContext（进程内只应调用一次）。

    Args:
        domain: CLI 域（如 "backtest", "factor"）。必须匹配 ^[a-z][a-z0-9_]*$。
        command: 子命令（如 "run", "eval ic"）
        log_dir_override: 覆盖默认 logs/<run_id>/ 目录；传 None 可用作禁用文件日志

    Raises:
        ValueError: domain 名不合法（例如纯数字 "2026"）
    """
    global _RUN_CONTEXT

    if not _DOMAIN_RE.match(domain):
        raise ValueError(
            f"Invalid domain name '{domain}': must match {_DOMAIN_RE.pattern} "
            f"(lowercase start, letters/numbers/underscores only)"
        )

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


@contextmanager
def run_scope(domain: str, command: str, category_dir: Path):
    """统一 context manager — 确保三件套落盘（result.json / report.md / manifest.json）。

    用法:
        with run_scope("backtest", "run", TEMP_BACKTEST_DIR) as ctx:
            ctx.set_result({"sharpe": 1.5})
            ctx.set_report("# Report")
            # __exit__ 自动调用 write_result / write_report / write_manifest
    """
    ctx = init_run_context(domain, command)
    ctx._category_dir = category_dir
    try:
        yield ctx
    finally:
        ctx.__exit__(None, None, None)
