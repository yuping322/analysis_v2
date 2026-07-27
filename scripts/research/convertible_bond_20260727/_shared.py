"""可转债 Alpha 研究 — 共用工具。

内联 RunContext + setup_logging（独立运行，不依赖 bplus_unmined）。
"""
from __future__ import annotations

import json
import logging
import os
import platform
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "data_cache" / "temp" / "research" / "convertible_bond_20260727"
OUT_ROOT.mkdir(parents=True, exist_ok=True)


def setup_logging(name: str, log_path: Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    has_stream = any(isinstance(h, logging.StreamHandler) for h in logger.handlers)
    if not has_stream:
        sh = logging.StreamHandler(sys.stderr)
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        has_file = any(
            isinstance(h, logging.FileHandler)
            and getattr(h, "baseFilename", None) == str(log_path)
            for h in logger.handlers
        )
        if not has_file:
            fh = logging.FileHandler(log_path, encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
        logger.propagate = False
    return logger


@dataclass
class RunContext:
    domain: str
    cmd: str
    out_dir: Path
    log_path: Path
    started_at: str
    finished_at: str = ""
    exit_code: int = 1
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        domain: str,
        cmd: str,
        prefix: str | None = None,
    ) -> "RunContext":
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = hex(int(time.time() * 1000))[-6:]
        prefix = prefix or f"{domain}_{cmd}_{ts}_{suffix}"
        out_dir = OUT_ROOT / prefix
        out_dir.mkdir(parents=True, exist_ok=True)
        return cls(
            domain=domain,
            cmd=cmd,
            out_dir=out_dir,
            log_path=out_dir / "run.log",
            started_at=datetime.now().isoformat(timespec="seconds"),
        )

    def write_result_json(self, payload: dict[str, Any]) -> Path:
        p = self.out_dir / "result.json"
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
        return p

    def write_report_md(self, md: str) -> Path:
        p = self.out_dir / "report.md"
        p.write_text(md, encoding="utf-8")
        return p

    def write_manifest(
        self,
        args: list[str] | None = None,
        notes: str = "",
    ) -> Path:
        sha = ""
        try:
            sha = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
        except Exception:
            pass
        manifest = {
            "cmd": self.cmd,
            "domain": self.domain,
            "args": args or sys.argv[1:],
            "started_at": self.started_at,
            "finished_at": self.finished_at or datetime.now().isoformat(timespec="seconds"),
            "exit_code": self.exit_code,
            "host": socket.gethostname(),
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "git_sha": sha,
            "cwd": os.getcwd(),
            "notes": notes,
            **self.extra,
        }
        p = self.out_dir / "manifest.json"
        p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        return p

    def finish(self, exit_code: int) -> None:
        self.exit_code = exit_code
        self.finished_at = datetime.now().isoformat(timespec="seconds")


__all__ = ["RunContext", "setup_logging", "ROOT", "OUT_ROOT"]