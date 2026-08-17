"""B+ 未开采方向快检 — 共用工具。

对应方案: docs/research/bplus_unmined_directions_20260723.md

提供:
  - RunContext: 输出目录 + result.json / report.md / manifest.json 三件套写入
  - setup_logging
  - panel_rank_corr: 截面 Spearman 秩相关系数（按日期取 mean/median/std）
  - decide_kill: 应用 Kill 规则 (|r| >= 0.6)
  - KILL_RHO 阈值常量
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
from scipy.stats import spearmanr

# ── 项目根路径 ────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[3]
OUT_ROOT = ROOT / "data_cache" / "temp" / "research" / "bplus_unmined_20260723"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

# ── Phase A: 重复度阈值 ─────────────────────────────────────────────
# 方案 §1.x: 与已迁同族 |Spearman| >= 0.6 → Kill
KILL_RHO = 0.6

# 方案 §1.x: 评估时间窗 — 与评估报告惯例对齐（2020-01 ~ 2026-06）
DEFAULT_START = "2020-01-01"
DEFAULT_END = "2026-06-30"


# ── 日志 ──────────────────────────────────────────────────────────────
def setup_logging(name: str, log_path: Path | None = None) -> logging.Logger:
    """单 logger，多 sink（stderr + 可选文件），不重复添加 handler。"""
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


# ── Run 三件套 ──────────────────────────────────────────────────────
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
    ) -> RunContext:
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
            "finished_at": self.finished_at
            or datetime.now().isoformat(timespec="seconds"),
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


# ── 截面 Spearman 相关 ──────────────────────────────────────────────
def panel_rank_corr(
    a: pd.DataFrame,
    b: pd.DataFrame,
    min_obs: int = 30,
) -> dict[str, float]:
    """按日期逐日截面 Spearman 秩相关，输出 mean/median/std/n_dates。

    Args:
        a, b: 同形状 DataFrame (date x symbol)
        min_obs: 单日截面最少有效 symbol 数（少于该数当日不计）
    """
    common = a.index.intersection(b.index)
    a, b = a.loc[common].align(b.loc[common], join="inner")
    rhos: list[float] = []
    for dt in common:
        row_a = a.loc[dt].dropna()
        row_b = b.loc[dt].dropna()
        sym = row_a.index.intersection(row_b.index)
        if len(sym) < min_obs:
            continue
        x = row_a.loc[sym].values
        y = row_b.loc[sym].values
        if np.std(x) == 0 or np.std(y) == 0:
            continue
        rho, _ = spearmanr(x, y)
        if np.isfinite(rho):
            rhos.append(float(rho))
    if not rhos:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "std": float("nan"),
            "n_dates": 0,
            "median_abs": float("nan"),
        }
    arr = np.asarray(rhos)
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std()),
        "n_dates": len(arr),
        "median_abs": float(np.median(np.abs(arr))),
    }


def decide_kill(rho_mean: float, rho_median_abs: float) -> dict[str, Any]:
    """Phase A kill 规则: |mean| >= 0.6 → Kill。

    注意: 无相关数据 (targets 空 / refs 空) 不算 Kill, 算 inconclusive。
    """
    if not np.isfinite(rho_mean):
        return {
            "kill": False,
            "inconclusive": True,
            "trigger": "no_overlap (no corr computed)",
            "value": float("nan"),
        }
    if abs(rho_mean) >= KILL_RHO:
        return {"kill": True, "trigger": f"|mean rho| >= {KILL_RHO}", "value": rho_mean}
    if np.isfinite(rho_median_abs) and rho_median_abs >= KILL_RHO:
        return {
            "kill": True,
            "trigger": f"median |rho| >= {KILL_RHO}",
            "value": rho_median_abs,
        }
    return {"kill": False, "inconclusive": False, "trigger": None, "value": rho_mean}
