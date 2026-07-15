"""[SHIM] 已迁移至 analysis_v2.evaluation.statistics.audit.ledger — 计划下下个清理周期删除。"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import warnings

logger = logging.getLogger(__name__)

# 账本路径
DATA_CACHE = Path(__file__).resolve().parent.parent.parent / "data_cache"
LEDGER_DIR = DATA_CACHE / "evaluation"
LEDGER_PATH = LEDGER_DIR / "ledger.jsonl"

# 按路径加锁：UnifiedEvaluator.evaluate_batch() 用线程池并发调用 evaluate(record=True)，
# 每次都新建一个 Ledger(path=...) 实例——锁必须按路径共享，不能挂在实例上，
# 否则并发 append() 会在 "读取上一行 hash → 写入新行" 之间发生竞态，破坏哈希链。
_LOCKS: dict[str, threading.Lock] = defaultdict(threading.Lock)


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                cwd=Path(__file__).resolve().parent.parent.parent,
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def _sha256(data: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


class Ledger:
    """研究提交账本。"""

    def __init__(self, path: Path | str | None = None):
        self._path = Path(path) if path else LEDGER_PATH
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def _last_hash(self) -> str | None:
        """读取最后一行的 content_hash，用于链接。"""
        if not self._path.exists() or self._path.stat().st_size == 0:
            return None
        with open(self._path) as f:
            last = ""
            for last in f:
                pass
        if last.strip():
            return json.loads(last).get("content_hash")
        return None

    def append(
        self,
        factor: str,
        cert: str,
        pool: str = "ZZ800",
        score: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> str:
        """向账本追加一条提交记录（进程内按路径加锁，防并发写破坏哈希链）。

        返回 content_hash。
        """
        with _LOCKS[str(self._path)]:
            prev_hash = self._last_hash()
            entry: dict[str, Any] = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "factor": factor,
                "cert": cert,
                "pool": pool,
                "git_sha": _git_sha(),
                "prev_hash": prev_hash or "",
            }
            if score is not None:
                entry["score"] = score
            if extra:
                entry["extra"] = extra

            content_hash = _sha256(entry)
            entry["content_hash"] = content_hash
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._path, "a") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            return content_hash

    def tail(self, n: int = 10) -> list[dict[str, Any]]:
        """返回最后 n 条记录。"""
        if not self._path.exists():
            return []
        lines = self._path.read_text().strip().splitlines()
        return [json.loads(line) for line in lines[-n:]]

    def iter_all(self) -> list[dict[str, Any]]:
        """返回全部记录。"""
        if not self._path.exists():
            return []
        return [json.loads(line) for line in self._path.read_text().strip().splitlines()]

    def count(self) -> int:
        """记录总数。"""
        if not self._path.exists():
            return 0
        return len(self._path.read_text().strip().splitlines())

    def count_by_factor(self) -> dict[str, int]:
        """每个因子的提交次数。"""
        counts: dict[str, int] = {}
        for entry in self.iter_all():
            f = entry.get("factor", "unknown")
            counts[f] = counts.get(f, 0) + 1
        return counts

    def entries_by_factor(self, factor: str) -> list[dict[str, Any]]:
        """返回指定因子的所有提交。"""
        return [e for e in self.iter_all() if e.get("factor") == factor]

    def verify_chain(self) -> bool:
        """验证哈希链完整性。"""
        entries = self.iter_all()
        if not entries:
            return True
        prev = ""
        for i, e in enumerate(entries):
            expected = _sha256({k: v for k, v in e.items() if k != "content_hash"})
            if e.get("content_hash") != expected:
                logger.error("行 %d: content_hash 不匹配", i)
                return False
            if e.get("prev_hash", "") != prev:
                logger.error("行 %d: prev_hash 不匹配", i)
                return False
            prev = e.get("content_hash", "")
        return True

import warnings
warnings.warn(
    "analysis_v2.evaluation.statistics.ledger 已迁移至 "
    "analysis_v2.evaluation.statistics.audit.ledger，旧路径将在未来版本移除",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.evaluation.statistics.audit.ledger import *  # noqa: E402,F401,F403
from analysis_v2.evaluation.statistics.audit.ledger import (  # noqa: E402,F401
    Ledger,
)
