"""研究提交账本 — append-only jsonl + 内容哈希链。

用于：
  1. 确权：每个 eval submit 唯一记录，不可篡改
  2. DSR 的 N：账本真实提交次数作为多重检验参数
  3. 审计：完整复现链（参数 + git SHA + 时间）

存储：core.config.TEMP_EVALUATION_DIR / ledger.jsonl
每行一个 JSON 对象，由 SHA256 内容哈希链接到上一行。

用法：
    Ledger().append(factor="low_vol", cert="PASS", ...)
    Ledger().tail(20)
    Ledger().count()              # 总提交数 → 用于 DSR 的 N
    Ledger().entries_by_factor()  # 按因子分组统计
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import threading
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from analysis_v2.core.config import PROJECT_ROOT, TEMP_EVALUATION_DIR

try:
    import fcntl as _fcntl_mod
except ImportError:  # pragma: no cover — fcntl is POSIX-only
    _fcntl_mod = None  # type: ignore[assignment]

#: POSIX 文件锁模块，非 POSIX 系统上为 None（见 _cross_process_lock）。
#: 显式标注 Any：mypy 在 POSIX 上会把 import 成功的分支当成唯一可能，
#: 从而把 `if fcntl is None` 判成 unreachable。
fcntl: Any = _fcntl_mod

logger = logging.getLogger(__name__)

# 账本路径（禁止硬编码 Path(__file__).parent...：那样会随模块在包内的层级
# 漂移，此前解析到的是包目录里的 analysis_v2/evaluation/data_cache/）
LEDGER_DIR = TEMP_EVALUATION_DIR
LEDGER_PATH = LEDGER_DIR / "ledger.jsonl"

# 按路径加锁：UnifiedEvaluator.evaluate_batch() 用线程池并发调用
# evaluate(record=True)，每次都新建一个 Ledger(path=...) 实例——锁必须按路径
# 共享，不能挂在实例上，否则并发 append() 会在 "读取上一行 hash → 写入新行"
# 之间发生竞态，破坏哈希链（verify_chain() 会失败）。
_LOCKS: dict[str, threading.Lock] = defaultdict(threading.Lock)
_LOCKS_GUARD = threading.Lock()


def _lock_for(path: Path) -> threading.Lock:
    """取得该路径的进程内共享锁。

    按 resolve() 后的绝对路径取键，避免同一个文件的相对/绝对写法拿到两把锁；
    defaultdict 自身不是线程安全的，故外面再套一把 guard。
    """
    with _LOCKS_GUARD:
        return _LOCKS[str(path.resolve())]


@contextmanager
def _cross_process_lock(path: Path):
    """POSIX 文件锁（fcntl.flock），覆盖 threading.Lock 管不到的场景：两个
    独立 CLI 进程同时跑（比如手动跑撞上 cron），各自的 _lock_for() 是不同
    进程里的不同锁对象，互相不认识，仍然可能在"读上一行 hash → 写新行"
    之间产生竞态，让两条记录共用同一个 prev_hash，之后 verify_chain() 间歇性
    失败。

    fcntl 不可用（非 POSIX 系统）时退化为 no-op——那种环境下只剩进程内的
    _lock_for，仍然覆盖同进程 ThreadPoolExecutor 的竞态，只是失去跨进程
    保护。
    """
    if fcntl is None:
        yield
        return
    lock_path = path.with_suffix(path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                cwd=PROJECT_ROOT,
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
        """向账本追加一条提交记录（进程内 + 跨进程加锁）。返回 content_hash。

        锁必须覆盖 "读上一行 hash → 写新行" 整段，否则并发写会让多行共用同一个
        prev_hash，哈希链断裂。同时持有进程内锁（覆盖同进程 ThreadPoolExecutor
        竞态）和跨进程文件锁（覆盖两个独立 CLI 进程同时跑的场景）。
        """
        with _lock_for(self._path), _cross_process_lock(self._path):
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
        """返回全部记录（与 append() 共享同一把进程内锁——DSRGate 等调用方
        在 evaluate_batch() 的 ThreadPoolExecutor 里跑，会有多个因子并发
        append()，读端不加锁会读到写到一半的状态）。"""
        with _lock_for(self._path):
            if not self._path.exists():
                return []
            return [
                json.loads(line)
                for line in self._path.read_text().strip().splitlines()
            ]

    def count(self) -> int:
        """记录总数（与 append() 共享同一把进程内锁，理由同 iter_all()——
        DSRGate 的 n_trials 直接读这个值，加锁前在并发 evaluate_batch() 里
        结果依调度顺序而不确定）。"""
        with _lock_for(self._path):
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


# 快速验证
if __name__ == "__main__":
    ledger = Ledger()
    h1 = ledger.append("test_factor", "PASS", score=0.15)
    h2 = ledger.append("test_factor2", "WEAK", score=0.08)
    print(f"追加 2 条: {h1[:12]}..., {h2[:12]}...")
    print(f"总记录: {ledger.count()}")
    print(f"链验证: {'OK' if ledger.verify_chain() else 'FAIL'}")
    for e in ledger.tail(3):
        print(f"  {e['factor']}: {e['cert']} (hash={e['content_hash'][:12]}...)")
