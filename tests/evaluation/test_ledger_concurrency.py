"""Regression tests for the Ledger locking fixes (P2).

Prior state: Ledger.append() held the process-local lock for its full
"read prev_hash -> write new line" critical section, but count()/iter_all()
read the file with no lock at all — a DSRGate call reading n_trials
concurrently with in-flight append() calls (exactly what happens inside
UnifiedEvaluator.evaluate_batch()'s ThreadPoolExecutor) could see a
torn/partial file state, making DSR's threshold nondeterministic across
runs of the same batch.
"""

from __future__ import annotations

import threading

import analysis_v2.evaluation.statistics.audit.ledger as ledger_module
from analysis_v2.evaluation.statistics.audit.ledger import Ledger


class _TrackingLock:
    """Drop-in replacement for threading.Lock that records every
    acquire/release, since threading.Lock instances don't support
    attribute patching (their methods are read-only C slots)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.acquisitions = 0

    def acquire(self, *args, **kwargs):
        self.acquisitions += 1
        return self._lock.acquire(*args, **kwargs)

    def release(self, *args, **kwargs):
        return self._lock.release(*args, **kwargs)

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc_info):
        self.release()
        return False


def test_count_and_iter_all_use_the_same_lock_as_append(tmp_path):
    ledger = Ledger(path=tmp_path / "ledger.jsonl")
    key = str(ledger._path.resolve())
    tracking_lock = _TrackingLock()
    ledger_module._LOCKS[key] = tracking_lock

    ledger.append(factor="f1", cert="PASS")
    assert tracking_lock.acquisitions >= 1, "append() did not use the shared lock"

    before = tracking_lock.acquisitions
    ledger.count()
    assert tracking_lock.acquisitions > before, "count() did not acquire the shared lock"

    before = tracking_lock.acquisitions
    ledger.iter_all()
    assert tracking_lock.acquisitions > before, (
        "iter_all() did not acquire the shared lock"
    )


def test_concurrent_appends_produce_a_valid_hash_chain(tmp_path):
    """Stress the full locking path (in-process lock + fcntl cross-process
    lock) with many concurrent writers; the resulting chain must verify and
    count() must exactly match the number of successful appends."""
    ledger_path = tmp_path / "ledger.jsonl"
    n_threads = 24

    def worker(i: int) -> None:
        Ledger(path=ledger_path).append(factor=f"f{i}", cert="PASS", score=float(i))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    ledger = Ledger(path=ledger_path)
    assert ledger.count() == n_threads
    assert ledger.verify_chain() is True


def test_count_reflects_concurrent_appends_from_the_same_batch(tmp_path):
    """Simulates the exact scenario the fix targets: N threads each call
    append() (as evaluate_batch()'s per-factor evaluate(record=True) does)
    while another thread repeatedly calls count() (as DSRGate does) mid-way
    through. Every count() observation must be an internally consistent
    snapshot (a valid non-negative integer no greater than the final
    count), never a value implying a torn read.
    """
    ledger_path = tmp_path / "ledger.jsonl"
    n_writers = 20
    observed_counts: list[int] = []
    stop = threading.Event()

    def writer(i: int) -> None:
        Ledger(path=ledger_path).append(factor=f"f{i}", cert="PASS")

    def reader() -> None:
        while not stop.is_set():
            observed_counts.append(Ledger(path=ledger_path).count())

    reader_thread = threading.Thread(target=reader)
    reader_thread.start()
    writers = [threading.Thread(target=writer, args=(i,)) for i in range(n_writers)]
    for t in writers:
        t.start()
    for t in writers:
        t.join()
    stop.set()
    reader_thread.join()

    final_count = Ledger(path=ledger_path).count()
    assert final_count == n_writers
    assert all(0 <= c <= final_count for c in observed_counts)
    assert Ledger(path=ledger_path).verify_chain() is True
