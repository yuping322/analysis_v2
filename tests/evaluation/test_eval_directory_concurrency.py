"""Regression test: EvalDirectory.pick_next_incoming() must not let two
concurrent callers both claim the same batch.

A prior implementation did list -> mkdir(dst) -> copy2 each file ->
rmtree(src), with no atomicity between the list and the rmtree: two
callers racing on the same incoming batch could both copy it into
processing/ and both attempt to rmtree the same source directory,
one of them raising FileNotFoundError instead of the whole operation
either fully succeeding for exactly one caller or safely no-op'ing for
the other.
"""

from __future__ import annotations

import threading

from analysis_v2.evaluation.statistics.audit.eval_directory import EvalDirectory


def test_concurrent_pick_next_incoming_claims_batch_exactly_once(tmp_path):
    eval_dir = EvalDirectory(tmp_path)
    eval_dir.place_incoming("batch_001")

    results: list[str | None] = []
    errors: list[Exception] = []
    lock = threading.Lock()

    def worker() -> None:
        try:
            picker = EvalDirectory(tmp_path)
            r = picker.pick_next_incoming()
        except Exception as e:  # pragma: no cover - failure path under test
            with lock:
                errors.append(e)
            return
        with lock:
            results.append(r)

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"pick_next_incoming raised under concurrency: {errors}"

    successful = [r for r in results if r is not None]
    assert successful == ["batch_001"], (
        f"expected exactly one caller to claim batch_001, got: {results}"
    )
    # Exactly one processing/ copy, not zero and not duplicated.
    assert eval_dir.processing_path("batch_001").exists()
    assert not eval_dir.incoming_path("batch_001").exists()


def test_pick_next_incoming_skips_batch_claimed_by_another_process(tmp_path):
    """If the incoming directory vanishes between listing and renaming
    (another process claimed it first), pick_next_incoming must move on to
    the next candidate rather than raising or silently returning nothing
    when other candidates remain."""
    eval_dir = EvalDirectory(tmp_path)
    eval_dir.place_incoming("batch_a")
    eval_dir.place_incoming("batch_b")

    # Simulate a competing process claiming batch_a right before this call.
    import shutil

    shutil.rmtree(eval_dir.incoming_path("batch_a"))

    picked = eval_dir.pick_next_incoming()
    assert picked == "batch_b"
