"""
Memory smoke tests — guard the factor-batch pipeline against memory regressions.

USAGE:
    pytest tests/perf/test_memory_smoke.py -v

These tests are marked ``slow`` and are not run by default.
Run ``pytest -m 'not slow'`` to skip them in everyday development.
"""

import pytest

from analysis_v2.factor_batch.pipeline import run
from analysis_v2.factor_batch import BatchConfig

# ── Baseline ───────────────────────────────────────────────────────────
# 通过 P0-4 测量：python3 -c "
#   from analysis_v2.factor_batch.pipeline import run
#   from analysis_v2.factor_batch import BatchConfig
#   config = BatchConfig(start_date='2025-01-01', end_date='2025-12-31',
#                        symbols=None, categories=['technical'], chunk_days=60, workers=2)
#   result = run(config)
#   print(f'PEAK_MEMORY_MB_BASELINE = {result.peak_memory_mb}')
# "
# TODO(2026-07-04): 等首次基线测量后填入真实值
PEAK_MEMORY_MB_BASELINE = 1200.0
_SLACK_FACTOR = 1.2


@pytest.mark.slow
def test_peak_memory_below_baseline() -> None:
    """整条 pipeline 的峰值内存不应超过基线 × 1.2。"""
    config = BatchConfig(
        start_date="2025-01-01",
        end_date="2025-12-31",
        symbols=None,
        categories=["technical"],
        chunk_days=60,
        workers=2,
    )
    result: object = run(config)
    peak = getattr(result, "peak_memory_mb", None)
    if peak is None:
        pytest.skip("BatchResult 未返回 peak_memory_mb")
    threshold = PEAK_MEMORY_MB_BASELINE * _SLACK_FACTOR
    assert peak <= threshold, f"peak_memory_mb {peak} > 基线 {PEAK_MEMORY_MB_BASELINE} × {_SLACK_FACTOR} = {threshold}"


@pytest.mark.slow
@pytest.mark.skip(reason="基线未测量，跳过")
def test_no_excessive_gc_collect() -> None:
    """gc.collect() 调用次数不应超过预期。"""
    pass


@pytest.mark.slow
@pytest.mark.skip(reason="基线未测量，跳过")
def test_memory_after_release_below_threshold() -> None:
    """Stage 2 末尾释放缓存后 RSS 应低于阈值。"""
    pass
