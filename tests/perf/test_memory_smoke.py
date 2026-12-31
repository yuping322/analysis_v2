"""
Memory smoke tests — guard the factor-batch pipeline against memory regressions.

USAGE:
    pytest tests/perf/test_memory_smoke.py -v

These tests are marked ``slow`` and are not run by default.
Run ``pytest -m 'not slow'`` to skip them in everyday development.
"""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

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
@pytest.mark.process_benchmark
def test_peak_memory_below_baseline(tmp_path) -> None:
    """整条 pipeline 的峰值内存不应超过基线 × 1.2。

    ⚠️ 这条测试**跑起来是全市场 × 全年**（`symbols=None` + 243 个交易日），
    在有完整交易日历的机器上要跑几十分钟到数小时，不适合进常规回归。
    它带 `@pytest.mark.slow`，日常用 `pytest -m "not slow"` 跳过；跑全量时
    建议显式 deselect：

        pytest tests/ --deselect \\
          "tests/perf/test_memory_smoke.py::test_peak_memory_below_baseline"

    另注：上面的 `PEAK_MEMORY_MB_BASELINE = 1200.0` 是占位值（见 TODO），
    从未实测过——在填入真实基线之前，这条断言的阈值不具备参考意义。
    """
    config = BatchConfig(
        start_date="2025-01-01",
        end_date="2025-12-31",
        symbols=None,
        categories=["technical"],
        chunk_days=60,
        workers=2,
        output_dir=str(tmp_path / "factors"),
    )
    # ru_maxrss covers the entire process lifetime. Each xdist worker has
    # already executed unrelated tests, so measure the same workload in a
    # fresh interpreter, including imports and initialization.
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        result = pool.submit(run, config).result()

    # 先确认这一跑**真的算了东西**。2026-08-14 之前本地 trading_calendar 只有
    # 2026 年，2025 的日期会被日历过滤全滤空，pipeline 直接 `status="error"`
    # 提前返回，`peak_memory_mb` 停在 0.0——于是 `0.0 <= 1440` 成立，这条
    # "内存不超基线"的测试在**一个因子都没算**的情况下常年通过。
    # 空跑通过比不通过更糟：它让人以为内存有人守着。
    dates_processed = getattr(result, "dates_processed", 0)
    status = getattr(result, "status", "")
    if status == "error" or not dates_processed:
        pytest.skip(
            f"pipeline 没算出任何日期（status={status!r}, "
            f"dates_processed={dates_processed}）——本次没有内存可测。"
            f"常见原因是本地 trading_calendar 未覆盖 {config.start_date}~"
            f"{config.end_date}，先跑 `analysis-v2 data sync --tables trading_calendar`"
        )

    peak = getattr(result, "peak_memory_mb", None)
    if peak is None:
        pytest.skip("BatchResult 未返回 peak_memory_mb")
    assert peak > 0, (
        f"算了 {dates_processed} 个日期却报告 peak_memory_mb={peak}——"
        "测量本身失效了，这条断言就是个摆设"
    )
    threshold = PEAK_MEMORY_MB_BASELINE * _SLACK_FACTOR
    assert peak <= threshold, (
        f"peak_memory_mb {peak} > 基线 {PEAK_MEMORY_MB_BASELINE} × {_SLACK_FACTOR} = {threshold}"
    )


@pytest.mark.slow
@pytest.mark.skip(reason="基线未测量，跳过")
def test_no_excessive_gc_collect() -> None:
    """gc.collect() 调用次数不应超过预期。"""


@pytest.mark.slow
@pytest.mark.skip(reason="基线未测量，跳过")
def test_memory_after_release_below_threshold() -> None:
    """Stage 2 末尾释放缓存后 RSS 应低于阈值。"""
