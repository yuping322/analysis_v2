"""Regression coverage for mixed data layouts, thread-local state and PIT checks."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from analysis_v2.cli_commands._weekly_cmds import _resolve_dates
from analysis_v2.core import FactorCache
from analysis_v2.data.context import DataSourceContext
from analysis_v2.evaluation.gates.pit_truncation_gate import PITTruncationGate
from analysis_v2.evaluation.unified_types import GateContext


def test_weekly_mixed_partitions_deduplicate_dates(tmp_path):
    root = tmp_path / "market_data" / "daily" / "stock_daily"
    (root / "date=2025-01-02").mkdir(parents=True)
    (root / "date=2025-01-03").mkdir()
    pd.DataFrame({"date": pd.to_datetime(["2025-01-02", "2025-01-06"])}).to_parquet(
        root / "2025.parquet"
    )
    args = SimpleNamespace(dates=None, latest=3)
    assert _resolve_dates(args, FactorCache(str(tmp_path))) == [
        "2025-01-02",
        "2025-01-03",
        "2025-01-06",
    ]


def test_reset_releases_published_source_only_from_main_thread(monkeypatch):
    import threading

    monkeypatch.setattr(DataSourceContext, "_local", threading.local())
    monkeypatch.setattr(DataSourceContext, "_global_default", None)
    source = object()
    DataSourceContext.set_data_source(source)
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(DataSourceContext.get_data_source).result() is source
        pool.submit(DataSourceContext.reset).result()
        assert pool.submit(DataSourceContext.get_data_source).result() is source
        DataSourceContext.reset()
        pool.submit(DataSourceContext.reset).result()
        assert not pool.submit(DataSourceContext.is_initialized).result()
    assert not DataSourceContext.is_initialized()


def test_pit_gate_handles_ties_and_boundary_loss():
    full = pd.DataFrame(
        np.tile(np.repeat(np.arange(20), 2), (12, 1)),
        index=pd.date_range("2025-01-01", periods=12),
        dtype=float,
    )
    truncated = full.copy()
    ctx = GateContext(
        full, None, {}, "fixture", cache={"truncated_factor_panel": truncated}
    )
    gate = PITTruncationGate()
    assert gate.evaluate(ctx).passed
    truncated.iloc[-1, 0] = 12
    result = gate.evaluate(ctx)
    assert not result.passed
    assert result.score == pytest.approx(
        spearmanr(full.iloc[-1], truncated.iloc[-1]).statistic
    )
    truncated.iloc[-1, :10] = np.nan
    result = gate.evaluate(ctx)
    assert not result.passed
    assert result.evidence["boundary_leak_reason"] == "boundary_nan_drop:40->30"
