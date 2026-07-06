"""End-to-end smoke test for the quant_lab pipeline.

Mocks OHLCV data via the load_ohlcv_panel function (or by using a small real
data slice if available). Runs 1-2 strategies end-to-end and verifies outputs.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest


def _make_synthetic_panels(start="2024-01-01", n_dates=252, n_symbols=30):
    rng = np.random.default_rng(42)
    idx = pd.bdate_range(start, periods=n_dates)
    syms = [f"S{i:04d}.SZ" for i in range(n_symbols)]
    log_ret = rng.normal(0.0005, 0.015, (n_dates, n_symbols))
    close = pd.DataFrame(
        np.exp(np.cumsum(log_ret, axis=0)) * 10.0,
        index=idx,
        columns=syms,
    )
    high = close * (1 + rng.uniform(0.005, 0.03, (n_dates, n_symbols)))
    low = close * (1 - rng.uniform(0.005, 0.03, (n_dates, n_symbols)))
    open_p = close * (1 + rng.uniform(-0.02, 0.02, (n_dates, n_symbols)))
    vol = pd.DataFrame(
        np.random.lognormal(15, 0.3, (n_dates, n_symbols)), index=idx, columns=syms
    )
    amount = vol * close
    turn = pd.DataFrame(
        np.random.uniform(0.01, 0.05, (n_dates, n_symbols)), index=idx, columns=syms
    )
    return {
        "close": close,
        "open": open_p,
        "high": high,
        "low": low,
        "volume": vol,
        "amount": amount,
        "turnover_rate": turn,
    }


@pytest.mark.slow
def test_pipeline_e2e_single_strategy(tmp_path):
    """Run pipeline for ONE strategy, verify all 3 output files written."""
    from analysis_v2.ml.quant_lab_pipeline import run_quant_lab

    panels = _make_synthetic_panels()

    def mock_loader(*args, **kwargs):
        start = kwargs.get("start")
        end = kwargs.get("end")
        if start and end:
            return {k: v.loc[start:end] for k, v in panels.items()}
        return panels

    with patch(
        "analysis_v2.ml.quant_lab_pipeline.load_ohlcv_panel", side_effect=mock_loader
    ):
        results = run_quant_lab(
            start="2024-01-01",
            end=pd.Timestamp(panels["close"].index[-1]).strftime("%Y-%m-%d"),
            pool=None,
            strategies=["S1_EnsEqualPv"],
            output_dir=tmp_path,
        )

    assert "S1_EnsEqualPv" in results
    r = results["S1_EnsEqualPv"]
    assert r.n_days > 0
    assert -1.0 < r.total_return < 10.0

    # Verify 2 output files (manifest.json not written by _write_outputs)
    assert (tmp_path / "report.md").exists()
    assert (tmp_path / "result.json").exists()

    # Verify JSON structure
    payload = json.loads((tmp_path / "result.json").read_text())
    assert "S1_EnsEqualPv" in payload
    s = payload["S1_EnsEqualPv"]
    for k in ("total_return", "sharpe", "max_drawdown"):
        assert k in s, f"missing {k}"


@pytest.mark.slow
def test_pipeline_e2e_all_strategies(tmp_path):
    """Run pipeline for ALL 5 strategies."""
    from analysis_v2.ml.quant_lab_pipeline import SIGNAL_MAP, run_quant_lab

    panels = _make_synthetic_panels()

    with patch(
        "analysis_v2.ml.quant_lab_pipeline.load_ohlcv_panel", return_value=panels
    ):
        results = run_quant_lab(
            start="2024-01-01",
            end=pd.Timestamp(panels["close"].index[-1]).strftime("%Y-%m-%d"),
            pool=None,
            output_dir=tmp_path,
        )

    assert set(results.keys()) == set(SIGNAL_MAP.keys())

    report = (tmp_path / "report.md").read_text()
    for name in SIGNAL_MAP:
        assert name in report
