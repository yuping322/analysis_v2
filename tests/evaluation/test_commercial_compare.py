"""Regression cases for file-based callers after migration to the panel engine."""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.evaluation.pipeline.commercial_compare import (
    compute_batch_factors,
    get_all_symbols,
    get_parquet_files,
    run_compute_and_compare,
)


def test_historical_panel_cutoff_and_cross_section(tmp_path, monkeypatch):
    monkeypatch.setenv("ANALYSIS_STOCK_DAILY_DIR", str(tmp_path))
    dates = pd.bdate_range("2024-01-01", periods=6)
    for i, d in enumerate(dates):
        folder = tmp_path / f"date={d.date()}"
        folder.mkdir()
        close = [10.0 + i, 22.0, 1000.0]
        frame = pd.DataFrame(
            {
                "symbol": ["000001", "600001", "000001"],
                "adjust": ["hfq", "hfq", "none"],
                "open": close,
                "close": close,
                "high": close,
                "low": close,
                "amount": [100.0] * 3,
                "volume": [10.0] * 3,
                "date": d,
            }
        )
        frame.to_parquet(folder / "part.parquet", index=False)
    day = "2024-01-05"
    files = get_parquet_files("2024-01-01", "2024-01-08")
    assert len(files) == 6
    assert get_all_symbols(files, day) == ["000001", "600001"]
    report = compute_batch_factors(files, day, symbols_per_batch=1, n_workers=2)
    panel = report["factors"]
    assert len(panel) == 10
    assert pd.to_datetime(panel["date"]).max() == pd.Timestamp(day)
    assert report["symbols"] == 2
    (tmp_path / f"{day}.csv").write_text(
        "code,comm_ma_5,absent\n000001,12,7\n600001,99,5\n"
    )
    result = run_compute_and_compare(
        day, "2024-01-01", 2, 1, str(tmp_path), True, True, str(tmp_path)
    )
    metrics = result["metrics"]
    assert metrics["match"] == metrics["diff"] == 1
    assert metrics["comm_only"] == 2
    assert metrics["match_rate"] == 25.0
    stored = pd.read_parquet(tmp_path / "factors" / "2024" / f"factors_{day}.parquet")
    pd.testing.assert_frame_equal(panel, stored)


def test_empty_session_and_invalid_parameters():
    assert compute_batch_factors([], "2024-01-01")["factors"].empty
    with pytest.raises(ValueError, match="lookback_start"):
        get_parquet_files("2025-03-01", "2025-02-28")
    with pytest.raises(ValueError, match="worker count"):
        compute_batch_factors([], "2024-01-01", n_workers=0)


def test_panel_export_preserves_previous_result_on_bad_keys(tmp_path):
    from analysis_v2.core.store.manager import StoreManager

    panel = pd.DataFrame(
        {"date": [pd.Timestamp("2024-01-08")], "symbol": ["000001"], "ma_5": [8.0]}
    )
    path = tmp_path / "panel.parquet"
    StoreManager.export_panel(path, panel, table="commercial_factors")
    with pytest.raises(ValueError, match="duplicate"):
        StoreManager.export_panel(
            path, pd.concat([panel, panel]), table="commercial_factors"
        )
    pd.testing.assert_frame_equal(pd.read_parquet(path), panel)
