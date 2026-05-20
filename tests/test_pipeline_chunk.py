"""Phase 1 分块 vs 全量加载写入结果一致性（尾部日期对齐比较）"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factor_batch.pipeline import _phase1_batch
from analysis_v2.factor_batch.types import BatchConfig, BatchResult


def _make_master_panel(n_bdays: int = 120) -> pd.DataFrame:
    dts = pd.bdate_range("2024-01-02", periods=n_bdays)
    rows: list[dict] = []
    for i, d in enumerate(dts):
        for sym in ("000001.SZ", "600000.SH"):
            base = 10.0 + 0.01 * i + (0.5 if "600000" in sym else 0.0)
            rows.append({
                "date": d,
                "symbol": sym,
                "open": base,
                "high": base + 0.2,
                "low": base - 0.2,
                "close": base,
                "volume": 1e6,
                "amount": 1e7,
            })
    return pd.DataFrame(rows)


@pytest.mark.parametrize("chunk_days", [12, 25])
def test_chunk_phase1_aligns_with_full_on_tail_dates(tmp_path, chunk_days: int):
    master = _make_master_panel(120)
    all_str = [pd.Timestamp(x).strftime("%Y-%m-%d") for x in master["date"].unique()]
    all_str.sort()
    dates = all_str[45:90]
    assert len(dates) > 20

    def fake_load(_data_dir, symbols, start, end, _adjust, _config=None):
        s0, e0 = pd.Timestamp(start), pd.Timestamp(end)
        m = master[(master["date"] >= s0) & (master["date"] <= e0)]
        return m[m["symbol"].isin(symbols)].copy()

    out_full = tmp_path / "full"
    out_chunk = tmp_path / "chunk"
    out_full.mkdir()
    out_chunk.mkdir()

    base_kw = dict(
        symbols=["000001.SZ", "600000.SH"],
        start_date=dates[0],
        end_date=dates[-1],
        factors=["ma_5"],
        data_dir="/fake/market",
        force=True,
        lookback_days=10,
    )

    cfg_full = BatchConfig(**base_kw, output_dir=str(out_full), chunk_days=0)
    cfg_chunk = BatchConfig(**base_kw, output_dir=str(out_chunk), chunk_days=chunk_days)

    with patch(
        "analysis_v2.factor_batch.pipeline._load_ohlcv_panel", side_effect=fake_load
    ):
        r1, r2 = BatchResult(), BatchResult()
        done1, done2 = set(), set()
        _phase1_batch(
            cfg_full,
            ["ma_5"],
            dates,
            r1,
            "/fake/market",
            str(out_full),
            done1,
        )
        _phase1_batch(
            cfg_chunk,
            ["ma_5"],
            dates,
            r2,
            "/fake/market",
            str(out_chunk),
            done2,
        )

    compare_from = 15
    for d in dates[compare_from:]:
        y = d[:4]
        p1 = out_full / y / d / "factors.parquet"
        p2 = out_chunk / y / d / "factors.parquet"
        assert p1.is_file(), d
        assert p2.is_file(), d
        df1 = pd.read_parquet(p1).sort_values("symbol").reset_index(drop=True)
        df2 = pd.read_parquet(p2).sort_values("symbol").reset_index(drop=True)
        pd.testing.assert_frame_equal(df1, df2, check_dtype=False)


def test_single_date_chunk_uses_calendar_lookback_and_ma5(tmp_path) -> None:
    """单日 + chunk_days=100：load_start 须早于目标日，且 ma_5 在目标日有值。"""
    from analysis_v2.factor_batch.pipeline import (
        _phase1_ohlcv_load_start,
    )

    master = _make_master_panel(80)
    target = "2024-03-15"
    assert target in [pd.Timestamp(x).strftime("%Y-%m-%d") for x in master["date"]]

    load_calls: list[tuple[str, str]] = []

    def fake_load(_data_dir, symbols, start, end, _adjust, _config=None):
        load_calls.append((start, end))
        s0, e0 = pd.Timestamp(start), pd.Timestamp(end)
        m = master[(master["date"] >= s0) & (master["date"] <= e0)]
        return m[m["symbol"].isin(symbols)].copy()

    out_dir = tmp_path / "single_chunk"
    out_dir.mkdir()
    cfg = BatchConfig(
        symbols=["000001.SZ", "600000.SH"],
        start_date=target,
        end_date=target,
        factors=["ma_5"],
        data_dir="/fake/market",
        output_dir=str(out_dir),
        force=True,
        lookback_days=20,
        chunk_days=100,
    )
    start_idx = _phase1_ohlcv_load_start([target], 0, cfg.lookback_days)
    assert start_idx < target

    with patch(
        "analysis_v2.factor_batch.pipeline._load_ohlcv_panel", side_effect=fake_load
    ):
        result = BatchResult()
        _phase1_batch(
            cfg,
            ["ma_5"],
            [target],
            result,
            "/fake/market",
            str(out_dir),
            set(),
        )

    assert load_calls
    assert load_calls[0][0] < target
    y = target[:4]
    pq = out_dir / y / target / "factors.parquet"
    assert pq.is_file()
    df = pd.read_parquet(pq)
    assert "ma_5" in df.columns
    assert df["ma_5"].notna().any()


def test_compute_batch_factors_reports_eval_group_errors() -> None:
    """组内 evaluate 失败应进入 errors（eval_group:）。"""
    from analysis_v2.factor_batch.batch_engine import compute_batch_factors
    from analysis_v2.factors.base import Factor, FactorRegistry
    from analysis_v2.factors.context import DataContext

    class _AlwaysFail(Factor):
        name = "__test_always_fail_phase1"
        category = "technical"
        inputs = {"close": ("ohlcv", "close", "qfq")}

        def evaluate(self, ctx: DataContext) -> np.ndarray:
            raise RuntimeError("intentional batch eval failure")

    FactorRegistry.register("__test_always_fail_phase1", _AlwaysFail())
    try:
        daily = _make_master_panel(30)
        daily["symbol"] = daily["symbol"].str.lower()
        _, errs = compute_batch_factors(daily, ["__test_always_fail_phase1"])
        assert any(k.startswith("eval_group:") for k, _ in errs)
    finally:
        from analysis_v2.factor_batch.batch_engine import _invalidate_auto_groups_cache

        with FactorRegistry._lock:
            FactorRegistry._FactorRegistry__factors.pop(  # noqa: SLF001
                "__test_always_fail_phase1",
                None,
            )
        _invalidate_auto_groups_cache()
