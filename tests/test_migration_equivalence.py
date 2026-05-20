"""迁移后因子的等价性校验（§12）：L1 compute vs compute_batch，L2 evaluate vs batch。"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factor_batch.batch_engine import compute_batch_factors
from analysis_v2.factor_batch.data_cube import DataCubeRegistry
from analysis_v2.factors import FactorRegistry
from analysis_v2.factors.context import DataContext
from analysis_v2.factors.migration_scope import (
    EXCLUDED_CATEGORIES,
    FactorScopeEntry,
    iter_implemented_factors,
    iter_smoke_factors,
    l2_panel_eligible_factors,
)
from analysis_v2.factors.momentum import CCI20Factor

from tests.conftest_migration import repopulate_factor_registry_after_contract_clear  # noqa: F401
from analysis_v2.factors.migration_mocks import (
    batch_series_for_symbol,
    make_migration_mock_data_source,
    series_diff_stats,
)
from tests.test_compute_batch_eval_equivalence import _two_symbol_panel


@pytest.fixture(autouse=True)
def _registry(repopulate_factor_registry_after_contract_clear):  # noqa: ANN001
    return None


def _l1_smoke_cases() -> list[FactorScopeEntry]:
    return iter_smoke_factors()


def _l1_full_cases() -> list[FactorScopeEntry]:
    return iter_implemented_factors()


def _compute_vs_batch(
    entry: FactorScopeEntry,
    *,
    sym: str = "000001.SZ",
    end_date: str = "2024-03-15",
    count: int = 120,
) -> tuple[float, int]:
    if entry.skip_reason:
        pytest.skip(entry.skip_reason)

    if entry.name == "cci_20":
        fac = CCI20Factor()
    else:
        fac = FactorRegistry.get(entry.name)

    mock = make_migration_mock_data_source(entry.input_tier, symbols=[sym])
    fetch_count = count
    if entry.input_tier == "gs_quant":
        fetch_count = max(count, 280)
    batch_count = fetch_count
    batch_kwargs: dict[str, object] = {"count": batch_count}
    if entry.input_tier in ("financial", "valuation", "mixed"):
        dates = pd.date_range(end=end_date, periods=batch_count, freq="B")
        batch_kwargs["start_date"] = str(dates[0].date())

    compute_count = fetch_count if entry.input_tier == "gs_quant" else count

    with patch.object(DataSourceContext, "get_data_source", return_value=mock):
        single = fac.compute(sym, end_date=end_date, count=compute_count)
        batch = fac.compute_batch([sym], end_date=end_date, **batch_kwargs)

    batch_col = batch_series_for_symbol(batch, sym, fac)

    if entry.input_tier == "industry":
        sv = float(single.iloc[-1])
        bv = float(batch_col.iloc[-1])
        return abs(sv - bv), 1

    n, mx, _ = series_diff_stats(single, batch_col)
    assert n > 0, f"{entry.name}: no overlapping finite points"
    return mx, n


@pytest.mark.migration
@pytest.mark.migration_ohlcv
@pytest.mark.parametrize("entry", _l1_smoke_cases(), ids=lambda e: e.name)
def test_l1_compute_matches_compute_batch_smoke(entry: FactorScopeEntry) -> None:
    """冒烟：单股与批量路径全序列（或行业标量）对齐。"""
    mx, _ = _compute_vs_batch(entry)
    assert mx < entry.threshold, (
        f"{entry.name}: max_diff={mx:.2e} > {entry.threshold:.1e}"
    )


@pytest.mark.slow
@pytest.mark.migration
@pytest.mark.parametrize("entry", _l1_full_cases(), ids=lambda e: e.name)
def test_l1_compute_matches_compute_batch_full(entry: FactorScopeEntry) -> None:
    """全量已实现因子：compute vs compute_batch。"""
    mx, _ = _compute_vs_batch(entry)
    assert mx < entry.threshold, (
        f"{entry.name}: max_diff={mx:.2e} > {entry.threshold:.1e}"
    )


@pytest.mark.slow
@pytest.mark.parametrize("factor_name", l2_panel_eligible_factors()[:80])
def test_l2_evaluate_matches_compute_batch_factors(factor_name: str) -> None:
    """Phase1 面板：``evaluate`` 与 ``compute_batch_factors`` 同名列对齐（抽样 80）。"""
    daily = _two_symbol_panel()
    fac = FactorRegistry.get(factor_name)
    ctx = DataContext.from_df(
        daily, fac.batch_input_map(), mode="batch", symbol_col="symbol"
    )
    ev = np.asarray(fac.evaluate(ctx), dtype=np.float64)
    out, errs = compute_batch_factors(daily, [factor_name])
    assert not errs, errs
    assert factor_name in out.columns
    np.testing.assert_allclose(
        ev,
        out[factor_name].to_numpy(dtype=np.float64),
        rtol=1e-5,
        atol=1e-5,
        err_msg=factor_name,
    )


def test_ohlcv_compute_batch_prefers_registered_data_cube() -> None:
    """提供 start/end 且注册 OHLCV 立方体时，不再逐票请求数据源。"""
    from analysis_v2.factors.technical import MA5Factor

    DataCubeRegistry.clear()
    try:
        dates = pd.date_range("2024-01-02", periods=20, freq="B")
        sym = "000001.SZ"
        rows: list[dict[str, object]] = []
        for d in dates:
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": 10.0,
                    "high": 11.0,
                    "low": 9.0,
                    "close": float(10 + len(rows) * 0.1),
                    "volume": 1e6,
                    "amount": 1e7,
                }
            )
        cube = pd.DataFrame(rows)
        start = str(dates[0].date())
        end = str(dates[-1].date())
        key = DataCubeRegistry.build_key("ohlcv", start, end, "qfq")
        DataCubeRegistry.register(key, cube)

        mock_ds = make_migration_mock_data_source("ohlcv")
        fac = MA5Factor()
        with patch.object(DataSourceContext, "get_data_source", return_value=mock_ds):
            out = fac.compute_batch(
                [sym], end_date=end, start_date=start, count=len(dates)
            )

        mock_ds.get_stock_daily.assert_not_called()
        assert sym in out.columns
        assert out[sym].notna().any()
    finally:
        DataCubeRegistry.clear()


def test_ma5_evaluate_matches_ma_ema_engine_group() -> None:
    """向量化引擎组 ma_ema 与 MA5 ``evaluate`` 在同一面板上对齐。"""
    from analysis_v2.factor_batch.batch_vector_engine import get_engine_batch_groups

    daily = _two_symbol_panel()
    fn, avail = get_engine_batch_groups()["ma_ema"]
    assert "ma_5" in avail
    gdf = fn(daily)
    ma5 = FactorRegistry.get("ma_5")
    ctx = DataContext.from_df(daily, ma5.batch_input_map(), mode="batch")
    row = ma5.evaluate(ctx)
    np.testing.assert_allclose(
        np.asarray(row, dtype=np.float64),
        np.asarray(gdf["ma_5"].values, dtype=np.float64),
        rtol=1e-5,
        atol=1e-5,
    )


def test_financial_cube_stub_compute_matches_batch_tail() -> None:
    """mock 季报 + OHLCV 日历：``compute`` 与 ``compute_batch`` 末点对齐。"""
    from analysis_v2.factors.base import Factor

    class _CubeRev(Factor):
        name = "__test_rev"
        category = "financial"
        description = "unit test cube passthrough"
        inputs = {
            "rev": ("financial", "income_total_revenue", "quarterly"),
            "close": ("ohlcv", "close", "qfq"),
        }

        def evaluate(self, ctx):
            return ctx["rev"]

    fac = _CubeRev()
    dates = pd.date_range("2024-06-03", periods=25, freq="B")
    sym = "000001.SZ"
    mock_ds = make_migration_mock_data_source("financial", symbols=[sym])

    end_date = str(dates[-1].date())
    start_date = str(dates[0].date())

    with patch.object(DataSourceContext, "get_data_source", return_value=mock_ds):
        single = fac.compute(sym, end_date=end_date, count=12)
        batch = fac.compute_batch(
            [sym],
            end_date=end_date,
            start_date=start_date,
            count=len(dates),
        )

    assert sym in batch.columns
    bv = batch[sym].dropna().astype(float).iloc[-1]
    sv = float(single.dropna().iloc[-1])
    assert abs(float(bv) - sv) < 1e-3


def test_valuation_compute_batch_prefers_registered_data_cube() -> None:
    """注册估值立方体时批量路径不重复请求 ``get_valuation``。"""
    DataCubeRegistry.clear()
    try:
        dates = pd.date_range("2024-01-02", periods=18, freq="B")
        sym = "000001.SZ"
        rows = []
        for d in dates:
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "market_cap": float(300 + len(rows)),
                    "pe_ratio": 15.0,
                }
            )
        cube = pd.DataFrame(rows)
        start = str(dates[0].date())
        end = str(dates[-1].date())
        key = DataCubeRegistry.build_key("valuation", start, end, "")
        DataCubeRegistry.register(key, cube)

        mock_ds = make_migration_mock_data_source("valuation")
        fac = FactorRegistry.get("market_cap")
        with patch.object(DataSourceContext, "get_data_source", return_value=mock_ds):
            out = fac.compute_batch(
                [sym], end_date=end, start_date=start, count=len(dates)
            )

        mock_ds.get_valuation.assert_not_called()
        assert sym in out.columns
        assert out[sym].notna().any()
    finally:
        DataCubeRegistry.clear()


# ── golden snapshot 对账 ──────────────────────────────────────────────


def _golden_cases() -> list[str]:
    """返回已存在 golden snapshot 的因子名。"""
    import os

    golden_dir = os.path.join(os.path.dirname(__file__), "golden")
    if not os.path.isdir(golden_dir):
        return []
    names: list[str] = []
    for f in sorted(os.listdir(golden_dir)):
        if f.endswith(".npy"):
            names.append(f[:-4])
    return names


@pytest.mark.slow
@pytest.mark.migration
@pytest.mark.parametrize("factor_name", _golden_cases())
def test_golden_snapshot_matches_compute(factor_name: str) -> None:
    """已生成 golden snapshot 的因子：当前 compute 输出与快照一致。"""
    import os

    golden_dir = os.path.join(os.path.dirname(__file__), "golden")
    npy_path = os.path.join(golden_dir, f"{factor_name}.npy")
    golden = np.load(npy_path)

    entry = None
    for e in iter_implemented_factors():
        if e.name == factor_name:
            entry = e
            break
    if entry is None or entry.skip_reason:
        pytest.skip("factor excluded from implemented scope")

    fac = FactorRegistry.get(factor_name)
    mock = make_migration_mock_data_source(entry.input_tier, symbols=["000001.SZ"])
    count = max(120, 280) if entry.input_tier == "gs_quant" else 100

    with patch.object(DataSourceContext, "get_data_source", return_value=mock):
        single = fac.compute("000001.SZ", end_date="2024-03-15", count=count)

    values = single.dropna().to_numpy(dtype=np.float64)
    min_len = min(len(values), len(golden))
    diff = np.abs(values[:min_len] - golden[:min_len])
    mx = float(np.max(diff))

    assert mx < entry.threshold, (
        f"{factor_name}: golden diff={mx:.2e} > thr={entry.threshold:.1e}"
    )


@pytest.mark.migration
def test_golden_directory_has_snapshots() -> None:
    """确保 golden/ 目录至少存在冒烟因子的快照。"""
    import os

    golden_dir = os.path.join(os.path.dirname(__file__), "golden")
    if not os.path.isdir(golden_dir):
        pytest.skip("golden/ directory not found (run generate_golden_snapshots.py first)")
    npy_files = [f for f in os.listdir(golden_dir) if f.endswith(".npy")]
    smoke_names = {e.name for e in iter_smoke_factors() if not e.skip_reason}
    missing = smoke_names - set(f[:-4] for f in npy_files)
    assert not missing, (
        f"Missing golden snapshots for smoke factors: {missing}\n"
        f"Run: python scripts/debug/generate_golden_snapshots.py --smoke"
    )


@pytest.mark.migration
def test_excluded_categories_inventory() -> None:
    """EXCLUDED_CATEGORIES 审计：确保死类别已清理且记录在案。"""
    dead_categories = {
        "style_quality", "style_growth", "news_sentiment", "qlib_alpha",
        "alpha", "analyst", "commercial", "risk", "trend_efficiency",
        "volume_extended",
    }
    remaining = {c for c in dead_categories if c in EXCLUDED_CATEGORIES}
    assert not remaining, (
        f"Dead categories still in EXCLUDED_CATEGORIES: {remaining}"
    )
    assert len(EXCLUDED_CATEGORIES) <= 20, (
        f"EXCLUDED_CATEGORIES should be ≤ 20 (was {len(EXCLUDED_CATEGORIES)})"
    )
