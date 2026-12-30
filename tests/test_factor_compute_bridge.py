"""Tests for the thin analysis_v2.factor_batch -> factor_compute bridge."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factor_batch import (
    BatchConfig,
    build_panels_from_ohlcv,
    compute_factors_with_fallback,
    compute_long_frame_with_fallback,
    is_factor_compute_available,
    partition_factors_for_bridge,
)


def _sample_panels(n_days: int = 80, n_stocks: int = 6) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    cols = [f"{i:06d}.SZ" for i in range(1, n_stocks + 1)]

    def df(a: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(a, index=dates, columns=cols)

    close = 10.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, (n_days, n_stocks)), axis=0))
    open_ = close * (1.0 + rng.normal(0.0, 0.006, (n_days, n_stocks)))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.002, 0.02, (n_days, n_stocks)))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.002, 0.02, (n_days, n_stocks)))
    volume = rng.lognormal(14.0, 0.3, (n_days, n_stocks))
    amount = volume * close
    mcap = close * 1e9
    pb = rng.uniform(1.5, 5.0, (n_days, n_stocks))

    return {
        "daily.open": df(open_),
        "daily.high": df(high),
        "daily.low": df(low),
        "daily.close": df(close),
        "daily.volume": df(volume),
        "daily.amount": df(amount),
        "daily.turnover_rate": df(rng.uniform(0.01, 0.06, (n_days, n_stocks))),
        "valuation.market_cap": df(mcap),
        "valuation.pb_ratio": df(pb),
        "fundamental.net_profit": df(rng.uniform(2e8, 8e8, (n_days, n_stocks))),
        "fundamental.total_assets": df(rng.uniform(8e9, 2e10, (n_days, n_stocks))),
    }


def _sample_long_ohlcv(
    n_days: int = 80,
    n_stocks: int = 6,
    *,
    alt_columns: bool = False,
    include_optional: bool = True,
) -> pd.DataFrame:
    panels = _sample_panels(n_days=n_days, n_stocks=n_stocks)
    date_col = "trade_date" if alt_columns else "date"
    sym_col = "ts_code" if alt_columns else "symbol"
    vol_col = "vol" if alt_columns else "volume"

    rows: list[dict[str, object]] = []
    dates = panels["daily.close"].index
    symbols = panels["daily.close"].columns
    pre_close = panels["daily.close"].shift(1).bfill()

    for dt in dates:
        for sym in symbols:
            rec: dict[str, object] = {
                date_col: dt.strftime("%Y-%m-%d"),
                sym_col: sym,
                "open": float(panels["daily.open"].loc[dt, sym]),
                "high": float(panels["daily.high"].loc[dt, sym]),
                "low": float(panels["daily.low"].loc[dt, sym]),
                "close": float(panels["daily.close"].loc[dt, sym]),
                vol_col: float(panels["daily.volume"].loc[dt, sym]),
                "amount": float(panels["daily.amount"].loc[dt, sym]),
            }
            if include_optional:
                rec["pre_close"] = float(pre_close.loc[dt, sym])
                rec["turnover_rate"] = float(panels["daily.turnover_rate"].loc[dt, sym])
            rows.append(rec)
    return pd.DataFrame(rows)


def test_batch_config_bridge_defaults() -> None:
    cfg = BatchConfig(start_date="2025-01-02", end_date="2025-01-31")
    assert cfg.use_factor_compute is True
    assert cfg.rank_ema_span is None

    cfg_custom = BatchConfig(
        start_date="2025-01-02",
        end_date="2025-01-31",
        use_factor_compute=False,
        rank_ema_span=20,
    )
    assert cfg_custom.use_factor_compute is False
    assert cfg_custom.rank_ema_span == 20


def test_build_panels_from_ohlcv_standard_and_alt_columns() -> None:
    ohlcv_std = _sample_long_ohlcv(n_days=15, n_stocks=4, alt_columns=False, include_optional=True)
    panels_std = build_panels_from_ohlcv(ohlcv_std)

    expected_keys = {
        "daily.open",
        "daily.high",
        "daily.low",
        "daily.close",
        "daily.volume",
        "daily.amount",
        "daily.pre_close",
        "daily.turnover_rate",
    }
    assert set(panels_std.keys()) == expected_keys
    for panel in panels_std.values():
        assert panel.shape == (15, 4)
        assert isinstance(panel.index, pd.DatetimeIndex)
        assert list(panel.columns) == ["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ"]

    ohlcv_alt = _sample_long_ohlcv(n_days=15, n_stocks=4, alt_columns=True, include_optional=False)
    panels_alt = build_panels_from_ohlcv(ohlcv_alt)
    assert set(panels_alt.keys()) == {
        "daily.open",
        "daily.high",
        "daily.low",
        "daily.close",
        "daily.volume",
        "daily.amount",
    }
    np.testing.assert_allclose(
        panels_std["daily.volume"].to_numpy(),
        panels_alt["daily.volume"].to_numpy(),
        atol=1e-12,
    )

    assert build_panels_from_ohlcv(pd.DataFrame()) == {}


@pytest.mark.skipif(not is_factor_compute_available(), reason="factor_compute not installed")
def test_bridge_routes_pure_and_falls_back_for_legacy() -> None:
    panels = _sample_panels()
    requested = [
        "alpha191_001",          # Batch 2A pure
        "roe_ttm",               # Batch 2B pure
        "chip_cyqk_c",           # Batch 1 pure
        "custom_legacy_only_x",  # Unknown -> legacy fallback
    ]
    routed, fallback = partition_factors_for_bridge(requested)
    assert set(routed) == {"alpha191_001", "roe_ttm", "chip_cyqk_c"}
    assert fallback == ["custom_legacy_only_x"]

    legacy_called: list[str] = []

    def fake_legacy(names):
        legacy_called.extend(names)
        return dict.fromkeys(names, panels["daily.close"] * 0.0 + 42.0)

    res, stats = compute_factors_with_fallback(
        requested,
        panels=panels,
        legacy_compute=fake_legacy,
    )
    assert stats.routed_count == 3
    assert stats.fallback_count == 1
    assert legacy_called == ["custom_legacy_only_x"]
    for name in requested:
        assert name in res
        assert res[name].shape == panels["daily.close"].shape
        assert np.isfinite(res[name].to_numpy(dtype=float)).any()


@pytest.mark.skipif(not is_factor_compute_available(), reason="factor_compute not installed")
def test_compute_long_frame_with_fallback_routes_pure_and_handles_missing_inputs() -> None:
    ohlcv = _sample_long_ohlcv(n_days=80, n_stocks=6, include_optional=True)
    close_panel = build_panels_from_ohlcv(ohlcv)["daily.close"]

    requested = [
        "alpha191_001",          # pure OHLCV -> routed
        "chip_cyqk_c",           # pure OHLCV + turnover_rate -> routed
        "roe_ttm",               # pure financial, missing fundamental/valuation -> KeyError fallback
        "custom_legacy_only_x",  # unknown -> legacy fallback
    ]
    legacy_called: list[str] = []

    def fake_legacy(names):
        legacy_called.extend(names)
        return dict.fromkeys(names, close_panel * 0.0 + 99.0)

    res, stats = compute_long_frame_with_fallback(
        requested,
        ohlcv,
        legacy_compute=fake_legacy,
        use_factor_compute=True,
    )
    assert set(stats.routed_names) == {"alpha191_001", "chip_cyqk_c"}
    assert set(stats.fallback_names) == {"roe_ttm", "custom_legacy_only_x"}
    assert set(legacy_called) == {"roe_ttm", "custom_legacy_only_x"}
    for name in requested:
        assert name in res
        assert res[name].shape == close_panel.shape
        assert np.isfinite(res[name].to_numpy(dtype=float)).any()


@pytest.mark.skipif(not is_factor_compute_available(), reason="factor_compute not installed")
def test_compute_long_frame_with_fallback_disabled_routes_100_percent_legacy() -> None:
    ohlcv = _sample_long_ohlcv(n_days=40, n_stocks=5)
    close_panel = build_panels_from_ohlcv(ohlcv)["daily.close"]

    requested = ["alpha191_001", "chip_cyqk_c", "custom_legacy_only_x"]
    legacy_called: list[str] = []

    def fake_legacy(names):
        legacy_called.extend(names)
        return dict.fromkeys(names, close_panel * 0.0 + 7.0)

    res, stats = compute_long_frame_with_fallback(
        requested,
        ohlcv,
        legacy_compute=fake_legacy,
        use_factor_compute=False,
    )
    assert stats.routed_count == 0
    assert stats.routed_names == ()
    assert stats.fallback_count == len(requested)
    assert list(stats.fallback_names) == requested
    assert legacy_called == requested
    for name in requested:
        assert name in res
        np.testing.assert_allclose(res[name].to_numpy(dtype=float), 7.0)


@pytest.mark.skipif(not is_factor_compute_available(), reason="factor_compute not installed")
def test_bridge_causal_rank_ema_option_is_pit_invariant() -> None:
    panels_full = _sample_panels(n_days=90, n_stocks=8)
    cut = 70
    panels_trunc = {k: v.iloc[:cut] for k, v in panels_full.items()}

    res_full, _ = compute_factors_with_fallback(["alpha191_001"], panels=panels_full, rank_ema_span=20)
    res_trunc, _ = compute_factors_with_fallback(["alpha191_001"], panels=panels_trunc, rank_ema_span=20)

    np.testing.assert_allclose(
        res_full["alpha191_001"].iloc[:cut].to_numpy(dtype=float),
        res_trunc["alpha191_001"].to_numpy(dtype=float),
        equal_nan=True,
        atol=1e-12,
    )


@pytest.mark.skipif(not is_factor_compute_available(), reason="factor_compute not installed")
def test_compute_long_frame_causal_rank_ema_is_pit_invariant() -> None:
    ohlcv_full = _sample_long_ohlcv(n_days=90, n_stocks=8)
    unique_dates = sorted(ohlcv_full["date"].unique())
    cut = 70
    cutoff_date = unique_dates[cut - 1]
    ohlcv_trunc = ohlcv_full[ohlcv_full["date"] <= cutoff_date].copy()

    res_full, _ = compute_long_frame_with_fallback(
        ["alpha191_001"], ohlcv_full, rank_ema_span=20
    )
    res_trunc, _ = compute_long_frame_with_fallback(
        ["alpha191_001"], ohlcv_trunc, rank_ema_span=20
    )

    np.testing.assert_allclose(
        res_full["alpha191_001"].iloc[:cut].to_numpy(dtype=float),
        res_trunc["alpha191_001"].to_numpy(dtype=float),
        equal_nan=True,
        atol=1e-12,
    )
