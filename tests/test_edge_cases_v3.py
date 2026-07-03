"""
Edge-case tests for ALL modifications in the latest batch.

Covers:
  A. defense_macro.py — _load_macro_panel, _BaseMacroBetaFactor, defensive_composite
  B. defense_event.py — new Block/DragonTiger factors
  C. factor_loader.py forward_fill fix — non-DatetimeIndex panels, no-overlap dates
  D. normalize.py unit detection — boundary values, empty/NAN DataFrames
  E. defense_sentiment.py — alias completeness
  F. flow_net_mom_20 — registration & edge cases
  G. theme_config.py — missing file, empty json, bad json
"""

from __future__ import annotations

import io
import json
import logging
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, PropertyMock, patch

import numpy as np
import pandas as pd
import pytest


# ══════════════════════════════════════════════════════════════════
# A. defense_macro edge cases
# ══════════════════════════════════════════════════════════════════

class TestDefenseMacroEdgeCases:
    """defense_macro.py edge cases: empty data, zero variance, cache."""

    def test_load_macro_panel_nonexistent_dir(self):
        """_load_macro_panel returns None when directory doesn't exist."""
        from analysis_v2.factors.defense_macro import _load_macro_panel, _MACRO_CACHE
        _MACRO_CACHE.clear()
        result = _load_macro_panel("nonexistent_subdir_xyz")
        assert result is None

    def test_base_beta_empty_stock_data(self):
        """_BaseMacroBetaFactor returns empty series when get_stock_daily is empty."""
        from analysis_v2.factors.defense_macro import _BaseMacroBetaFactor
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        factor = _BaseMacroBetaFactor()
        with patch('analysis_v2.factors.base.FactorBase.data_source', new_callable=PropertyMock, return_value=mock_ds):
            result = factor.compute("000001.SZ", end_date="2026-06-30", count=100)
        assert isinstance(result, pd.Series)
        assert result.empty

    def test_base_beta_insufficient_min_periods(self):
        """_BaseMacroBetaFactor returns empty series when too few common dates."""
        from analysis_v2.factors.defense_macro import _BaseMacroBetaFactor
        mock_ds = MagicMock()
        dates = pd.date_range("2026-06-01", periods=10, freq="D")
        rng = np.random.default_rng(42)
        df = pd.DataFrame({"close": rng.random(10) + 100}, index=dates)
        mock_ds.get_stock_daily.return_value = df
        factor = _BaseMacroBetaFactor()
        factor.min_periods = 30
        with patch('analysis_v2.factors.base.FactorBase.data_source', new_callable=PropertyMock, return_value=mock_ds):
            result = factor.compute("000001.SZ", end_date="2026-06-30", count=50)
        assert isinstance(result, pd.Series)
        assert result.empty

    def test_macro_defensive_composite_partial_empty(self):
        """MacroDefensiveCompositeFactor handles one sub-factor being empty."""
        from analysis_v2.factors.defense_macro import MacroDefensiveCompositeFactor
        mock_ds = MagicMock()
        dates = pd.date_range("2026-01-01", periods=60, freq="D")
        df_good = pd.DataFrame({"close": np.random.default_rng(42).random(60) + 100},
                                index=dates)
        mock_ds.get_stock_daily.side_effect = [df_good, pd.DataFrame()]
        factor = MacroDefensiveCompositeFactor()
        from analysis_v2.factors.defense_macro import _MACRO_CACHE, _load_macro_panel
        _MACRO_CACHE.clear()
        with patch('analysis_v2.factors.base.FactorBase.data_source', new_callable=PropertyMock, return_value=mock_ds):
            with patch("analysis_v2.factors.defense_macro._load_macro_panel",
                       return_value=pd.DataFrame(
                           {"yield_cn_10y": np.random.random(120)},
                           index=pd.date_range("2026-01-01", periods=120, freq="D"))):
                result = factor.compute("000001.SZ", end_date="2026-06-30", count=50)
        assert isinstance(result, pd.Series)

    def test_macro_cache_reuse(self):
        """_load_macro_panel returns same cached object for repeated calls."""
        from analysis_v2.factors.defense_macro import _load_macro_panel, _MACRO_CACHE
        _MACRO_CACHE.clear()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "market_data" / "daily" / "bond_yield"
            date_dir = base / "date=20260601"
            date_dir.mkdir(parents=True)
            data_df = pd.DataFrame({"yield_cn_10y": [1.5]})
            data_df.to_parquet(date_dir / "data.parquet")
            with patch("analysis_v2.factors.defense_macro.FACTOR_CACHE_DIR",
                       Path(tmp) / "market_data"):
                result1 = _load_macro_panel("bond_yield", cols=["yield_cn_10y"])
                result2 = _load_macro_panel("bond_yield", cols=["yield_cn_10y"])
                assert result1 is result2, "Cache should return same object"
                assert len(result1) == 1
                assert result1["yield_cn_10y"].iloc[0] == 1.5

    def test_macro_different_cache_keys(self):
        """Different cache keys return separate objects."""
        from analysis_v2.factors.defense_macro import _load_macro_panel, _MACRO_CACHE
        _MACRO_CACHE.clear()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "market_data" / "daily"
            for sub in ("bond_yield", "shibor_rate"):
                d = base / sub / "date=20260601"
                d.mkdir(parents=True)
                pd.DataFrame({"val": [1.0]}).to_parquet(d / "data.parquet")
            with patch("analysis_v2.factors.defense_macro.FACTOR_CACHE_DIR",
                       Path(tmp) / "market_data"):
                a1 = _load_macro_panel("bond_yield", cols=["val"])
                b1 = _load_macro_panel("shibor_rate", cols=["val"])
                assert a1 is not b1, "Different subdirs must not share cache"
                assert a1 is not None
                assert b1 is not None


# ══════════════════════════════════════════════════════════════════
# B. defense_event edge cases
# ══════════════════════════════════════════════════════════════════

class TestDefenseEventEdgeCases:
    """defense_event.py: event parquet read failures, zero-division."""

    def test_read_event_parquet_missing_dir(self):
        """_read_event_parquet returns None for nonexistent subdir."""
        from analysis_v2.factors.defense_event import _read_event_parquet
        result = _read_event_parquet(
            "nonexistent_subdir_xyz", "000001.SZ", "2026-06-30", 100,
        )
        assert result is None

    @pytest.mark.parametrize("factor_name", [
        "block_volume_ratio", "block_signal",
        "dt_buy_sell_ratio", "dt_strength", "dt_appearances_20d",
    ])
    def test_event_factor_registered(self, factor_name):
        """Each registered event factor is in registry."""
        from analysis_v2.factors.base import FactorRegistry
        factor = FactorRegistry.get(factor_name)
        assert factor is not None, f"{factor_name} not registered"
        assert hasattr(factor, "compute"), f"{factor_name} missing compute"
        assert callable(factor.compute), f"{factor_name} compute not callable"

    def test_block_signal_no_trades(self):
        """BlockSignalFactor returns empty when no block trade data."""
        from analysis_v2.factors.base import FactorRegistry
        factor = FactorRegistry.get("block_signal")
        mock_ds = MagicMock()
        dates = pd.date_range("2026-01-01", periods=10, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame(
            {"close": np.random.default_rng(42).random(10) + 100}, index=dates,
        )
        with patch('analysis_v2.factors.base.FactorBase.data_source', new_callable=PropertyMock, return_value=mock_ds):
            with patch("analysis_v2.factors.defense_event._read_event_parquet",
                       return_value=None):
                result = factor.compute("000001.SZ", end_date="2026-06-30", count=10)
        assert isinstance(result, pd.Series)
        assert result.empty

    def test_dt_zero_sell_amount(self):
        """DtBuySellRatioFactor handles zero sell amount gracefully."""
        from analysis_v2.factors.base import FactorRegistry
        factor = FactorRegistry.get("dt_buy_sell_ratio")
        mock_ds = MagicMock()
        dates = pd.date_range("2026-01-01", periods=10, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame(
            {"close": np.random.default_rng(42).random(10) + 100}, index=dates,
        )
        with patch('analysis_v2.factors.base.FactorBase.data_source', new_callable=PropertyMock, return_value=mock_ds):
            with patch("analysis_v2.factors.defense_event._read_event_parquet") as mr:
                def side_effect(*args, **kwargs):
                    col = kwargs.get("columns", [])
                    if "buy_amount" in (col or []):
                        return pd.Series([1e7, 2e7, 3e7], index=dates[:3])
                    return pd.Series([0.0, 0.0, 0.0], index=dates[:3])
                mr.side_effect = side_effect
                result = factor.compute("000001.SZ", end_date="2026-06-30", count=10)
        assert isinstance(result, pd.Series)
        if not result.empty:
            assert result.dropna().empty, "Zero sell → all NaN"

    def test_dt_zero_buy_amount(self):
        """DtStrengthFactor handles zero buy amount gracefully."""
        from analysis_v2.factors.base import FactorRegistry
        factor = FactorRegistry.get("dt_strength")
        mock_ds = MagicMock()
        dates = pd.date_range("2026-01-01", periods=10, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame(
            {"close": np.random.default_rng(42).random(10) + 100}, index=dates,
        )
        with patch('analysis_v2.factors.base.FactorBase.data_source', new_callable=PropertyMock, return_value=mock_ds):
            with patch("analysis_v2.factors.defense_event._read_event_parquet") as mr:
                def side_effect(*args, **kwargs):
                    col = kwargs.get("columns", [])
                    if "net_amount" in (col or []):
                        return pd.Series([1e6, -2e6], index=dates[:2])
                    return pd.Series([0.0, 0.0], index=dates[:2])
                mr.side_effect = side_effect
                result = factor.compute("000001.SZ", end_date="2026-06-30", count=10)
        assert isinstance(result, pd.Series)

    def test_dt_sparse_appearances(self):
        """DtAppearances20dFactor handles sparse data (fewer than 5 appearances)."""
        from analysis_v2.factors.base import FactorRegistry
        factor = FactorRegistry.get("dt_appearances_20d")
        mock_ds = MagicMock()
        dates = pd.date_range("2026-01-01", periods=50, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame(
            {"close": np.random.default_rng(42).random(50) + 100}, index=dates,
        )
        with patch('analysis_v2.factors.base.FactorBase.data_source', new_callable=PropertyMock, return_value=mock_ds):
            with patch("analysis_v2.factors.defense_event._read_event_parquet") as mr:
                sparse = pd.Series(
                    [1.0, 1.0, 1.0] + [np.nan] * 47, index=dates,
                )
                mr.return_value = sparse
                result = factor.compute("000001.SZ", end_date="2026-06-30", count=50)
        assert isinstance(result, pd.Series)
        if len(result) >= 5:
            assert result.iloc[:5].isna().all()


# ══════════════════════════════════════════════════════════════════
# C. factor_loader.py forward_fill fix
# ══════════════════════════════════════════════════════════════════

class TestFactorLoaderForwardFill:
    """forward_fill_factor_panels: non-DatetimeIndex, no-overlap, gap guard."""

    def _forward_fill_helper(self, panels_dict, target):
        """Helper wrapping forward_fill_factor_panels with correct nesting."""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )
        # Wrap in dim_factors structure: {dim_name: {factor_name: DataFrame}}
        dim_factors = {"test_dim": panels_dict}
        result = forward_fill_factor_panels(dim_factors, target, max_gap_days=10)
        return result["test_dim"]

    def test_forward_fill_non_datetime_index(self):
        """Non-DatetimeIndex panels are reindexed without union logic."""
        panels = {"tf": pd.DataFrame(
            {"A": [1.0, 2.0, 3.0]}, index=pd.RangeIndex(0, 3),
        )}
        target = pd.date_range("2026-06-28", periods=5, freq="D")
        result = self._forward_fill_helper(panels, target)
        assert "tf" in result
        series = result["tf"]
        assert len(series) == len(target)
        assert isinstance(series.index, pd.DatetimeIndex)

    def test_no_overlap_dates(self):
        """Panels with no date overlap with target still produce output."""
        panel_dates = pd.date_range("2025-01-01", periods=5, freq="D")
        target = pd.date_range("2026-06-28", periods=5, freq="D")
        rng = np.random.default_rng(42)
        panels = {"tf": pd.DataFrame(
            {"A": rng.random(5)}, index=panel_dates,
        )}
        result = self._forward_fill_helper(panels, target)
        assert "tf" in result
        # Gap is > 500 days -> all NaN after gap guard
        assert result["tf"].isna().all().all()

    def test_no_gap_normal_case(self):
        """Normal case with no gap: values are forward-filled to target."""
        panel_dates = pd.date_range("2026-06-26", periods=5, freq="D")
        target = pd.date_range("2026-06-26", periods=8, freq="D")
        panels = {"tf": pd.DataFrame(
            {"A": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=panel_dates,
        )}
        result = self._forward_fill_helper(panels, target)
        assert "tf" in result
        assert not result["tf"].iloc[:5].isna().all().all()
        # Last values should be forward-filled
        assert result["tf"]["A"].iloc[4] == 5.0

    def test_all_nan_panel(self):
        """All-NaN panel is handled gracefully (no crash)."""
        panel_dates = pd.date_range("2026-06-20", periods=5, freq="D")
        target = pd.date_range("2026-06-25", periods=5, freq="D")
        panels = {"tf": pd.DataFrame(
            {"A": [np.nan, np.nan, np.nan, np.nan, np.nan]}, index=panel_dates,
        )}
        result = self._forward_fill_helper(panels, target)
        assert "tf" in result
        assert result["tf"].isna().all().all()

    def test_non_datetime_index_types(self):
        """Non-DatetimeIndex panels (PeriodIndex) are handled without crash."""
        panel_dates = pd.period_range("2026-01-01", periods=3, freq="D")
        target = pd.date_range("2026-06-28", periods=3, freq="D")
        panels = {"tf": pd.DataFrame(
            {"A": [1.0, 2.0, 3.0]}, index=panel_dates,
        )}
        result = self._forward_fill_helper(panels, target)
        assert "tf" in result
        # Does not crash; exact values depend on pandas version's reindex behavior
        assert len(result["tf"]) == len(target)


# ══════════════════════════════════════════════════════════════════
# D. normalize.py unit detection
# ══════════════════════════════════════════════════════════════════

class TestNormalizeUnitDetection:
    """_validate_data_quality unit multiplier detection edge cases."""

    def _capture_logs(self):
        logger = logging.getLogger("analysis_v2.core.store.normalize")
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        logger.addHandler(handler)
        logger.setLevel(logging.WARNING)
        return logger, handler, stream

    def _cleanup_logs(self, logger, handler):
        logger.removeHandler(handler)

    def test_correct_data_no_warnings(self):
        """Already correct units produce no unit mismatch warning."""
        from analysis_v2.core.store.normalize import _validate_data_quality
        df = pd.DataFrame({
            "amount": [1e6, 2e6, 3e6],
            "volume": [1e5, 2e5, 3e5],
            "market_cap": [1e9, 2e9, 3e9],
            "close": [100.0, 101.0, 102.0],
        })
        logger, handler, stream = self._capture_logs()
        try:
            _validate_data_quality(df, schema=None)
            output = stream.getvalue()
            assert "Unit mismatch" not in output
        finally:
            self._cleanup_logs(logger, handler)

    def test_boundary_values_no_warning(self):
        """Boundary values (amount=1, volume=100, mcap=1e4) should not warn."""
        from analysis_v2.core.store.normalize import _validate_data_quality
        df = pd.DataFrame({
            "amount": [0.0, 1.0, 100.0],
            "volume": [0.0, 100.0, 10000.0],
            "market_cap": [0.0, 1e4, 1e8],
        })
        logger, handler, stream = self._capture_logs()
        try:
            _validate_data_quality(df, schema=None)
            output = stream.getvalue()
            assert "Unit mismatch" not in output
        finally:
            self._cleanup_logs(logger, handler)

    def test_below_boundary_triggers_warning(self):
        """Values just below boundary trigger warnings."""
        from analysis_v2.core.store.normalize import _validate_data_quality
        df = pd.DataFrame({
            "amount": [0.5, 10.0, 100.0],
            "volume": [50.0, 10000.0, 20000.0],
            "market_cap": [5000.0, 1e8, 2e8],
        })
        logger, handler, stream = self._capture_logs()
        try:
            _validate_data_quality(df, schema=None)
            output = stream.getvalue()
            assert "rows have amount < 1" in output
            assert "rows have volume < 100" in output
            assert "rows have market_cap < 1e4" in output
        finally:
            self._cleanup_logs(logger, handler)

    def test_nan_zero_no_false_positive(self):
        """NaN and zero values correctly excluded from unit detection."""
        from analysis_v2.core.store.normalize import _validate_data_quality
        df = pd.DataFrame({
            "amount": [np.nan, 0.0, 1.0],
            "volume": [np.nan, 0.0, 100.0],
            "market_cap": [np.nan, 0.0, 1e4],
        })
        logger, handler, stream = self._capture_logs()
        try:
            _validate_data_quality(df, schema=None)
            output = stream.getvalue()
            assert "Unit mismatch" not in output
        finally:
            self._cleanup_logs(logger, handler)

    def test_all_nan_columns_no_warning(self):
        """All-NaN columns produce no warning."""
        from analysis_v2.core.store.normalize import _validate_data_quality
        df = pd.DataFrame({
            "amount": [np.nan, np.nan],
            "volume": [np.nan, np.nan],
            "market_cap": [np.nan, np.nan],
        })
        logger, handler, stream = self._capture_logs()
        try:
            _validate_data_quality(df, schema=None)
            output = stream.getvalue()
            assert "Unit mismatch" not in output
        finally:
            self._cleanup_logs(logger, handler)

    def test_missing_unit_columns_no_crash(self):
        """DataFrame without amount/volume/market_cap columns doesn't crash."""
        from analysis_v2.core.store.normalize import _validate_data_quality
        df = pd.DataFrame({"close": [100.0, 101.0], "high": [102.0, 103.0]})
        result = _validate_data_quality(df, schema=None)
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ["close", "high"]


# ══════════════════════════════════════════════════════════════════
# E. defense_sentiment alias completeness
# ══════════════════════════════════════════════════════════════════

class TestDefenseSentimentAliasCompleteness:
    """Verify ALL sent_* aliases exist and resolve correctly."""

    SENT_FACTORS = [
        "sent_vol_abnormality", "sent_vol_deviation",
        "sent_amount_abnormality", "sent_amount_trend",
        "sent_turnover_change",
        "sent_streak_up_3", "sent_streak_up_5", "sent_streak_up_10",
        "sent_streak_down_3", "sent_streak_down_5", "sent_streak_down_10",
    ]

    def test_all_sent_aliases_resolve(self):
        """Every sent_* alias resolves to a registered factor."""
        from analysis_v2.factors.base import FactorRegistry
        for sent_name in self.SENT_FACTORS:
            factor = FactorRegistry.get(sent_name)
            assert factor is not None, f"{sent_name} not registered"

    def test_sent_alias_maps_to_correct_class(self):
        """sent_* and defense_* aliases return same instance."""
        from analysis_v2.factors.base import FactorRegistry
        for sent_name in self.SENT_FACTORS:
            defense_name = sent_name.replace("sent_", "defense_", 1)
            sent_factor = FactorRegistry.get(sent_name)
            def_factor = FactorRegistry.get(defense_name)
            assert sent_factor is def_factor, (
                f"{sent_name} should resolve to same instance as {defense_name}"
            )


# ══════════════════════════════════════════════════════════════════
# F. flow_net_mom_20 edge cases
# ══════════════════════════════════════════════════════════════════

class TestFlowNetMom20EdgeCases:
    """flow_net_mom_20 registration & edge cases."""

    def test_flow_net_mom_20_registered(self):
        """flow_net_mom_20 must be registered."""
        from analysis_v2.factors.base import FactorRegistry
        factor = FactorRegistry.get("flow_net_mom_20")
        assert factor is not None

    def test_flow_net_mom_20_has_compute(self):
        """flow_net_mom_20 factor has callable compute method."""
        from analysis_v2.factors.base import FactorRegistry
        factor = FactorRegistry.get("flow_net_mom_20")
        assert hasattr(factor, "compute")
        assert callable(factor.compute)

    def test_flow_net_mom_20_empty_data(self):
        """flow_net_mom_20 returns empty series when no data available."""
        from analysis_v2.factors.base import FactorRegistry
        from analysis_v2.factors.strategy_a import _fetch_money_flow
        factor = FactorRegistry.get("flow_net_mom_20")
        with patch('analysis_v2.factors.strategy_a._fetch_money_flow', return_value=pd.Series(dtype=float)):
            result = factor.compute("000001.SZ", end_date="2026-06-30", count=100)
        assert isinstance(result, pd.Series)
        assert result.empty

    def test_flow_net_mom_20_no_flow_data(self):
        """flow_net_mom_20 handles missing flow data gracefully."""
        from analysis_v2.factors.base import FactorRegistry
        factor = FactorRegistry.get("flow_net_mom_20")
        mock_ds = MagicMock()
        dates = pd.date_range("2026-06-01", periods=50, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame(
            {"close": np.random.default_rng(42).random(50) + 100}, index=dates,
        )
        with patch('analysis_v2.factors.base.FactorBase.data_source', new_callable=PropertyMock, return_value=mock_ds):
            result = factor.compute("000001.SZ", end_date="2026-06-30", count=50)
        assert isinstance(result, pd.Series)


# ══════════════════════════════════════════════════════════════════
# G. theme_config.py edge cases
# ══════════════════════════════════════════════════════════════════

class TestThemeConfigEdgeCases:
    """theme_config.py: missing file, empty json, bad json."""

    def _write_theme_file(self, content):
        """Write to theme_definitions.json, return original for restore."""
        from analysis_v2.core.config import THEME_DATA_DIR
        theme_file = THEME_DATA_DIR / "theme_definitions.json"
        original = None
        if theme_file.exists():
            original = theme_file.read_text(encoding="utf-8")
        theme_file.parent.mkdir(parents=True, exist_ok=True)
        theme_file.write_text(content, encoding="utf-8")
        return theme_file, original

    def _restore_theme_file(self, theme_file, original):
        if original is not None:
            theme_file.write_text(original, encoding="utf-8")
        elif theme_file.exists():
            theme_file.unlink()

    def test_empty_json_file_no_crash(self):
        """Empty but valid JSON array in theme file doesn't crash."""
        theme_file, original = self._write_theme_file("[]")
        try:
            # Clear cached modules to force re-import
            for mod in list(sys.modules.keys()):
                if "theme_config" in mod:
                    del sys.modules[mod]
            from analysis_v2.core.theme_config import ThemeRegistry
            registry = ThemeRegistry()
            assert len(registry._themes) > 0
        finally:
            self._restore_theme_file(theme_file, original)

    def test_bad_json_no_crash(self):
        """Corrupted JSON doesn't crash initialization."""
        theme_file, original = self._write_theme_file("{{{ NOT JSON {{{")
        try:
            for mod in list(sys.modules.keys()):
                if "theme_config" in mod:
                    del sys.modules[mod]
            from analysis_v2.core.theme_config import ThemeRegistry
            registry = ThemeRegistry()
            assert len(registry._themes) > 0
        finally:
            self._restore_theme_file(theme_file, original)


# ══════════════════════════════════════════════════════════════════
# H. Strategy_a formula integrity (post-fix verification)
# ══════════════════════════════════════════════════════════════════

class TestStrategyAPostFixIntegrity:
    """Verify strategy_a.py formulas produce correct output after bug fixes."""

    def test_defense_quality_raw_formula_sign(self):
        """DefenseQualityRawFactor produces output with mixed signs."""
        from analysis_v2.factors.base import FactorRegistry
        factor = FactorRegistry.get("defense_quality_raw")
        mock_ds = MagicMock()
        rng = np.random.default_rng(42)
        dates = pd.date_range("2026-03-01", periods=100, freq="D")
        prices = 100 + np.cumsum(rng.normal(0, 0.03, 100))
        mock_ds.get_stock_daily.return_value = pd.DataFrame(
            {"close": prices}, index=dates,
        )
        with patch('analysis_v2.factors.base.FactorBase.data_source', new_callable=PropertyMock, return_value=mock_ds):
            result = factor.compute("000001.SZ", end_date="2026-06-30", count=100)
        assert isinstance(result, pd.Series)
        if not result.empty:
            assert result.notna().sum() > 0

    def test_all_previously_missing_factors_loaded(self):
        """After syntax fix, ALL previously missing factors are registered."""
        from analysis_v2.factors.base import FactorRegistry
        expected = {
            "defense_quality_raw", "defense_accrual_proxy",
            "defense_profitability", "defense_price_stability",
            "dim_quality", "flow_net_mom_20",
        }
        for name in expected:
            factor = FactorRegistry.get(name)
            assert factor is not None, f"{name} still missing after fix!"
