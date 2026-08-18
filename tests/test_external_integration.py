"""Integration tests: realistic QuantGPT→analysis_v2 external factor import.

Tests the full round-trip from QuantGPT alpha_zoo.db export JSON format
through schema validation, registration, and FactorRegistry integration.
"""

from __future__ import annotations

import json
import tempfile
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors import FactorRegistry
from analysis_v2.factors.external import register_external_factors
from analysis_v2.factors.external.importer import ImportReport
from analysis_v2.factors.external.panel_factor import PanelExpressionFactor
from analysis_v2.factors.external.stored_factor import StoredValueFactor

# ── realistic QuantGPT alpha_zoo.db export ──────────────────────

MOCK_QUANTGPT_EXPORT = {
    "version": 1,
    "exported_at": "2026-06-28T12:00:00Z",
    "source": "quantgpt_alpha_zoo",
    "stock_pools": ["csi500", "csi1000"],
    "factors": [
        # expression type — pure time-series, no cross-sectional ops
        {
            "name": "mom_20d",
            "type": "expression",
            "expression": "ts_mean(close, 20) / ts_std(close, 20)",
            "description": "20-day momentum (mean/std)",
            "meta": {
                "source": "ga",
                "stock_pool": "csi500",
                "horizon": 20,
                "rank_ic": 0.038,
                "rank_ir": 0.52,
                "ic_mean": 0.032,
                "ic_ir": 0.48,
                "oos_rank_ic": 0.029,
                "oos_ic_ir": 0.35,
                "sharpe": 1.24,
                "turnover": 0.28,
                "max_drawdown": -0.12,
                "n_stocks_evaluated": 500,
                "n_dates_evaluated": 120,
            },
        },
        # panel type — contains rank() which needs cross-sectional semantics
        {
            "name": "rank_corr",
            "type": "panel",
            "expression": "rank(ts_corr(close, volume, 20))",
            "description": "Cross-sectional rank of price-volume correlation",
            "meta": {
                "source": "mcts",
                "stock_pool": "csi1000",
                "horizon": 10,
                "rank_ic": 0.033,
                "rank_ir": 0.45,
                "oos_rank_ic": 0.025,
                "oos_ic_ir": 0.30,
                "sharpe": 1.05,
                "turnover": 0.35,
            },
        },
        # panel type — zscore + rank
        {
            "name": "vol_zscore_rank",
            "type": "panel",
            "expression": "rank(zscore(ts_std(close, 20)))",
            "description": "Rank of z-scored 20-day volatility",
            "meta": {
                "source": "ga",
                "stock_pool": "csi500",
                "horizon": 5,
                "rank_ic": 0.029,
            },
        },
        # stored type — pre-computed values
        {
            "name": "proprietary_alpha",
            "type": "stored",
            "values": {
                "2026-01-05": {"000001.SZ": 0.42, "600000.SH": -0.15},
                "2026-01-06": {"000001.SZ": 0.38, "600000.SH": -0.21},
                "2026-01-07": {"000001.SZ": 0.45, "600000.SH": -0.18},
            },
            "description": "Proprietary signal (methodology not disclosed)",
            "meta": {
                "source": "proprietary",
                "stock_pool": "csi500",
                "horizon": 20,
                "rank_ic": 0.045,
                "sharpe": 1.8,
            },
        },
        # expression — simple arithmetic
        {
            "name": "volume_trend",
            "type": "expression",
            "expression": "ema(volume, 5) / ema(volume, 20)",
            "description": "Short-term volume trend vs medium-term",
            "meta": {
                "source": "llm_agent",
                "stock_pool": "csi500",
                "horizon": 10,
                "rank_ic": 0.025,
                "oos_rank_ic": 0.018,
            },
        },
        # expression — technical indicator
        {
            "name": "rsi_reversal",
            "type": "expression",
            "expression": "rsi(close, 14)",
            "description": "14-day RSI for mean reversion signals",
            "meta": {
                "source": "manual",
                "stock_pool": "csi1000",
                "horizon": 5,
                "rank_ic": 0.031,
            },
        },
        # stored type — inline values (no parquet dependency)
        {
            "name": "external_ml_score",
            "type": "stored",
            "values": {
                "2026-01-05": {"000001.SZ": 0.52, "600000.SH": 0.48},
                "2026-01-06": {"000001.SZ": 0.55, "600000.SH": 0.50},
            },
            "description": "ML model output from external pipeline",
            "meta": {
                "source": "external_ml",
                "stock_pool": "csi2000",
                "rank_ic": 0.052,
            },
        },
    ],
}


class TestQuantGPTExportImport:
    def test_import_full_export(self):
        """Import a realistic QuantGPT export with mixed factor types."""
        report = register_external_factors(MOCK_QUANTGPT_EXPORT)
        assert isinstance(report, ImportReport)
        assert report.total == 7
        assert report.registered == 7
        assert report.errors == []

        names = {
            "mom_20d",
            "rank_corr",
            "vol_zscore_rank",
            "proprietary_alpha",
            "volume_trend",
            "rsi_reversal",
            "external_ml_score",
        }
        for name in names:
            factor = FactorRegistry.get(name)
            assert factor is not None, f"Factor '{name}' not registered"

        for name in names:
            FactorRegistry.unregister(name)

    def test_detail_built_from_meta(self):
        """Verify detail string is auto-built from meta fields."""
        report = register_external_factors(MOCK_QUANTGPT_EXPORT)
        mom = FactorRegistry.get("mom_20d")
        assert "source=ga" in mom.detail
        assert "pool=csi500" in mom.detail
        assert "h=20" in mom.detail
        assert "rank_ic=" in mom.detail
        assert "oos_rank_ic=" in mom.detail

        for name in [
            "mom_20d",
            "rank_corr",
            "vol_zscore_rank",
            "proprietary_alpha",
            "volume_trend",
            "rsi_reversal",
            "external_ml_score",
        ]:
            FactorRegistry.unregister(name)

    def test_factor_types_correct(self):
        """Verify each factor has the correct runtime type."""
        report = register_external_factors(MOCK_QUANTGPT_EXPORT)
        assert FactorRegistry.get("mom_20d").__class__.__name__ == "ExpressionFactor"
        assert isinstance(FactorRegistry.get("rank_corr"), PanelExpressionFactor)
        assert isinstance(FactorRegistry.get("vol_zscore_rank"), PanelExpressionFactor)
        assert isinstance(FactorRegistry.get("proprietary_alpha"), StoredValueFactor)
        assert (
            FactorRegistry.get("volume_trend").__class__.__name__ == "ExpressionFactor"
        )
        assert (
            FactorRegistry.get("rsi_reversal").__class__.__name__ == "ExpressionFactor"
        )
        assert isinstance(FactorRegistry.get("external_ml_score"), StoredValueFactor)

        for name in [
            "mom_20d",
            "rank_corr",
            "vol_zscore_rank",
            "proprietary_alpha",
            "volume_trend",
            "rsi_reversal",
            "external_ml_score",
        ]:
            FactorRegistry.unregister(name)

    def test_stored_values_preserved(self):
        """Verify StoredValueFactor retains its pre-computed values."""
        report = register_external_factors(MOCK_QUANTGPT_EXPORT)
        factor = FactorRegistry.get("proprietary_alpha")
        assert isinstance(factor, StoredValueFactor)
        assert "000001.SZ" in factor._values.columns
        assert "600000.SH" in factor._values.columns
        assert factor._values.loc["2026-01-05", "000001.SZ"] == 0.42
        assert factor._values.loc["2026-01-07", "600000.SH"] == -0.18

        FactorRegistry.unregister("proprietary_alpha")

    def test_import_from_json_file(self):
        """Import from a JSON file on disk."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(MOCK_QUANTGPT_EXPORT, f)
            f.flush()
            report = register_external_factors(f.name)
            assert report.registered == 7
            Path(f.name).unlink()

        for name in [
            "mom_20d",
            "rank_corr",
            "vol_zscore_rank",
            "proprietary_alpha",
            "volume_trend",
            "rsi_reversal",
            "external_ml_score",
        ]:
            FactorRegistry.unregister(name)

    def test_min_rank_ic_filter_applied(self):
        """Only factors with rank_ic >= 0.03 should be imported."""
        report = register_external_factors(MOCK_QUANTGPT_EXPORT, min_rank_ic=0.03)
        assert report.total == 7
        # Factors with rank_ic >= 0.03: mom_20d(0.038), rank_corr(0.033),
        #   proprietary_alpha(0.045), rsi_reversal(0.031), external_ml_score(0.052)
        assert report.registered == 5
        for name in [
            "mom_20d",
            "rank_corr",
            "proprietary_alpha",
            "rsi_reversal",
            "external_ml_score",
        ]:
            assert FactorRegistry.get(name) is not None, (
                f"'{name}' should be registered"
            )

        for name in [
            "mom_20d",
            "rank_corr",
            "proprietary_alpha",
            "rsi_reversal",
            "external_ml_score",
        ]:
            FactorRegistry.unregister(name)

    def test_min_oos_ic_filter_applied(self):
        """Only factors with oos_rank_ic >= 0.02 should be imported.
        Factors without OOS data pass through the filter (not skipped)."""
        report = register_external_factors(MOCK_QUANTGPT_EXPORT, min_oos_ic=0.02)
        assert report.total == 7
        # vol_zscore_rank(no oos) and proprietary_alpha(no oos) and
        #   volume_trend(oos=0.018 < 0.02) are the only ones without
        #   oos_rank_ic >= 0.02 or missing oos_rank_ic entirely.
        # Actually: volume_trend has oos=0.018 which IS < 0.02 → skipped.
        #   mom_20d(oos=0.029≥0.02), rank_corr(0.025≥0.02) pass.
        #   Factors without oos_rank_ic: vol_zscore_rank, proprietary_alpha,
        #     rsi_reversal, external_ml_score → pass through.
        # So: skipped = 1 (volume_trend), registered = 6
        assert report.skipped == 1
        assert report.registered == 6
        assert FactorRegistry.get("mom_20d") is not None
        assert FactorRegistry.get("rank_corr") is not None

        all_names = [
            "mom_20d",
            "rank_corr",
            "vol_zscore_rank",
            "proprietary_alpha",
            "rsi_reversal",
            "external_ml_score",
        ]
        for name in all_names:
            try:
                FactorRegistry.unregister(name)
            except Exception:
                pass

    def test_limit_clips_count(self):
        """Limit parameter should restrict import to first N factors."""
        report = register_external_factors(MOCK_QUANTGPT_EXPORT, limit=3)
        assert report.registered == 3
        assert FactorRegistry.get("mom_20d") is not None
        assert FactorRegistry.get("rank_corr") is not None
        assert FactorRegistry.get("vol_zscore_rank") is not None

        for name in ["mom_20d", "rank_corr", "vol_zscore_rank"]:
            FactorRegistry.unregister(name)

    def test_dry_run_previews_without_registering(self):
        """Dry-run should report what would be imported without actually registering."""
        report = register_external_factors(MOCK_QUANTGPT_EXPORT, dry_run=True)
        assert report.registered == 7
        assert len(report.details) == 7
        # No factors should actually be registered
        with pytest.raises(ValueError):
            FactorRegistry.get("mom_20d")

    def test_duplicate_name_deduplication(self):
        """Duplicate names should get _001, _002 suffixes."""
        doc = {
            "factors": [
                {
                    "name": "dup",
                    "type": "expression",
                    "expression": "close",
                    "meta": {"rank_ic": 0.05},
                },
                {
                    "name": "dup",
                    "type": "expression",
                    "expression": "close * 2",
                    "meta": {"rank_ic": 0.04},
                },
                {
                    "name": "dup",
                    "type": "expression",
                    "expression": "close ^ 2",
                    "meta": {"rank_ic": 0.03},
                },
            ]
        }
        report = register_external_factors(doc)
        assert report.registered == 3
        assert FactorRegistry.get("dup") is not None
        assert FactorRegistry.get("dup_001") is not None
        assert FactorRegistry.get("dup_002") is not None

        FactorRegistry.unregister("dup")
        FactorRegistry.unregister("dup_001")
        FactorRegistry.unregister("dup_002")

    def test_stored_factor_compute_values(self):
        """StoredValueFactor should return correct values via compute methods."""
        report = register_external_factors(MOCK_QUANTGPT_EXPORT)
        factor = FactorRegistry.get("proprietary_alpha")
        assert isinstance(factor, StoredValueFactor)

        s = factor.compute("000001.SZ")
        assert isinstance(s, pd.Series)
        assert len(s) == 3

        s_unknown = factor.compute("UNKNOWN")
        assert isinstance(s_unknown, pd.Series) and s_unknown.empty

        df = factor.compute_batch(["000001.SZ", "600000.SH"])
        assert isinstance(df, pd.DataFrame)
        assert list(df.columns) == ["000001.SZ", "600000.SH"]

        FactorRegistry.unregister("proprietary_alpha")

    def test_expression_safety_enforced(self):
        """Unsafe expressions should be rejected during import."""
        doc = {
            "factors": [
                {
                    "name": "unsafe1",
                    "type": "expression",
                    "expression": "eval('close')",
                    "meta": {"rank_ic": 0.05},
                },
                {
                    "name": "unsafe2",
                    "type": "panel",
                    "expression": "__import__('os').system('ls')",
                    "meta": {"rank_ic": 0.04},
                },
                {
                    "name": "safe",
                    "type": "expression",
                    "expression": "ts_mean(close, 20)",
                    "meta": {"rank_ic": 0.03},
                },
            ]
        }
        report = register_external_factors(doc)
        assert report.registered == 1
        assert report.skipped == 2
        assert FactorRegistry.get("safe") is not None
        FactorRegistry.unregister("safe")

    def test_factor_registry_integration(self):
        """Imported factors should be discoverable via FactorRegistry.list_factors()."""
        report = register_external_factors(MOCK_QUANTGPT_EXPORT)
        all_names = FactorRegistry.list_factors()
        for name in [
            "mom_20d",
            "rank_corr",
            "vol_zscore_rank",
            "proprietary_alpha",
            "volume_trend",
            "rsi_reversal",
        ]:
            assert name in all_names, f"'{name}' not in FactorRegistry"

        for name in [
            "mom_20d",
            "rank_corr",
            "vol_zscore_rank",
            "proprietary_alpha",
            "volume_trend",
            "rsi_reversal",
            "external_ml_score",
        ]:
            FactorRegistry.unregister(name)

    def test_invalid_entries_skipped(self):
        """Invalid entries should be skipped with other entries still importing."""
        doc = {
            "factors": [
                {
                    "name": "valid_1",
                    "type": "expression",
                    "expression": "close",
                    "meta": {"rank_ic": 0.05},
                },
                {"name": "", "type": "expression", "expression": "close"},
                {
                    "name": "valid_2",
                    "type": "panel",
                    "expression": "rank(close)",
                    "meta": {"rank_ic": 0.04},
                },
                {"name": "no_type", "expression": "close"},
                {
                    "name": "valid_3",
                    "type": "stored",
                    "values": {"2026-01-01": {"A": 1.0}},
                    "meta": {"rank_ic": 0.03},
                },
            ]
        }
        report = register_external_factors(doc)
        assert report.registered == 3
        assert FactorRegistry.get("valid_1") is not None
        assert FactorRegistry.get("valid_2") is not None
        assert FactorRegistry.get("valid_3") is not None

        FactorRegistry.unregister("valid_1")
        FactorRegistry.unregister("valid_2")
        FactorRegistry.unregister("valid_3")

    def test_panel_expression_factor_properties(self):
        """PanelExpressionFactor should expose correct metadata."""
        f = PanelExpressionFactor(
            name="test_panel",
            expression="rank(ts_corr(close, volume, 20))",
            description="Cross-sectional rank of corr",
            category="expression",
            detail="source=mcts | pool=csi1000 | h=10 | rank_ic=0.0330",
        )
        assert f.name == "test_panel"
        assert f.expression == "rank(ts_corr(close, volume, 20))"
        assert f.cross_sectional is True
        assert f.phase == 2
        assert f.category == "expression"
        assert "source=mcts" in f.detail

    def test_large_import(self):
        """Import many factors to stress-test the import pipeline."""
        N = 50
        factors = []
        for i in range(N):
            factors.append(
                {
                    "name": f"stress_{i:04d}",
                    "type": "expression",
                    "expression": f"ts_mean(close, {5 + i % 50}) / ts_std(close, {5 + i % 50})",
                    "meta": {
                        "rank_ic": 0.02 + (i % 20) * 0.001,
                        "source": "ga",
                        "stock_pool": "csi500",
                    },
                }
            )
        doc = {"version": 1, "factors": factors}
        report = register_external_factors(doc)
        assert report.total == N
        assert report.registered == N

        for i in range(N):
            name = f"stress_{i:04d}"
            assert FactorRegistry.get(name) is not None
            FactorRegistry.unregister(name)


class TestAutoImportConfig:
    def test_default_path_not_configured(self):
        """When EXTERNAL_FACTORS_DEFAULT_PATH is empty, no auto-import happens."""
        from analysis_v2.core.config import EXTERNAL_FACTORS_DEFAULT_PATH

        assert EXTERNAL_FACTORS_DEFAULT_PATH == ""

    def test_auto_import_with_missing_file(self, monkeypatch):
        """When default path points to a non-existent file, no error is raised."""
        monkeypatch.setattr(
            "analysis_v2.core.config.EXTERNAL_FACTORS_DEFAULT_PATH",
            "/nonexistent/path.json",
        )
        from analysis_v2.factors.external import _auto_import

        _auto_import()

    def test_auto_import_with_valid_file(self, monkeypatch):
        """When default path points to a valid JSON file, auto-import works."""
        doc = {
            "factors": [
                {
                    "name": "auto_mom",
                    "type": "expression",
                    "expression": "ts_mean(close, 20)",
                    "meta": {"rank_ic": 0.05},
                },
                {
                    "name": "auto_vol",
                    "type": "expression",
                    "expression": "ts_std(close, 20)",
                    "meta": {"rank_ic": 0.04},
                },
            ]
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(doc, f)
            f.flush()
            json_path = f.name

        monkeypatch.setattr(
            "analysis_v2.core.config.EXTERNAL_FACTORS_DEFAULT_PATH",
            json_path,
        )
        from analysis_v2.factors.external import _auto_import

        _auto_import()

        assert FactorRegistry.get("auto_mom") is not None
        assert FactorRegistry.get("auto_vol") is not None

        FactorRegistry.unregister("auto_mom")
        FactorRegistry.unregister("auto_vol")
        Path(json_path).unlink()
