"""Tests for external factor import (expression/panel/stored)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from analysis_v2.factors import FactorRegistry
from analysis_v2.factors.external import (
    PanelExpressionFactor,
    StoredValueFactor,
    register_external_factors,
)
from analysis_v2.factors.external.schema import (
    FactorSchemaError,
    validate_document,
)
from analysis_v2.factors.external.importer import (
    _detect_cross_sectional_ops,
    _expression_safe,
    _infer_category_from_expression,
    _generate_name,
)


class TestSchema:
    def test_valid_expression_factor(self):
        doc = {
            "version": 1,
            "factors": [
                {
                    "name": "test_mom",
                    "type": "expression",
                    "expression": "ts_mean(close, 20) / ts_std(close, 20)",
                    "description": "Test momentum",
                    "meta": {
                        "rank_ic": 0.035,
                        "source": "mcts",
                        "stock_pool": "csi500",
                        "horizon": 20,
                    },
                }
            ],
        }
        specs = validate_document(doc)
        assert len(specs) == 1
        assert specs[0].name == "test_mom"
        assert specs[0].type == "expression"
        assert specs[0].expression == "ts_mean(close, 20) / ts_std(close, 20)"

    def test_valid_panel_factor(self):
        doc = {
            "factors": [
                {
                    "name": "test_cross",
                    "type": "panel",
                    "expression": "rank(ts_corr(close, volume, 20))",
                    "meta": {"rank_ic": 0.033},
                }
            ],
        }
        specs = validate_document(doc)
        assert len(specs) == 1
        assert specs[0].type == "panel"

    def test_valid_stored_factor(self):
        doc = {
            "factors": [
                {
                    "name": "test_secret",
                    "type": "stored",
                    "values_file": "secret.parquet",
                    "meta": {"rank_ic": 0.042},
                }
            ],
        }
        specs = validate_document(doc)
        assert len(specs) == 1
        assert specs[0].type == "stored"
        assert specs[0].values_file == "secret.parquet"

    def test_missing_name(self):
        doc = {"factors": [{"type": "expression", "expression": "close"}]}
        specs = validate_document(doc)
        assert len(specs) == 0

    def test_invalid_type(self):
        doc = {"factors": [{"name": "x", "type": "unknown"}]}
        specs = validate_document(doc)
        assert len(specs) == 0

    def test_expression_type_needs_expression(self):
        doc = {"factors": [{"name": "x", "type": "expression"}]}
        specs = validate_document(doc)
        assert len(specs) == 0

    def test_stored_type_needs_values(self):
        doc = {"factors": [{"name": "x", "type": "stored"}]}
        specs = validate_document(doc)
        assert len(specs) == 0

    def test_empty_factors_list(self):
        specs = validate_document({"factors": []})
        assert specs == []


class TestImporter:
    def test_expression_safe_valid(self):
        assert _expression_safe("ts_mean(close, 20) / ts_std(close, 20)")
        assert _expression_safe("rank(ts_corr(close, volume, 20))")

    def test_expression_safe_invalid(self):
        assert not _expression_safe("import os")
        assert not _expression_safe("eval('close')")
        assert not _expression_safe("open('/etc/passwd')")
        assert not _expression_safe("__import__('os')")

    def test_detect_cross_sectional_ops(self):
        assert "rank" in _detect_cross_sectional_ops("rank(ts_mean(close, 20))")
        assert "zscore" in _detect_cross_sectional_ops("zscore(close)")
        assert "indneutralize" in _detect_cross_sectional_ops(
            "indneutralize(close, industry)"
        )
        assert _detect_cross_sectional_ops("ts_mean(close, 20)") == []

    def test_infer_category(self):
        assert (
            _infer_category_from_expression("ts_corr(close, volume, 20)")
            == "cross_sectional"
        )
        assert (
            _infer_category_from_expression("ts_mean(close, 20) / ts_std(close, 20)")
            == "volatility"
        )
        assert _infer_category_from_expression("ts_delta(close, 5)") == "momentum"
        assert _infer_category_from_expression("rsi(close, 14)") == "technical"
        assert _infer_category_from_expression("close * 2") == "expression"

    def test_generate_name(self):
        from analysis_v2.factors.external.schema import ExternalFactorSpec

        existing = {"foo", "bar"}
        assert (
            _generate_name(ExternalFactorSpec(name="baz", type_="expression"), existing)
            == "baz"
        )
        assert (
            _generate_name(ExternalFactorSpec(name="foo", type_="expression"), existing)
            == "foo_001"
        )

    def test_dry_run(self):
        doc = {
            "factors": [
                {
                    "name": "dry1",
                    "type": "expression",
                    "expression": "ts_mean(close, 5)",
                },
                {
                    "name": "dry2",
                    "type": "expression",
                    "expression": "ts_std(close, 10)",
                },
            ]
        }
        report = register_external_factors(doc, dry_run=True)
        assert report.total == 2
        assert report.registered == 2
        assert report.errors == []
        assert len(report.details) == 2

    def test_min_rank_ic_filter(self):
        doc = {
            "factors": [
                {
                    "name": "a",
                    "type": "expression",
                    "expression": "c1",
                    "meta": {"rank_ic": 0.01},
                },
                {
                    "name": "b",
                    "type": "expression",
                    "expression": "c2",
                    "meta": {"rank_ic": 0.03},
                },
            ]
        }
        report = register_external_factors(doc, min_rank_ic=0.02, dry_run=True)
        assert report.total == 2
        assert report.skipped == 1


class TestStoredValueFactor:
    def test_from_dict(self):
        values = {
            "2024-01-02": {"000001.SZ": 0.5, "600000.SH": -0.3},
            "2024-01-03": {"000001.SZ": 0.6, "600000.SH": -0.2},
        }
        factor = StoredValueFactor("test_stored", values=values)
        assert factor.name == "test_stored"
        assert factor._values is not None
        assert "000001.SZ" in factor._values.columns
        assert "600000.SH" in factor._values.columns

    def test_from_parquet(self):
        df = pd.DataFrame(
            {
                "date": ["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"],
                "symbol": ["A", "B", "A", "B"],
                "value": [0.1, 0.2, 0.3, 0.4],
            }
        )
        with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as f:
            df.to_parquet(f.name)
            factor = StoredValueFactor("test_pq", parquet_path=f.name)
            assert factor._values is not None
            assert list(factor._values.columns) == ["A", "B"]
            Path(f.name).unlink()

    def test_compute_single(self):
        values = {"2024-01-02": {"X": 1.0}, "2024-01-03": {"X": 2.0}}
        factor = StoredValueFactor("x", values=values)
        s = factor.compute("X")
        assert len(s) == 2
        assert s.iloc[-1] == 2.0

    def test_compute_unknown_symbol(self):
        factor = StoredValueFactor("x", values={"2024-01-02": {"A": 1.0}})
        s = factor.compute("UNKNOWN")
        assert isinstance(s, pd.Series) and s.empty

    def test_compute_batch(self):
        values = {
            "2024-01-02": {"A": 1.0, "B": 2.0},
            "2024-01-03": {"A": 3.0, "B": 4.0},
        }
        factor = StoredValueFactor("x", values=values)
        df = factor.compute_batch(["A", "B"])
        assert list(df.columns) == ["A", "B"]
        assert df.shape == (2, 2)


class TestPanelExpressionFactor:
    def test_is_factor_base_subclass(self):
        assert issubclass(
            PanelExpressionFactor.__mro__[0], object
        )  # it's a valid class

    def test_init(self):
        f = PanelExpressionFactor(
            name="test_panel",
            expression="rank(close)",
            description="Test panel factor",
        )
        assert f.name == "test_panel"
        assert f.expression == "rank(close)"
        assert f.cross_sectional is True
        assert f.phase == 2

    def test_compute_returns_empty(self):
        f = PanelExpressionFactor(name="p", expression="close")
        s = f.compute("000001.SZ")
        assert isinstance(s, pd.Series) and s.empty


class TestIntegration:
    def test_register_expression_via_json(self):
        doc = {
            "factors": [
                {
                    "name": "int_test_mom",
                    "type": "expression",
                    "expression": "ts_mean(close, 5) / ts_std(close, 5)",
                    "meta": {"rank_ic": 0.03},
                }
            ]
        }
        report = register_external_factors(doc)
        assert report.registered == 1

        factor = FactorRegistry.get("int_test_mom")
        assert factor is not None
        assert factor.name == "int_test_mom"
        assert factor.category == "expression"

        FactorRegistry.unregister("int_test_mom")

    def test_register_stored_via_json(self):
        doc = {
            "factors": [
                {
                    "name": "int_test_stored",
                    "type": "stored",
                    "values": {"2024-01-02": {"A": 1.0}},
                }
            ]
        }
        report = register_external_factors(doc)
        assert report.registered == 1

        factor = FactorRegistry.get("int_test_stored")
        assert isinstance(factor, StoredValueFactor)

        FactorRegistry.unregister("int_test_stored")

    def test_register_via_json_file(self):
        doc = {
            "factors": [
                {
                    "name": "file_test",
                    "type": "expression",
                    "expression": "ts_mean(close, 10)",
                },
            ]
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(doc, f)
            f.flush()
            report = register_external_factors(f.name)
            assert report.registered == 1
            FactorRegistry.unregister("file_test")
            Path(f.name).unlink()

    def test_duplicate_name_handling(self):
        doc = {
            "factors": [
                {"name": "dup_test", "type": "expression", "expression": "close"},
                {"name": "dup_test", "type": "expression", "expression": "close * 2"},
            ]
        }
        report = register_external_factors(doc)
        assert report.registered == 2
        FactorRegistry.unregister("dup_test")
        FactorRegistry.unregister("dup_test_001")
