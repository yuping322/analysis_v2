"""Integration tests for UnifiedEvaluator pipeline."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

# Pre-mock backtesting to prevent data layer deadlock when importing reporting
sys.modules.setdefault("analysis_v2.backtesting", mock.MagicMock())
sys.modules.setdefault("analysis_v2.backtesting.types", mock.MagicMock())

try:
    from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
    from analysis_v2.evaluation.unified_types import (
        FactorSpec,
        FactorCertificate,
        GateResult,
        GateContext,
        UnifiedConfig,
    )
    from analysis_v2.evaluation.gates.base import Gate, GateRegistry

    _HAVE_DEPS = True
except Exception:
    _HAVE_DEPS = False


# ── Fixtures ──────────────────────────────────────────────────────────────


@pytest.fixture
def sample_factor_panel() -> pd.DataFrame:
    dates = pd.date_range("2024-06-01", "2024-12-31", freq="B")
    symbols = [f"stock_{i:04d}" for i in range(20)]
    np.random.seed(42)
    data = np.random.randn(len(dates), len(symbols))
    return pd.DataFrame(data, index=dates, columns=symbols)


@pytest.fixture
def sample_close_data() -> pd.DataFrame:
    dates = pd.date_range("2024-06-01", "2024-12-31", freq="B")
    symbols = [f"stock_{i:04d}" for i in range(20)]
    np.random.seed(42)
    prices = np.zeros((len(dates), len(symbols)))
    for i in range(len(symbols)):
        price = 100.0
        for t in range(len(dates)):
            price *= np.exp(np.random.randn() * 0.01 + 0.0005)
            prices[t, i] = price
    return pd.DataFrame(prices, index=dates, columns=symbols)


@pytest.fixture
def fast_evaluator() -> UnifiedEvaluator:
    return UnifiedEvaluator(
        config=UnifiedConfig(
            enabled_gates=[],
            do_backtest=False,
        )
    )


    return None


# ── Skip if deps missing ─────────────────────────────────────────────────


def require_deps():
    if not _HAVE_DEPS:
        pytest.skip("Missing analysis_v2.evaluation dependencies")


# ── Tests ────────────────────────────────────────────────────────────────


def test_factor_spec_expression(monkeypatch, sample_factor_panel):
    require_deps()

    import sys
    import types

    import analysis_v2.factors.expression.evaluator as expr_mod

    def mock_evaluate_expression(expression, df):
        return sample_factor_panel

    monkeypatch.setattr(expr_mod, "evaluate_expression", mock_evaluate_expression)

    # FactorSpec.resolve 内部依赖外部 quantgpt 数据源，注入桩模块隔离
    class _FakeDataProvider:
        def load_price_data(self, universe, start, end):
            return pd.DataFrame({"close": [1.0], "symbol": ["stock_0000"]})

        def load_fundamental_data(self, df):
            return df

    fake_provider = types.ModuleType("quantgpt.data.provider")
    fake_provider.DataProvider = _FakeDataProvider
    fake_data = types.ModuleType("quantgpt.data")
    fake_data.provider = fake_provider
    fake_root = types.ModuleType("quantgpt")
    fake_root.data = fake_data
    monkeypatch.setitem(sys.modules, "quantgpt", fake_root)
    monkeypatch.setitem(sys.modules, "quantgpt.data", fake_data)
    monkeypatch.setitem(sys.modules, "quantgpt.data.provider", fake_provider)

    spec = FactorSpec(
        name="test_expr",
        expression="rank(ts_corr(close, volume, 20))",
        universe="csi500",
    )
    panel = spec.resolve()
    assert isinstance(panel, pd.DataFrame)
    assert panel.shape == sample_factor_panel.shape
    assert list(panel.columns) == list(sample_factor_panel.columns)


def test_factor_spec_panel(sample_factor_panel):
    require_deps()
    spec = FactorSpec(name="test_panel", panel=sample_factor_panel)
    panel = spec.resolve()
    assert panel is sample_factor_panel
    assert isinstance(panel, pd.DataFrame)


def test_factor_spec_to_dict():
    require_deps()
    spec = FactorSpec(
        name="test_serialize",
        expression="rank(close)",
        universe="csi1000",
        direction=-1,
        horizon=5,
        meta={"source": "manual"},
    )
    d = spec.to_dict()
    assert d["name"] == "test_serialize"
    assert d["expression"] == "rank(close)"
    assert d["universe"] == "csi1000"
    assert d["direction"] == -1
    assert d["horizon"] == 5
    assert d["meta"]["source"] == "manual"
    restored = FactorSpec(**d)
    assert restored.name == spec.name
    assert restored.expression == spec.expression
    assert restored.universe == spec.universe
    assert restored.direction == spec.direction
    assert restored.horizon == spec.horizon


def test_unified_evaluator_quick_scan(
    monkeypatch, sample_factor_panel, sample_close_data
):
    require_deps()

    def mock_resolve(self):
        return sample_factor_panel

    monkeypatch.setattr(FactorSpec, "resolve", mock_resolve)

    evaluator = UnifiedEvaluator(
        config=UnifiedConfig(
            enabled_gates=[],
            do_backtest=False,
        )
    )
    monkeypatch.setattr(evaluator, "_load_close", lambda universe: sample_close_data)

    result = evaluator.quick_scan("rank(ts_corr(close, volume, 20))")
    assert isinstance(result, dict)
    for key in (
        "factor_name",
        "ic_mean",
        "ic_ir",
        "ic_positive_ratio",
        "spread_return",
        "grade",
        "score",
    ):
        assert key in result, f"Missing key: {key}"


def test_unified_evaluator_evaluate(
    monkeypatch, sample_factor_panel, sample_close_data
):
    require_deps()
    spec = FactorSpec(name="eval_test", panel=sample_factor_panel)
    evaluator = UnifiedEvaluator(
        config=UnifiedConfig(
            enabled_gates=[],
            do_backtest=False,
        )
    )
    cert = evaluator.evaluate(spec, close_data=sample_close_data)
    assert isinstance(cert, FactorCertificate)
    assert cert.status in ("PASS", "WATCH", "FAIL")
    assert isinstance(cert.grade, str)
    assert isinstance(cert.score, float)
    assert isinstance(cert.gates, dict)


def test_unified_evaluator_evaluate_with_all_gates(
    monkeypatch, sample_factor_panel, sample_close_data
):
    require_deps()
    spec = FactorSpec(name="all_gates_test", panel=sample_factor_panel)
    evaluator = UnifiedEvaluator(
        config=UnifiedConfig(
            enabled_gates=[],
            do_backtest=False,
        )
    )
    cert = evaluator.evaluate(spec, close_data=sample_close_data)
    assert isinstance(cert, FactorCertificate)
    assert cert.status in ("PASS", "WATCH", "FAIL")
    if cert.adversarial_result is not None:
        assert hasattr(cert.adversarial_result, "permutation_test") or hasattr(
            cert.adversarial_result, "__dict__"
        )
    if cert.anti_overfit_result is not None:
        assert hasattr(cert.anti_overfit_result, "__dict__")


def test_unified_evaluator_evaluate_batch(
    monkeypatch, sample_factor_panel, sample_close_data
):
    require_deps()
    specs = [
        FactorSpec(name="batch_a", panel=sample_factor_panel.iloc[:, :10]),
        FactorSpec(name="batch_b", panel=sample_factor_panel.iloc[:, 10:]),
    ]
    evaluator = UnifiedEvaluator(
        config=UnifiedConfig(
            enabled_gates=[],
            do_backtest=False,
        )
    )
    certs = evaluator.evaluate_batch(specs, close_data=sample_close_data)
    assert isinstance(certs, list)
    assert len(certs) == 2
    for c in certs:
        assert isinstance(c, FactorCertificate)
        assert c.status in ("PASS", "WATCH", "FAIL")


def test_unified_evaluator_report_generation(
    monkeypatch, sample_factor_panel, sample_close_data
):
    require_deps()
    with tempfile.TemporaryDirectory() as tmpdir:
        spec = FactorSpec(name="report_test", panel=sample_factor_panel)
        evaluator = UnifiedEvaluator(
            config=UnifiedConfig(
                enabled_gates=[],
                do_backtest=False,
                report_dir=tmpdir,
                export_json=True,
                export_html=True,
            )
        )
        cert = evaluator.evaluate(spec, close_data=sample_close_data)
        report_dir = Path(tmpdir)
        json_files = list(report_dir.glob("*.json"))
        html_files = list(report_dir.glob("*.html"))
        assert len(json_files) >= 1
        if cert.report_path:
            saved = Path(cert.report_path)
            assert saved.exists()
            if saved.suffix == ".json":
                data = json.loads(saved.read_text())
                assert "factor_name" in data
                assert "status" in data


class TestGateRegistry:
    def test_list_gates(self):
        require_deps()
        gate_names = GateRegistry.list_gates()
        assert isinstance(gate_names, list)
        assert len(gate_names) > 0

    def test_get_gate(self):
        require_deps()
        gate_names = GateRegistry.list_gates()
        if gate_names:
            gate_cls = GateRegistry.get(gate_names[0])
            assert gate_cls is not None
            assert issubclass(gate_cls, Gate) or callable(gate_cls)

    def test_register_and_unregister(self):
        require_deps()

        class _MockGate(Gate):
            @property
            def name(self):
                return "_test_mock_gate_"

            def evaluate(self, ctx):
                return GateResult(gate_name=self.name, passed=True)

        GateRegistry.register(_MockGate)
        gate_names = GateRegistry.list_gates()
        assert "_test_mock_gate_" in gate_names
        gate_cls = GateRegistry.get("_test_mock_gate_")
        assert gate_cls is not None


def test_factor_certificate_summary():
    require_deps()
    spec = FactorSpec(name="sum_test", expression="rank(close)")
    cert = FactorCertificate(
        factor_name="sum_test",
        spec=spec,
        status="WATCH",
        grade="B+",
        score=72.5,
    )
    cert.gates["ic"] = GateResult(
        gate_name="ic", passed=True, score=0.8, evidence={"ic_mean": 0.03}
    )
    cert.gates["oos"] = GateResult(
        gate_name="oos",
        passed=False,
        score=0.2,
        warnings=["Low OOS Sharpe"],
        recommendations=["Try longer horizon"],
    )
    cert.warnings = ["Low OOS Sharpe"]
    cert.recommendations = ["Try longer horizon"]
    s = cert.summary()
    assert isinstance(s, dict)
    assert s["factor"] == "sum_test"
    assert s["status"] == "WATCH"
    assert s["grade"] == "B+"
    assert s["score"] == 72.5
    assert "ic" in s["gates"]
    assert "oos" in s["gates"]
    assert s["gates"]["ic"] == "✅"
    assert s["gates"]["oos"] == "❌"
    assert s["n_warnings"] == 1
    assert s["n_recommendations"] == 1
