"""Tests for analysis_v2 M5 migration bridge and consumer shadow_compare wiring."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import pytest

# Load modules without triggering heavy optional imports (e.g. statsmodels / duckdb)
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, _REPO_ROOT / rel_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pytest.importorskip("factor_evaluation")
bridge = _load_module("_factor_eval_bridge", "analysis_v2/evaluation/migration/_factor_eval_bridge.py")
ic_core = _load_module("ic_core", "analysis_v2/core/ic_core.py")


def test_m5_bridge_evaluate_field_mapping_and_shadow_compare():
    rng = np.random.default_rng(20261215)
    days = pd.bdate_range("2025-01-02", periods=20, name="date")
    syms = pd.Index([f"S{i:02d}" for i in range(15)], name="symbol")

    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rng.normal(scale=0.015, size=(20, 15)).clip(-0.1, 0.1), axis=0),
        index=days,
        columns=syms,
    )
    fwd1 = prices.pct_change(fill_method=None).shift(-1)
    factor = pd.DataFrame(rng.normal(size=(20, 15)), index=days, columns=syms)

    # Legacy ic_core
    old_ic = ic_core.cross_sectional_ic(factor, fwd1, method="rank", min_stocks=10)
    old_ir = ic_core.ic_ir(old_ic)

    # New factor-evaluation via M5 bridge
    res = bridge.evaluate_panel_v1(
        factor,
        fwd1,
        entry_shift=1,
        horizon=1,
        method="rank",
        min_observations=10,
        min_dates=10,
        groups=5,
        nw_lags=0,
    )
    mapped = bridge.map_evaluation_to_legacy_fields(res)

    assert np.isclose(mapped["true_ir"], old_ir, rtol=1e-9, atol=1e-12)
    assert mapped["coverage"] == 1.0
    assert mapped["ic_reason"] is None

    diff_df = bridge.shadow_compare_ic(old_ic, res)
    assert (diff_df["status"] == "MATCH").all()


def test_m5_bridge_canonical_portfolios_and_summary():
    rng = np.random.default_rng(99)
    days = pd.bdate_range("2025-01-02", periods=15, name="date")
    syms = pd.Index([f"S{i:02d}" for i in range(10)], name="symbol")
    r1 = pd.DataFrame(
        rng.normal(scale=0.015, size=(15, 10)).clip(-0.1, 0.1), index=days, columns=syms
    )
    r1.iloc[0] = np.nan
    factor = pd.DataFrame(rng.normal(size=(15, 10)), index=days, columns=syms)
    bench = r1.mean(axis=1)

    path, summ = bridge.run_canonical_portfolios(
        factor,
        r1,
        decision_dates=days[:-2:3],
        entry_shift=1,
        groups=5,
        min_members=2,
        direction="high",
        benchmark_returns=bench,
        buy_cost_bps=5.0,
        sell_cost_bps=10.0,
        periods_per_year=252,
        risk_free_annual=0.0,
        min_periods=5,
    )
    assert len(summ) == 5
    assert summ["path_reason"].isna().all()
    assert not path.rebalances.empty


def test_enhanced_metrics_shadow_compare_preserves_legacy_output(monkeypatch):
    for pkg_name, rel in [
        ("analysis_v2", "analysis_v2"),
        ("analysis_v2.core", "analysis_v2/core"),
        ("analysis_v2.data", "analysis_v2/data"),
        ("analysis_v2.evaluation", "analysis_v2/evaluation"),
        ("analysis_v2.evaluation.statistics", "analysis_v2/evaluation/statistics"),
    ]:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(_REPO_ROOT / rel)]
        monkeypatch.setitem(sys.modules, pkg_name, pkg)

    core_metrics = _load_module("analysis_v2.core.metrics", "analysis_v2/core/metrics.py")
    data_error = _load_module("analysis_v2.data._error", "analysis_v2/data/_error.py")
    monkeypatch.setitem(sys.modules, "analysis_v2.core.ic_core", ic_core)
    monkeypatch.setitem(sys.modules, "analysis_v2.core.metrics", core_metrics)
    monkeypatch.setitem(sys.modules, "analysis_v2.data._error", data_error)
    monkeypatch.setitem(sys.modules, "analysis_v2.evaluation.migration._factor_eval_bridge", bridge)
    sys.modules["analysis_v2.core"].ic_core = ic_core

    enhanced_metrics = _load_module(
        "analysis_v2.evaluation.statistics.enhanced_metrics",
        "analysis_v2/evaluation/statistics/enhanced_metrics.py",
    )
    compute_enhanced_metrics = enhanced_metrics.compute_enhanced_metrics

    rng = np.random.default_rng(7)
    days = pd.bdate_range("2025-01-02", periods=25, name="date")
    syms = pd.Index([f"S{i:02d}" for i in range(15)], name="symbol")
    close_panel = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rng.normal(scale=0.015, size=(25, 15)).clip(-0.1, 0.1), axis=0),
        index=days,
        columns=syms,
    )
    factor_panels = {
        "f_alpha": pd.DataFrame(rng.normal(size=(25, 15)), index=days, columns=syms),
        "f_beta": pd.DataFrame(rng.normal(size=(25, 15)), index=days, columns=syms),
    }

    df_legacy = compute_enhanced_metrics(factor_panels, close_panel, min_dates=10, min_stocks=10)
    df_shadow = compute_enhanced_metrics(
        factor_panels, close_panel, min_dates=10, min_stocks=10, shadow_compare=True
    )

    pd.testing.assert_frame_equal(df_legacy, df_shadow)
    assert "factor_evaluation_shadow" not in df_legacy.attrs
    assert "factor_evaluation_shadow" in df_shadow.attrs

    shadow_df = df_shadow.attrs["factor_evaluation_shadow"]
    assert len(shadow_df) == 2
    assert (shadow_df["ic_mean_abs_diff"] < 1e-5).all()
    assert (shadow_df["ir_abs_diff"] < 1e-3).all()
    assert (shadow_df["coverage_v1"] == 1.0).all()


def test_factor_returns_phase2_shadow_compare(monkeypatch):
    for pkg_name, rel in [
        ("analysis_v2", "analysis_v2"),
        ("analysis_v2.core", "analysis_v2/core"),
    ]:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(_REPO_ROOT / rel)]
        monkeypatch.setitem(sys.modules, pkg_name, pkg)
    core_metrics = _load_module("analysis_v2.core.metrics", "analysis_v2/core/metrics.py")
    monkeypatch.setitem(sys.modules, "analysis_v2.core.metrics", core_metrics)

    fr_mod = _load_module(
        "factor_returns", "analysis_v2/evaluation/statistics/ic/factor_returns.py"
    )
    rng = np.random.default_rng(123)
    days = pd.bdate_range("2025-01-02", periods=25, name="date")
    syms = pd.Index([f"S{i:02d}" for i in range(15)], name="symbol")
    close_panel = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rng.normal(scale=0.015, size=(25, 15)).clip(-0.1, 0.1), axis=0),
        index=days,
        columns=syms,
    )
    fwd1 = close_panel.pct_change(fill_method=None).shift(-1).dropna(how="all")
    factor_panels = {
        "f1": pd.DataFrame(rng.normal(size=(25, 15)), index=days, columns=syms),
        "f2": pd.DataFrame(rng.normal(size=(25, 15)), index=days, columns=syms),
    }

    legacy_fr = fr_mod.compute_factor_returns(
        factor_panels, fwd1, n_quantiles=5, min_dates=10, min_stocks=10
    )
    shadow_fr = bridge.shadow_compare_factor_returns(
        factor_panels, close_panel, legacy_fr, n_quantiles=5, min_dates=10, min_members=2
    )
    assert len(shadow_fr) == 2
    assert shadow_fr["top_path_reason"].isna().all()
    assert (shadow_fr["n_spread_days_v1"] >= 10).all()


def test_quality_gate_shadow_compare_and_batch_bhy():
    rng = np.random.default_rng(42)
    days = pd.bdate_range("2025-01-02", periods=30, name="date")
    syms = pd.Index([f"S{i:02d}" for i in range(20)], name="symbol")
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rng.normal(scale=0.015, size=(30, 20)).clip(-0.1, 0.1), axis=0),
        index=days,
        columns=syms,
    )
    fwd1 = prices.pct_change(fill_method=None).shift(-1)
    factor = pd.DataFrame(rng.normal(size=(30, 20)), index=days, columns=syms)

    # Simulate legacy QualityGateResult with ic_core outputs
    old_ic = ic_core.cross_sectional_ic(factor, fwd1, method="rank", min_stocks=10).dropna()
    nw_t, nw_p = ic_core.ic_newey_west_tstat(old_ic)
    legacy_qg = types.SimpleNamespace(
        ic_analysis=types.SimpleNamespace(
            ic_mean=ic_core.ic_mean(old_ic),
            ic_ir=ic_core.ic_ir(old_ic),
            ic_nw_t_stat=nw_t,
            ic_nw_p_value=nw_p,
            rolling_ic=old_ic,
        ),
        group_analysis=types.SimpleNamespace(
            q1_return=0.0,
            q5_return=0.0,
            spread_return=0.0,
        ),
    )

    rep = bridge.shadow_compare_quality_gate(
        factor,
        fwd1,
        legacy_qg,
        factor_name="f_test",
        min_observations=10,
        min_dates=10,
        groups=5,
        horizon=1,
    )
    assert rep["factor"] == "f_test"
    assert rep["ic_diff_count"] == 0
    assert rep["diffs"]["ic_mean_abs_diff"] < 1e-12
    assert rep["diffs"]["ir_abs_diff"] < 1e-12

    bhy_df = bridge.shadow_batch_bhy({"f1": 0.001, "f2": 0.02, "f3": 0.45}, alpha=0.05)
    assert list(bhy_df["factor"]) == ["f1", "f2", "f3"]
    assert bool(bhy_df.loc[bhy_df["factor"] == "f1", "rejected"].iloc[0]) is True
    assert bool(bhy_df.loc[bhy_df["factor"] == "f3", "rejected"].iloc[0]) is False


def test_m5_shadow_compare_signatures_across_consumers():
    """Verify keyword-only shadow_compare=False exists on all M5 consumer entrypoints."""
    expected = [
        ("analysis_v2/api/__init__.py", None, "quick_eval"),
        ("analysis_v2/api/__init__.py", None, "evaluate_factors"),
        ("analysis_v2/evaluation/statistics/enhanced_metrics.py", None, "compute_enhanced_metrics"),
        ("analysis_v2/evaluation/statistics/quality_gate.py", "QualityAnalyzer", "validate_factor"),
        ("analysis_v2/evaluation/pipeline/engine.py", "EvaluationEngine", "run"),
        ("analysis_v2/evaluation/pipeline/engine.py", "EvaluationEngine", "run_quick"),
        ("analysis_v2/evaluation/reporting/unified.py", "UnifiedEvaluator", "evaluate"),
        ("analysis_v2/evaluation/reporting/unified.py", "UnifiedEvaluator", "evaluate_batch"),
    ]
    for rel_path, cls_name, fn_name in expected:
        tree = ast.parse((_REPO_ROOT / rel_path).read_text(encoding="utf-8"))
        nodes = tree.body
        if cls_name is not None:
            cls_node = next(
                n for n in nodes if isinstance(n, ast.ClassDef) and n.name == cls_name
            )
            nodes = cls_node.body
        fn_node = next(
            n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == fn_name
        )
        kw_names = [a.arg for a in fn_node.args.kwonlyargs]
        assert "shadow_compare" in kw_names, f"{rel_path}:{cls_name}.{fn_name} missing shadow_compare"
        idx = kw_names.index("shadow_compare")
        default_node = fn_node.args.kw_defaults[idx]
        assert isinstance(default_node, ast.Constant)
        assert default_node.value is False


def test_m5_shadow_audit_clean_and_tie_missing_cases(monkeypatch):
    for pkg_name, rel in [
        ("analysis_v2", "analysis_v2"),
        ("analysis_v2.core", "analysis_v2/core"),
        ("analysis_v2.evaluation", "analysis_v2/evaluation"),
    ]:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(_REPO_ROOT / rel)]
        monkeypatch.setitem(sys.modules, pkg_name, pkg)
    monkeypatch.setitem(sys.modules, "analysis_v2.core.ic_core", ic_core)
    monkeypatch.setitem(sys.modules, "analysis_v2.evaluation.migration._factor_eval_bridge", bridge)
    sys.modules["analysis_v2.core"].ic_core = ic_core

    audit_mod = _load_module("m5_shadow_audit", "analysis_v2/evaluation/migration/m5_shadow_audit.py")

    rng = np.random.default_rng(2026)
    days = pd.bdate_range("2025-01-02", periods=25, name="date")
    syms = pd.Index([f"S{i:02d}" for i in range(15)], name="symbol")
    close_panel = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rng.normal(scale=0.015, size=(25, 15)).clip(-0.1, 0.1), axis=0),
        index=days,
        columns=syms,
    )
    f_clean = pd.DataFrame(rng.normal(size=(25, 15)), index=days, columns=syms)
    f_ties = f_clean.copy()
    f_ties.iloc[3, :5] = 0.0  # introduce ties
    close_missing = close_panel.copy()
    close_missing.iloc[6, 0] = np.nan  # introduce missing forward return label

    report = audit_mod.run_m5_shadow_audit(
        {"clean": f_clean, "ties": f_ties},
        close_missing,
        groups=5,
        min_observations=10,
        min_dates=10,
    )
    assert report.unknown_count == 0
    assert report.ready_for_cutover is True
    assert set(report.daily_diff.columns) == {
        "case_id",
        "date",
        "n_pairs_old",
        "n_pairs_new",
        "ic_old",
        "ic_new",
        "spread_old",
        "spread_new",
        "reason",
    }
    assert set(report.member_diff.columns) == {
        "case_id",
        "date",
        "symbol",
        "old_group",
        "new_group",
    }
    assert len(report.batch_bhy) == 2
    assert len(report.portfolio_diff) == 2


def test_compare_predictive_vs_portfolio_and_v2_protocol():
    bridge_rep = _load_module(
        "evaluation_backtest_bridge",
        "analysis_v2/evaluation/reporting/evaluation_backtest_bridge.py",
    )
    rng = np.random.default_rng(55)
    days = pd.bdate_range("2025-01-02", periods=20, name="date")
    syms = pd.Index([f"S{i:02d}" for i in range(15)], name="symbol")
    r1 = pd.DataFrame(
        rng.normal(scale=0.01, size=(20, 15)).clip(-0.08, 0.08), index=days, columns=syms
    )
    r1.iloc[0] = np.nan
    factor = pd.DataFrame(rng.normal(size=(20, 15)), index=days, columns=syms)

    ev1 = bridge.evaluate_panel_v1(factor, r1.shift(-1), min_observations=10, min_dates=10)
    _, summ1 = bridge.run_canonical_portfolios(
        factor, r1, decision_dates=days[:-2:3], min_members=2, min_periods=5
    )
    comp1 = bridge_rep.compare_predictive_vs_portfolio("f_scale", ev1, summ1)

    ev2 = bridge.evaluate_panel_v1(factor, (2.0 * r1).shift(-1), min_observations=10, min_dates=10)
    _, summ2 = bridge.run_canonical_portfolios(
        factor, 2.0 * r1, decision_dates=days[:-2:3], min_members=2, min_periods=5
    )
    comp2 = bridge_rep.compare_predictive_vs_portfolio("f_scale", ev2, summ2)

    # Rank IC is invariant to positive return scaling, whereas spread doubles
    assert np.isclose(comp1["predictive"]["ic_mean"], comp2["predictive"]["ic_mean"], atol=1e-12)
    assert np.isclose(
        2.0 * comp1["predictive"]["spread_mean"], comp2["predictive"]["spread_mean"], atol=1e-12
    )
    assert "ic_predicted_return" not in comp1["predictive"]
    assert "cagr" in comp1["portfolio"]

    # Verify v2 draft protocol exists alongside untouched v1.yaml
    v2_path = _REPO_ROOT / "analysis_v2/evaluation/protocol/v2_factor_evaluation.yaml"
    v2_text = v2_path.read_text(encoding="utf-8")
    assert 'protocol_version: "2.0-draft"' in v2_text
    assert 'ic_ir_metric: "true_ir"' in v2_text
    assert "method: BHY" in v2_text
    assert "require_unknown_diff_count: 0" in v2_text


def test_m5_bridge_resilience_against_dirty_legacy_panels():
    """Verify shadow helpers never crash on messy legacy inputs (dup axes, 0-close inf, empty overlap)."""
    rng = np.random.default_rng(777)
    days = pd.bdate_range("2025-01-02", periods=15)
    syms = pd.Index([f"S{i:02d}" for i in range(10)])

    # 1. Duplicate dates + mixed-case duplicate columns
    dup_days = days.append(pd.DatetimeIndex([days[-1]]))
    f_dup = pd.DataFrame(rng.normal(size=(16, 11)), index=dup_days, columns=[*syms, "s00"])
    r_clean = pd.DataFrame(rng.normal(scale=0.01, size=(15, 10)), index=days, columns=syms)
    res_dup = bridge.evaluate_panel_v1(f_dup, r_clean, min_observations=5, min_dates=5)
    assert res_dup.summary.n_ic == 15

    # 2. Zero close price -> pct_change() produces inf, must be sanitized to NaN
    close_zero = pd.DataFrame(100.0, index=days, columns=syms)
    close_zero.iloc[3, 0] = 0.0
    f_ok = pd.DataFrame(rng.normal(size=(15, 10)), index=days, columns=syms)
    leg_df = pd.DataFrame([{"factor": "f1", "ic_mean": 0.0, "ic_ir": 0.0}])
    sh_zero = bridge.shadow_compare_enhanced_metrics(
        {"f1": f_ok}, close_zero, leg_df, min_dates=5, min_stocks=5
    )
    assert len(sh_zero) == 1

    # 3. Empty date overlap -> must return empty/safe shadow output without raising
    f_disjoint = pd.DataFrame(
        1.0, index=pd.bdate_range("2020-01-02", periods=15), columns=syms
    )
    sh_empty = bridge.shadow_compare_enhanced_metrics(
        {"f1": f_disjoint}, close_zero.replace(0.0, 100.0), leg_df, min_dates=5, min_stocks=5
    )
    assert sh_empty.empty

    qg_empty = bridge.shadow_compare_quality_gate(
        f_disjoint, r_clean, types.SimpleNamespace(), factor_name="f_disjoint"
    )
    assert "shadow_error" in qg_empty
    assert qg_empty["ic_diff_count"] == 0
