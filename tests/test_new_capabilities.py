"""Tests for analysis_v2.data API surface additions"""

import pytest


def test_get_sector_fund_flow_exported():
    from analysis_v4.data._error import log_api_error
    from analysis_v3.data import _ensure_initialized
    _ensure_initialized()
    import analysis_v3.data as d
    assert hasattr(d, 'get_sector_fund_flow')


def test_get_stock_hk_daily_exported():
    import analysis_v3.data as d
    assert hasattr(d, 'get_stock_hk_daily')


def test_money_flow_loader_importable():
    from analysis_v2.data.money_flow import MoneyFlowLoader
    assert callable(MoneyFlowLoader)


def test_realtime_minute_importable():
    from analysis_v2.data.realtime_minute import MinuteFetcher
    assert callable(MinuteFetcher)


def test_ml_models_importable():
    from analysis_v2.ml.models import (
        build_lgbm_regressor,
        build_xgb_regressor,
        build_logistic_classifier,
        build_rf_classifier,
        build_svm_classifier,
        build_voting_ensemble,
        build_stacking_ensemble,
    )
    assert callable(build_lgbm_regressor)


def test_composite_optimizer_importable():
    from analysis_v2.mining.composite_optimizer import (
        perturb_weights,
        build_composite,
        evaluate_composite,
        gated_composite,
        ols_ensemble,
        select_low_correlation,
        optimize_composite,
    )
    assert callable(perturb_weights)


def test_mining_init_exports():
    import analysis_v2.mining as m
    assert hasattr(m, "build_composite")
    assert hasattr(m, "evaluate_composite")
    assert hasattr(m, "optimize_composite")
    assert hasattr(m, "perturb_weights")
    assert hasattr(m, "ols_ensemble")
    assert hasattr(m, "gated_composite")
    assert hasattr(m, "select_low_correlation")


def test_akshare_hk_normalize():
    from analysis_v2.data.akshare_adapter import _normalize_hk_symbol
    assert _normalize_hk_symbol("00700") == "00700.HK"
    assert _normalize_hk_symbol("0700.HK") == "00700.HK"
    assert _normalize_hk_symbol("00700.HK") == "00700.HK"
    assert _normalize_hk_symbol("700.HK") == "00700.HK"
    assert _normalize_hk_symbol("AAPL") is None


def test_plans_contains_concepts():
    from analysis_v2.data_download.plans import PLANS
    assert "concepts" in PLANS
    assert PLANS["concepts"].name == "concepts"
    assert len(PLANS["concepts"].stages) >= 1
