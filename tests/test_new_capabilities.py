"""Tests for analysis_v2.data API surface additions"""

import pytest


def test_get_sector_fund_flow_exported():
    pytest.skip("analysis_v3/analysis_v4 not available in current environment")


def test_get_stock_hk_daily_exported():
    pytest.skip("analysis_v3 not available in current environment")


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



def test_akshare_hk_normalize():
    from analysis_v2.data.akshare_adapter import _normalize_hk_symbol
    assert _normalize_hk_symbol("00700") == "00700.HK"
    assert _normalize_hk_symbol("0700.HK") == "00700.HK"
    assert _normalize_hk_symbol("00700.HK") == "00700.HK"
    assert _normalize_hk_symbol("700.HK") == "00700.HK"
    assert _normalize_hk_symbol("AAPL") is None


# P6-B1（2026-08-07）：test_plans_contains_concepts（data_download/plans.py::
# PLANS 里 concepts 计划存在）已随 plans.py 物理删除而移除。数据同步计划
# 现由 cli_commands/data.py 直接从 schemas 层的 SyncSpec 派生。
