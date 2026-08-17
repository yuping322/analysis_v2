"""
Tests for run_lookahead_audit — single-factor lookahead bias audit API.

Coverage:
  - classify_factor: 各 class 关键代表因子
  - Detector 1 (expr lookahead): shift(-1) 触发 d1=2；future_ 前缀触发 d1=1
  - Detector 2 (IC 错位): 同日收益相关远强于次日收益 → d2=2；反号 → d2=1
  - Detector 4 (IR vs n_dates): 高 IR + 薄样本 → d2=2
  - Detector 5 (经济先验): production_pool + 异常 IR → d5=2
  - label / meta_data: 跳过 IC 检测，只跑 d1
  - 薄样本 (n_dates<30): d2=2 (保守)
  - 完整端到端 result 数据契约

参考: docs/plans/audit_lookahead_fullscan_20260723.md
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation.statistics.audit import (
    LookaheadAuditResult,
    classify_factor,
    run_lookahead_audit,
)


# ─────────────────── fixtures ───────────────────


@pytest.fixture
def panels_clean():
    """100 dates × 50 symbols 的随机 factor + close，无 lookahead."""
    np.random.seed(0)
    dates = pd.date_range("2024-01-01", periods=100, freq="D")
    syms = [f"S{i:03d}" for i in range(50)]
    factor = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=syms)
    # close 随机游走，与 factor 无任何相关
    close = pd.DataFrame(
        100.0 + np.cumsum(np.random.randn(100, 50) * 0.5, axis=0),
        index=dates,
        columns=syms,
    )
    return factor, close


@pytest.fixture
def panels_lookahead():
    """构造一个含 lookahead 的 factor：factor = next_day_return + noise.

    应触发 d2: 同日收益相关远强于次日收益（因为它就是同日 ret 本身）。
    """
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=200, freq="D")
    syms = [f"S{i:03d}" for i in range(50)]
    close = pd.DataFrame(
        100.0 + np.cumsum(np.random.randn(200, 50) * 0.5, axis=0),
        index=dates,
        columns=syms,
    )
    rets_t = close.pct_change()
    # factor = 同日收益 + 小噪声 → 与 t 强相关，与 t+1 弱相关
    factor = rets_t + 0.01 * np.random.randn(200, 50)
    factor.iloc[0] = np.nan
    return factor, close


# ─────────────────── classify_factor ───────────────────


class TestClassifyFactor:
    @pytest.mark.parametrize(
        ("name", "expected_class"),
        [
            ("future_return_1d", "label"),
            ("returns_5d", "label"),
            ("date", "meta_data"),
            ("symbol", "meta_data"),
            ("close", "raw_price_volume"),
            ("volume", "raw_price_volume"),
            ("dt_strength", "event_flow"),
            ("block_deal_summary", "event_flow"),
            ("raw_money_flow_super_large_net_inflow_lag0", "event_flow"),
            ("raw_daily_amount_lag5", "raw_price_volume"),
            ("alpha101_022", "derived_alpha"),
            ("qlib_alpha158_MA5", "derived_alpha"),
            ("talib_rsi_14", "derived_alpha"),
            ("prod_amt_std", "derived_alpha"),
            ("emac_20", "derived_alpha"),
            ("cr_20", "derived_alpha"),
            ("rsi", "derived_alpha"),
            ("cpi_yoy", "macro_factor"),
        ],
    )
    def test_class(self, name, expected_class):
        cls, _ = classify_factor(name, None)
        assert cls == expected_class, f"{name} → {cls} (expected {expected_class})"

    def test_registry_meta_defense_event(self):
        cls, sub = classify_factor("xyz", {"category": "defense_event"})
        assert cls == "event_flow"
        assert sub == "defense_event"

    def test_registry_meta_fundamental(self):
        cls, sub = classify_factor("xyz", {"category": "fundamental"})
        assert cls == "derived_alpha"
        assert sub == "fundamental"

    def test_unknown_falls_to_other(self):
        cls, sub = classify_factor("totally_unknown_factor", None)
        assert cls == "derived_alpha"
        assert sub == "other"

    def test_lag_family_subclass(self):
        cls, sub = classify_factor("raw_daily_close_lag10", None)
        assert cls == "raw_price_volume"
        assert sub == "raw_daily_close_lag"


# ─────────────────── Detector 1 ───────────────────


class TestDetector1:
    def test_shift_negative(self, panels_clean):
        factor, close = panels_clean
        r = run_lookahead_audit(
            factor,
            close,
            factor_name="test_x",
            expr_str="close.shift(-1) / close - 1",
            n_dates_ic=100,
            ic_ir=0.0,
        )
        assert r.d1_score == 2
        assert r.level in ("critical", "high")

    def test_factor_name_future_prefix(self, panels_clean):
        factor, close = panels_clean
        r = run_lookahead_audit(
            factor,
            close,
            factor_name="future_xxx",
            expr_str=None,
            n_dates_ic=100,
            ic_ir=0.0,
        )
        assert r.d1_score == 1

    def test_clean_factor_no_d1(self, panels_clean):
        factor, close = panels_clean
        r = run_lookahead_audit(
            factor,
            close,
            factor_name="momentum_5d",
            expr_str="close / close.shift(5) - 1",
            n_dates_ic=100,
            ic_ir=0.0,
        )
        assert r.d1_score == 0


# ─────────────────── Detector 2 ───────────────────


class TestDetector2:
    def test_lookahead_factor_triggers_d2(self, panels_lookahead):
        factor, close = panels_lookahead
        r = run_lookahead_audit(
            factor,
            close,
            factor_name="leaky_factor",
            expr_str=None,
            n_dates_ic=200,
            ic_ir=None,
        )
        # factor ≈ rets_t → |ic_wrong| >> |ic_correct|
        assert r.d2_score >= 1
        assert not np.isnan(r.ic_wrong_mean)
        assert abs(r.ic_wrong_mean) > abs(r.ic_correct_mean) or r.sign_flip

    def test_clean_factor_no_d2(self, panels_clean):
        factor, close = panels_clean
        # factor 与 close 独立，IC 都近 0；小样本噪声可能触发 sign_flip
        # 改用宽松判定: d2_score 不应达到 2 (即不应远超)
        r = run_lookahead_audit(
            factor,
            close,
            factor_name="independent_factor",
            expr_str=None,
            n_dates_ic=100,
            ic_ir=0.0,
        )
        assert r.d2_score < 2
        assert abs(r.ic_correct_mean) < 0.2
        assert abs(r.ic_wrong_mean) < 0.2

    def test_thin_sample_triggers_d2(self, panels_clean):
        factor, close = panels_clean
        # n_dates_ic < 30 → d2_score = 2 (保守)
        r = run_lookahead_audit(
            factor,
            close,
            factor_name="thin_factor",
            n_dates_ic=10,
            ic_ir=0.0,
        )
        assert r.d2_score == 2


# ─────────────────── Detector 4 ───────────────────


class TestDetector4:
    def test_high_ir_thin_sample(self, panels_clean):
        factor, close = panels_clean
        r = run_lookahead_audit(
            factor,
            close,
            factor_name="x",
            n_dates_ic=20,
            ic_ir=6.0,
        )
        # |IR|=6 + n_dates=20 < 30 → d4=2
        assert r.d4_score == 2

    def test_high_ir_thick_sample(self, panels_clean):
        factor, close = panels_clean
        r = run_lookahead_audit(
            factor,
            close,
            factor_name="x",
            n_dates_ic=200,
            ic_ir=6.0,
        )
        # |IR|=6 + n_dates=200 ≥ 60 → d4=2
        assert r.d4_score == 2

    def test_moderate_ir_thick_sample(self, panels_clean):
        factor, close = panels_clean
        r = run_lookahead_audit(
            factor,
            close,
            factor_name="x",
            n_dates_ic=200,
            ic_ir=4.0,
        )
        # 3 ≤ |IR| < 5 + n_dates ≥ 60 → d4=1
        assert r.d4_score == 1

    def test_low_ir(self, panels_clean):
        factor, close = panels_clean
        r = run_lookahead_audit(
            factor,
            close,
            factor_name="x",
            n_dates_ic=200,
            ic_ir=1.0,
        )
        assert r.d4_score == 0


# ─────────────────── Detector 5 ───────────────────


class TestDetector5:
    def test_production_pool_high_ir(self, panels_clean):
        factor, close = panels_clean
        r = run_lookahead_audit(
            factor,
            close,
            factor_name="prod_xxx",
            n_dates_ic=200,
            ic_ir=8.0,
        )
        # subclass=production_pool, prior=2, |IR|=8 > median*2=2.0 → d5=2
        assert r.d5_score == 2

    def test_alpha101_low_prior(self, panels_clean):
        factor, close = panels_clean
        r = run_lookahead_audit(
            factor,
            close,
            factor_name="alpha101_xxx",
            n_dates_ic=200,
            ic_ir=8.0,
        )
        # subclass=alpha101, prior=0 → d5=0
        assert r.d5_score == 0


# ─────────────────── label / meta_data 跳过 ───────────────────


class TestLabelMeta:
    def test_label_skips_ic(self, panels_clean):
        factor, close = panels_clean
        r = run_lookahead_audit(
            factor,
            close,
            factor_name="future_return_1d",
            expr_str="close.shift(-1) / close - 1",
            n_dates_ic=100,
            ic_ir=None,
        )
        assert r.factor_class == "label"
        assert r.d2_score == 0
        assert r.d4_score == 0
        assert r.d5_score == 0
        assert r.d1_score == 2  # expr lookahead
        assert np.isnan(r.ic_correct_mean)
        assert np.isnan(r.ic_wrong_mean)
        assert r.lookahead_score == 60.0  # 2 * 30
        assert r.level == "high"

    def test_meta_data_skips_all_detectors(self, panels_clean):
        factor, close = panels_clean
        r = run_lookahead_audit(
            factor,
            close,
            factor_name="symbol",
            n_dates_ic=100,
            ic_ir=None,
        )
        assert r.factor_class == "meta_data"
        assert r.d1_score == 0
        assert r.d2_score == 0
        assert r.d4_score == 0
        assert r.d5_score == 0
        assert r.lookahead_score == 0.0
        assert r.level == "low"


# ─────────────────── 总分 + level ───────────────────


class TestScoring:
    def test_critical_score(self, panels_clean):
        factor, close = panels_clean
        r = run_lookahead_audit(
            factor,
            close,
            factor_name="prod_xxx",
            expr_str="close.shift(-1) / close - 1",
            n_dates_ic=20,
            ic_ir=8.0,
        )
        # d1=2, d2=2 (thin n_dates), d4=2, d5=2 (production + |IR|=8)
        # total = 2*30 + 2*25 + 2*20 + 2*10 = 170
        assert r.d1_score == 2
        assert r.d2_score == 2
        assert r.d4_score == 2
        assert r.d5_score == 2
        assert r.lookahead_score == 170.0
        assert r.level == "critical"

    def test_low_score_clean_factor(self, panels_clean):
        factor, close = panels_clean
        r = run_lookahead_audit(
            factor,
            close,
            factor_name="alpha101_001",
            expr_str="close / close.shift(20) - 1",
            n_dates_ic=200,
            ic_ir=1.0,
        )
        # alpha101 prior=0 不触发 d5；ic_ir=1.0 不触发 d4; d1 也清白
        # 小样本噪声可能触发 d2=1（sign_flip），但 score 不应高
        assert r.d1_score == 0
        assert r.d4_score == 0
        assert r.d5_score == 0
        assert r.lookahead_score <= 25  # 至多 d2=1
        assert r.level in ("low", "medium")


# ─────────────────── 数据契约 ───────────────────


class TestDataContract:
    def test_result_to_dict(self, panels_clean):
        factor, close = panels_clean
        r = run_lookahead_audit(
            factor,
            close,
            factor_name="test_x",
            n_dates_ic=100,
            ic_ir=1.0,
        )
        d = r.to_dict()
        expected_keys = {
            "factor_name",
            "factor_class",
            "subclass",
            "d1_score",
            "d2_score",
            "d4_score",
            "d5_score",
            "lookahead_score",
            "level",
            "ic_correct_mean",
            "ic_wrong_mean",
            "sign_flip",
            "n_dates_ic",
            "ic_ir",
            "coverage",
            "failure_reasons",
            "details",
        }
        assert set(d.keys()) == expected_keys

    def test_result_is_dataclass(self, panels_clean):
        from dataclasses import is_dataclass

        factor, close = panels_clean
        r = run_lookahead_audit(
            factor,
            close,
            factor_name="x",
            n_dates_ic=100,
            ic_ir=1.0,
        )
        assert is_dataclass(r)
        assert isinstance(r, LookaheadAuditResult)


# ─────────────────── 缺省参数 ───────────────────


class TestDefaults:
    def test_n_dates_ic_inferred_from_panel(self, panels_clean):
        factor, close = panels_clean
        r = run_lookahead_audit(factor, close, factor_name="x")
        # 默认从面板非全 NaN 行数推断
        assert r.n_dates_ic == 100.0

    def test_coverage_inferred(self, panels_clean):
        factor, close = panels_clean
        r = run_lookahead_audit(factor, close, factor_name="x")
        assert r.coverage == 1.0  # 全无 NaN

    def test_ic_ir_none_d4_zero(self, panels_clean):
        factor, close = panels_clean
        r = run_lookahead_audit(factor, close, factor_name="x")
        assert r.d4_score == 0
        assert np.isnan(r.ic_ir)
