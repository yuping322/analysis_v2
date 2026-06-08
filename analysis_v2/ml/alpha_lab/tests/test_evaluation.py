"""Unit tests for evaluation module."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

logging.basicConfig(level=logging.WARNING)

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))


def _make_wide(n_dates: int = 100, n_stocks: int = 200, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_dates, freq="D")
    syms = [f"{i:06d}.XSHE" for i in range(n_stocks)]
    factor_vals = rng.normal(size=(n_dates, n_stocks))
    ret_vals = rng.normal(loc=0.001, scale=0.02, size=(n_dates, n_stocks))
    f_w = pd.DataFrame(factor_vals, index=dates, columns=syms)
    r_w = pd.DataFrame(ret_vals, index=dates, columns=syms)
    return f_w, r_w


def test_evaluate_factor_random():
    from analysis_v2.ml.alpha_lab.evaluation import evaluate_factor

    f_w, r_w = _make_wide()
    res = evaluate_factor("test", "test", f_w, r_w)
    assert res.name == "test"
    assert res.n_dates > 50
    assert 0.0 <= res.total_score <= 100.0
    assert res.grade in ["A+", "A", "A-", "B+", "B", "B-", "C+", "C", "C-", "D"]


def test_evaluate_factor_real_factor():
    from analysis_v2.ml.alpha_lab.data import load_factor_panel
    from analysis_v2.ml.alpha_lab.evaluation import evaluate_factor

    fp, rp, _ = load_factor_panel(years=(2026,), min_coverage=0.5, cache_to_parquet=True)
    f_w = fp["market_cap"].unstack(level=1)
    r_w = rp["future_return_1d"].unstack(level=1)
    common_dates = f_w.index.intersection(r_w.index)
    common_syms = f_w.columns.intersection(r_w.columns)
    f_w = f_w.loc[common_dates, common_syms]
    r_w = r_w.loc[common_dates, common_syms]
    res = evaluate_factor("market_cap", "market_cap", f_w, r_w)
    assert res.error is None or res.grade != "D"
    assert 0.0 <= res.total_score <= 100.0


def test_walk_forward_eval_random():
    from analysis_v2.ml.alpha_lab.evaluation import walk_forward_eval

    f_w, r_w = _make_wide()
    res = walk_forward_eval("test", "test", f_w, r_w, n_splits=3, train_years=0.3, val_years=0.1)
    assert res.n_splits > 0
    assert isinstance(res.avg_train_ic_ir, float)
    assert isinstance(res.avg_val_ic_ir, float)


def test_walk_forward_eval_insufficient_data():
    from analysis_v2.ml.alpha_lab.evaluation import walk_forward_eval

    f_w, r_w = _make_wide(n_dates=20, n_stocks=20)
    res = walk_forward_eval("test", "test", f_w, r_w)
    assert res.n_splits == 0
    assert not res.passed


def test_backtest_runner_random():
    from analysis_v2.ml.alpha_lab.evaluation import run_backtest

    f_w, r_w = _make_wide()
    res = run_backtest("test", "test", f_w, r_w, n_quantiles=5)
    assert res.name == "test"
    assert isinstance(res.sharpe_ratio, float)
    assert isinstance(res.max_drawdown, float)


# ─────────────────────────────────────────────────────────────────────────
# Fix 3: FactorEvalResult.to_dict() 不再 pop/改名 regime_spread
# ─────────────────────────────────────────────────────────────────────────


class TestFactorEvalResultDictContract:
    """验证 ``FactorEvalResult.to_dict()`` 不再把 ``regime_spread`` 改为 ``spread_top_bottom``。

    旧版 ``to_dict``:
        d = asdict(self)
        d["spread_top_bottom"] = d.pop("regime_spread")  # ← 误导:含义是 IC regime
        return d
    新版: 直接返回 asdict(self),键名如实反映字段名。
    """

    def test_field_name_uses_regime_spread(self):
        from analysis_v2.ml.alpha_lab.evaluation.full_evaluator import FactorEvalResult

        r = FactorEvalResult(name="x", expression="x", n_dates=100)
        assert hasattr(r, "regime_spread"), "regime_spread 字段应存在"
        # 旧名应不存在
        assert not hasattr(r, "spread_top_bottom"), (
            "spread_top_bottom 字段名应已被移除(避免字段含义混淆)"
        )

    def test_to_dict_emits_regime_spread(self):
        from analysis_v2.ml.alpha_lab.evaluation.full_evaluator import FactorEvalResult

        r = FactorEvalResult(
            name="x", expression="x", n_dates=100, regime_spread=0.0123
        )
        d = r.to_dict()
        assert "regime_spread" in d, "to_dict 应输出 regime_spread 键"
        assert d["regime_spread"] == 0.0123

    def test_to_dict_does_not_emit_old_key(self):
        from analysis_v2.ml.alpha_lab.evaluation.full_evaluator import FactorEvalResult

        r = FactorEvalResult(
            name="x", expression="x", n_dates=100, regime_spread=0.5
        )
        d = r.to_dict()
        assert "spread_top_bottom" not in d, (
            "to_dict 不应再输出 spread_top_bottom 键(语义错误,实际是 IC regime 差)"
        )

    def test_to_dict_returns_dataclass_asdict(self):
        """to_dict 应等价于 dataclasses.asdict,无任何 rename。"""
        from dataclasses import asdict

        from analysis_v2.ml.alpha_lab.evaluation.full_evaluator import FactorEvalResult

        r = FactorEvalResult(
            name="x",
            expression="x",
            n_dates=100,
            regime_spread=0.1,
            annualized_spread=0.2,
            monotonicity=0.3,
        )
        d = r.to_dict()
        expected = asdict(r)
        assert d == expected, "to_dict 输出与 asdict 应完全一致"

    def test_annualized_spread_distinct_from_regime_spread(self):
        """字段语义清晰区分: annualized_spread 是 quintile spread, regime_spread 是 IC regime 差。"""
        from analysis_v2.ml.alpha_lab.evaluation.full_evaluator import FactorEvalResult

        r = FactorEvalResult(
            name="x",
            expression="x",
            n_dates=100,
            regime_spread=0.005,        # IC regime 差(小)
            annualized_spread=0.15,     # quintile annualized spread(大)
        )
        assert r.annualized_spread != r.regime_spread
        d = r.to_dict()
        assert d["annualized_spread"] == 0.15
        assert d["regime_spread"] == 0.005


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
