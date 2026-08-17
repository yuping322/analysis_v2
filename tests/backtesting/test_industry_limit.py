"""Industry exposure cap enforces ±5% per industry on the target portfolio."""
import pandas as pd

from analysis_v2.backtesting.runner import apply_industry_limit
import pytest

# `single_factor_backtest` 需要可选依赖 vectorbt（pyproject extra: backtesting）。
# CI 装的是 `pip install -e .[dev]`，默认 `uv sync` 也不装它——没有这道守卫时
# 本文件的用例在这两种环境下全部 ImportError 失败，把"环境没装可选依赖"伪装
# 成"回测坏了"，淹没真正的失败信号。
pytest.importorskip(
    "vectorbt", reason="回测引擎需要可选依赖 vectorbt（extra: backtesting）"
)


def test_industry_cap_scales_overweight():
    weights = {f"S{i:04d}": 0.05 for i in range(20)}  # 20 stocks, all 0.05 = 100%
    ind = {f"S{i:04d}": "Tech" for i in range(20)}
    capped = apply_industry_limit(weights, ind, limit_pct=0.50)
    tech_total = sum(w for sym, w in capped.items() if ind[sym] == "Tech")
    assert abs(tech_total - 0.50) < 1e-9


def test_industry_cap_under_limit_unchanged():
    weights = {f"S{i:04d}": 0.01 for i in range(10)}  # 10 stocks, 0.01 each
    ind = {f"S{i:04d}": "Bank" for i in range(10)}
    capped = apply_industry_limit(weights, ind, limit_pct=0.50)
    assert capped == weights


def test_industry_cap_multi_industry_only_overweight_scales():
    weights = {f"S{i:04d}": 0.05 for i in range(20)}  # Tech 50%
    weights.update({f"B{i:04d}": 0.025 for i in range(20)})  # Bank 50%
    ind = {f"S{i:04d}": "Tech" for i in range(20)}
    ind.update({f"B{i:04d}": "Bank" for i in range(20)})
    capped = apply_industry_limit(weights, ind, limit_pct=0.40)
    tech_total = sum(w for sym, w in capped.items() if ind[sym] == "Tech")
    bank_total = sum(w for sym, w in capped.items() if ind[sym] == "Bank")
    assert abs(tech_total - 0.40) < 1e-9
    assert abs(bank_total - 0.40) < 1e-9


def test_industry_cap_empty_inputs():
    assert apply_industry_limit({}, {}, 0.05) == {}
    assert apply_industry_limit({"A": 0.1}, {}, 0.05) == {"A": 0.1}


def test_industry_cap_default_5pct():
    weights = {f"S{i:04d}": 0.10 for i in range(20)}  # 200% weight
    ind = {f"S{i:04d}": "Tech" for i in range(20)}
    capped = apply_industry_limit(weights, ind)
    tech_total = sum(w for sym, w in capped.items() if ind[sym] == "Tech")
    assert abs(tech_total - 0.05) < 1e-9


# ── Wiring into single_factor_backtest (Phase 2.10) ───────────────────────
import numpy as np


def _make_industry_concentrated_ohlcv(n_dates=20, n_syms=10, seed=42):
    """Synthetic panel where top-quantile symbols are all in one industry.

    Returns (ohlcv, factor, industry_map).
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n_dates)
    cols = [f"S{i:04d}" for i in range(n_syms)]

    # Stable positive prices (avoid NaN in vectorbt)
    prices = 10.0 + np.abs(rng.standard_normal((n_dates, n_syms)).cumsum(axis=0))
    close = pd.DataFrame(prices, index=idx, columns=cols)

    # Factor: top 2 always Tech, rest bottom
    factor = pd.DataFrame(-10.0, index=idx, columns=cols)
    factor.iloc[:, 0] = 10.0  # S0000 always top
    factor.iloc[:, 1] = 9.0   # S0001 always 2nd

    # OHLCV in MultiIndex (date, symbol) format
    rows = []
    for d in idx:
        for c in cols:
            p = float(close.at[d, c])
            rows.append((d, c, p, p, p, p, 1_000_000.0))
    ohlcv = pd.DataFrame(rows, columns=["date", "symbol", "open", "high", "low", "close", "volume"])
    ohlcv = ohlcv.set_index(["date", "symbol"])

    industry_map = {f"S{i:04d}": "Tech" if i < 2 else "Bank" for i in range(n_syms)}
    return ohlcv, factor, industry_map


def test_industry_limit_wired_into_single_factor_backtest():
    """industry_limit_pct>0 must actually change the equity curve / trades."""
    from analysis_v2.backtesting.engine import single_factor_backtest

    ohlcv, factor, ind_map = _make_industry_concentrated_ohlcv()

    common = dict(
        factor_name="test",
        n_quantiles=5,
        enable_limit_filter=False,
        enable_market_impact=False,
        proactive_stop_loss=False,
    )

    result_off = single_factor_backtest(
        ohlcv=ohlcv, factor=factor, industry_limit_pct=0.0, **common,
    )
    result_on = single_factor_backtest(
        ohlcv=ohlcv, factor=factor,
        industry_limit_pct=0.5, industry_map=ind_map, **common,
    )

    eq_off = np.asarray(result_off.equity_curve, dtype=float)
    eq_on = np.asarray(result_on.equity_curve, dtype=float)
    assert eq_off.size > 0
    assert eq_on.size > 0
    diff = float(np.abs(eq_off - eq_on).sum())
    assert diff > 1.0, f"industry_limit_pct had no effect (eq diff={diff})"


def test_industry_limit_lazy_loads_industry_map_when_omitted():
    """industry_map=None → engine tries to lazy-load from FactorCache.
    If no cache hit, it should silently skip without crashing.
    """
    from analysis_v2.backtesting.engine import single_factor_backtest

    ohlcv, factor, _ = _make_industry_concentrated_ohlcv()
    # No industry_map passed — should not crash, just skip the limit
    result = single_factor_backtest(
        ohlcv=ohlcv, factor=factor,
        industry_limit_pct=0.5,  # requested, but no map → no-op
        n_quantiles=5,
        enable_limit_filter=False,
        enable_market_impact=False,
        proactive_stop_loss=False,
    )
    assert result is not None
    assert len(result.equity_curve) > 0
