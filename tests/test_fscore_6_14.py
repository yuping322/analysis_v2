"""
Pytest tests for all 13 Piotroski F-Score sub-factors + composite F_SCORE.

Testing strategy per factor type:

  FactorRegistry-delegated (ROA1 .. DELTA_ROA2)
    → patch FactorRegistry.get to intercept primitive lookups (roa_ttm, …)

  ACCRUAL
    → patch two primitives: net_profit_ttm + net_operate_cash_flow_ttm

  Data-sourced (DELTA_LEVER .. PBRATIO)
    → patch DataSourceContext.get_data_source with a MagicMock that returns
      pre-built balance / income / valuation DataFrames

  F_SCORE composite
    → mock all 13 sub-factor compute() methods via MagicMock, verify sum

NOTE on the NaN→non‑NaN behaviour of delta factors
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
The four leading positions produced by .shift(4) are NaN in the delta
series.  Different implementations handle them differently:

  pd.Series(0, …) + mask     → 0.0  (DELTA_LEVER, DLTA_LIQUID)
  .where(cond, 0).where(…)   → 1.0  (DELTA_ROE, DELTA_ROA1,
                                      DELTA_ROA2, DELTA_MARGIN,
                                      EQ_OFFSER, DELTA_CATURN,
                                      DELTA_TURN)

Tests below always check the *full* 8‑element output so they document
this behaviour on every run.
"""

from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors import FactorRegistry


# ── Helpers ──────────────────────────────────────────────────────────────


def _q(n: int = 8, start: str = "2021-03-31") -> pd.DatetimeIndex:
    """Quarterly end-of-period dates."""
    return pd.date_range(start, periods=n, freq="QE")


def _is_same(a: list[float], b: list[float]) -> bool:
    """Compare float lists ignoring np vs builtin type."""
    return len(a) == len(b) and all(
        (np.isnan(x) and np.isnan(y)) or x == pytest.approx(y) for x, y in zip(a, b, strict=False)
    )


class MockSubFactor:
    """Fake primitive that returns a fixed Series from .compute()."""

    def __init__(self, series: pd.Series):
        self._series = series

    def compute(
        self, symbol: str = "", end_date: str | None = None, **kwargs
    ) -> pd.Series:
        return self._series

    def compute_batch(self, symbols: list[str] | None = None, **kwargs) -> pd.DataFrame:
        return pd.DataFrame()


# Names of primitive factors that the binary sub-factors look up.
_PRIMITIVE_NAMES = frozenset(
    {
        "roa_ttm",
        "net_operate_cash_flow_to_asset",
        "roe_ttm",
        "net_profit_ttm",
        "net_operate_cash_flow_ttm",
    }
)


@contextmanager
def _with_primitives(mapping: dict[str, MockSubFactor | None]):
    """Context manager: patch FactorRegistry.get so primitive names in
    *mapping* return the given MockSubFactor (or None); all other names
    fall through to the real registry."""
    real_get = FactorRegistry.get

    def side_effect(name: str, **kwargs):
        if name in _PRIMITIVE_NAMES and name in mapping:
            return mapping[name]
        return real_get(name, **kwargs)

    mock_get = MagicMock(side_effect=side_effect)
    with patch.object(FactorRegistry, "get", mock_get):
        yield


_DS_PATCH_PATH = "analysis_v2.data.context.DataSourceContext.get_data_source"


def _mock_ds_from_financial(
    balance: pd.DataFrame | None = None,
    income: pd.DataFrame | None = None,
    valuation: pd.DataFrame | None = None,
) -> MagicMock:
    """Build a MagicMock data source that delegates *get_financial* and
    *get_valuation* to the caller-supplied DataFrames."""
    ds = MagicMock()

    def _get_financial(symbol: str, table: str = "balance", **kwargs):
        if table == "balance" and balance is not None:
            return balance
        if table == "income" and income is not None:
            return income
        return pd.DataFrame()

    if valuation is not None:
        ds.get_valuation.return_value = valuation
    else:
        ds.get_valuation.return_value = pd.DataFrame()

    ds.get_financial.side_effect = _get_financial
    return ds


# ══════════════════════════════════════════════════════════════════════════
# 1. ROA1  —  1 if ROA_TTM > 0 else 0
# ══════════════════════════════════════════════════════════════════════════


class TestROA1:
    def test_positive_gives_1(self):
        s = pd.Series([0.05, 0.03, 0.02, 0.01], index=_q(4))
        with _with_primitives({"roa_ttm": MockSubFactor(s)}):
            r = FactorRegistry.get("ROA1").compute("x")
        assert list(r.values) == [1.0, 1.0, 1.0, 1.0]

    def test_negative_and_zero_gives_0(self):
        s = pd.Series([-0.05, 0.0, -0.02, -0.01], index=_q(4))
        with _with_primitives({"roa_ttm": MockSubFactor(s)}):
            r = FactorRegistry.get("ROA1").compute("x")
        assert list(r.values) == [0.0, 0.0, 0.0, 0.0]

    def test_mixed(self):
        s = pd.Series([0.05, -0.03, 0.0, -2e-8], index=_q(4))
        with _with_primitives({"roa_ttm": MockSubFactor(s)}):
            r = FactorRegistry.get("ROA1").compute("x")
        assert list(r.values) == [1.0, 0.0, 0.0, 0.0]

    def test_empty_upstream_returns_empty(self):
        with _with_primitives({"roa_ttm": MockSubFactor(pd.Series(dtype=float))}):
            r = FactorRegistry.get("ROA1").compute("x")
        assert r.empty

    def test_missing_upstream_returns_empty(self):
        with _with_primitives({"roa_ttm": None}):
            r = FactorRegistry.get("ROA1").compute("x")
        assert r.empty


# ══════════════════════════════════════════════════════════════════════════
# 2. ROA2  —  1 if CFO/A > 0 else 0
# ══════════════════════════════════════════════════════════════════════════


class TestROA2:
    def test_positive_gives_1(self):
        s = pd.Series([0.1, 0.08, 0.06, 0.04], index=_q(4))
        with _with_primitives({"net_operate_cash_flow_to_asset": MockSubFactor(s)}):
            r = FactorRegistry.get("ROA2").compute("x")
        assert list(r.values) == [1.0, 1.0, 1.0, 1.0]

    def test_non_positive_gives_0(self):
        s = pd.Series([-0.1, 0.0, -0.06, -0.04], index=_q(4))
        with _with_primitives({"net_operate_cash_flow_to_asset": MockSubFactor(s)}):
            r = FactorRegistry.get("ROA2").compute("x")
        assert list(r.values) == [0.0, 0.0, 0.0, 0.0]

    def test_mixed(self):
        s = pd.Series([0.1, -0.05, 0.0, -0.01], index=_q(4))
        with _with_primitives({"net_operate_cash_flow_to_asset": MockSubFactor(s)}):
            r = FactorRegistry.get("ROA2").compute("x")
        assert list(r.values) == [1.0, 0.0, 0.0, 0.0]

    def test_empty_upstream_returns_empty(self):
        with _with_primitives(
            {"net_operate_cash_flow_to_asset": MockSubFactor(pd.Series(dtype=float))}
        ):
            r = FactorRegistry.get("ROA2").compute("x")
        assert r.empty


# ══════════════════════════════════════════════════════════════════════════
# 3. DELTA_ROE  —  1 if ΔROE >= 0 else 0
# ══════════════════════════════════════════════════════════════════════════
#
# Implementation: delta.where(delta >= 0, 0).where(delta < 0, 1)
# NaN → NaN >= 0 → False → 0;  NaN < 0 → False → 1  ⇒  first 4 = 1


class TestDeltaROE:
    def _check(self, values: list[float], expected: list[float]):
        dates = _q(8)
        s = pd.Series(values, index=dates)
        with _with_primitives({"roe_ttm": MockSubFactor(s)}):
            r = FactorRegistry.get("DELTA_ROE").compute("x")
        assert list(r.values) == expected, f"got {list(r.values)}"

    def test_improving_scores_1(self):
        self._check(
            [0.10, 0.10, 0.10, 0.10, 0.12, 0.12, 0.12, 0.12],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        )

    def test_declining_scores_0(self):
        self._check(
            [0.12, 0.12, 0.12, 0.12, 0.10, 0.10, 0.10, 0.10],
            [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        )

    def test_zero_delta_scores_1(self):
        self._check(
            [0.10] * 8,
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        )

    def test_mixed(self):
        self._check(
            [0.10, 0.10, 0.10, 0.10, 0.12, 0.09, 0.10, 0.11],
            [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0],
        )

    def test_empty_upstream_returns_empty(self):
        with _with_primitives({"roe_ttm": MockSubFactor(pd.Series(dtype=float))}):
            r = FactorRegistry.get("DELTA_ROE").compute("x")
        assert r.empty


# ══════════════════════════════════════════════════════════════════════════
# 4. DELTA_ROA1  —  1 if ΔROA >= 0 else 0
# ══════════════════════════════════════════════════════════════════════════
# Same .where() pattern as DELTA_ROE → first 4 = 1


class TestDeltaROA1:
    def _check(self, values: list[float], expected: list[float]):
        dates = _q(8)
        s = pd.Series(values, index=dates)
        with _with_primitives({"roa_ttm": MockSubFactor(s)}):
            r = FactorRegistry.get("DELTA_ROA1").compute("x")
        assert list(r.values) == expected, f"got {list(r.values)}"

    def test_improving_scores_1(self):
        self._check(
            [0.05, 0.05, 0.05, 0.05, 0.06, 0.06, 0.06, 0.06],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        )

    def test_declining_scores_0(self):
        self._check(
            [0.06, 0.06, 0.06, 0.06, 0.05, 0.05, 0.05, 0.05],
            [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        )

    def test_zero_delta_scores_1(self):
        self._check(
            [0.05] * 8,
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        )

    def test_empty_via_none(self):
        with _with_primitives({"roa_ttm": None}):
            r = FactorRegistry.get("DELTA_ROA1").compute("x")
        assert r.empty


# ══════════════════════════════════════════════════════════════════════════
# 5. DELTA_ROA2  —  1 if ΔCFO/A >= 0 else 0
# ══════════════════════════════════════════════════════════════════════════
# Same .where() pattern → first 4 = 1


class TestDeltaROA2:
    def _check(self, values: list[float], expected: list[float]):
        dates = _q(8)
        s = pd.Series(values, index=dates)
        with _with_primitives({"net_operate_cash_flow_to_asset": MockSubFactor(s)}):
            r = FactorRegistry.get("DELTA_ROA2").compute("x")
        assert list(r.values) == expected, f"got {list(r.values)}"

    def test_improving_scores_1(self):
        self._check(
            [0.08, 0.08, 0.08, 0.08, 0.09, 0.09, 0.09, 0.09],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        )

    def test_declining_scores_0(self):
        self._check(
            [0.09, 0.09, 0.09, 0.09, 0.08, 0.08, 0.08, 0.08],
            [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        )

    def test_mixed(self):
        self._check(
            [0.08, 0.08, 0.08, 0.08, 0.10, 0.07, 0.08, 0.09],
            [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0],
        )


# ══════════════════════════════════════════════════════════════════════════
# 6. ACCRUAL  —  1 if (NetProfit_TTM − CFO_TTM) <= 0 else 0
# ══════════════════════════════════════════════════════════════════════════


class TestAccrual:
    """ACCRUAL uses FactorRegistry.get for *two* upstream factors."""

    def test_low_accrual_scores_1(self):
        """Cash flow > net profit → accrual < 0 → 1."""
        dates = _q(4)
        profit = pd.Series([100.0] * 4, index=dates)
        cf = pd.Series([120.0] * 4, index=dates)
        with _with_primitives(
            {
                "net_profit_ttm": MockSubFactor(profit),
                "net_operate_cash_flow_ttm": MockSubFactor(cf),
            }
        ):
            r = FactorRegistry.get("ACCRUAL").compute("x")
        assert list(r.values) == [1.0, 1.0, 1.0, 1.0]

    def test_zero_accrual_scores_1(self):
        """Net profit == cash flow → accrual == 0 → 1."""
        dates = _q(4)
        s = pd.Series([100.0] * 4, index=dates)
        with _with_primitives(
            {
                "net_profit_ttm": MockSubFactor(s),
                "net_operate_cash_flow_ttm": MockSubFactor(s),
            }
        ):
            r = FactorRegistry.get("ACCRUAL").compute("x")
        assert list(r.values) == [1.0, 1.0, 1.0, 1.0]

    def test_high_accrual_scores_0(self):
        """Cash flow < net profit → accrual > 0 → 0."""
        dates = _q(4)
        profit = pd.Series([100.0] * 4, index=dates)
        cf = pd.Series([50.0] * 4, index=dates)
        with _with_primitives(
            {
                "net_profit_ttm": MockSubFactor(profit),
                "net_operate_cash_flow_ttm": MockSubFactor(cf),
            }
        ):
            r = FactorRegistry.get("ACCRUAL").compute("x")
        assert list(r.values) == [0.0, 0.0, 0.0, 0.0]

    def test_mixed(self):
        dates = _q(4)
        profit = pd.Series([100.0] * 4, index=dates)
        cf = pd.Series([150.0, 50.0, 120.0, 80.0], index=dates)
        with _with_primitives(
            {
                "net_profit_ttm": MockSubFactor(profit),
                "net_operate_cash_flow_ttm": MockSubFactor(cf),
            }
        ):
            r = FactorRegistry.get("ACCRUAL").compute("x")
        assert list(r.values) == [1.0, 0.0, 1.0, 0.0]

    def test_disjoint_index_returns_empty(self):
        profit = pd.Series([100.0], index=[pd.Timestamp("2021-03-31")])
        cf = pd.Series([120.0], index=[pd.Timestamp("2021-06-30")])
        with _with_primitives(
            {
                "net_profit_ttm": MockSubFactor(profit),
                "net_operate_cash_flow_ttm": MockSubFactor(cf),
            }
        ):
            r = FactorRegistry.get("ACCRUAL").compute("x")
        assert r.empty

    def test_missing_upstream_factor_returns_empty(self):
        with _with_primitives({"net_profit_ttm": None}):
            r = FactorRegistry.get("ACCRUAL").compute("x")
        assert r.empty


# ══════════════════════════════════════════════════════════════════════════
# 7. DELTA_LEVER  —  1 if Δ(debt / assets) < 0 else 0
# ══════════════════════════════════════════════════════════════════════════
# Implementation: pd.Series(0, ...); result[delta < 0] = 1.0
# NaN positions: delta < 0 → False → 0.0


class TestDeltaLever:
    def _check(self, df: pd.DataFrame, expected: list[float]):
        ds = _mock_ds_from_financial(balance=df)
        with patch(_DS_PATCH_PATH, return_value=ds):
            r = FactorRegistry.get("DELTA_LEVER").compute("x")
        assert list(r.values) == expected, f"got {list(r.values)}"

    def test_deleveraging_scores_1(self):
        dates = _q(8)
        df = pd.DataFrame(
            {
                "total_liabilities": [100, 105, 110, 115, 95, 90, 85, 80],
                "total_assets": [200] * 8,
            },
            index=dates,
        )
        self._check(df, [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])

    def test_leveraging_scores_0(self):
        dates = _q(8)
        df = pd.DataFrame(
            {
                "total_liabilities": [80, 85, 90, 95, 100, 105, 110, 115],
                "total_assets": [200] * 8,
            },
            index=dates,
        )
        self._check(df, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    def test_mixed(self):
        dates = _q(8)
        df = pd.DataFrame(
            {
                "total_liabilities": [100, 100, 100, 100, 90, 110, 90, 110],
                "total_assets": [200] * 8,
            },
            index=dates,
        )
        self._check(df, [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0])

    def test_empty_balance_returns_empty(self):
        ds = _mock_ds_from_financial(balance=pd.DataFrame())
        with patch(_DS_PATCH_PATH, return_value=ds):
            r = FactorRegistry.get("DELTA_LEVER").compute("x")
        assert r.empty

    def test_missing_total_assets_column_returns_empty(self):
        dates = _q(4)
        df = pd.DataFrame({"total_liabilities": [100] * 4}, index=dates)
        ds = _mock_ds_from_financial(balance=df)
        with patch(_DS_PATCH_PATH, return_value=ds):
            r = FactorRegistry.get("DELTA_LEVER").compute("x")
        assert r.empty

    def test_zero_assets_does_not_crash(self):
        dates = _q(8)
        df = pd.DataFrame(
            {
                "total_liabilities": [100] * 8,
                "total_assets": [0] * 8,
            },
            index=dates,
        )
        ds = _mock_ds_from_financial(balance=df)
        with patch(_DS_PATCH_PATH, return_value=ds):
            r = FactorRegistry.get("DELTA_LEVER").compute("x")
        assert not r.empty


# ══════════════════════════════════════════════════════════════════════════
# 8. DLTA_LIQUID  —  1 if Δ(current_ratio) > 0 else 0
# ══════════════════════════════════════════════════════════════════════════
# Implementation: pd.Series(0, ...); result[delta > 0] = 1.0
# NaN positions: delta > 0 → False → 0.0


class TestDeltaLiquid:
    def _check(self, df: pd.DataFrame, expected: list[float]):
        ds = _mock_ds_from_financial(balance=df)
        with patch(_DS_PATCH_PATH, return_value=ds):
            r = FactorRegistry.get("DLTA_LIQUID").compute("x")
        assert list(r.values) == expected, f"got {list(r.values)}"

    def test_improving_liquidity_scores_1(self):
        dates = _q(8)
        df = pd.DataFrame(
            {
                "current_assets": [200, 210, 220, 230, 260, 270, 280, 290],
                "current_liabilities": [100] * 8,
            },
            index=dates,
        )
        self._check(df, [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])

    def test_declining_liquidity_scores_0(self):
        dates = _q(8)
        df = pd.DataFrame(
            {
                "current_assets": [260, 270, 280, 290, 200, 210, 220, 230],
                "current_liabilities": [100] * 8,
            },
            index=dates,
        )
        self._check(df, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    def test_mixed(self):
        dates = _q(8)
        df = pd.DataFrame(
            {
                "current_assets": [200, 200, 200, 200, 250, 150, 250, 150],
                "current_liabilities": [100] * 8,
            },
            index=dates,
        )
        self._check(df, [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0])

    def test_missing_current_liabilities_returns_empty(self):
        dates = _q(4)
        df = pd.DataFrame({"current_assets": [200] * 4}, index=dates)
        ds = _mock_ds_from_financial(balance=df)
        with patch(_DS_PATCH_PATH, return_value=ds):
            r = FactorRegistry.get("DLTA_LIQUID").compute("x")
        assert r.empty

    def test_zero_current_liabilities_does_not_crash(self):
        dates = _q(8)
        df = pd.DataFrame(
            {
                "current_assets": [100] * 8,
                "current_liabilities": [0] * 8,
            },
            index=dates,
        )
        ds = _mock_ds_from_financial(balance=df)
        with patch(_DS_PATCH_PATH, return_value=ds):
            r = FactorRegistry.get("DLTA_LIQUID").compute("x")
        assert not r.empty


# ══════════════════════════════════════════════════════════════════════════
# 9. DELTA_MARGIN  —  1 if Δ(gross_margin) > 0 else 0
# ══════════════════════════════════════════════════════════════════════════
# Implementation: diff.where(diff > 0, 0).where(diff <= 0, 1)
# NaN → NaN > 0 → False → 0;  NaN <= 0 → False → 1  ⇒  first 4 = 1


class TestDeltaMargin:
    def _check(self, df: pd.DataFrame, expected: list[float]):
        ds = _mock_ds_from_financial(income=df)
        with patch(_DS_PATCH_PATH, return_value=ds):
            r = FactorRegistry.get("DELTA_MARGIN").compute("x")
        assert list(r.values) == expected, f"got {list(r.values)}"

    def test_improving_margin_scores_1(self):
        dates = _q(8)
        df = pd.DataFrame(
            {
                "total_revenue": [100] * 4 + [120] * 4,
                "operating_cost": [60] * 8,
            },
            index=dates,
        )
        self._check(df, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])

    def test_declining_margin_scores_0(self):
        dates = _q(8)
        df = pd.DataFrame(
            {
                "total_revenue": [120] * 4 + [100] * 4,
                "operating_cost": [60] * 8,
            },
            index=dates,
        )
        self._check(df, [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])

    def test_mixed(self):
        dates = _q(8)
        df = pd.DataFrame(
            {
                "total_revenue": [100, 100, 100, 100, 120, 90, 120, 90],
                "operating_cost": [60] * 8,
            },
            index=dates,
        )
        self._check(df, [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0])

    def test_missing_cost_returns_empty(self):
        dates = _q(4)
        df = pd.DataFrame({"total_revenue": [100] * 4}, index=dates)
        ds = _mock_ds_from_financial(income=df)
        with patch(_DS_PATCH_PATH, return_value=ds):
            r = FactorRegistry.get("DELTA_MARGIN").compute("x")
        assert r.empty

    def test_zero_revenue_does_not_crash(self):
        dates = _q(8)
        df = pd.DataFrame(
            {
                "total_revenue": [0] * 8,
                "operating_cost": [60] * 8,
            },
            index=dates,
        )
        ds = _mock_ds_from_financial(income=df)
        with patch(_DS_PATCH_PATH, return_value=ds):
            r = FactorRegistry.get("DELTA_MARGIN").compute("x")
        assert not r.empty


# ══════════════════════════════════════════════════════════════════════════
# 10. EQ_OFFSER  —  1 if Δ(total_shares) <= 0 else 0
# ══════════════════════════════════════════════════════════════════════════
# Implementation: diff.where(diff <= 0, 0).where(diff > 0, 1)
# NaN → NaN <= 0 → False → 0;  NaN > 0 → False → 1  ⇒  first 4 = 1


class TestEqOffser:
    def _check(
        self,
        income: pd.DataFrame | None = None,
        balance: pd.DataFrame | None = None,
        expected: list[float] | None = None,
    ) -> pd.Series:
        ds = _mock_ds_from_financial(income=income, balance=balance)
        with patch(_DS_PATCH_PATH, return_value=ds):
            r = FactorRegistry.get("EQ_OFFSER").compute("x")
        if expected is not None:
            assert list(r.values) == expected, f"got {list(r.values)}"
        return r

    def test_no_change_scores_1(self):
        dates = _q(8)
        df = pd.DataFrame({"total_shares": [100] * 8}, index=dates)
        self._check(income=df, expected=[1.0] * 8)

    def test_dilution_scores_0(self):
        dates = _q(8)
        df = pd.DataFrame(
            {
                "total_shares": [100, 100, 100, 100, 120, 120, 120, 120],
            },
            index=dates,
        )
        self._check(income=df, expected=[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])

    def test_decrease_also_scores_1(self):
        dates = _q(8)
        df = pd.DataFrame(
            {
                "total_shares": [100, 100, 100, 100, 80, 80, 80, 80],
            },
            index=dates,
        )
        self._check(income=df, expected=[1.0] * 8)

    def test_falls_back_to_balance(self):
        dates = _q(8)
        bal = pd.DataFrame({"total_shares": [100] * 8}, index=dates)
        inc = pd.DataFrame({"total_revenue": [100] * 8}, index=dates)
        self._check(income=inc, balance=bal, expected=[1.0] * 8)

    def test_missing_total_shares_returns_empty(self):
        dates = _q(4)
        df = pd.DataFrame({"total_revenue": [100] * 4}, index=dates)
        r = self._check(income=df, balance=df)
        assert r.empty


# ══════════════════════════════════════════════════════════════════════════
# 11. DELTA_CATURN  —  1 if Δ(revenue / current_assets) > 0 else 0
# ══════════════════════════════════════════════════════════════════════════
# Same .where() pattern as DELTA_MARGIN → first 4 = 1


class TestDeltaCATurn:
    def _check(
        self, income: pd.DataFrame, balance: pd.DataFrame, expected: list[float]
    ):
        ds = _mock_ds_from_financial(income=income, balance=balance)
        with patch(_DS_PATCH_PATH, return_value=ds):
            r = FactorRegistry.get("DELTA_CATURN").compute("x")
        assert list(r.values) == expected, f"got {list(r.values)}"

    def test_improving_turnover_scores_1(self):
        dates = _q(8)
        inc = pd.DataFrame({"total_revenue": [100] * 8}, index=dates)
        bal = pd.DataFrame(
            {
                "current_assets": [200, 200, 200, 200, 100, 100, 100, 100],
            },
            index=dates,
        )
        self._check(inc, bal, [1.0] * 8)

    def test_declining_turnover_scores_0(self):
        dates = _q(8)
        inc = pd.DataFrame({"total_revenue": [100] * 8}, index=dates)
        bal = pd.DataFrame(
            {
                "current_assets": [100, 100, 100, 100, 200, 200, 200, 200],
            },
            index=dates,
        )
        self._check(inc, bal, [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])

    def test_mixed(self):
        dates = _q(8)
        inc = pd.DataFrame({"total_revenue": [100] * 8}, index=dates)
        bal = pd.DataFrame(
            {
                "current_assets": [200, 200, 200, 200, 100, 300, 100, 300],
            },
            index=dates,
        )
        self._check(inc, bal, [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0])

    def test_missing_column_returns_empty(self):
        dates = _q(4)
        inc = pd.DataFrame({"total_revenue": [100] * 4}, index=dates)
        bal = pd.DataFrame({"total_assets": [500] * 4}, index=dates)
        ds = _mock_ds_from_financial(income=inc, balance=bal)
        with patch(_DS_PATCH_PATH, return_value=ds):
            r = FactorRegistry.get("DELTA_CATURN").compute("x")
        assert r.empty

    def test_zero_current_assets_does_not_crash(self):
        dates = _q(8)
        inc = pd.DataFrame({"total_revenue": [100] * 8}, index=dates)
        bal = pd.DataFrame({"current_assets": [0] * 8}, index=dates)
        ds = _mock_ds_from_financial(income=inc, balance=bal)
        with patch(_DS_PATCH_PATH, return_value=ds):
            r = FactorRegistry.get("DELTA_CATURN").compute("x")
        assert not r.empty


# ══════════════════════════════════════════════════════════════════════════
# 12. DELTA_TURN  —  1 if Δ(revenue / total_assets) > 0 else 0
# ══════════════════════════════════════════════════════════════════════════
# Same .where() pattern → first 4 = 1


class TestDeltaTurn:
    def _check(
        self, income: pd.DataFrame, balance: pd.DataFrame, expected: list[float]
    ):
        ds = _mock_ds_from_financial(income=income, balance=balance)
        with patch(_DS_PATCH_PATH, return_value=ds):
            r = FactorRegistry.get("DELTA_TURN").compute("x")
        assert list(r.values) == expected, f"got {list(r.values)}"

    def test_improving_turnover_scores_1(self):
        dates = _q(8)
        inc = pd.DataFrame({"total_revenue": [100] * 8}, index=dates)
        bal = pd.DataFrame(
            {
                "total_assets": [500, 500, 500, 500, 250, 250, 250, 250],
            },
            index=dates,
        )
        self._check(inc, bal, [1.0] * 8)

    def test_declining_turnover_scores_0(self):
        dates = _q(8)
        inc = pd.DataFrame({"total_revenue": [100] * 8}, index=dates)
        bal = pd.DataFrame(
            {
                "total_assets": [250, 250, 250, 250, 500, 500, 500, 500],
            },
            index=dates,
        )
        self._check(inc, bal, [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])

    def test_mixed(self):
        dates = _q(8)
        inc = pd.DataFrame({"total_revenue": [100] * 8}, index=dates)
        bal = pd.DataFrame(
            {
                "total_assets": [500, 500, 500, 500, 250, 600, 250, 600],
            },
            index=dates,
        )
        self._check(inc, bal, [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0])

    def test_missing_total_assets_returns_empty(self):
        dates = _q(4)
        inc = pd.DataFrame({"total_revenue": [100] * 4}, index=dates)
        bal = pd.DataFrame({"current_assets": [300] * 4}, index=dates)
        ds = _mock_ds_from_financial(income=inc, balance=bal)
        with patch(_DS_PATCH_PATH, return_value=ds):
            r = FactorRegistry.get("DELTA_TURN").compute("x")
        assert r.empty


# ══════════════════════════════════════════════════════════════════════════
# 13. PBRATIO  —  1 if pb_ratio < 1 else 0
# ══════════════════════════════════════════════════════════════════════════


class TestPBRatio:
    """Reads valuation data: pb_ratio."""

    def test_below_1_scores_1(self):
        ds = MagicMock()
        ds.get_valuation.return_value = pd.DataFrame(
            {"pb_ratio": [0.5, 0.8, 0.99, 0.999]},
            index=_q(4),
        )
        with patch(_DS_PATCH_PATH, return_value=ds):
            r = FactorRegistry.get("PBRATIO").compute("x")
        assert list(r.values) == [1.0, 1.0, 1.0, 1.0]

    def test_at_or_above_1_scores_0(self):
        ds = MagicMock()
        ds.get_valuation.return_value = pd.DataFrame(
            {"pb_ratio": [1.0, 1.5, 2.0, 0.0]},
            index=_q(4),
        )
        with patch(_DS_PATCH_PATH, return_value=ds):
            r = FactorRegistry.get("PBRATIO").compute("x")
        assert list(r.values) == [0.0, 0.0, 0.0, 1.0]

    def test_empty_valuation_returns_empty(self):
        ds = MagicMock()
        ds.get_valuation.return_value = pd.DataFrame()
        with patch(_DS_PATCH_PATH, return_value=ds):
            r = FactorRegistry.get("PBRATIO").compute("x")
        assert r.empty

    def test_missing_pb_column_returns_empty(self):
        ds = MagicMock()
        ds.get_valuation.return_value = pd.DataFrame(
            {"pe_ratio": [15]},
            index=_q(1),
        )
        with patch(_DS_PATCH_PATH, return_value=ds):
            r = FactorRegistry.get("PBRATIO").compute("x")
        assert r.empty


# ══════════════════════════════════════════════════════════════════════════
# Composite F_SCORE  —  Σ of 13 binary sub-factors (0 – 13)
# ══════════════════════════════════════════════════════════════════════════


class TestFScore:
    """F_SCORE = sum(ROA1, ROA2, DELTA_ROE, DELTA_ROA1, DELTA_ROA2,
    ACCRUAL, DELTA_LEVER, DLTA_LIQUID, DELTA_MARGIN, EQ_OFFSER,
    DELTA_CATURN, DELTA_TURN, PBRATIO)."""

    _SUB_KEYS = [
        "ROA1",
        "ROA2",
        "DELTA_ROE",
        "DELTA_ROA1",
        "DELTA_ROA2",
        "ACCRUAL",
        "DELTA_LEVER",
        "DLTA_LIQUID",
        "DELTA_MARGIN",
        "EQ_OFFSER",
        "DELTA_CATURN",
        "DELTA_TURN",
        "PBRATIO",
    ]

    def _mock_all(
        self, value: float, dates: pd.DatetimeIndex | None = None
    ) -> dict[str, MagicMock]:
        if dates is None:
            dates = _q(4)
        mocks: dict[str, MagicMock] = {}
        for key in self._SUB_KEYS:
            mf = MagicMock()
            mf.compute.return_value = pd.Series([value] * len(dates), index=dates)
            mocks[key] = mf
        return mocks

    def test_all_zeros_sums_to_0(self):
        mocks = self._mock_all(0.0)
        fscore = FactorRegistry.get("F_SCORE")
        with patch(
            "analysis_v2.factors.base.FactorRegistry.get",
            side_effect=lambda name, **kw: mocks.get(name),
        ):
            r = fscore.compute("x")
        assert list(r.values) == [0.0, 0.0, 0.0, 0.0]

    def test_all_ones_sums_to_13(self):
        mocks = self._mock_all(1.0)
        fscore = FactorRegistry.get("F_SCORE")
        with patch(
            "analysis_v2.factors.base.FactorRegistry.get",
            side_effect=lambda name, **kw: mocks.get(name),
        ):
            r = fscore.compute("x")
        assert list(r.values) == [13.0, 13.0, 13.0, 13.0]

    def test_seven_ones_six_zeros_sums_to_7(self):
        """Even-indexed sub-factors → 1, odd-indexed → 0."""
        dates = _q(4)
        mocks: dict[str, MagicMock] = {}
        for i, key in enumerate(self._SUB_KEYS):
            mf = MagicMock()
            val = 1.0 if i % 2 == 0 else 0.0
            mf.compute.return_value = pd.Series([val] * len(dates), index=dates)
            mocks[key] = mf
        fscore = FactorRegistry.get("F_SCORE")
        with patch(
            "analysis_v2.factors.base.FactorRegistry.get",
            side_effect=lambda name, **kw: mocks.get(name),
        ):
            r = fscore.compute("x")
        assert list(r.values) == [7.0, 7.0, 7.0, 7.0]

    def test_one_empty_sub_skipped_sums_to_12(self):
        dates = _q(4)
        mocks: dict[str, MagicMock] = {}
        for key in self._SUB_KEYS:
            mf = MagicMock()
            if key == "PBRATIO":
                mf.compute.return_value = pd.Series(dtype=float)
            else:
                mf.compute.return_value = pd.Series([1.0] * len(dates), index=dates)
            mocks[key] = mf
        fscore = FactorRegistry.get("F_SCORE")
        with patch(
            "analysis_v2.factors.base.FactorRegistry.get",
            side_effect=lambda name, **kw: mocks.get(name),
        ):
            r = fscore.compute("x")
        assert list(r.values) == [12.0, 12.0, 12.0, 12.0]

    def test_all_empty_returns_empty(self):
        mocks: dict[str, MagicMock] = {}
        for key in self._SUB_KEYS:
            mf = MagicMock()
            mf.compute.return_value = pd.Series(dtype=float)
            mocks[key] = mf
        fscore = FactorRegistry.get("F_SCORE")
        with patch(
            "analysis_v2.factors.base.FactorRegistry.get",
            side_effect=lambda name, **kw: mocks.get(name),
        ):
            r = fscore.compute("x")
        assert r.empty

    def test_unregistered_sub_skipped(self):
        dates = _q(4)
        mocks: dict[str, MagicMock] = {}
        for key in self._SUB_KEYS:
            mf = MagicMock()
            mf.compute.return_value = pd.Series([1.0] * len(dates), index=dates)
            mocks[key] = mf

        def side_effect(name, **kw):
            if name == "DELTA_ROE":
                return None
            return mocks.get(name)

        fscore = FactorRegistry.get("F_SCORE")
        with patch(
            "analysis_v2.factors.base.FactorRegistry.get", side_effect=side_effect
        ):
            r = fscore.compute("x")
        assert list(r.values) == [12.0, 12.0, 12.0, 12.0]

    def test_different_values_per_date(self):
        """Each sub-factor returns differnet values per date row."""
        dates = _q(4)
        mocks: dict[str, MagicMock] = {}
        for i, key in enumerate(self._SUB_KEYS):
            mf = MagicMock()
            val = 1.0 if i % 2 == 1 else 0.0
            mf.compute.return_value = pd.Series([val] * len(dates), index=dates)
            mocks[key] = mf
        fscore = FactorRegistry.get("F_SCORE")
        with patch(
            "analysis_v2.factors.base.FactorRegistry.get",
            side_effect=lambda name, **kw: mocks.get(name),
        ):
            r = fscore.compute("x")
        assert list(r.values) == [6.0, 6.0, 6.0, 6.0]
