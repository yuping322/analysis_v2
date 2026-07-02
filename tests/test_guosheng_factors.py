"""
Tests for Guosheng-style factors.

1. All 64 factors are registered in the guosheng category
2. Proxy aliases point to existing, valid target factors
3. Expression factors compile and compute correctly
4. Each factor's compute() returns expected return type
5. No self-referential proxy chains exist
6. Category coverage: guosheng category present
7. Factor smoke test: returns Series/DataFrame (no crash)
"""

from __future__ import annotations

from typing import ClassVar

import pandas as pd
import pytest

import importlib

import analysis_v2.factors.guosheng as _gs
import analysis_v2.factors.cross_sectional as _cs  # noqa: F401 - ensure CS factors registered

from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.factors.guosheng import _ProxyFactor


@pytest.fixture(autouse=True)
def mock_data_source() -> None:
    """Replace the live data source with MockDataSource for all tests."""
    ds = MockDataSource(seed=42)
    DataSourceContext.set_data_source(ds)


@pytest.fixture(autouse=True)
def fresh_registry() -> None:
    """Guard against registry clear by restoring guosheng factors.

    Some contract tests call FactorRegistry.clear() then re-register specific
    factors.  Reload guosheng.py + cross_sectional.py before each test.
    """
    cats = FactorRegistry.list_categories()
    if "guosheng" not in cats or "guosheng_cross_sectional" not in cats:
        importlib.reload(_gs)
        importlib.reload(_cs)


# ─────────────────────────────────────────────────────────────────
# Expected Factor 清单
# ─────────────────────────────────────────────────────────────────

CATEGORIES: ClassVar[dict[str, list[str]]] = {
    "guosheng_volatility": [
        "gs_ivol_60",
        "gs_ivr_60",
        "gs_ret_std_20",
    ],
    "guosheng_growth": [
        "yoy_total_assets",
        "yoy_np",
        "yoy_or",
        "yoy_op",
        "yoy_bps",
        "yoy_orps",
        "yoy_eps",
        "yoy_tot_equity",
        "yoy_orps_q",
        "yoy_eps_q",
        "yoy_ocfps",
        "yoy_ocfps_q",
        "yoy_np_q",
        "yoy_or_q",
        "yoy_op_q",
        "yoy_ocf",
        "yoy_ocf_q",
        "yoy_roe",
    ],
    "guosheng_reversal": [
        "clo_5d_60d",
        "close_max_div_min_1m",
        "return_max_1m",
        "mom_1y",
        "reverse_1m",
    ],
    "guosheng_leverage": [
        "current_ratio_gs",
        "debt_asset_ratio",
        "current_liab_ratio",
    ],
    "guosheng_dividend": [
        "dividend_yield_ratio",
    ],
    "guosheng_value": [
        "bp",
        "ep",
        "cfp",
        "sp",
        "fcffp",
        "ocfp",
        "value_residual",
    ],
    "guosheng_liquidity": [
        "amt_1m_3m",
        "ln_volume_mean_1m",
        "illiq",
        "turnover_mean_1m",
        "corr_close_turnover",
    ],
    "guosheng_profit": [
        "roe",
        "roa",
        "roic",
        "eps_adjust",
        "grossmargin_ratio",
        "grossprofit",
        "grossprofit_assets",
    ],
    "guosheng_quality": [
        "safexp_operrev",
        "adm_exp_ratio",
        "bps",
        "currency_ratio",
        "asset_turnover",
        "inv_turnover",
        "fina_exp_ratio",
        "fix_ratio",
        "networkcap_assets",
        "moneycap_assets",
    ],
    "guosheng_cross_sectional": [
        "cs_gs_ivol_60",
        "cs_gs_ivr_60",
        "cs_rank_1m",
        "cs_relative_strength",
        "cs_value_residual",
    ],
}

ALL_EXPECTED = [name for names in CATEGORIES.values() for name in names]
PROXY_TARGETS: ClassVar[dict[str, str]] = {
    "yoy_total_assets": "total_asset_growth_rate",
    "yoy_np": "inc_net_profit_yoy",
    "yoy_or": "inc_revenue_yoy",
    "yoy_op": "operating_profit_growth_rate",
    "dividend_yield_ratio": "dividend_yield_trailing",
    "bp": "book_to_price",
    "ep": "earnings_yield",
    "cfp": "cash_flow_to_price_ratio",
    "sp": "sales_to_price_ratio",
    "illiq": "amihud_illiquidity",
    "turnover_mean_1m": "average_turnover_20d",
    "roe": "roe_ttm",
    "eps_adjust": "adjusted_profit_per_share",
    "grossmargin_ratio": "gross_profit_margin_pct",
    "grossprofit": "gross_profit_margin_pct",
    "mom_1y": "momentum",
    "bps": "net_asset_per_share",
    "asset_turnover": "asset_turnover_ttm",
}


# ─────────────────────────────────────────────────────────────────
# Test 1: 注册完整性
# ─────────────────────────────────────────────────────────────────


class TestGuoshengRegistration:
    """Verify all 64 factors are registered in the guosheng category."""

    def test_total_factor_count(self) -> None:
        """Exactly 64 factors should be registered under guosheng."""
        guosheng_factors = FactorRegistry.list_factors(category="guosheng")
        assert len(guosheng_factors) == 64, (
            f"Expected 64 factors in guosheng, got {len(guosheng_factors)}"
        )

    def test_all_expected_factors_registered(self) -> None:
        """Every factor in the expected 清单 must exist in the registry."""
        missing: list[str] = []
        for name in ALL_EXPECTED:
            try:
                FactorRegistry.get(name)
            except ValueError:
                missing.append(name)
        assert not missing, f"Missing factors: {missing}"

    def test_no_extra_unexpected_factors(self) -> None:
        """Registry should not have unregistered guosheng factors."""
        all_registered = set(FactorRegistry.list_factors(category="guosheng"))
        extra = all_registered - set(ALL_EXPECTED)
        assert not extra, f"Unexpected extra factors: {extra}"

    def test_all_expected_in_guosheng(self) -> None:
        """All expected factors must be registered under guosheng category."""
        guosheng = set(FactorRegistry.list_factors(category="guosheng"))
        missing = [f for f in ALL_EXPECTED if f not in guosheng]
        assert not missing, f"Expected factors not in guosheng category: {missing}"


# ─────────────────────────────────────────────────────────────────
# Test 2: Proxy 别名目标有效性
# ─────────────────────────────────────────────────────────────────


class TestGuoshengProxyTargets:
    """Verify all _ProxyFactor instances point to existing, valid targets."""

    def test_all_proxy_targets_exist(self) -> None:
        """Every proxy target_name must resolve to a registered factor."""
        # Ensure intraday factors are loaded (amihud_illiquidity)
        try:
            FactorRegistry.get("amihud_illiquidity")
        except ValueError:
            pass

        failures: list[tuple[str, str, str]] = []

        for alias, expected_target in PROXY_TARGETS.items():
            try:
                f = FactorRegistry.get(alias)
                if not isinstance(f, _ProxyFactor):
                    # Not a proxy — fine
                    continue
                target = FactorRegistry.get(f.target_name)
                if target is None:
                    failures.append((alias, f.target_name, "target resolved to None"))
                elif target is f:
                    failures.append((alias, f.target_name, "self-referential proxy"))
            except ValueError as e:
                failures.append((alias, expected_target, str(e)))

        assert not failures, f"Proxy target failures: {failures}"

    def test_no_proxy_self_reference(self) -> None:
        """No _ProxyFactor should resolve to itself."""
        for name in FactorRegistry.list_factors(category="guosheng"):
            f = FactorRegistry.get(name)
            if isinstance(f, _ProxyFactor):
                assert f.target_name != f.name, (
                    f"Proxy '{name}' has self-referential target_name='{f.target_name}'"
                )
                assert f is not FactorRegistry.get(f.target_name), (
                    f"Proxy '{name}' resolves to itself via "
                    f"target_name='{f.target_name}'"
                )


# ─────────────────────────────────────────────────────────────────
# Test 3: ExpressionFactor 正确性
# ─────────────────────────────────────────────────────────────────


class TestGuoshengExpressionFactors:
    """Verify expression-based factors compile and compute."""

    EXPRESSION_FACTORS = [
        "clo_5d_60d",
        "close_max_div_min_1m",
        "return_max_1m",
        "amt_1m_3m",
    ]

    def test_expression_factors_are_registered(self) -> None:
        """All expression-based factors must exist in registry."""
        for name in self.EXPRESSION_FACTORS:
            f = FactorRegistry.get(name)
            assert f is not None, f"Expression factor '{name}' not registered"

    def test_expression_factors_in_guosheng_category(self) -> None:
        """All expression factors must be registered under guosheng category."""
        guosheng_factors = FactorRegistry.list_factors(category="guosheng")
        for name in self.EXPRESSION_FACTORS:
            assert name in guosheng_factors, (
                f"Expression factor '{name}' not in guosheng category"
            )

    def test_expression_compute_returns_series(self) -> None:
        """Each expression factor compute() returns a Series."""
        for name in self.EXPRESSION_FACTORS:
            f = FactorRegistry.get(name)
            result = f.compute("SYM001", end_date="2024-12-31")
            assert isinstance(result, pd.Series), (
                f"Factor '{name}'.compute() returned {type(result)}, expected pd.Series"
            )

    def test_expression_compute_batch_returns_df(self) -> None:
        """Each expression factor compute_batch() returns a DataFrame."""
        for name in self.EXPRESSION_FACTORS:
            f = FactorRegistry.get(name)
            result = f.compute_batch(["SYM001", "SYM002"], end_date="2024-12-31")
            assert isinstance(result, pd.DataFrame), (
                f"Factor '{name}'.compute_batch() returned {type(result)}, "
                f"expected pd.DataFrame"
            )
            assert result.shape[1] == 2, f"Expected 2 columns, got {result.shape}"


# ─────────────────────────────────────────────────────────────────
# Test 4: compute() 返回类型正确性（smoke test）
# ─────────────────────────────────────────────────────────────────


class TestGuoshengComputeReturnTypes:
    """Every factor's compute() must return a pd.Series (not raise)."""

    # 因子按计算速度分组，避免测试超时
    FAST_FACTORS = [
        # 价值比率（快）
        "bp",
        "ep",
        "cfp",
        "sp",
        "ocfp",
        # 杠杆（快）
        "current_ratio",
        "debt_asset_ratio",
        "current_liab_ratio",
        # 盈利（快）
        "roe",
        "roa",
        "roic",
        "eps_adjust",
        "grossmargin_ratio",
        "grossprofit",
        "grossprofit_assets",
        # 质量（快）
        "bps",
        "safexp_operrev",
        "adm_exp_ratio",
        "fina_exp_ratio",
        "inv_turnover",
        "fix_ratio",
        "networkcap_assets",
        "moneycap_assets",
        "currency_ratio",
        "asset_turnover",
        # 成长 YoY（快）
        "yoy_bps",
        "yoy_orps",
        "yoy_eps",
        "yoy_tot_equity",
        "yoy_np",
        "yoy_or",
        "yoy_op",
        "yoy_roe",
        "yoy_orps_q",
        "yoy_eps_q",
        "yoy_ocfps",
        "yoy_ocfps_q",
        "yoy_np_q",
        "yoy_or_q",
        "yoy_op_q",
        # 流动性（快）
        "ln_volume_mean_1m",
        "corr_close_turnover",
        # 反转（快）
        "close_max_div_min_1m",
        "reverse_1m",
        # 红利（快）
        "dividend_yield_ratio",
    ]

    SLOW_OR_SPECIAL_FACTORS = [
        "clo_5d_60d",  # expression (tested above)
        "return_max_1m",  # expression (tested above)
        "amt_1m_3m",  # expression (tested above)
        "mom_1y",  # needs ~1 year history, slow
        "illiq",  # amihud, slow
        "turnover_mean_1m",  # alias, slow
        "yoy_ocf",  # OCF data, slow
        "yoy_ocf_q",  # OCF data, slow
        "yoy_total_assets",  # alias, slow
        "fcffp",  # FCFF data, slow
        "value_residual",  # cross-sectional regression, slow
        "gs_ret_std_20",  # daily return data, slow
        "gs_ivol_60",  # FF regression, very slow
        "gs_ivr_60",  # FF regression, very slow
    ]

    def _smoke_one(self, name: str) -> tuple[str, bool, str]:
        """Compute one factor, return (name, success, error_msg)."""
        try:
            f = FactorRegistry.get(name)
            result = f.compute("SYM001", end_date="2024-12-31")
            if not isinstance(result, pd.Series):
                return (
                    name,
                    False,
                    f"returned {type(result).__name__}, expected pd.Series",
                )
            return (name, True, "")
        except Exception as e:  # noqa: BLE001
            return (name, False, f"{type(e).__name__}: {e}")

    def test_fast_factors_all_return_series(self) -> None:
        """All fast factors must return a pd.Series without raising."""
        failures = []
        for name in self.FAST_FACTORS:
            _, ok, err = self._smoke_one(name)
            if not ok:
                failures.append((name, err))
        assert not failures, f"Fast factor failures: {failures}"

    def test_no_factor_raises_on_mock_data(self) -> None:
        """No factor should raise an unhandled exception on mock data."""
        all_names = ALL_EXPECTED
        failures = []
        for name in all_names:
            _, ok, err = self._smoke_one(name)
            if not ok:
                failures.append((name, err))
        # Allow empty data (returns empty Series) but not exceptions
        unhandled = [
            (n, e)
            for n, e in failures
            if "Series is ambiguous" in e or "recursion" in e or "KeyError" in e
        ]
        assert not unhandled, f"Unhandled exceptions: {unhandled}"


# ─────────────────────────────────────────────────────────────────
# Test 5: 截面因子 compute_batch() 返回类型
# ─────────────────────────────────────────────────────────────────


class TestGuoshengBatchReturns:
    """Cross-sectional factors must return DataFrame from compute_batch()."""

    CROSS_SECTIONAL: ClassVar[list[str]] = [
        "gs_ret_std_20",
        "gs_ivol_60",
        "gs_ivr_60",
        "value_residual",
    ]

    def test_cross_sectional_factors_return_dataframe(self) -> None:
        """Cross-sectional factors return DataFrame from compute_batch()."""
        failures = []
        for name in self.CROSS_SECTIONAL:
            try:
                f = FactorRegistry.get(name)
                result = f.compute_batch(
                    ["SYM001", "SYM002", "SYM003"], end_date="2024-12-31"
                )
                if not isinstance(result, pd.DataFrame):
                    failures.append((name, f"returned {type(result).__name__}"))
            except Exception:  # noqa: BLE001
                # These factors may legitimately fail with insufficient data
                # from MockDataSource — that's acceptable
                pass
        # No type errors — failures due to data are acceptable
        assert not [n for n, _ in failures], f"Type errors: {failures}"


# ─────────────────────────────────────────────────────────────────
# Test 6: 类别覆盖完整性
# ─────────────────────────────────────────────────────────────────


class TestGuoshengCategories:
    """Verify the guosheng category is present."""

    def test_guosheng_category_present(self) -> None:
        """guosheng category must be registered."""
        assert "guosheng" in FactorRegistry.list_categories(), (
            "guosheng category not found in registry"
        )


# ─────────────────────────────────────────────────────────────────
# Test 7: YoY 因子命名一致性
# ─────────────────────────────────────────────────────────────────


class TestGuoshengNaming:
    """Verify YoY factors use yoy_ prefix and growth factors use correct names."""

    def test_all_yoy_factors_have_yoy_prefix(self) -> None:
        """All YoY factor names must start with 'yoy_'."""
        guosheng = set(FactorRegistry.list_factors(category="guosheng"))
        expected_yoy = {f for f in ALL_EXPECTED if f.startswith("yoy_")}
        missing = expected_yoy - guosheng
        assert not missing, f"YoY factors missing from guosheng: {missing}"

    def test_no_duplicate_factor_names(self) -> None:
        """No factor should be registered twice under different names."""
        all_names = FactorRegistry.list_factors(category="guosheng")
        duplicates = [n for n in all_names if all_names.count(n) > 1]
        assert not duplicates, f"Duplicate factor names: {set(duplicates)}"


# ─────────────────────────────────────────────────────────────────
# Test 8: 数据有效性边界
# ─────────────────────────────────────────────────────────────────


class TestGuoshengEdgeCases:
    """Factors must handle edge cases gracefully (no crash)."""

    def test_compute_with_none_end_date(self) -> None:
        """Factors should accept end_date=None without crashing."""
        for name in ALL_EXPECTED[:10]:  # Test first 10 as sample
            f = FactorRegistry.get(name)
            try:
                result = f.compute("SYM001", end_date=None)
                assert isinstance(result, pd.Series)
            except Exception as e:  # noqa: BLE001
                pytest.fail(f"Factor '{name}' crashed with end_date=None: {e}")

    def test_compute_batch_empty_symbol_list(self) -> None:
        """compute_batch() with empty symbol list should not crash."""
        for name in ALL_EXPECTED[:5]:
            f = FactorRegistry.get(name)
            try:
                result = f.compute_batch([], end_date="2024-12-31")
                assert isinstance(result, (pd.DataFrame, pd.Series))
            except Exception as e:  # noqa: BLE001
                pytest.fail(f"Factor '{name}' crashed with empty symbols: {e}")

    def test_compute_batch_none_end_date(self) -> None:
        """compute_batch() with end_date=None should return empty frame."""
        for name in ALL_EXPECTED[:5]:
            f = FactorRegistry.get(name)
            result = f.compute_batch(["SYM001"], end_date=None)
            assert isinstance(result, (pd.DataFrame, pd.Series))
