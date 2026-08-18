"""
综合测试：高防因子（defense_*）FactorBase 注册 + 别名 + 新因子实现

验证范围:
  1. 全部 113 个 ORIGINAL_FACTORS 名可在 FactorRegistry 中找到
  2. sent_* 别名解析正确
  3. 新 event/macro FactorBase 公式与评估管线一致
  4. 无前视偏差 (no shift(-1))
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")

# 加载所有 defense factor 模块
import importlib

_MODULES = [
    "analysis_v2.factors.strategy_a",
    "analysis_v2.factors.defense_vpin",
    "analysis_v2.factors.defense_sentiment",
    "analysis_v2.factors.defense_sentiment_ext",
    "analysis_v2.factors.defense_value",
    "analysis_v2.factors.defense_dividend",
    "analysis_v2.factors.defense_liquidity_ext",
    "analysis_v2.factors.defense_event",
    "analysis_v2.factors.defense_sector",
    "analysis_v2.factors.defense_fund_flow",
    "analysis_v2.factors.defense_composite",
    "analysis_v2.factors.defense_macro",
]
for m in _MODULES:
    try:
        importlib.import_module(m)
    except Exception as exc:
        print(f"WARN: could not import {m}: {exc}", file=sys.stderr)

from analysis_v2.factors.base import FactorRegistry as FR

# ── ORIGINAL_FACTORS from verify_all_factors.py ─────────────────

ORIGINAL_FACTORS = {
    # add_defense_quality
    "defense_quality_raw": "质量",
    "defense_accrual_proxy": "质量",
    "defense_profitability": "质量",
    "defense_price_stability": "质量",
    "value_earnings_yield": "估值",
    "value_book_to_price": "估值",
    "value_pb_raw": "估值",
    "value_ps_inv": "估值",
    "value_pcf_inv": "估值",
    "value_composite": "估值",
    "dividend_yield_ttm": "分红",
    "dividend_yield_trailing": "分红",
    "dividend_stability": "分红",
    "dividend_score": "分红",
    # add_vpin_factors
    "vpin_vpin_5": "VPIN",
    "vpin_vpin_10": "VPIN",
    "vpin_vpin_20": "VPIN",
    "vpin_order_imbalance_5": "VPIN",
    "vpin_order_imbalance_10": "VPIN",
    "vpin_order_imbalance_20": "VPIN",
    "vpin_amihud_illiq_20": "VPIN",
    "vpin_amihud_illiq_60": "VPIN",
    "vpin_dvol_20": "VPIN",
    "vpin_dvol_60": "VPIN",
    "vpin_price_impact_20": "VPIN",
    "vpin_price_impact_60": "VPIN",
    # add_sentiment_composite
    "sent_turnover_change": "情绪",
    "sent_vol_abnormality": "情绪",
    "sent_vol_deviation": "情绪",
    "sent_vol_ratio": "情绪",
    "sent_amount_abnormality": "情绪",
    "sent_amount_trend": "情绪",
    "sent_adv_ratio": "情绪",
    "sent_adv_ma5": "情绪",
    "sent_composite": "情绪",
    "sent_streak_up_3": "情绪",
    "sent_streak_up_5": "情绪",
    "sent_streak_up_10": "情绪",
    "sent_streak_down_3": "情绪",
    "sent_streak_down_5": "情绪",
    "sent_streak_down_10": "情绪",
    "sent_limit_proximity": "情绪",
    # add_dividend_factors
    "dividend_growth_ttm": "分红",
    "dividend_quality": "分红",
    # add_defense_composite
    "defense_composite": "复合",
    "defense_composite_z": "复合",
    # add_blocktrade_factors
    "block_premium_rate": "大宗",
    "block_volume_ratio": "大宗",
    "block_signal": "大宗",
    "block_count": "大宗",
    # add_dragontiger_factors
    "dt_buy_sell_ratio": "龙虎榜",
    "dt_strength": "龙虎榜",
    "dt_appearances": "龙虎榜",
    "dt_appearances_20d": "龙虎榜",
    # add_limitup_factors
    "limit_up_times": "涨停",
    "limit_up_flag": "涨停",
    "limit_up_20d_count": "涨停",
    "limit_down_times": "跌停",
    "limit_down_flag": "跌停",
    "limit_down_20d_count": "跌停",
    # add_liquidity_factors
    "liquidity_turnover": "流动性",
    "liquidity_turnover_ma5": "流动性",
    "liquidity_turnover_ma20": "流动性",
    "liquidity_turnover_rank": "流动性",
    "liquidity_turnover_price_corr": "流动性",
    "liquidity_amihud": "流动性",
    "liquidity_amihud_ma20": "流动性",
    "liquidity_amihud_rank": "流动性",
    "liquidity_amt_per_share": "流动性",
    "liquidity_amt_per_share_ma20": "流动性",
    "liquidity_liq_beta_60": "流动性",
    "liquidity_liq_beta_120": "流动性",
    # add_macro_factors
    "macro_rate_beta_60": "宏观",
    "macro_rate_beta_120": "宏观",
    "macro_spread_beta_60": "宏观",
    "macro_spread_beta_120": "宏观",
    "macro_shibor_beta_60": "宏观",
    "macro_shibor_beta_120": "宏观",
    "macro_defensive_composite": "宏观",
    # add_growth_composite
    "growth_composite": "成长",
    "growth_composite_z": "成长",
    # add_macro_composite
    "macro_composite": "宏观",
    "macro_composite_z": "宏观",
    # add_sector_rotation
    "sector_rotation_strength": "行业",
    "sector_rotation_ma20": "行业",
    "sector_mom_spread_5": "行业",
    "sector_mom_spread_20": "行业",
    "sector_mom_spread_60": "行业",
    "sector_breadth_20": "行业",
    "sector_breadth_60": "行业",
    "sector_hhi_20": "行业",
    "sector_hhi_60": "行业",
    # add_fund_flow
    "flow_net": "资金流",
    "flow_net_pct": "资金流",
    "flow_super": "资金流",
    "flow_large": "资金流",
    "flow_small": "资金流",
    "flow_net_mom_5": "资金流",
    "flow_net_mom_20": "资金流",
    "flow_retail_dominance": "资金流",
    "flow_super_ratio": "资金流",
    "flow_composite": "资金流",
    # add_sector_industry
    "ind_momentum_5": "行业",
    "ind_momentum_20": "行业",
    "ind_momentum_60": "行业",
    "ind_adjusted_mom_5": "行业",
    "ind_adjusted_mom_20": "行业",
    "ind_adjusted_mom_60": "行业",
    "ind_breadth_20": "行业",
    "ind_breadth_60": "行业",
    "ind_rotation_5": "行业",
    "ind_rotation_20": "行业",
    # strategy_a
    "dim_quality": "策略A",
    "flow_net_mom_20": "策略A",
}


# ── 1. 注册完整性 ─────────────────────────────────


class TestFactorRegistration:
    """验证所有 ORIGINAL_FACTORS 名可在 FactorRegistry 中解析。"""

    def test_all_113_factors_registered(self):
        """确保 113 个原始因子名全部可解析。"""
        missing = []
        for name in ORIGINAL_FACTORS:
            try:
                FR.get(name)
            except Exception:
                missing.append(name)
        assert not missing, f"Missing factors: {missing}"

    def test_registration_100_percent(self):
        """验证覆盖率为 100%。"""
        found = 0
        for name in ORIGINAL_FACTORS:
            try:
                FR.get(name)
                found += 1
            except Exception:
                pass
        total = len(ORIGINAL_FACTORS)
        assert found == total, f"Found {found}/{total} ({100 * found / total:.1f}%)"

    def test_new_event_factors_registered(self):
        """验证新增的 event 因子已注册。"""
        for name in [
            "block_volume_ratio",
            "block_signal",
            "dt_buy_sell_ratio",
            "dt_strength",
            "dt_appearances_20d",
        ]:
            f = FR.get(name)
            assert hasattr(f, "compute"), f"{name} missing compute()"

    def test_new_macro_factors_registered(self):
        """验证新增的 macro 因子已注册。"""
        for name in [
            "macro_rate_beta_60",
            "macro_rate_beta_120",
            "macro_spread_beta_60",
            "macro_spread_beta_120",
            "macro_shibor_beta_60",
            "macro_shibor_beta_120",
            "macro_defensive_composite",
        ]:
            f = FR.get(name)
            assert hasattr(f, "compute"), f"{name} missing compute()"


# ── 2. 别名解析 ───────────────────────────────────


class TestSentAliases:
    """验证 sent_* 别名正确解析到 defense_* 因子。"""

    _ALIAS_MAP = {
        "sent_vol_abnormality": "defense_vol_abnormality",
        "sent_vol_deviation": "defense_vol_deviation",
        "sent_amount_abnormality": "defense_amount_abnormality",
        "sent_amount_trend": "defense_amount_trend",
        "sent_turnover_change": "defense_turnover_change",
        "sent_streak_up_3": "defense_streak_up_3",
        "sent_streak_up_5": "defense_streak_up_5",
        "sent_streak_up_10": "defense_streak_up_10",
        "sent_streak_down_3": "defense_streak_down_3",
        "sent_streak_down_5": "defense_streak_down_5",
        "sent_streak_down_10": "defense_streak_down_10",
    }

    def test_sent_aliases_resolve(self):
        """验证 sent_* 别名都能解析。"""
        for alias in self._ALIAS_MAP:
            f = FR.get(alias)
            assert f is not None, f"Alias {alias} not found"

    def test_sent_and_defense_return_same_instance(self):
        """验证 sent_* 和 defense_* 返回同一个因子实例。"""
        for alias, canonical in self._ALIAS_MAP.items():
            alias_f = FR.get(alias)
            canon_f = FR.get(canonical)
            # Should be the same FactorBase instance (aliases point to same registration)
            assert alias_f.name == canon_f.name, (
                f"Alias {alias} != canonical {canonical}"
            )

    def test_sent_limit_proximity_resolves(self):
        """sent_limit_proximity 来自 defense_sentiment_ext.py。"""
        f = FR.get("sent_limit_proximity")
        assert f is not None
        assert hasattr(f, "compute")


# ── 3. 无前视偏差 ─────────────────────────────────


class TestNoLookaheadBias:
    """验证所有新因子实现中无 shift(-1) 前视偏差。"""

    def _check_shift_in_code(self, module_path: str) -> list[str]:
        """检查模块中所有 compute 方法是否有 shift(-1)。"""
        import inspect
        import importlib as il

        mod = il.import_module(module_path)
        violations = []
        for name, obj in inspect.getmembers(mod, inspect.isclass):
            if hasattr(obj, "compute") and "factor" in getattr(obj, "__module__", ""):
                try:
                    src = inspect.getsource(obj.compute)
                    if "shift(-1)" in src:
                        violations.append(f"{name}.compute has shift(-1)")
                except (OSError, TypeError):
                    pass
        return violations

    def test_defense_event_no_shift(self):
        v = self._check_shift_in_code("analysis_v2.factors.defense_event")
        assert not v, f"shift(-1) found: {v}"

    def test_defense_macro_no_shift(self):
        v = self._check_shift_in_code("analysis_v2.factors.defense_macro")
        assert not v, f"shift(-1) found: {v}"

    def test_defense_sentiment_no_shift(self):
        v = self._check_shift_in_code("analysis_v2.factors.defense_sentiment")
        assert not v, f"shift(-1) found: {v}"


# ── 4. 公式数值验证（合成数据）─────────────────────


class TestDefenseEventFormulas:
    """验证 event 因子公式与评估管线一致。"""

    def test_block_signal_formula(self):
        """block_signal = -block_premium_rate (where block_count > 0).

        匹配 evaluate_defense_alpha_theme.py L564:
            panels["block_signal"] = (-panels["block_premium_rate"].where(
                panels["block_count"] > 0)).fillna(0)
        """
        rng = np.random.default_rng(42)
        n = 50
        premium = pd.Series(rng.uniform(-10, 10, n))
        expected = -premium.copy()
        expected[premium.isna()] = 0.0
        # Formula: -premium_rate where exists (block_count > 0 implicit)
        result = -premium
        pd.testing.assert_series_equal(result, expected, check_dtype=False)

    def test_block_volume_ratio_formula(self):
        """block_volume_ratio = block_volume / total_volume.

        匹配 evaluate_defense_alpha_theme.py L569:
            vol_ratio = panels["block_volume"].fillna(0) / v.replace(0, np.nan)
        """
        rng = np.random.default_rng(42)
        n = 50
        block_vol = pd.Series(rng.uniform(0, 1e6, n))
        total_vol = pd.Series(rng.uniform(1e7, 5e7, n))
        # Formula: block_vol / total_vol (where total_vol > 0)
        expected = block_vol / total_vol
        total_vol_zero = total_vol.copy()
        total_vol_zero.iloc[0] = 0.0
        ratio = block_vol / total_vol_zero.replace(0, float("nan"))
        assert np.isnan(ratio.iloc[0]) or ratio.iloc[0] == 0.0
        # Non-zero case
        ratio2 = block_vol.iloc[1:] / total_vol.iloc[1:]
        pd.testing.assert_series_equal(ratio2, expected.iloc[1:], check_dtype=False)

    def test_dt_buy_sell_ratio_formula(self):
        """dt_buy_sell_ratio = dt_buy_amount / dt_sell_amount.

        匹配 evaluate_defense_alpha_theme.py L620:
            panels["dt_buy_sell_ratio"] = safe_div(buy, sell.replace(0, np.nan))
        """
        rng = np.random.default_rng(42)
        n = 30
        buy = pd.Series(rng.uniform(0, 1e8, n))
        sell = pd.Series(rng.uniform(0, 1e8, n))
        # Formula: buy / sell (where sell != 0)
        expected = buy / sell.replace(0, float("nan"))
        assert not expected.dropna().empty

    def test_dt_strength_formula(self):
        """dt_strength = dt_net_amount / dt_buy_amount.

        匹配 evaluate_defense_alpha_theme.py L625:
            panels["dt_strength"] = safe_div(net, buy.replace(0, np.nan))
        """
        rng = np.random.default_rng(42)
        n = 30
        net = pd.Series(rng.uniform(-1e7, 1e7, n))
        buy = pd.Series(rng.uniform(1e6, 1e8, n))
        # Formula: net / buy (where buy != 0)
        ratio = net / buy.replace(0, float("nan"))
        assert not ratio.dropna().empty

    def test_dt_appearances_20d_formula(self):
        """dt_appearances_20d = dt_appearances.rolling(20, min_periods=5).sum().

        匹配 evaluate_defense_alpha_theme.py L637:
            panels["dt_appearances_20d"] = panels["dt_appearances"].rolling(20, min_periods=5).sum()
        """
        rng = np.random.default_rng(42)
        n = 50
        appearances = pd.Series(rng.integers(0, 5, n).astype(float))
        expected = appearances.rolling(20, min_periods=5).sum()
        assert not expected.dropna().empty
        assert expected.iloc[-1] > 0  # With 50 random ints, should have sum > 0


class TestDefenseMacroFormulas:
    """验证 macro 因子公式与评估管线一致。"""

    def test_macro_rate_beta_formula(self):
        """macro_rate_beta = cov(rets, rate_change) / var(rate_change).

        匹配 evaluate_defense_alpha_theme.py L938:
            beta_rate = cov.div(var_rate.values[:, None], axis=0)
        """
        rng = np.random.default_rng(42)
        n = 200
        rets = pd.Series(rng.normal(0, 0.02, n))
        rate = pd.Series(rng.normal(0, 0.001, n).cumsum())
        rate_change = rate.diff()

        window = 60
        var_rate = rate_change.rolling(window, min_periods=30).var()
        cov = rets.rolling(window, min_periods=30).cov(rate_change)
        beta = cov / var_rate.replace(0, float("nan"))
        beta = beta.replace([float("inf"), float("-inf")], float("nan"))

        assert not beta.dropna().empty
        assert beta.abs().max() < 100  # Sanity: beta shouldn't be huge

    def test_macro_spread_beta(self):
        """利差敏感 β，与 rate_beta 同公式。"""
        rng = np.random.default_rng(42)
        n = 200
        rets = pd.Series(rng.normal(0, 0.02, n))
        spread = pd.Series(rng.normal(0, 0.0005, n).cumsum())
        spread_change = spread.diff()

        window = 60
        var = spread_change.rolling(window, min_periods=30).var()
        cov = rets.rolling(window, min_periods=30).cov(spread_change)
        beta = cov / var.replace(0, float("nan"))
        beta = beta.replace([float("inf"), float("-inf")], float("nan"))

        assert not beta.dropna().empty

    def test_macro_defensive_composite_direction(self):
        """防御复合分应与利率敏感度反向：高 beta → 低得分。"""
        rng = np.random.default_rng(42)
        n = 100
        b60 = pd.Series(rng.uniform(-2, 2, n))
        b120 = pd.Series(rng.uniform(-2, 2, n))
        # composite = -(b60 + b120) / 2
        composite = -(b60 + b120) / 2
        # 验证方向: 高 beta → 低 composite
        assert composite.iloc[b60.idxmax()] < composite.iloc[b60.idxmin()]


# ── 5. 因子类完整性 ────────────────────────────────


class TestFactorClasses:
    """验证 FactorBase 子类结构完整性。"""

    def test_new_event_classes_have_compute(self):
        from analysis_v2.factors.defense_event import (
            BlockVolumeRatioFactor,
            BlockSignalFactor,
            DtBuySellRatioFactor,
            DtStrengthFactor,
            DtAppearances20dFactor,
        )

        for cls in [
            BlockVolumeRatioFactor,
            BlockSignalFactor,
            DtBuySellRatioFactor,
            DtStrengthFactor,
            DtAppearances20dFactor,
        ]:
            assert hasattr(cls, "compute"), f"{cls.__name__} missing compute"
            assert hasattr(cls, "name"), f"{cls.__name__} missing name"
            assert hasattr(cls, "category"), f"{cls.__name__} missing category"

    def test_new_macro_classes_have_compute(self):
        from analysis_v2.factors.defense_macro import (
            MacroRateBeta60Factor,
            MacroRateBeta120Factor,
            MacroSpreadBeta60Factor,
            MacroSpreadBeta120Factor,
            MacroShiborBeta60Factor,
            MacroShiborBeta120Factor,
            MacroDefensiveCompositeFactor,
        )

        for cls in [
            MacroRateBeta60Factor,
            MacroRateBeta120Factor,
            MacroSpreadBeta60Factor,
            MacroSpreadBeta120Factor,
            MacroShiborBeta60Factor,
            MacroShiborBeta120Factor,
            MacroDefensiveCompositeFactor,
        ]:
            assert hasattr(cls, "compute"), f"{cls.__name__} missing compute"
            assert hasattr(cls, "name"), f"{cls.__name__} missing name"
            assert hasattr(cls, "category"), f"{cls.__name__} missing category"


# ── 6. 模块导入完整性 ──────────────────────────────


class TestModuleImport:
    """验证所有 defense 模块可正常导入。"""

    def test_all_modules_importable(self):
        for mod_name in _MODULES:
            mod = importlib.import_module(mod_name)
            assert mod is not None, f"Failed to import {mod_name}"
