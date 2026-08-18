"""测试：别名映射、因子注册完整性、元数据属性、策略集覆盖"""

from __future__ import annotations

import inspect
import logging
from typing import Any

import pytest

import os

from analysis_v2.factors.base import FactorRegistry

logger = logging.getLogger(__name__)

# price_impact 等日内因子在 SKIP_INTRADAY=1（默认）时不加载。
#
# 读包里实际捕获的 SKIP_INTRADAY_FACTORS，而不是在这里重读 os.environ：
# analysis_v2.factors 在自己被 import 的那一刻就把环境变量固化成
# SKIP_INTRADAY_FACTORS 了。而 tests/test_intraday_extra.py 在模块导入时
# `os.environ.setdefault("ANALYSIS_SKIP_INTRADAY", "0")`——全量收集时它若先于
# 本文件被导入，本文件重读 env 会得到"日内已启用"，但 analysis_v2.factors 早已
# 以 skip=1 完成导入、日内模块根本没加载，于是期望 price_impact 存在而实际
# 不存在。单独跑本文件不会触发，只在全量运行里按收集顺序偶发。
from analysis_v2.factors import SKIP_INTRADAY_FACTORS as _SKIP_INTRADAY

_INTRADAY_ENABLED = not _SKIP_INTRADAY


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True, scope="module")
def _ensure_all_factors_loaded():
    """模块级自动触发惰性加载，确保所有因子子模块已导入。"""
    FactorRegistry._ensure_loaded()


@pytest.fixture(scope="module")
def loaded_registry():
    """返回已完全加载的 FactorRegistry（惰性加载后）。"""
    FactorRegistry._ensure_loaded()
    return FactorRegistry


# ==============================================================================
# 1. 别名映射测试
# ==============================================================================


class TestCommercialAliases:
    """验证 commercial_aliases.py 中的别名映射能正确解析到已有因子。"""

    # 用户指定的 15 个关键映射
    #
    # inc_net_profit_yoy/inc_revenue_yoy/gross_profit_margin_pct/
    # total_asset_turnover 后来各自有了独立注册的真实因子实现（同名），
    # COMMERCIAL_ALIASES 里指向旧目标的条目已移除（2026-08-10）——
    # 这里改成验证它们解析到"自己"，不再解析到旧的别名目标。
    KEY_ALIASES = {
        "debt_to_assets": "debt_to_asset_ratio",
        "book_to_price_ratio": "book_to_price",
        "earnings_to_price_ratio": "earnings_yield",
        "inc_net_profit_yoy": "inc_net_profit_yoy",
        "inc_revenue_yoy": "inc_revenue_yoy",
        "gross_profit_margin_pct": "gross_profit_margin_pct",
        "natural_log_market_cap": "natural_log_of_market_cap",
        "residual_vol": "residual_volatility",
        "NCFP": "ocfp",
        "total_asset_turnover": "total_asset_turnover",
    }

    def test_key_aliases_resolve_to_target(self, loaded_registry):
        """验证关键别名能通过 FactorRegistry.get() 解析到目标因子。"""
        for alias, expected_canonical in self.KEY_ALIASES.items():
            factor = loaded_registry.get(alias)
            assert factor is not None, f"Alias '{alias}' failed to resolve"
            assert factor.name == expected_canonical, (
                f"Alias '{alias}' → got '{factor.name}', expected canonical '{expected_canonical}'"
            )

    def test_debt_to_assets_maps_to_debt_to_asset_ratio(self, loaded_registry):
        """debt_to_assets → debt_to_asset_ratio"""
        factor = loaded_registry.get("debt_to_assets")
        assert factor is not None
        assert factor.name == "debt_to_asset_ratio"

    def test_book_to_price_ratio_maps_to_book_to_price(self, loaded_registry):
        """book_to_price_ratio → book_to_price"""
        factor = loaded_registry.get("book_to_price_ratio")
        assert factor is not None
        assert factor.name == "book_to_price"

    def test_earnings_to_price_ratio_maps_to_earnings_yield(self, loaded_registry):
        """earnings_to_price_ratio → earnings_yield"""
        factor = loaded_registry.get("earnings_to_price_ratio")
        assert factor is not None
        assert factor.name == "earnings_yield"

    def test_inc_revenue_yoy_is_its_own_factor(self, loaded_registry):
        """inc_revenue_yoy 现在是独立注册的真实因子（不再是 revenue_growth 的别名，
        见 financials/growth.py::IncRevenueYOYFactor，2026-08-10 复查确认）。"""
        factor = loaded_registry.get("inc_revenue_yoy")
        assert factor is not None
        assert factor.name == "inc_revenue_yoy"

    def test_gross_profit_margin_pct_is_its_own_factor(self, loaded_registry):
        """gross_profit_margin_pct 现在是独立注册的真实因子（不再是
        gross_income_ratio 的别名，见 financials/profitability.py，
        2026-08-10 复查确认）。"""
        factor = loaded_registry.get("gross_profit_margin_pct")
        assert factor is not None
        assert factor.name == "gross_profit_margin_pct"

    def test_ncfp_maps_to_ocfp(self, loaded_registry):
        """NCFP → ocfp"""
        factor = loaded_registry.get("NCFP")
        assert factor is not None
        assert factor.name == "ocfp"

    def test_residual_vol_maps_to_residual_volatility(self, loaded_registry):
        """residual_vol → residual_volatility"""
        factor = loaded_registry.get("residual_vol")
        assert factor is not None
        assert factor.name == "residual_volatility"

    def test_natural_log_market_cap_maps(self, loaded_registry):
        """natural_log_market_cap → natural_log_of_market_cap"""
        factor = loaded_registry.get("natural_log_market_cap")
        assert factor is not None
        assert factor.name == "natural_log_of_market_cap"

    def test_total_asset_turnover_is_its_own_factor(self, loaded_registry):
        """total_asset_turnover 现在是独立注册的真实因子（不再是
        total_asset_turnover_rate 的别名，见 financials/liquidity.py，
        2026-08-10 复查确认）。"""
        factor = loaded_registry.get("total_asset_turnover")
        assert factor is not None
        assert factor.name == "total_asset_turnover"

    def test_alias_roundtrip_via_get_aliases(self, loaded_registry):
        """验证通过 get_aliases 能查看到已注册的别名映射。"""
        aliases = loaded_registry.get_aliases("debt_to_asset_ratio")
        assert "debt_to_assets" in aliases, (
            f"debt_to_assets not found in aliases for debt_to_asset_ratio: {aliases}"
        )

    def test_all_commercial_aliases_resolve(self, loaded_registry):
        """验证 COMMERCIAL_ALIASES 中所有别名均能解析到已有因子。"""
        from analysis_v2.factors.commercial.commercial_aliases import COMMERCIAL_ALIASES

        KNOWN_OVERRIDES = {
            "growth": "growth_composite_score",
        }

        failures = []
        for comm_name, our_name in COMMERCIAL_ALIASES.items():
            try:
                factor = loaded_registry.get(comm_name)
                if factor is None:
                    failures.append(f"{comm_name} → None")
                elif factor.name != our_name:
                    expected = KNOWN_OVERRIDES.get(comm_name, our_name)
                    if factor.name != expected:
                        failures.append(
                            f"{comm_name} → {factor.name} (expected {expected})"
                        )
            except ValueError:
                failures.append(f"{comm_name} → ValueError (not found)")
        assert not failures, "COMMERCIAL_ALIASES resolution failures:\n" + "\n".join(
            failures
        )


# ==============================================================================
# 2. 新因子注册完整性测试
# ==============================================================================


class TestNewFactorRegistration:
    """验证所有新因子已正确注册到 FactorRegistry。"""

    EXPECTED_FACTORS = [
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
        "F_SCORE",
        "roe_q",
        "roa_q",
        "development_expenditure",
        "G_PER",
        "PB_ROE",
        # 市场广度因子（此前 market_breadth 模块未挂载到 Registry）
        "zt_count_full_a",
        "adv_decl_ratio",
        "adv_decl_line",
        "trin",
        "mcclellan_osc",
        "mcclellan_summ",
        # 学术困境/估值长尾因子（O-Score/Campbell/KZ/CAPE/EVA/WACC/托宾Q）
        "tobin_q",
        "o_score",
        "campbell_distress",
        "kz_index",
        "cape_ratio",
        "wacc_estimate",
        "eva",
        # ESG 因子（综合/E/S/G分项/多源分歧度）
        "esg_score",
        "esg_env_score",
        "esg_social_score",
        "esg_gov_score",
        "esg_dispersion",
        # 股权发行代理因子（补齐 MGMT 六异象）
        "net_stock_issuance",
        "composite_equity_issuance",
        "net_operating_assets",
        "investment_to_assets",
        "mgmt_mispricing",
        # 高频/期权相关因子（Yang-Zhang波动率/跳跃风险代理/QVIX隐含波动率）
        "yang_zhang_vol_20",
        "jump_risk_overnight_20",
        "qvix_300etf",
        # 经济学完备性补齐（无需新数据）：高阶矩/流动性价差/季节性/隔夜
        "coskewness_60",
        "downside_beta_252",
        "idiosyncratic_skewness_60",
        "corwin_schultz_spread",
        "roll_spread",
        "zero_return_ratio",
        "return_seasonality",
        "overnight_return_20",
        # 动量精细化 + 企业价值倍数
        "residual_momentum_12_1",
        "info_discreteness_12_1",
        "sales_to_ev",
        # 分析师预期扩展 + 股东结构（akshare adapter 已有数据，此前无因子消费）
        "analyst_eps_dispersion",
        "analyst_coverage_count",
        "shareholder_avg_holding_ratio",
        "top3_shareholder_concentration",
        "shareholder_herfindahl",
        "institution_ownership_ratio",
        "institution_holder_count",
        # 质量/派息复合因子
        "sustainable_growth",
        "net_payout_yield",
        "qmj_quality_minus_junk",
        # 行业相对估值（复用 pe_ratio + 行业分类，不新增数据源）
        "industry_relative_pe",
        "industry_pe_percentile",
        # 投资者关注/情绪明细（千股千评快照广播）
        "institution_participation_degree",
        "stock_attention_index",
    ]

    if _INTRADAY_ENABLED:
        EXPECTED_FACTORS = [*EXPECTED_FACTORS, "price_impact"]

    def test_all_expected_factors_registered(self, loaded_registry):
        failures = []
        for name in self.EXPECTED_FACTORS:
            try:
                f = loaded_registry.get(name)
                if f is None:
                    failures.append(f"{name} → None")
            except ValueError:
                failures.append(f"{name} → ValueError (not found)")
        assert not failures, "Expected factors not registered:\n" + "\n".join(failures)

    def test_all_expected_factors_have_description(self, loaded_registry):
        for name in self.EXPECTED_FACTORS:
            f = loaded_registry.get(name)
            assert f.description, f"{name}: description is empty"

    def test_all_expected_factors_have_category(self, loaded_registry):
        for name in self.EXPECTED_FACTORS:
            f = loaded_registry.get(name)
            assert f.category, f"{name}: category is empty"

    def test_all_expected_factors_have_compute(self, loaded_registry):
        for name in self.EXPECTED_FACTORS:
            f = loaded_registry.get(name)
            assert callable(f.compute), f"{name}: compute not callable"

    def test_f_score_sub_factors_registered(self, loaded_registry):
        for sub in [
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
        ]:
            assert loaded_registry.get(sub) is not None, (
                f"F_SCORE sub-factor {sub} not registered"
            )

    def test_compound_factors_have_aliases(self, loaded_registry):
        g_per_aliases = [a.lower() for a in loaded_registry.get_aliases("G_PER")]
        assert "g/pe" in g_per_aliases, f"G_PER aliases: {g_per_aliases}"

        pb_aliases = [a.lower() for a in loaded_registry.get_aliases("PB_ROE")]
        assert "pb-roe" in pb_aliases, f"PB_ROE aliases: {pb_aliases}"


# ==============================================================================
# 3. 新因子类别和属性验证
# ==============================================================================


class TestFactorMetadata:
    """验证每个因子的 metadata 正确设置。"""

    FACTOR_METADATA: dict[str, dict[str, Any]] = {
        # F-Score 系列 (style_quality.py)
        "ROA1": {"category": "quality"},
        "ROA2": {"category": "quality"},
        "DELTA_ROE": {"category": "quality"},
        "DELTA_ROA1": {"category": "quality"},
        "DELTA_ROA2": {"category": "quality"},
        "ACCRUAL": {"category": "quality"},
        "DELTA_LEVER": {"category": "quality"},
        "DLTA_LIQUID": {"category": "quality"},
        "DELTA_MARGIN": {"category": "quality"},
        "EQ_OFFSER": {"category": "quality"},
        "DELTA_CATURN": {"category": "quality"},
        "DELTA_TURN": {"category": "quality"},
        "PBRATIO": {"category": "quality"},
        "F_SCORE": {"category": "quality"},
        # 季度财务因子 (financials.py)
        "roe_q": {"category": "financial"},
        "roa_q": {"category": "financial"},
        "development_expenditure": {"category": "financial"},
        # 复合因子 (compound.py)
        "G_PER": {"category": "compound"},
        "PB_ROE": {"category": "compound"},
        # 价格冲击 (intraday_price_volume.py)
        "price_impact": {"category": "intraday"},
    }

    @property
    def _active_metadata(self):
        if _INTRADAY_ENABLED:
            return self.FACTOR_METADATA
        return {k: v for k, v in self.FACTOR_METADATA.items() if k != "price_impact"}

    def test_factor_name_matches_registration(self, loaded_registry):
        for name in self._active_metadata:
            f = loaded_registry.get(name)
            assert f.name == name, f"{name}: factor.name={f.name}"

    def test_factor_category(self, loaded_registry):
        for name, meta in self._active_metadata.items():
            f = loaded_registry.get(name)
            assert f.category == meta["category"], (
                f"{name}: category={f.category}, expected={meta['category']}"
            )

    def test_factor_description_not_empty(self, loaded_registry):
        for name in self._active_metadata:
            f = loaded_registry.get(name)
            assert f.description, f"{name}: description is empty"

    def test_compute_method_callable(self, loaded_registry):
        for name in self._active_metadata:
            f = loaded_registry.get(name)
            assert callable(f.compute), f"{name}: compute not callable"

    def test_compute_takes_symbol_and_end_date(self, loaded_registry):
        for name in self._active_metadata:
            f = loaded_registry.get(name)
            sig = inspect.signature(f.compute)
            params = list(sig.parameters)
            assert "symbol" in params, f"{name}: compute missing 'symbol' param"
            assert "end_date" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ), f"{name}: compute missing 'end_date' or **kwargs"

    def test_factor_detail_exists(self, loaded_registry):
        for name in self._active_metadata:
            f = loaded_registry.get(name)
            assert hasattr(f, "detail"), f"{name}: missing detail attribute"

    def test_registered_in_list_factors(self, loaded_registry):
        all_factors = loaded_registry.list_factors()
        factor_set = {n.lower() for n in all_factors}
        for name in self._active_metadata:
            assert name.lower() in factor_set, (
                f"{name} not found in FactorRegistry.list_factors()"
            )


# ==============================================================================
# 4. 策略集命名覆盖验证
# ==============================================================================


class TestStrategyNamingCoverage:
    """验证策略集常用因子名都能通过 FactorRegistry.get() 找到（直接或通过别名）。"""

    STRATEGY_FACTOR_NAMES = [
        "debt_to_assets",
        "book_to_price_ratio",
        "earnings_to_price_ratio",
        "roe_q",
        "roa_q",
        "G/PE",
        "G_PER",
        "PB-ROE",
        "PB_ROE",
        "development_expenditure",
        "NCFP",
        "inc_net_profit_yoy",
        "inc_revenue_yoy",
        "gross_profit_margin_pct",
        "natural_log_market_cap",
        "residual_vol",
        "total_asset_turnover",
    ]

    if _INTRADAY_ENABLED:
        STRATEGY_FACTOR_NAMES = [*STRATEGY_FACTOR_NAMES, "price_impact"]

    def test_all_strategy_names_resolve(self, loaded_registry):
        failures = []
        for name in self.STRATEGY_FACTOR_NAMES:
            try:
                f = loaded_registry.get(name)
                if f is None:
                    failures.append(f"{name} → None")
            except ValueError:
                failures.append(f"{name} → ValueError")
        assert not failures, "Strategy naming failures:\n" + "\n".join(failures)

    def test_strategy_names_with_normalized_spelling(self, loaded_registry):
        g_pe = loaded_registry.get("G/PE")
        assert g_pe is not None
        assert g_pe.name == "G_PER"

        pb_roe = loaded_registry.get("PB-ROE")
        assert pb_roe is not None
        assert pb_roe.name == "PB_ROE"


# ==============================================================================
# 5. 注册表一致性
# ==============================================================================


class TestRegistryConsistency:
    """验证注册表内部一致性。"""

    def test_alias_samples_resolve(self, loaded_registry):
        samples = [
            "debt_to_assets",
            "book_to_price_ratio",
            "earnings_to_price_ratio",
            "roe_q",
            "roa_q",
            "G_PER",
            "PB_ROE",
            "ROA1",
            "F_SCORE",
        ]
        if _INTRADAY_ENABLED:
            samples.append("price_impact")
        for name in samples:
            try:
                assert loaded_registry.get(name) is not None
            except ValueError as e:
                pytest.fail(str(e))

    def test_all_aliases_resolve_back_to_canonical(self, loaded_registry):
        test_aliases = [
            "debt_to_assets",
            "book_to_price_ratio",
            "earnings_to_price_ratio",
            "NCFP",
            "G/PE",
            "PB-ROE",
            "roe_q",
            "roa_q",
        ]
        for alias in test_aliases:
            via_alias = loaded_registry.get(alias)
            assert via_alias is not None, f"{alias} → None"
            via_canonical = loaded_registry.get(via_alias.name)
            assert via_canonical is not None, f"{via_alias.name} → None"
            assert via_alias is via_canonical, (
                f"Alias '{alias}' → {via_alias.name}: different instance"
            )
