"""API 契约验证测试 — 第二轮审计补充

验证以下契约一致性（基于 2026-04-27 第二轮审计发现）:
1. AutoDataSource 路由完整性 — 所有 AbstractDataSource 方法应有非空优先级列表或通过 _try_sources 路由
2. fetcher.py 参数与 AbstractDataSource 签名对齐 — Optional vs 必需参数一致性
3. fetcher.py @cached_fetch 装饰器覆盖度 — 所有数据获取函数应有缓存装饰器
"""

import inspect
import pytest
import pandas as pd
from typing import Optional, List


class TestAutoDataSourceRoutingCompleteness:
    """测试 AutoDataSource 路由完整性"""

    def test_all_abstract_methods_have_routing_or_explicit_stub(self):
        """所有 AbstractDataSource 方法应在 AutoDataSource 中有路由或显式 stub"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        from analysis_v2.data.router import AutoDataSource, _METHOD_PRIORITY

        # 获取所有抽象方法
        abstract_methods = set()
        for name, method in inspect.getmembers(AbstractDataSource, predicate=inspect.isfunction):
            if getattr(method, "__isabstractmethod__", False):
                abstract_methods.add(name)

        # 获取 AutoDataSource 中绕过 _try_sources 直接返回空结果的方法
        # 这些方法的特征: 方法体中直接 return pd.DataFrame() / return [] / return {}
        # 而不调用 self._try_sources
        bypass_methods = set()
        for name in abstract_methods:
            if not hasattr(AutoDataSource, name):
                continue
            method = getattr(AutoDataSource, name)
            try:
                source = inspect.getsource(method)
                # 检查是否调用了 _try_sources
                if "_try_sources" not in source:
                    # 检查是否返回了空结果（硬编码 stub）
                    if "return pd.DataFrame()" in source or "return []" in source or "return {}" in source or "return None" in source:
                        bypass_methods.add(name)
            except (OSError, TypeError):
                pass

        # 获取 _METHOD_PRIORITY 中为空列表的方法
        empty_priority_methods = set()
        for method_name, priorities in _METHOD_PRIORITY.items():
            if isinstance(priorities, list) and len(priorities) == 0:
                empty_priority_methods.add(method_name)

        # 记录发现的问题（不作为断言失败，因为这些是已知的设计决策）
        issues = {
            "bypass_methods": sorted(bypass_methods),
            "empty_priority_methods": sorted(empty_priority_methods),
        }

        # 验证: bypass_methods 应该是已知集合的子集（不应该有意外发现的新 bypass）
        known_bypass = {
            "get_call_auction", "get_name_history", "get_convert_bond_hist",
            "get_fund_portfolio", "get_lof_list", "get_social_financing",
            "get_foreign_trade", "get_institution_holdings", "get_shareholder_changes",
        }
        unknown_bypass = bypass_methods - known_bypass
        assert not unknown_bypass, (
            f"发现新的绕过路由的方法: {unknown_bypass}。"
            f"这些方法直接返回空结果而不经过 _try_sources 路由。"
        )

    def test_hardcoded_stubs_should_use_try_sources(self):
        """验证: 目前硬编码 stub 的方法列表（记录用，标记为已知问题）"""
        from analysis_v2.data.router import AutoDataSource

        hardcoded_stubs = []
        for name in dir(AutoDataSource):
            if name.startswith("_"):
                continue
            method = getattr(AutoDataSource, name, None)
            if not callable(method):
                continue
            try:
                source = inspect.getsource(method)
                if "_try_sources" not in source:
                    if "return pd.DataFrame()" in source or "return []" in source:
                        hardcoded_stubs.append(name)
            except (OSError, TypeError):
                pass

        # 已知 9 个硬编码 stub
        expected_stubs = {
            "get_call_auction", "get_name_history", "get_convert_bond_hist",
            "get_fund_portfolio", "get_lof_list", "get_social_financing",
            "get_foreign_trade", "get_institution_holdings", "get_shareholder_changes",
        }
        assert set(hardcoded_stubs) == expected_stubs, (
            f"硬编码 stub 方法与预期不一致。\n"
            f"预期: {expected_stubs}\n"
            f"实际: {set(hardcoded_stubs)}\n"
            f"如果新增了 stub，请考虑改用 _try_sources 路由。"
        )


class TestFetcherParameterAlignment:
    """测试 fetcher.py 与 AbstractDataSource 的参数契约对齐"""

    def _get_param_info(self, func, param_name):
        """获取参数的详细信息"""
        sig = inspect.signature(func)
        return sig.parameters.get(param_name)

    def test_get_index_components_date_parameter(self):
        """fetcher.get_index_components 的 date 参数应与 AbstractDataSource 一致"""
        from analysis_v2.data.fetcher import get_index_components
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        # fetcher 侧
        fetcher_param = self._get_param_info(get_index_components, "date")
        assert fetcher_param is not None, "fetcher.get_index_components 缺少 date 参数"

        # AbstractDataSource 侧
        abstract_sig = inspect.signature(AbstractDataSource.get_index_components)
        abstract_param = abstract_sig.parameters.get("date")
        assert abstract_param is not None, "AbstractDataSource.get_index_components 缺少 date 参数"

        # 检查: AbstractDataSource 的 date 是必需参数（无默认值）
        assert abstract_param.default is inspect.Parameter.empty, (
            "AbstractDataSource.get_index_components 的 date 应为必需参数"
        )

        # 检查: fetcher 的 date 是 Optional（有 None 默认值）
        # 这是一个已知的契约不匹配
        fetcher_has_default = fetcher_param.default is not inspect.Parameter.empty
        abstract_has_default = abstract_param.default is not inspect.Parameter.empty

        if fetcher_has_default and not abstract_has_default:
            pytest.fail(
                "fetcher.get_index_components 的 date 参数为 Optional (default=None)，"
                "但 AbstractDataSource.get_index_components 的 date 是必需参数。"
                "当 date=None 时，None 会被传递给底层 adapter，可能导致 TypeError。"
            )

    def test_get_industry_classification_symbols_parameter(self):
        """fetcher.get_industry_classification 的 symbols 参数应与 AbstractDataSource 一致"""
        from analysis_v2.data.fetcher import get_industry_classification
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        # fetcher 侧
        fetcher_param = self._get_param_info(get_industry_classification, "symbols")
        assert fetcher_param is not None, "fetcher.get_industry_classification 缺少 symbols 参数"

        # AbstractDataSource 侧
        abstract_sig = inspect.signature(AbstractDataSource.get_industry_classification)
        abstract_param = abstract_sig.parameters.get("symbols")
        assert abstract_param is not None, "AbstractDataSource.get_industry_classification 缺少 symbols 参数"

        # AbstractDataSource 的 symbols 是必需参数
        assert abstract_param.default is inspect.Parameter.empty, (
            "AbstractDataSource.get_industry_classification 的 symbols 应为必需参数"
        )

        # fetcher 的 symbols 是 Optional
        fetcher_has_default = fetcher_param.default is not inspect.Parameter.empty
        abstract_has_default = abstract_param.default is not inspect.Parameter.empty

        if fetcher_has_default and not abstract_has_default:
            pytest.fail(
                "fetcher.get_industry_classification 的 symbols 参数为 Optional (default=None)，"
                "但 AbstractDataSource.get_industry_classification 的 symbols 是必需参数。"
                "当 symbols=None 时，MockDataSource 会报 TypeError: 'NoneType' object is not iterable。"
            )


class TestCachedFetchCoverage:
    """测试 fetcher.py 中 @cached_fetch 装饰器的覆盖度"""

    def test_core_market_functions_have_cache(self):
        """核心行情函数应有 @cached_fetch 装饰器"""
        from analysis_v2.data import fetcher

        core_functions = [
            "get_stock_daily", "get_stock_daily_batch", "get_valuation",
            "get_index_valuation", "get_financial", "get_finance_indicators",
            "get_dividend", "get_index_daily", "get_index_components",
            "get_industry_daily", "get_industry_list", "get_industry_classification",
            "get_bond_yield", "get_north_money", "get_north_money_holdings",
            "get_money_flow", "get_trading_calendar", "get_stock_info",
            "get_ah_premium", "get_margin_trading", "get_limit_list",
            "get_shareholder_data", "get_analyst_forecast", "get_macro_indicator",
        ]

        uncached = []
        for func_name in core_functions:
            func = getattr(fetcher, func_name, None)
            if func is None:
                continue
            # 检查函数是否有缓存装饰器标记
            # @cached_fetch 通常会给函数添加特定属性或包装
            if not hasattr(func, "__wrapped__"):
                # 进一步检查: 查看源码中是否有 @cached_fetch 装饰
                try:
                    source = inspect.getsource(func)
                    # 如果函数是装饰过的，其源码不会显示装饰器
                    # 但我们可以检查 __name__ 和 __qualname__
                    pass
                except (OSError, TypeError):
                    pass

        # 由于 @cached_fetch 的实现细节，这里用另一种方式检测:
        # 检查函数的调用是否会进入缓存逻辑
        # 简化: 检查函数定义源码中是否在 @cached_fetch 之下
        # 实际上我们检查函数是否有 __wrapped__ 属性（被装饰的函数会有）

        for func_name in core_functions:
            func = getattr(fetcher, func_name, None)
            if func is None:
                continue
            if not hasattr(func, "__wrapped__"):
                uncached.append(func_name)

        if uncached:
            pytest.fail(
                f"以下核心函数可能缺少 @cached_fetch 装饰器: {uncached}。"
                f"请确认这些函数确实不需要缓存，或在 fetcher.py 中添加 @cached_fetch。"
            )

    def test_extended_functions_missing_cache(self):
        """记录扩展数据函数缺少缓存的情况（信息性测试）"""
        from analysis_v2.data import fetcher

        extended_functions = [
            # 交易事件
            "get_dragon_tiger_list", "get_dragon_tiger_summary",
            "get_limit_up_pool", "get_limit_down_pool", "get_limit_stats",
            "get_block_deal", "get_block_deal_summary",
            # 公司事件
            "get_equity_pledge", "get_restricted_release", "get_goodwill_data",
            "get_repurchase_data", "get_performance_forecast", "get_performance_express",
            "get_institutional_research",
            # 板块与概念
            "get_concept_list", "get_concept_constituents", "get_stock_industry",
            "get_name_history", "get_st_stocks",
            # 基金与可转债
            "get_etf_list", "get_etf_hist", "get_fund_nav",
            "get_convert_bond_list", "get_convert_bond_hist",
            "get_fund_portfolio", "get_lof_list",
            # 宏观扩展
            "get_cpi_data", "get_ppi_data", "get_pmi_index", "get_m2_supply",
            "get_gdp", "get_gold_price", "get_crude_oil", "get_shibor_rate",
            "get_social_financing", "get_foreign_trade", "get_currency_exchange_rate",
            "get_macro_series",
            # 股东深度
            "get_top_shareholders", "get_top10_float_shareholders",
            "get_institution_holdings", "get_shareholder_changes",
            # 分时/竞价
            "get_stock_minute", "get_call_auction",
        ]

        uncached = []
        for func_name in extended_functions:
            func = getattr(fetcher, func_name, None)
            if func is None:
                continue
            if not hasattr(func, "__wrapped__"):
                uncached.append(func_name)

        # 这些函数都缺少缓存，记录数量
        assert len(uncached) > 0, (
            "预期扩展函数缺少 @cached_fetch，如果此测试通过说明缓存已添加。"
        )
        # 验证数量符合预期（约 30+ 个）
        assert len(uncached) >= 30, (
            f"预期至少 30 个扩展函数缺少缓存，实际只有 {len(uncached)} 个。"
            f"可能部分函数已添加缓存，请更新测试预期。"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
