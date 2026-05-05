#!/usr/bin/env python3
"""
API 契约测试 - 验证数据源实现是否符合 AbstractDataSource 接口
"""

import inspect
import unittest
from typing import Dict, List, Set
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis_v2.data.abstract_data_source import AbstractDataSource


class TestDataSourceContract(unittest.TestCase):
    """数据源接口契约测试"""

    def setUp(self):
        """测试前准备 - 获取抽象方法签名"""
        self.abstract_methods: Dict[str, inspect.Signature] = {}
        for name, member in inspect.getmembers(AbstractDataSource):
            if inspect.isfunction(member) and getattr(member, '__isabstractmethod__', False):
                self.abstract_methods[name] = inspect.signature(member)

    def test_abstract_method_count(self):
        """测试 AbstractDataSource 定义的抽象方法数量"""
        self.assertEqual(len(self.abstract_methods), 69,
                         f"预期 69 个抽象方法，实际 {len(self.abstract_methods)} 个")

    def test_required_methods_exist(self):
        """测试所有必需的方法都已定义"""
        required_methods = {
            'get_stock_daily', 'get_stock_minute', 'get_call_auction',
            'get_valuation', 'get_index_valuation',
            'get_financial', 'get_finance_indicators', 'get_dividend',
            'get_index_daily', 'get_index_components',
            'get_industry_daily', 'get_industry_list', 'get_industry_classification',
            'get_bond_yield', 'get_market_spot', 'get_money_flow',
            'get_north_money', 'get_north_money_holdings',
            'get_analyst_forecast', 'get_shareholder_data', 'get_macro_indicator',
            'get_trading_calendar', 'get_stock_info', 'get_ah_premium',
            'get_margin_trading',
            'get_dragon_tiger_list', 'get_dragon_tiger_summary',
            'get_limit_up_pool', 'get_limit_down_pool', 'get_limit_stats',
            'get_limit_list', 'get_block_deal', 'get_block_deal_summary',
            'get_equity_pledge', 'get_restricted_release', 'get_goodwill_data',
            'get_repurchase_data', 'get_performance_forecast',
            'get_performance_express', 'get_institutional_research',
            'get_concept_list', 'get_concept_constituents', 'get_stock_industry',
            'get_name_history', 'get_st_stocks',
            'get_etf_list', 'get_etf_hist', 'get_fund_nav',
            'get_convert_bond_list', 'get_convert_bond_hist', 'get_fund_portfolio',
            'get_lof_list',
            'get_cpi_data', 'get_ppi_data', 'get_pmi_index', 'get_m2_supply',
            'get_gdp', 'get_gold_price', 'get_crude_oil', 'get_shibor_rate',
            'get_social_financing', 'get_foreign_trade', 'get_currency_exchange_rate',
            'get_macro_series',
            'get_top_shareholders', 'get_top10_float_shareholders',
            'get_institution_holdings', 'get_shareholder_changes',
            'is_available'
        }
        defined_methods = set(self.abstract_methods.keys())
        self.assertEqual(defined_methods, required_methods,
                         f"方法集合不匹配 - 缺失: {required_methods - defined_methods}, 多余: {defined_methods - required_methods}")

    def test_mock_data_source_compliance(self):
        """测试 MockDataSource 是否完全实现接口"""
        from analysis_v2.data.mock_adapter import MockDataSource

        # 检查是否是 AbstractDataSource 的子类
        self.assertTrue(issubclass(MockDataSource, AbstractDataSource))

        # 检查是否实现了所有抽象方法
        mock_methods = set()
        for name, member in inspect.getmembers(MockDataSource):
            if inspect.isfunction(member) or inspect.ismethod(member):
                if not name.startswith('_'):
                    mock_methods.add(name)

        abstract_method_names = set(self.abstract_methods.keys())
        missing = abstract_method_names - mock_methods
        self.assertEqual(len(missing), 0, f"MockDataSource 缺失方法: {missing}")


if __name__ == '__main__':
    unittest.main()
