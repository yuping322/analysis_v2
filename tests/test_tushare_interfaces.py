"""Tushare Pro 数据接口综合测试

测试所有已实现的 tushare 接口，包括抽象层契约方法和 Tushare 专属扩展方法。

抽象层契约方法（与 AbstractDataSource 一致）:
  基础数据、行情、财务、宏观、ST股票、概念板块、资金流向、
  公司事件、交易事件、股东、可转债、基金

Tushare 专属扩展方法（不在 AbstractDataSource 中，仅 Tushare 提供）:
  get_option_list, get_option_hist, get_broker_recommend,
  get_chip_distribution, get_hk_stock_connect
"""

import pandas as pd
import pytest

pytestmark = pytest.mark.skip(reason="tushare fixture removed")


class TestTushareBasicData:
    """基础数据测试"""

    def test_etf_list(self, tushare_ds):
        """ETF列表"""
        df = tushare_ds.get_etf_list()
        assert isinstance(df, pd.DataFrame), "ETF列表应返回DataFrame"
        if not df.empty:
            assert len(df) > 0, "ETF列表应有数据"
            print(f"ETF列表: {len(df)} 条记录, 列: {list(df.columns)[:5]}")

    def test_etf_hist(self, tushare_ds):
        """ETF历史净值"""
        df = tushare_ds.get_etf_hist("510300.SH", count=5)
        assert isinstance(df, pd.DataFrame), "ETF历史净值应返回DataFrame"
        if not df.empty:
            print(f"ETF历史净值: {len(df)} 条记录, 列: {list(df.columns)[:5]}")
            print(df.head(2))

    def test_lof_list(self, tushare_ds):
        """LOF列表"""
        df = tushare_ds.get_lof_list()
        assert isinstance(df, pd.DataFrame), "LOF列表应返回DataFrame"
        if not df.empty:
            print(f"LOF列表: {len(df)} 条记录")

    def test_fund_nav(self, tushare_ds):
        """基金净值"""
        df = tushare_ds.get_fund_nav(
            "510300.SH", start_date="20260501", end_date="20260508"
        )
        assert isinstance(df, pd.DataFrame), "基金净值应返回DataFrame"
        if not df.empty:
            print(f"基金净值: {len(df)} 条记录")

    def test_fund_portfolio(self, tushare_ds):
        """基金持仓"""
        df = tushare_ds.get_fund_portfolio("510300.SH")
        assert isinstance(df, pd.DataFrame), "基金持仓应返回DataFrame"
        if not df.empty:
            print(f"基金持仓: {len(df)} 条记录, 列: {list(df.columns)[:5]}")

    def test_fund_list(self, tushare_ds):
        """全量公募基金列表"""
        df = tushare_ds.get_fund_list()
        assert isinstance(df, pd.DataFrame), "get_fund_list() 应返回DataFrame"
        assert not df.empty, "get_fund_list() 不应为空"
        assert any(col in df.columns for col in ["ts_code", "fund_code"])

    def test_option_list(self, tushare_ds):
        """期权列表"""
        df = tushare_ds.get_option_list("SSE")
        assert isinstance(df, pd.DataFrame), "期权列表应返回DataFrame"
        if not df.empty:
            print(f"期权列表: {len(df)} 条记录, 列: {list(df.columns)[:5]}")

    def test_option_hist(self, tushare_ds):
        """期权历史行情"""
        df = tushare_ds.get_option_hist(
            "10000012.SH", start_date="20260501", end_date="20260508"
        )
        assert isinstance(df, pd.DataFrame), "期权历史行情应返回DataFrame"
        if not df.empty:
            print(f"期权历史行情: {len(df)} 条记录")


class TestTushareConceptData:
    """概念板块数据测试"""

    def test_concept_list(self, tushare_ds):
        """概念板块列表"""
        df = tushare_ds.get_concept_list()
        assert isinstance(df, pd.DataFrame), "概念板块列表应返回DataFrame"
        if not df.empty:
            print(f"概念板块列表: {len(df)} 条记录, 列: {list(df.columns)[:5]}")
            print(df.head(2))

    def test_concept_constituents(self, tushare_ds):
        """概念板块成分股"""
        df = tushare_ds.get_concept_constituents("885728.TI")
        assert isinstance(df, pd.DataFrame), "概念板块成分股应返回DataFrame"
        if not df.empty:
            print(f"概念板块成分股: {len(df)} 条记录, 列: {list(df.columns)[:5]}")

    def test_stock_industry(self, tushare_ds):
        """股票行业"""
        result = tushare_ds.get_stock_industry("000001.SZ")
        assert isinstance(result, dict), "股票行业应返回dict"
        if result:
            print(f"股票行业: {result}")

    def test_name_history(self, tushare_ds):
        """股票名称历史"""
        df = tushare_ds.get_name_history("000001.SZ")
        assert isinstance(df, pd.DataFrame), "股票名称历史应返回DataFrame"
        if not df.empty:
            print(f"股票名称历史: {len(df)} 条记录")


class TestTushareTradingEvent:
    """交易事件数据测试（龙虎榜、涨跌停、大宗交易）"""

    def test_dragon_tiger_list(self, tushare_ds):
        """龙虎榜列表"""
        df = tushare_ds.get_dragon_tiger_list("20240510")
        assert isinstance(df, pd.DataFrame), "龙虎榜列表应返回DataFrame"
        if not df.empty:
            print(f"龙虎榜列表: {len(df)} 条记录, 列: {list(df.columns)[:5]}")
            print(df.head(2))

    def test_limit_up_pool(self, tushare_ds):
        """涨停股池"""
        df = tushare_ds.get_limit_up_pool("20240510")
        assert isinstance(df, pd.DataFrame), "涨停股池应返回DataFrame"
        if not df.empty:
            print(f"涨停股池: {len(df)} 条记录, 列: {list(df.columns)[:5]}")

    def test_limit_stats(self, tushare_ds):
        """涨停统计"""
        df = tushare_ds.get_limit_stats("20240501", "20240510")
        assert isinstance(df, pd.DataFrame), "涨停统计应返回DataFrame"
        if not df.empty:
            print(f"涨停统计: {len(df)} 条记录")


class TestTushareCorporateEvent:
    """公司事件数据测试（质押、解禁、回购、业绩预告/快报）"""

    def test_equity_pledge(self, tushare_ds):
        """股权质押"""
        df = tushare_ds.get_equity_pledge("000001.SZ")
        assert isinstance(df, pd.DataFrame), "股权质押应返回DataFrame"
        if not df.empty:
            print(f"股权质押: {len(df)} 条记录, 列: {list(df.columns)[:5]}")

    def test_restricted_release(self, tushare_ds):
        """限售股解禁"""
        df = tushare_ds.get_restricted_release(
            start_date="20240101", end_date="20240601"
        )
        assert isinstance(df, pd.DataFrame), "限售股解禁应返回DataFrame"
        if not df.empty:
            print(f"限售股解禁: {len(df)} 条记录")

    def test_repurchase_data(self, tushare_ds):
        """股票回购"""
        df = tushare_ds.get_repurchase_data("000001.SZ")
        assert isinstance(df, pd.DataFrame), "股票回购应返回DataFrame"
        if not df.empty:
            print(f"股票回购: {len(df)} 条记录")

    def test_performance_forecast(self, tushare_ds):
        """业绩预告"""
        df = tushare_ds.get_performance_forecast("000001.SZ")
        assert isinstance(df, pd.DataFrame), "业绩预告应返回DataFrame"
        if not df.empty:
            print(f"业绩预告: {len(df)} 条记录, 列: {list(df.columns)[:5]}")
            print(df.head(2))

    def test_performance_express(self, tushare_ds):
        """业绩快报"""
        df = tushare_ds.get_performance_express("000001.SZ")
        assert isinstance(df, pd.DataFrame), "业绩快报应返回DataFrame"
        if not df.empty:
            print(f"业绩快报: {len(df)} 条记录")


class TestTushareShareholderData:
    """股东数据测试"""

    def test_top_shareholders(self, tushare_ds):
        """前十大股东"""
        df = tushare_ds.get_top_shareholders("000001.SZ")
        assert isinstance(df, pd.DataFrame), "前十大股东应返回DataFrame"
        if not df.empty:
            print(f"前十大股东: {len(df)} 条记录")

    def test_top10_float_shareholders(self, tushare_ds):
        """前十大流通股东"""
        df = tushare_ds.get_top10_float_shareholders("000001.SZ")
        assert isinstance(df, pd.DataFrame), "前十大流通股东应返回DataFrame"
        if not df.empty:
            print(f"前十大流通股东: {len(df)} 条记录")

    def test_institution_holdings(self, tushare_ds):
        """机构持股"""
        df = tushare_ds.get_institution_holdings("000001.SZ")
        assert isinstance(df, pd.DataFrame), "机构持股应返回DataFrame"
        if not df.empty:
            print(f"机构持股: {len(df)} 条记录")

    def test_shareholder_changes(self, tushare_ds):
        """股东变化"""
        df = tushare_ds.get_shareholder_changes("000001.SZ")
        assert isinstance(df, pd.DataFrame), "股东变化应返回DataFrame"
        if not df.empty:
            print(f"股东变化: {len(df)} 条记录")


class TestTushareSpecialList:
    """特殊股票列表测试"""

    def test_st_stocks(self, tushare_ds):
        """ST股票列表"""
        result = tushare_ds.get_st_stocks()
        assert isinstance(result, list), "ST股票列表应返回list"
        if result:
            print(f"ST股票列表: {len(result)} 只")
            print(f"前5只: {result[:5]}")

    def test_hk_stock_connect_sh(self, tushare_ds):
        """沪股通股票列表"""
        result = tushare_ds.get_hk_stock_connect("SH")
        assert isinstance(result, list), "沪股通股票列表应返回list"
        if result:
            print(f"沪股通股票: {len(result)} 只")
            print(f"前5只: {result[:5]}")

    def test_hk_stock_connect_sz(self, tushare_ds):
        """深股通股票列表"""
        result = tushare_ds.get_hk_stock_connect("SZ")
        assert isinstance(result, list), "深股通股票列表应返回list"
        if result:
            print(f"深股通股票: {len(result)} 只")


class TestTushareFeatureData:
    """特色数据测试"""

    def test_institutional_research(self, tushare_ds):
        """机构调研"""
        df = tushare_ds.get_institutional_research("000001.SZ")
        assert isinstance(df, pd.DataFrame), "机构调研应返回DataFrame"
        if not df.empty:
            print(f"机构调研: {len(df)} 条记录, 列: {list(df.columns)[:5]}")
            print(df.head(2))

    def test_broker_recommend(self, tushare_ds):
        """券商金股"""
        df = tushare_ds.get_broker_recommend()
        assert isinstance(df, pd.DataFrame), "券商金股应返回DataFrame"
        if not df.empty:
            print(f"券商金股: {len(df)} 条记录")

    def test_chip_distribution(self, tushare_ds):
        """筹码分布"""
        df = tushare_ds.get_chip_distribution("000001.SZ")
        assert isinstance(df, pd.DataFrame), "筹码分布应返回DataFrame"
        if not df.empty:
            print(f"筹码分布: {len(df)} 条记录")


class TestTushareConvertBond:
    """可转债数据测试"""

    def test_convert_bond_list(self, tushare_ds):
        """可转债列表"""
        df = tushare_ds.get_convert_bond_list()
        assert isinstance(df, pd.DataFrame), "可转债列表应返回DataFrame"
        if not df.empty:
            print(f"可转债列表: {len(df)} 条记录, 列: {list(df.columns)[:5]}")
            print(df.head(2))

    def test_convert_bond_hist(self, tushare_ds):
        """可转债历史行情"""
        df = tushare_ds.get_convert_bond_hist(
            "110081.SH", start_date="20260501", end_date="20260508"
        )
        assert isinstance(df, pd.DataFrame), "可转债历史行情应返回DataFrame"
        if not df.empty:
            print(f"可转债历史行情: {len(df)} 条记录")


class TestTushareMacroData:
    """宏观经济数据测试"""

    def test_shibor_rate(self, tushare_ds):
        """SHIBOR利率"""
        df = tushare_ds.get_shibor_rate("20240501", "20240601")
        assert isinstance(df, pd.DataFrame), "SHIBOR利率应返回DataFrame"
        if not df.empty:
            print(f"SHIBOR利率: {len(df)} 条记录, 列: {list(df.columns)[:5]}")
            print(df.head(2))

    def test_gdp(self, tushare_ds):
        """GDP数据"""
        df = tushare_ds.get_gdp("20200101", "20240601")
        assert isinstance(df, pd.DataFrame), "GDP数据应返回DataFrame"
        if not df.empty:
            print(f"GDP数据: {len(df)} 条记录")

    def test_cpi_data(self, tushare_ds):
        """CPI数据"""
        df = tushare_ds.get_cpi_data("20230101", "20240601")
        assert isinstance(df, pd.DataFrame), "CPI数据应返回DataFrame"
        if not df.empty:
            print(f"CPI数据: {len(df)} 条记录")

    def test_ppi_data(self, tushare_ds):
        """PPI数据"""
        df = tushare_ds.get_ppi_data("20230101", "20240601")
        assert isinstance(df, pd.DataFrame), "PPI数据应返回DataFrame"
        if not df.empty:
            print(f"PPI数据: {len(df)} 条记录")

    def test_m2_supply(self, tushare_ds):
        """M2货币供应"""
        df = tushare_ds.get_m2_supply("20230101", "20240601")
        assert isinstance(df, pd.DataFrame), "M2货币供应应返回DataFrame"
        if not df.empty:
            print(f"M2货币供应: {len(df)} 条记录")

    def test_macro_series(self, tushare_ds):
        """宏观系列数据"""
        df = tushare_ds.get_macro_series(["shibor", "gdp"], "20240501", "20240601")
        assert isinstance(df, pd.DataFrame), "宏观系列数据应返回DataFrame"
        if not df.empty:
            print(f"宏观系列数据: {len(df)} 条记录")


class TestTushareGoodwillData:
    """商誉数据测试"""

    def test_goodwill_data(self, tushare_ds):
        """商誉数据"""
        df = tushare_ds.get_goodwill_data(
            "000001.SZ", start_date="20240101", end_date="20240601"
        )
        assert isinstance(df, pd.DataFrame), "商誉数据应返回DataFrame"
        if not df.empty:
            print(f"商誉数据: {len(df)} 条记录")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
