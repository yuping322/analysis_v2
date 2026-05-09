"""数据源抽象接口定义

定义所有指标计算需要的数据接口，是"需求方"视角的抽象层。
所有具体数据源实现都应继承 AbstractDataSource 并实现全部抽象方法。

类别 Mixin：
  新数据源可以只实现部分 Mixin（如 MarketDataMixin + FinancialMixin），
  再由 CompositeProvider/AutoDataSource 组合使用。
"""
from __future__ import annotations


from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Callable, Optional, List, Dict, Literal
import threading
import pandas as pd

# 类型定义
FinancialTable = Literal["income", "balance", "cashflow"]
ReportPeriod = Literal["quarterly", "annual", "ttm"]
AdjustType = Literal["qfq", "hfq", "none"]
MinuteFreq = Literal["1min", "5min", "15min", "30min", "60min"]
IndustryLevel = Literal["sw_l1", "sw_l2", "sw_l3"]


# =========================================================================
# 类别 Mixin — 新适配器可实现其中部分或全部
# =========================================================================


class MarketDataMixin(ABC):
    """第一类：行情数据"""

    @abstractmethod
    def get_stock_daily(self, symbol, start_date=None, end_date=None, count=None, adjust="qfq"): ...
    @abstractmethod
    def get_stock_minute(self, symbol, date, freq="5min"): ...
    @abstractmethod
    def get_call_auction(self, symbol, date): ...


class ValuationMixin(ABC):
    """估值数据"""

    @abstractmethod
    def get_valuation(self, symbol, start_date=None, end_date=None): ...
    @abstractmethod
    def get_index_valuation(self, index_symbol, start_date=None, end_date=None): ...
    def get_peer_comparison(self, symbol, comparison_type: str = "growth") -> pd.DataFrame:
        raise NotImplementedError


class FinancialMixin(ABC):
    """第三类：财务数据"""

    @abstractmethod
    def get_financial(self, symbol, table, period="quarterly"): ...
    @abstractmethod
    def get_finance_indicators(self, symbol, start_date=None, end_date=None): ...
    @abstractmethod
    def get_dividend(self, symbol): ...
    def get_dividend_plan(self, symbol=None, year=None) -> pd.DataFrame:
        raise NotImplementedError


class IndexIndustryMixin(ABC):
    """第四类：指数与行业"""

    @abstractmethod
    def get_index_daily(self, symbol, start_date=None, end_date=None, count=None): ...
    @abstractmethod
    def get_index_components(self, index_symbol, date): ...
    def get_index_spot(self, symbol=None) -> pd.DataFrame:
        """获取指数实时行情数据（可选实现）

        Args:
            symbol: 指数类别，如 "上证系列指数"。为 None 时返回所有指数

        Returns:
            DataFrame，index 为代码，列包括:
                - name: 名称
                - close: 最新价
                - change: 涨跌额
                - change_pct: 涨跌幅
                - open: 今开
                - high: 最高
                - low: 最低
                - prev_close: 昨收
                - volume: 成交量
                - amount: 成交额
        """
        raise NotImplementedError
    def get_index_minute(self, symbol, freq="5min", start_date=None, end_date=None) -> pd.DataFrame:
        """获取指数分时行情数据（可选实现）

        Args:
            symbol: 指数代码，如 "000001"
            freq: 分钟频率，"1min"|"5min"|"15min"|"30min"|"60min"
            start_date: 开始时间，格式 "YYYY-MM-DD HH:MM:SS"
            end_date: 结束时间，格式 "YYYY-MM-DD HH:MM:SS"

        Returns:
            DataFrame，index 为时间戳，列包括:
                - open: 开盘价
                - high: 最高价
                - low: 最低价
                - close: 收盘价
                - volume: 成交量
                - amount: 成交额
                - avg_price: 均价
        """
        raise NotImplementedError
    @abstractmethod
    def get_industry_daily(self, industry_name, start_date=None, end_date=None): ...
    @abstractmethod
    def get_industry_list(self, level="sw_l1"): ...
    @abstractmethod
    def get_industry_classification(self, symbols, level="sw_l1"): ...


class MacroMixin(ABC):
    """第五类：宏观与情绪"""

    @abstractmethod
    def get_bond_yield(self, start_date=None, end_date=None): ...
    @abstractmethod
    def get_market_spot(self, date): ...
    @abstractmethod
    def get_macro_indicator(self, indicator_type, start_date=None, end_date=None): ...
    @abstractmethod
    def get_cpi_data(self, start_date=None, end_date=None): ...
    @abstractmethod
    def get_ppi_data(self, start_date=None, end_date=None): ...
    @abstractmethod
    def get_pmi_index(self, start_date=None, end_date=None): ...
    @abstractmethod
    def get_m2_supply(self, start_date=None, end_date=None): ...
    @abstractmethod
    def get_gdp(self, start_date=None, end_date=None): ...
    @abstractmethod
    def get_gold_price(self, start_date=None, end_date=None): ...
    @abstractmethod
    def get_crude_oil(self, start_date=None, end_date=None): ...
    @abstractmethod
    def get_shibor_rate(self, start_date=None, end_date=None): ...
    @abstractmethod
    def get_social_financing(self, start_date=None, end_date=None): ...
    @abstractmethod
    def get_foreign_trade(self, start_date=None, end_date=None): ...
    @abstractmethod
    def get_currency_exchange_rate(self, start_date=None, end_date=None): ...
    @abstractmethod
    def get_macro_series(self, indicators, start_date=None, end_date=None): ...


class MoneyFlowMixin(ABC):
    """资金流向"""

    @abstractmethod
    def get_money_flow(self, symbol, start_date=None, end_date=None): ...
    @abstractmethod
    def get_north_money(self, start_date=None, end_date=None): ...
    @abstractmethod
    def get_north_money_holdings(self, symbol, start_date=None, end_date=None): ...
    @abstractmethod
    def get_analyst_forecast(self, symbol, start_date=None, end_date=None): ...
    @abstractmethod
    def get_shareholder_data(self, symbol, start_date=None, end_date=None): ...


class TradingEventMixin(ABC):
    """交易事件（龙虎榜、涨跌停、大宗交易）"""

    @abstractmethod
    def get_dragon_tiger_list(self, date): ...
    @abstractmethod
    def get_dragon_tiger_summary(self, symbol, start_date=None, end_date=None): ...
    @abstractmethod
    def get_limit_up_pool(self, date, pool_type: str = "today") -> pd.DataFrame: ...
    @abstractmethod
    def get_limit_down_pool(self, date): ...
    @abstractmethod
    def get_limit_stats(self, start_date=None, end_date=None): ...
    @abstractmethod
    def get_limit_list(self, symbol, start_date=None, end_date=None): ...
    @abstractmethod
    def get_block_deal(self, symbol, start_date=None, end_date=None): ...
    @abstractmethod
    def get_block_deal_summary(self, date): ...
    def get_market_anomalies(self) -> pd.DataFrame:
        raise NotImplementedError


class CorporateEventMixin(ABC):
    """公司事件（股权质押、解禁、回购等）"""

    @abstractmethod
    def get_equity_pledge(self, symbol, start_date=None, end_date=None): ...
    @abstractmethod
    def get_restricted_release(self, symbol=None, start_date=None, end_date=None) -> pd.DataFrame: ...
    @abstractmethod
    def get_goodwill_data(self, symbol, start_date=None, end_date=None): ...
    @abstractmethod
    def get_repurchase_data(self, symbol, start_date=None, end_date=None): ...
    @abstractmethod
    def get_performance_forecast(self, symbol, start_date=None, end_date=None): ...
    @abstractmethod
    def get_performance_express(self, symbol, start_date=None, end_date=None): ...
    @abstractmethod
    def get_institutional_research(self, symbol, start_date=None, end_date=None): ...


class ConceptMixin(ABC):
    """板块与概念"""

    @abstractmethod
    def get_concept_list(self): ...
    @abstractmethod
    def get_concept_constituents(self, concept_code): ...
    @abstractmethod
    def get_stock_industry(self, symbol): ...
    @abstractmethod
    def get_name_history(self, symbol): ...
    @abstractmethod
    def get_st_stocks(self): ...


class FundMixin(ABC):
    """基金与可转债"""

    @abstractmethod
    def get_etf_list(self): ...
    @abstractmethod
    def get_etf_hist(self, symbol, start_date=None, end_date=None, count=None): ...
    @abstractmethod
    def get_fund_nav(self, symbol, start_date=None, end_date=None): ...
    @abstractmethod
    def get_convert_bond_list(self): ...
    @abstractmethod
    def get_convert_bond_hist(self, symbol, start_date=None, end_date=None): ...
    @abstractmethod
    def get_fund_portfolio(self, fund_code): ...
    @abstractmethod
    def get_lof_list(self): ...


class ShareholderMixin(ABC):
    """股东深度"""

    @abstractmethod
    def get_top_shareholders(self, symbol, start_date=None, end_date=None): ...
    @abstractmethod
    def get_top10_float_shareholders(self, symbol, start_date=None, end_date=None): ...
    @abstractmethod
    def get_institution_holdings(self, symbol, start_date=None, end_date=None): ...
    @abstractmethod
    def get_shareholder_changes(self, symbol, start_date=None, end_date=None): ...
    def get_management_holdings(self, symbol) -> pd.DataFrame:
        raise NotImplementedError


class AuxiliaryMixin(ABC):
    """辅助数据（交易日历、股票信息、AH溢价、融资融券）"""

    @abstractmethod
    def get_trading_calendar(self, start_date=None, end_date=None, count=None): ...
    @abstractmethod
    def get_stock_info(self, symbol): ...
    @abstractmethod
    def get_ah_premium(self, symbol, start_date=None, end_date=None): ...
    @abstractmethod
    def get_margin_trading(self, symbol, start_date=None, end_date=None): ...
    def get_share_structure(self, symbol) -> pd.DataFrame:
        raise NotImplementedError
    def get_new_high_low_stat(self) -> pd.DataFrame:
        raise NotImplementedError
    def get_below_net_asset_stat(self) -> pd.DataFrame:
        raise NotImplementedError


class NewsMixin(ABC):
    """第十三类：新闻数据

    提供聚合新闻数据（知乎、微博、财联社、华尔街见闻等）的获取接口。
    """

    @abstractmethod
    def get_news_sources(self) -> pd.DataFrame:
        """获取可用新闻源列表

        Returns:
            DataFrame 列: source_id, name, column, type, interval, home, title, desc
        """
        ...

    @abstractmethod
    def get_news_data(self, source_id: str, limit: int = 50) -> pd.DataFrame:
        """获取指定新闻源的最新条目

        Args:
            source_id: 新闻源 ID（zhihu / weibo / wallstreetcn-quick ...）
            limit: 返回条数上限

        Returns:
            DataFrame 列: id, title, url, mobile_url, pub_date, extra
        """
        ...


class RealTimeMixin:
    """第十四类：实时行情推送

    提供逐笔成交、实时快照的订阅/取消订阅接口。
    这是一个可选 Mixin，非默认实现。数据源适配器可以选择性地继承它。
    """

    def connect(self) -> bool:
        """建立实时数据连接"""
        raise NotImplementedError("Real-time not supported by this data source")

    def disconnect(self) -> None:
        """断开实时数据连接"""
        raise NotImplementedError("Real-time not supported by this data source")

    def is_connected(self) -> bool:
        """检查实时连接状态"""
        return False

    def subscribe_ticks(
        self,
        symbols: List[str],
        on_tick: Callable[[str, pd.DataFrame], None],
    ) -> None:
        """订阅逐笔成交数据"""
        raise NotImplementedError("Real-time not supported by this data source")

    def subscribe_quotes(
        self,
        symbols: List[str],
        on_quote: Callable[[str, pd.DataFrame], None],
    ) -> None:
        """订阅实时快照（5档行情）"""
        raise NotImplementedError("Real-time not supported by this data source")

    def unsubscribe(self, symbols: Optional[List[str]] = None) -> None:
        """取消订阅"""
        raise NotImplementedError("Real-time not supported by this data source")


class ESGMixin(ABC):
    """ESG评级数据

    这是可选 Mixin，提供环境、社会和治理(ESG)评级数据。
    支持新浪(sina)、MSCI(msci)、路孚特(rft)、秩鼎(zd)、华证指数(hz) 五种来源。
    """

    @abstractmethod
    def get_esg_rating(self, source: str = "sina") -> pd.DataFrame: ...


class AbstractDataSource(
    MarketDataMixin, ValuationMixin, FinancialMixin,
    IndexIndustryMixin, MacroMixin, MoneyFlowMixin,
    TradingEventMixin, CorporateEventMixin, ConceptMixin,
    FundMixin, ShareholderMixin, AuxiliaryMixin, ABC,
):
    """数据源抽象基类

    定义所有指标计算所需的数据接口。
    子类必须实现全部抽象方法。

    可选 Mixin（按需实现）：
    - ESGMixin: ESG评级
    - RealTimeMixin: 实时行情推送

    数据源适配器可以选择性地继承这些可选 Mixin。
    """

    # =========================================================================
    # 第一类：行情数据 (4个)
    # =========================================================================

    @abstractmethod
    def get_stock_daily(
        self,
        symbol: str | List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        adjust: AdjustType = "qfq",
    ) -> pd.DataFrame | Dict[str, pd.DataFrame]:
        """获取股票的日线行情数据

        Args:
            symbol: 股票代码，如 "000001.XSHE" 或 "000001"，也支持 List[str] 批量查询
            start_date: 开始日期，格式 "YYYY-MM-DD"
            end_date: 结束日期，格式 "YYYY-MM-DD"
            count: 获取最近 count 个交易日的数据，与 start_date/end_date 互斥
            adjust: 复权类型，"qfq"=前复权，"hfq"=后复权，"none"=不复权

        Returns:
            当 symbol 为 str 时，返回 DataFrame，index 为 DatetimeIndex，列包括:
                - open: 开盘价 (float64)
                - high: 最高价 (float64)
                - low: 最低价 (float64)
                - close: 收盘价 (float64)
                - volume: 成交量，单位为股 (float64)
                - amount: 成交额，单位为元 (float64)
                - turnover_rate: 换手率，小数格式如0.05表示5% (float64, 如数据源提供)
            当 symbol 为 List[str] 时，返回 Dict[str, DataFrame]，key 为股票代码
        """
        ...



    @abstractmethod
    def get_stock_minute(
        self,
        symbol: str,
        date: str,
        freq: MinuteFreq = "5min",
    ) -> pd.DataFrame:
        """获取单只股票的分时行情数据

        Args:
            symbol: 股票代码
            date: 交易日期，格式 "YYYY-MM-DD"
            freq: 分钟频率，"1min"|"5min"|"15min"|"30min"|"60min"

        Returns:
            DataFrame，index 为 DatetimeIndex，列包括:
                - open: 开盘价
                - high: 最高价
                - low: 最低价
                - close: 收盘价
                - volume: 成交量
                - amount: 成交额
        """
        ...

    @abstractmethod
    def get_call_auction(
        self,
        symbol: str,
        date: str,
    ) -> pd.DataFrame:
        """获取单只股票的集合竞价数据

        Args:
            symbol: 股票代码
            date: 交易日期，格式 "YYYY-MM-DD"

        Returns:
            DataFrame，index 为时间戳，列包括:
                - price: 价格
                - volume: 成交量
                - amount: 成交额
                - bid_volume: 买盘量
                - ask_volume: 卖盘量
        """
        ...

    # =========================================================================
    # 第二类：估值数据 (2个)
    # =========================================================================

    @abstractmethod
    def get_valuation(
        self,
        symbol: str | List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame | Dict[str, pd.DataFrame]:
        """获取股票的估值数据

        Args:
            symbol: 股票代码，也支持 List[str] 批量查询
            start_date: 开始日期，格式 "YYYY-MM-DD"
            end_date: 结束日期，格式 "YYYY-MM-DD"

        Returns:
            当 symbol 为 str 时，返回 DataFrame，index 为 DatetimeIndex，列包括:
                - pe_ratio: 市盈率
                - pb_ratio: 市净率
                - ps_ratio: 市销率
                - pcf_ratio: 市现率
                - market_cap: 总市值
                - circulating_market_cap: 流通市值
            当 symbol 为 List[str] 时，返回 Dict[str, DataFrame]，key 为股票代码
        """
        ...



    @abstractmethod
    def get_index_valuation(
        self,
        index_symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取指数的估值数据

        Args:
            index_symbol: 指数代码，如 "000300.XSHG"
            start_date: 开始日期，格式 "YYYY-MM-DD"
            end_date: 结束日期，格式 "YYYY-MM-DD"

        Returns:
            DataFrame，index 为 DatetimeIndex，列包括:
                - pe: 滚动市盈率(TTM)
                - pb: 市净率
                - pe_static: 静态市盈率
                - pe_static_equal_weight: 等权静态市盈率
                - pe_static_median: 静态市盈率中位数
                - pe_ttm_equal_weight: 等权滚动市盈率
                - pe_ttm_median: 滚动市盈率中位数
                - pb_equal_weight: 等权市净率
                - pb_median: 市净率中位数
                - index_value: 指数点位
        """
        ...

    # =========================================================================
    # 第三类：财务数据 (3个)
    # =========================================================================

    @abstractmethod
    def get_financial(
        self,
        symbol: str,
        table: FinancialTable,
        period: ReportPeriod = "quarterly",
    ) -> pd.DataFrame:
        """获取单只股票的财务报表数据

        Args:
            symbol: 股票代码
            table: 报表类型，"income"=利润表，"balance"=资产负债表，"cashflow"=现金流量表
            period: 报告周期，"quarterly"=单季度，"annual"=年度，"ttm"=滚动12个月

        Returns:
            DataFrame，index 为报告期 (DatetimeIndex)，列为对应财务报表科目。
            具体列名因 table 类型而异。
        """
        ...

    @abstractmethod
    def get_finance_indicators(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取单只股票的财务指标数据

        Args:
            symbol: 股票代码
            start_date: 开始日期，格式 "YYYY-MM-DD"
            end_date: 结束日期，格式 "YYYY-MM-DD"

        Returns:
            DataFrame，index 为 DatetimeIndex，列包括:
                - roe: 净资产收益率
                - roa: 总资产收益率
                - gross_profit_margin: 毛利率
                - net_profit_margin: 净利率
                - debt_to_asset: 资产负债率
                - current_ratio: 流动比率
                - quick_ratio: 速动比率
                - asset_turnover: 总资产周转率
                - inventory_turnover: 存货周转率
                - receivables_turnover: 应收账款周转率
        """
        ...

    @abstractmethod
    def get_dividend(
        self,
        symbol: str,
    ) -> pd.DataFrame:
        """获取单只股票的分红送转数据

        Args:
            symbol: 股票代码

        Returns:
            DataFrame，index 为 DatetimeIndex，列包括:
                - cash_dividend: 现金分红（每股）
                - stock_dividend: 股票股利（每股送股数）
                - stock_split: 转增股本（每股转增数）
                - ex_date: 除权除息日
        """
        ...

    # =========================================================================
    # 第四类：指数与行业 (5个)
    # =========================================================================

    @abstractmethod
    def get_index_daily(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
    ) -> pd.DataFrame:
        """获取指数的日线行情数据

        Args:
            symbol: 指数代码，如 "000300.XSHG"
            start_date: 开始日期，格式 "YYYY-MM-DD"
            end_date: 结束日期，格式 "YYYY-MM-DD"
            count: 获取最近 count 个交易日的数据，与 start_date/end_date 互斥

        Returns:
            DataFrame，index 为 DatetimeIndex，列包括:
                - open: 开盘价
                - high: 最高价
                - low: 最低价
                - close: 收盘价
                - volume: 成交量
                - amount: 成交额
        """
        ...

    @abstractmethod
    def get_index_components(
        self,
        index_symbol: str,
        date: str,
    ) -> List[str]:
        """获取指数在指定日期的成分股列表

        Args:
            index_symbol: 指数代码，如 "000300.XSHG"
            date: 查询日期，格式 "YYYY-MM-DD"

        Returns:
            List[str]，成分股股票代码列表
        """
        ...

    def get_index_spot(
        self,
        symbol: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取指数实时行情数据（可选实现）

        Args:
            symbol: 指数类别，如 "上证系列指数"。为 None 时返回所有指数

        Returns:
            DataFrame，index 为代码，列包括:
                - name: 名称
                - close: 最新价
                - change: 涨跌额
                - change_pct: 涨跌幅
                - open: 今开
                - high: 最高
                - low: 最低
                - prev_close: 昨收
                - volume: 成交量
                - amount: 成交额
        """
        ...

    def get_index_minute(
        self,
        symbol: str,
        freq: MinuteFreq = "5min",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取指数分时行情数据（可选实现）

        Args:
            symbol: 指数代码，如 "000001"
            freq: 分钟频率，"1min"|"5min"|"15min"|"30min"|"60min"
            start_date: 开始时间，格式 "YYYY-MM-DD HH:MM:SS"
            end_date: 结束时间，格式 "YYYY-MM-DD HH:MM:SS"

        Returns:
            DataFrame，index 为时间戳，列包括:
                - open: 开盘价
                - high: 最高价
                - low: 最低价
                - close: 收盘价
                - volume: 成交量
                - amount: 成交额
                - avg_price: 均价
        """
        ...

    @abstractmethod
    def get_industry_daily(
        self,
        industry_name: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取行业指数的日线行情数据

        Args:
            industry_name: 行业名称，如 "银行"、"电子"
            start_date: 开始日期，格式 "YYYY-MM-DD"
            end_date: 结束日期，格式 "YYYY-MM-DD"

        Returns:
            DataFrame，index 为 DatetimeIndex，列包括:
                - open: 开盘价
                - high: 最高价
                - low: 最低价
                - close: 收盘价
                - volume: 成交量
                - amount: 成交额
                - change_pct: 涨跌幅
        """
        ...

    @abstractmethod
    def get_industry_list(
        self,
        level: IndustryLevel = "sw_l1",
    ) -> List[str]:
        """获取行业分类列表

        Args:
            level: 行业分类级别，"sw_l1"=申万一级，"sw_l2"=申万二级，"sw_l3"=申万三级

        Returns:
            List[str]，行业名称列表
        """
        ...

    @abstractmethod
    def get_industry_classification(
        self,
        symbols: List[str],
        level: IndustryLevel = "sw_l1",
    ) -> pd.DataFrame:
        """获取股票的行业分类信息

        Args:
            symbols: 股票代码列表
            level: 行业分类级别，"sw_l1"=申万一级，"sw_l2"=申万二级，"sw_l3"=申万三级

        Returns:
            DataFrame，列包括:
                - symbol: 股票代码
                - industry: 行业名称
                - industry_code: 行业代码
        """
        ...

    # =========================================================================
    # 第五类：宏观与情绪 (5个)
    # =========================================================================

    @abstractmethod
    def get_bond_yield(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取国债收益率曲线数据

        Args:
            start_date: 开始日期，格式 "YYYY-MM-DD"
            end_date: 结束日期，格式 "YYYY-MM-DD"

        Returns:
            DataFrame，index 为 DatetimeIndex，列包括:
                - yield_1y: 1年期国债收益率
                - yield_5y: 5年期国债收益率
                - yield_10y: 10年期国债收益率
                - yield_30y: 30年期国债收益率
        """
        ...

    @abstractmethod
    def get_market_spot(
        self,
        date: str,
    ) -> pd.DataFrame:
        """获取指定日期的全市场行情快照

        Args:
            date: 交易日期，格式 "YYYY-MM-DD"

        Returns:
            DataFrame，index 为股票代码 (symbol)，列包括:
                - name: 股票名称
                - close: 收盘价
                - change_pct: 涨跌幅
                - volume: 成交量
                - amount: 成交额
                - market_cap: 总市值
                - pe_ratio: 市盈率
                - pb_ratio: 市净率
                - turnover_rate: 换手率
        """
        ...

    @abstractmethod
    def get_money_flow(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取单只股票的资金流向数据

        Args:
            symbol: 股票代码
            start_date: 开始日期，格式 "YYYY-MM-DD"
            end_date: 结束日期，格式 "YYYY-MM-DD"

        Returns:
            DataFrame，index 为 DatetimeIndex，列包括:
                - net_inflow: 净流入总额
                - net_inflow_small: 小单净流入
                - net_inflow_medium: 中单净流入
                - net_inflow_large: 大单净流入
                - net_inflow_super: 超大单净流入
        """
        ...

    @abstractmethod
    def get_north_money(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取北向资金（沪深股通）的每日净流入数据

        Args:
            start_date: 开始日期，格式 "YYYY-MM-DD"
            end_date: 结束日期，格式 "YYYY-MM-DD"

        Returns:
            DataFrame，index 为 DatetimeIndex，列包括:
                - net_inflow: 净流入额
                - buy_amount: 买入金额
                - sell_amount: 卖出金额
        """
        ...

    @abstractmethod
    def get_north_money_holdings(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取北向资金对单只股票的持仓数据

        Args:
            symbol: 股票代码
            start_date: 开始日期，格式 "YYYY-MM-DD"
            end_date: 结束日期，格式 "YYYY-MM-DD"

        Returns:
            DataFrame，index 为 DatetimeIndex，列包括:
                - hold_shares: 持股数量
                - hold_ratio: 持股比例（占总股本）
                - hold_amount: 持股市值
        """
        ...

    @abstractmethod
    def get_analyst_forecast(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取分析师盈利预测数据（一致预期）

        Args:
            symbol: 股票代码
            start_date: 开始日期，格式 "YYYY-MM-DD"
            end_date: 结束日期，格式 "YYYY-MM-DD"

        Returns:
            DataFrame，index 为 DatetimeIndex，列包括:
                - year: 预测年度 (int)
                - num_analysts: 预测机构数
                - eps_mean: 每股收益均值
                - eps_min: 每股收益最小值
                - eps_max: 每股收益最大值
        """
        ...

    @abstractmethod
    def get_shareholder_data(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取股东人数及户均持股数据

        Args:
            symbol: 股票代码
            start_date: 开始日期，格式 "YYYY-MM-DD"
            end_date: 结束日期，格式 "YYYY-MM-DD"

        Returns:
            DataFrame，index 为 DatetimeIndex，列包括:
                - num_shareholders: 股东人数
                - num_shareholders_change: 股东人数变化比例
                - avg_hold_shares: 户均持股数
        """
        ...

    @abstractmethod
    def get_macro_indicator(
        self,
        indicator_type: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取宏观经济指标数据

        Args:
            indicator_type: 指标类型，如 "shibor", "cpi", "ppi", "pmi"
            start_date: 开始日期，格式 "YYYY-MM-DD"
            end_date: 结束日期，格式 "YYYY-MM-DD"

        Returns:
            DataFrame，index 为 DatetimeIndex，列为对应指标值。
        """
        ...

    # =========================================================================
    # 第六类：辅助数据 (3个)
    # =========================================================================

    @abstractmethod
    def get_trading_calendar(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
    ) -> pd.DatetimeIndex:
        """获取交易日历

        Args:
            start_date: 开始日期，格式 "YYYY-MM-DD"
            end_date: 结束日期，格式 "YYYY-MM-DD"
            count: 获取最近 count 个交易日，与 start_date/end_date 互斥

        Returns:
            DatetimeIndex，交易日期序列
        """
        ...

    @abstractmethod
    def get_stock_info(
        self,
        symbol: str,
    ) -> Dict:
        """获取单只股票的基本信息

        Args:
            symbol: 股票代码

        Returns:
            Dict，包含以下字段:
                - name: 股票名称
                - industry: 所属行业
                - list_date: 上市日期
                - delist_date: 退市日期（未退市为 None）
                - special_name: 特殊处理名称（如 ST、*ST，正常为 None）
        """
        ...

    @abstractmethod
    def get_ah_premium(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取AH股溢价数据

        Args:
            symbol: 股票代码
            start_date: 开始日期，格式 "YYYY-MM-DD"
            end_date: 结束日期，格式 "YYYY-MM-DD"

        Returns:
            DataFrame，index 为 DatetimeIndex，列包括:
                - a_price: A股价格
                - h_price: H股价格
                - exchange_rate: 汇率
                - premium_rate: 溢价率
        """
        ...

    @abstractmethod
    def get_margin_trading(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取单只股票的融资融券数据

        Args:
            symbol: 股票代码
            start_date: 开始日期，格式 "YYYY-MM-DD"
            end_date: 结束日期，格式 "YYYY-MM-DD"

        Returns:
            DataFrame，index 为 DatetimeIndex，列包括:
                - margin_balance: 融资余额
                - margin_buy: 融资买入额
                - margin_repay: 融资偿还额
                - short_balance: 融券余量
                - short_sell: 融券卖出量
        """
        ...


    # =========================================================================
    # 第七类：交易事件 (7个)
    # =========================================================================

    @abstractmethod
    def get_dragon_tiger_list(
        self,
        date: str,
    ) -> pd.DataFrame:
        """获取指定日期的龙虎榜明细数据"""
        ...

    @abstractmethod
    def get_dragon_tiger_summary(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取个股龙虎榜统计数据"""
        ...

    @abstractmethod
    def get_limit_up_pool(
        self,
        date: str,
        pool_type: str = "today",
    ) -> pd.DataFrame:
        """获取指定日期的涨停股池

        Args:
            date: 日期，格式 "YYYY-MM-DD"
            pool_type: 股池类型，可选 "today"(当日涨停)、"yg"(连板)、"bc"(炸板)、"ct"(昨日涨停今表现)、"dtc"(跌停)、"qsg"(强势股)
        """
        ...

    @abstractmethod
    def get_limit_down_pool(
        self,
        date: str,
    ) -> pd.DataFrame:
        """获取指定日期的跌停股池"""
        ...

    @abstractmethod
    def get_limit_stats(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取涨跌停统计数据"""
        ...

    @abstractmethod
    def get_limit_list(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取个股涨跌停历史列表

        Args:
            symbol: 股票代码
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，包含:
                - date: 日期
                - limit_type: 涨停/跌停
                - limit_count: 连板数
        """
        ...

    @abstractmethod
    def get_block_deal(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取个股大宗交易数据"""
        ...

    @abstractmethod
    def get_block_deal_summary(
        self,
        date: str,
    ) -> pd.DataFrame:
        """获取指定日期的大宗交易汇总"""
        ...

    # =========================================================================
    # 第八类：公司事件 (7个)
    # =========================================================================

    @abstractmethod
    def get_equity_pledge(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取个股股权质押数据"""
        ...

    @abstractmethod
    def get_goodwill_data(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取个股商誉数据"""
        ...

    @abstractmethod
    def get_repurchase_data(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取个股回购数据"""
        ...

    @abstractmethod
    def get_performance_forecast(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取个股业绩预告数据"""
        ...

    @abstractmethod
    def get_performance_express(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取个股业绩快报数据"""
        ...

    @abstractmethod
    def get_institutional_research(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取机构调研数据"""
        ...

    # =========================================================================
    # 第九类：板块与概念 (5个)
    # =========================================================================

    @abstractmethod
    def get_concept_list(
        self,
    ) -> pd.DataFrame:
        """获取概念板块列表"""
        ...

    @abstractmethod
    def get_concept_constituents(
        self,
        concept_code: str,
    ) -> pd.DataFrame:
        """获取概念板块成分股"""
        ...

    @abstractmethod
    def get_stock_industry(
        self,
        symbol: str,
    ) -> Dict:
        """获取个股行业信息"""
        ...

    @abstractmethod
    def get_name_history(
        self,
        symbol: str,
    ) -> pd.DataFrame:
        """获取股票更名历史"""
        ...

    @abstractmethod
    def get_st_stocks(
        self,
    ) -> List[str]:
        """获取ST股票列表"""
        ...

    # =========================================================================
    # 第十类：基金与可转债 (7个)
    # =========================================================================

    @abstractmethod
    def get_etf_list(
        self,
    ) -> pd.DataFrame:
        """获取ETF列表"""
        ...

    @abstractmethod
    def get_etf_hist(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
    ) -> pd.DataFrame:
        """获取ETF历史行情

        Args:
            symbol: ETF代码
            start_date: 开始日期，格式 "YYYY-MM-DD"
            end_date: 结束日期，格式 "YYYY-MM-DD"
            count: 获取最近 count 个交易日的数据，与 start_date/end_date 互斥
        """
        ...

    @abstractmethod
    def get_fund_nav(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取基金净值历史"""
        ...

    @abstractmethod
    def get_convert_bond_list(
        self,
    ) -> pd.DataFrame:
        """获取可转债列表"""
        ...

    @abstractmethod
    def get_convert_bond_hist(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取可转债历史行情"""
        ...

    @abstractmethod
    def get_fund_portfolio(
        self,
        fund_code: str,
    ) -> pd.DataFrame:
        """获取基金持仓数据"""
        ...

    @abstractmethod
    def get_lof_list(
        self,
    ) -> pd.DataFrame:
        """获取LOF基金列表"""
        ...

    # =========================================================================
    # 第十一类：宏观扩展 (12个)
    # =========================================================================

    @abstractmethod
    def get_cpi_data(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取CPI数据"""
        ...

    @abstractmethod
    def get_ppi_data(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取PPI数据"""
        ...

    @abstractmethod
    def get_pmi_index(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取PMI指数"""
        ...

    @abstractmethod
    def get_m2_supply(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取M2货币供应量数据"""
        ...

    @abstractmethod
    def get_gdp(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取GDP数据"""
        ...

    @abstractmethod
    def get_gold_price(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取黄金价格数据"""
        ...

    @abstractmethod
    def get_crude_oil(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取原油价格数据"""
        ...

    @abstractmethod
    def get_shibor_rate(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取Shibor利率数据"""
        ...

    @abstractmethod
    def get_social_financing(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取社会融资规模数据"""
        ...

    @abstractmethod
    def get_foreign_trade(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取外贸数据"""
        ...

    @abstractmethod
    def get_currency_exchange_rate(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取汇率数据"""
        ...

    @abstractmethod
    def get_macro_series(
        self,
        indicators: List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取多个宏观经济指标的时间序列"""
        ...

    # =========================================================================
    # 第十二类：股东深度 (4个)
    # =========================================================================

    @abstractmethod
    def get_top_shareholders(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取前十大股东数据"""
        ...

    @abstractmethod
    def get_top10_float_shareholders(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取前十大流通股东数据"""
        ...

    @abstractmethod
    def get_institution_holdings(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取机构持仓数据"""
        ...

    @abstractmethod
    def get_shareholder_changes(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取股东增减持数据"""
        ...

    # =========================================================================
    # 第十三类：情绪、排名与扩展数据 (7个)
    # =========================================================================

    def get_esg_rating(
        self,
        source: str = "sina",
    ) -> pd.DataFrame:
        """获取ESG评级数据

        Args:
            source: 评级来源，可选 "sina" / "msci" / "rft" / "zd" / "hz"

        Returns:
            DataFrame 列: symbol, name, esg_score, esg_rating, env_score,
                          social_score, gov_score, source
        """
        raise NotImplementedError(
            "ESG rating not supported by this data source"
        )

    def get_stock_hot_rank(self) -> pd.DataFrame:
        """获取个股热度排行

        Returns:
            DataFrame 列: date, symbol, name, hot_rank, hot_score, change_pct
        """
        raise NotImplementedError(
            "Stock hot rank not supported by this data source"
        )

    def get_stock_comment(
        self,
        symbol: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取千股千评/股票综合评论

        Args:
            symbol: 股票代码，为 None 时返回全市场

        Returns:
            DataFrame 列: symbol, name, rating, score, market_type, overall_rating
        """
        raise NotImplementedError(
            "Stock comment not supported by this data source"
        )

    def get_technical_ranking(
        self,
        ranking_type: str = "cxg",
    ) -> pd.DataFrame:
        """获取技术指标排行

        Args:
            ranking_type: 排行类型
                cxg=创新高, cxd=创新低, lxsz=连续上涨, lxxd=连续下跌,
                cxfl=持续放量, cxsl=持续缩量, xstp=向上突破, xxtp=向下突破,
                ljqs=量价齐升, ljqd=量价齐跌, xzjp=险资举牌

        Returns:
            DataFrame 列: symbol, name, close, change_pct, 以及其他排行相关字段
        """
        raise NotImplementedError(
            "Technical ranking not supported by this data source"
        )

    def get_dividend_plan(
        self,
        symbol: Optional[str] = None,
        year: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取分红配送计划

        Args:
            symbol: 股票代码，为 None 时返回全市场
            year: 分红年度

        Returns:
            DataFrame 列: symbol, name, dividend_plan, cash_dividend,
                          stock_dividend, ex_date, record_date, announce_date
        """
        raise NotImplementedError(
            "Dividend plan not supported by this data source"
        )

    def get_management_holdings(
        self,
        symbol: str,
    ) -> pd.DataFrame:
        """获取高管持股变动

        Args:
            symbol: 股票代码

        Returns:
            DataFrame 列: symbol, name, change_date, shareholder_name,
                          position, change_shares, change_ratio, change_reason
        """
        raise NotImplementedError(
            "Management holdings not supported by this data source"
        )

    def get_share_structure(
        self,
        symbol: str,
    ) -> pd.DataFrame:
        """获取股本结构

        Args:
            symbol: 股票代码

        Returns:
            DataFrame 列: 股本类型、数量、占比等
        """
        raise NotImplementedError(
            "Share structure not supported by this data source"
        )

    def get_new_high_low_stat(self) -> pd.DataFrame:
        """获取创新高新低股票统计

        Returns:
            DataFrame 列: date, new_high_count, new_low_count,
                          break_high_count, break_low_count
        """
        raise NotImplementedError(
            "New high/low stat not supported by this data source"
        )

    def get_below_net_asset_stat(self) -> pd.DataFrame:
        """获取破净股统计

        Returns:
            DataFrame 列: date, symbol, name, close, pb_ratio, change_pct
        """
        raise NotImplementedError(
            "Below net asset stat not supported by this data source"
        )

    def get_peer_comparison(
        self,
        symbol: str,
        comparison_type: str = "growth",
    ) -> pd.DataFrame:
        """获取同行比较数据

        Args:
            symbol: 股票代码
            comparison_type: 比较类型
                growth=成长性对比, valuation=估值对比,
                dupont=杜邦分析对比, scale=规模对比

        Returns:
            DataFrame 列: 根据 comparison_type 不同，返回对应的同行比较指标
        """
        raise NotImplementedError(
            "Peer comparison not supported by this data source"
        )

    def get_market_anomalies(self) -> pd.DataFrame:
        """获取盘口异动数据

        Returns:
            DataFrame 列: symbol, name, time, change_pct, reason, description
        """
        raise NotImplementedError(
            "Market anomalies not supported by this data source"
        )

    @abstractmethod
    def is_available(self) -> bool:
        """检查数据源是否可用

        Returns:
            如果数据源可用返回 True，否则返回 False
        """
        ...


class DataSourceContext:
    """数据源上下文管理器

    管理每个线程独立的数据源实例。
    - 主线程 set_data_source 时记录全局默认值
    - 子线程首次 get 时自动创建一份全新的 AutoDataSource（非 deepcopy）
    - 子线程随后可通过 set 切换自己的数据源，互不干扰
    """

    _global_default: Optional[AbstractDataSource] = None
    _local = threading.local()

    @classmethod
    def set_data_source(cls, data_source: AbstractDataSource) -> None:
        """设置当前线程的数据源实例。"""
        cls._local._data_source = data_source
        import threading
        if threading.current_thread() is threading.main_thread():
            cls._global_default = data_source

    @classmethod
    def get_data_source(cls) -> AbstractDataSource:
        """获取当前线程的数据源实例。"""
        ds = getattr(cls._local, '_data_source', None)
        if ds is not None:
            return ds
        # 子线程首次访问时使用主线程设置的全局默认源
        if cls._global_default is not None:
            cls._local._data_source = cls._global_default
            return cls._local._data_source
        # 无默认源时自动创建一份 AutoDataSource
        from ..data.router import AutoDataSource
        cls._local._data_source = AutoDataSource()
        return cls._local._data_source

    @classmethod
    def reset(cls) -> None:
        if hasattr(cls._local, '_data_source'):
            del cls._local._data_source

    @classmethod
    def create_realtime_source(cls, source: str = "mootdx", **kwargs):
        """创建支持实时行情的数据源实例。

        Args:
            source: 数据源名称（当前仅 "mootdx" 支持）
            **kwargs: 传递给构造函数的参数

        Returns:
            实现了 RealTimeMixin 的数据源实例

        Raises:
            RuntimeError: 数据源不存在或不支持实时行情
        """
        if source == "mootdx":
            from .mootdx_adapter import MootdxDataSource
            ds = MootdxDataSource(**kwargs)
        else:
            raise RuntimeError(
                f"数据源 '{source}' 不存在或不支持实时行情。当前仅 'mootdx' 可用"
            )

        if not isinstance(ds, RealTimeMixin):
            raise RuntimeError(
                f"数据源 '{source}' 未实现 RealTimeMixin，无法提供实时行情"
            )
        return ds

    @classmethod
    @contextmanager
    def temporary_data_source(cls, data_source: "AbstractDataSource"):
        """临时切换数据源（上下文管理器），退出时自动恢复。

        用法:
            with DataSourceContext.temporary_data_source(my_ds):
                ...  # 此范围内使用 my_ds
        """
        original = getattr(cls._local, '_data_source', None)
        try:
            cls.set_data_source(data_source)
            yield
        finally:
            if original is not None:
                cls.set_data_source(original)
            else:
                cls.reset()
