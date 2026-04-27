"""扩展数据源抽象接口定义

定义超出核心22个方法的扩展数据接口，
包括：交易事件、公司事件、板块概念、基金可转债、宏观扩展、股东深度等。
所有具体数据源实现都应继承 ExtendedDataSource 并实现全部抽象方法。
"""

from abc import ABC, abstractmethod
from typing import Optional, List, Dict
import pandas as pd


class ExtendedDataSource(ABC):
    """扩展数据源抽象基类

    定义高级数据接口，补充 AbstractDataSource 的 22 个核心方法。
    子类必须实现全部抽象方法。
    """

    # =========================================================================
    # A. 交易事件 (7个)
    # =========================================================================

    @abstractmethod
    def get_dragon_tiger_list(
        self,
        date: str,
    ) -> pd.DataFrame:
        """获取指定日期的龙虎榜明细数据

        Args:
            date: 交易日期，格式 "YYYY-MM-DD"

        Returns:
            DataFrame，index 为股票代码，列包括:
                - name: 股票名称
                - close: 收盘价
                - change_pct: 涨跌幅
                - turnover_rate: 换手率
                - amount: 成交额
                - net_inflow: 龙虎榜净流入
                - buy_amount: 买入金额
                - sell_amount: 卖出金额
                - reason: 上榜原因
        """
        ...

    @abstractmethod
    def get_dragon_tiger_summary(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取个股龙虎榜统计数据

        Args:
            symbol: 股票代码
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - date: 日期
                - reason: 上榜原因
                - buy_amount: 买入金额
                - sell_amount: 卖出金额
                - net_inflow: 净流入
        """
        ...

    @abstractmethod
    def get_limit_up_pool(
        self,
        date: str,
    ) -> pd.DataFrame:
        """获取指定日期的涨停股池

        Args:
            date: 交易日期，格式 "YYYY-MM-DD"

        Returns:
            DataFrame，列包括:
                - code: 股票代码
                - name: 股票名称
                - close: 收盘价
                - change_pct: 涨跌幅
                - limit_count: 连板数
                - limit_amount: 封板金额
                - first_limit_time: 首次涨停时间
                - last_limit_time: 最后涨停时间
                - reason: 涨停原因
        """
        ...

    @abstractmethod
    def get_limit_down_pool(
        self,
        date: str,
    ) -> pd.DataFrame:
        """获取指定日期的跌停股池

        Args:
            date: 交易日期，格式 "YYYY-MM-DD"

        Returns:
            DataFrame，列结构与 get_limit_up_pool 相同
        """
        ...

    @abstractmethod
    def get_limit_stats(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取涨跌停统计数据

        Args:
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - date: 日期
                - limit_up_count: 涨停家数
                - limit_down_count: 跌停家数
                - limit_up_open: 涨停打开次数
                - limit_up_first: 首板涨停数
                - limit_up_continue: 连板数
        """
        ...

    @abstractmethod
    def get_block_deal(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取个股大宗交易数据

        Args:
            symbol: 股票代码
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - date: 交易日期
                - price: 成交价格
                - volume: 成交量
                - amount: 成交额
                - buyer: 买方营业部
                - seller: 卖方营业部
                - premium_rate: 折溢率
        """
        ...

    @abstractmethod
    def get_block_deal_summary(
        self,
        date: str,
    ) -> pd.DataFrame:
        """获取指定日期的大宗交易汇总

        Args:
            date: 交易日期，格式 "YYYY-MM-DD"

        Returns:
            DataFrame，列包括:
                - code: 股票代码
                - name: 股票名称
                - close: 收盘价
                - price: 成交均价
                - volume: 成交量
                - amount: 成交额
                - premium_rate: 折溢率
                - buyer: 买方
                - seller: 卖方
        """
        ...

    # =========================================================================
    # B. 公司事件 (7个)
    # =========================================================================

    @abstractmethod
    def get_equity_pledge(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取个股股权质押数据

        Args:
            symbol: 股票代码
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - date: 质押日期
                - pledgor: 出质人
                - pledgee: 质权人
                - pledge_amount: 质押数量
                - start_date: 质押开始日期
                - end_date: 质押解除日期
                - pledge_ratio: 质押比例
        """
        ...

    @abstractmethod
    def get_restricted_release(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取限售解禁数据

        Args:
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - code: 股票代码
                - name: 股票名称
                - release_date: 解禁日期
                - release_shares: 解禁数量
                - release_ratio: 解禁比例
                - holder: 解禁股东
        """
        ...

    @abstractmethod
    def get_goodwill_data(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取个股商誉数据

        Args:
            symbol: 股票代码
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - date: 报告期
                - goodwill: 商誉原值
                - goodwill_net: 商誉净值
                - goodwill_impairment: 商誉减值
                - goodwill_ratio: 商誉占净资产比例
        """
        ...

    @abstractmethod
    def get_repurchase_data(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取个股回购数据

        Args:
            symbol: 股票代码
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - date: 回购日期
                - shares_bought: 回购数量
                - highest_price: 最高成交价
                - lowest_price: 最低成交价
                - amount: 回购金额
                - shares_ratio: 回购占总股本比例
        """
        ...

    @abstractmethod
    def get_performance_forecast(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取个股业绩预告数据

        Args:
            symbol: 股票代码
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - report_date: 报告期
                - forecast_date: 发布日期
                - net_profit_min: 净利润下限
                - net_profit_max: 净利润上限
                - change_pct_min: 同比变化下限
                - change_pct_max: 同比变化上限
                - forecast_type: 预告类型
        """
        ...

    @abstractmethod
    def get_performance_express(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取个股业绩快报数据

        Args:
            symbol: 股票代码
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - report_date: 报告期
                - publish_date: 发布日期
                - revenue: 营业收入
                - operating_profit: 营业利润
                - net_profit: 净利润
                - eps: 每股收益
                - roe: 净资产收益率
        """
        ...

    @abstractmethod
    def get_institutional_research(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取机构调研数据

        Args:
            symbol: 股票代码
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - date: 调研日期
                - institution_name: 机构名称
                - institution_type: 机构类型
                -接待人员: 接待人员
                - research_content: 调研内容摘要
        """
        ...

    # =========================================================================
    # C. 板块与概念 (5个)
    # =========================================================================

    @abstractmethod
    def get_concept_list(
        self,
    ) -> pd.DataFrame:
        """获取概念板块列表

        Returns:
            DataFrame，列包括:
                - code: 概念代码
                - name: 概念名称
                - change_pct: 涨跌幅
                - amount: 成交额
                - stock_count: 成分股数量
        """
        ...

    @abstractmethod
    def get_concept_constituents(
        self,
        concept_code: str,
    ) -> pd.DataFrame:
        """获取概念板块成分股

        Args:
            concept_code: 概念代码

        Returns:
            DataFrame，列包括:
                - code: 股票代码
                - name: 股票名称
                - close: 收盘价
                - change_pct: 涨跌幅
                - volume: 成交量
                - amount: 成交额
        """
        ...

    @abstractmethod
    def get_stock_industry(
        self,
        symbol: str,
    ) -> Dict:
        """获取个股行业信息

        Args:
            symbol: 股票代码

        Returns:
            Dict，包含:
                - name: 股票名称
                - industry: 所属行业
                - industry_code: 行业代码
                - concept: 所属概念列表
        """
        ...

    @abstractmethod
    def get_name_history(
        self,
        symbol: str,
    ) -> pd.DataFrame:
        """获取股票更名历史

        Args:
            symbol: 股票代码

        Returns:
            DataFrame，列包括:
                - start_date: 开始日期
                - end_date: 结束日期
                - name: 股票名称
        """
        ...

    @abstractmethod
    def get_st_stocks(
        self,
    ) -> List[str]:
        """获取ST股票列表

        Returns:
            List[str]，ST股票代码列表
        """
        ...

    # =========================================================================
    # D. 基金与可转债 (7个)
    # =========================================================================

    @abstractmethod
    def get_etf_list(
        self,
    ) -> pd.DataFrame:
        """获取ETF列表

        Returns:
            DataFrame，列包括:
                - code: ETF代码
                - name: ETF名称
                - close: 最新价
                - change_pct: 涨跌幅
                - volume: 成交量
                - amount: 成交额
                - fund_manager: 基金管理人
        """
        ...

    @abstractmethod
    def get_etf_hist(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取ETF历史行情

        Args:
            symbol: ETF代码
            start_date: 开始日期
            end_date: 结束日期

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
    def get_fund_nav(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取基金净值历史

        Args:
            symbol: 基金代码
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - date: 日期
                - nav: 单位净值
                - acc_nav: 累计净值
                - change_pct: 日增长率
        """
        ...

    @abstractmethod
    def get_convert_bond_list(
        self,
    ) -> pd.DataFrame:
        """获取可转债列表

        Returns:
            DataFrame，列包括:
                - bond_code: 转债代码
                - bond_name: 转债名称
                - stock_code: 正股代码
                - stock_name: 正股名称
                - price: 转债价格
                - conversion_price: 转股价
                - conversion_value: 转股价值
                - premium_rate: 转股溢价率
        """
        ...

    @abstractmethod
    def get_convert_bond_hist(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取可转债历史行情

        Args:
            symbol: 转债代码
            start_date: 开始日期
            end_date: 结束日期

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
    def get_fund_portfolio(
        self,
        fund_code: str,
    ) -> pd.DataFrame:
        """获取基金持仓数据

        Args:
            fund_code: 基金代码

        Returns:
            DataFrame，列包括:
                - date: 报告期
                - stock_code: 股票代码
                - stock_name: 股票名称
                - hold_shares: 持仓股数
                - hold_amount: 持仓市值
                - nav_ratio: 占净值比例
        """
        ...

    @abstractmethod
    def get_lof_list(
        self,
    ) -> pd.DataFrame:
        """获取LOF基金列表

        Returns:
            DataFrame，列包括:
                - code: LOF代码
                - name: LOF名称
                - nav: 单位净值
                - close: 收盘价
                - change_pct: 涨跌幅
                - premium_rate: 溢价率
        """
        ...

    # =========================================================================
    # E. 宏观扩展 (12个)
    # =========================================================================

    @abstractmethod
    def get_cpi_data(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取CPI数据

        Args:
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - date: 日期
                - cpi_yoy: CPI同比
                - cpi_mom: CPI环比
        """
        ...

    @abstractmethod
    def get_ppi_data(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取PPI数据

        Args:
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - date: 日期
                - ppi_yoy: PPI同比
                - ppi_mom: PPI环比
        """
        ...

    @abstractmethod
    def get_pmi_index(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取PMI指数

        Args:
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - date: 日期
                - pmi: 制造业PMI
                - pmi_production: 生产指数
                - pmi_new_orders: 新订单指数
        """
        ...

    @abstractmethod
    def get_m2_supply(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取M2货币供应量数据

        Args:
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - date: 日期
                - m2: M2余额
                - m2_yoy: M2同比
                - m1: M1余额
                - m1_yoy: M1同比
                - m0: M0余额
                - m0_yoy: M0同比
        """
        ...

    @abstractmethod
    def get_gdp(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取GDP数据

        Args:
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - date: 日期
                - gdp: GDP绝对值
                - gdp_yoy: GDP同比
                - primary_industry: 第一产业
                - secondary_industry: 第二产业
                - tertiary_industry: 第三产业
        """
        ...

    @abstractmethod
    def get_gold_price(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取黄金价格数据

        Args:
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - date: 日期
                - gold_price: 国内金价(元/克)
                - gold_intl: 国际金价(美元/盎司)
        """
        ...

    @abstractmethod
    def get_crude_oil(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取原油价格数据

        Args:
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - date: 日期
                - brent: 布伦特原油(美元/桶)
                - wti: WTI原油(美元/桶)
        """
        ...

    @abstractmethod
    def get_shibor_rate(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取Shibor利率数据

        Args:
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - date: 日期
                - on: 隔夜
                - 1w: 1周
                - 2w: 2周
                - 1m: 1月
                - 3m: 3月
                - 6m: 6月
                - 9m: 9月
                - 1y: 1年
        """
        ...

    @abstractmethod
    def get_social_financing(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取社会融资规模数据

        Args:
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - date: 日期
                - total: 社会融资规模增量
                - loan_rmb: 人民币贷款
                - loan_foreign: 外币贷款
                - entrusted_loan: 委托贷款
                - trust_loan: 信托贷款
                - acceptance: 未贴现银行承兑汇票
                - bond: 企业债券
                - stock: 非金融企业境内股票融资
        """
        ...

    @abstractmethod
    def get_foreign_trade(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取外贸数据

        Args:
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - date: 日期
                - export: 出口额
                - import: 进口额
                - trade_balance: 贸易差额
        """
        ...

    @abstractmethod
    def get_currency_exchange_rate(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取汇率数据

        Args:
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - date: 日期
                - usd_cny: 美元兑人民币中间价
                - usd_cny_spot: 美元兑人民币即期汇率
        """
        ...

    @abstractmethod
    def get_macro_series(
        self,
        indicators: List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取多个宏观经济指标的时间序列

        Args:
            indicators: 指标列表，如 ["cpi", "ppi", "pmi", "m2"]
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，index 为 DatetimeIndex，各列为对应指标值
        """
        ...

    # =========================================================================
    # F. 股东深度 (4个)
    # =========================================================================

    @abstractmethod
    def get_top_shareholders(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取前十大股东数据

        Args:
            symbol: 股票代码
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - date: 报告期
                - holder_name: 股东名称
                - holder_type: 股东类型
                - hold_shares: 持股数量
                - hold_ratio: 持股比例
                - nature: 持股性质
        """
        ...

    @abstractmethod
    def get_top10_float_shareholders(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取前十大流通股东数据

        Args:
            symbol: 股票代码
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列结构与 get_top_shareholders 相同
        """
        ...

    @abstractmethod
    def get_institution_holdings(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取机构持仓数据

        Args:
            symbol: 股票代码
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - date: 报告期
                - institution_count: 机构家数
                - hold_shares: 持股总量
                - hold_ratio: 持股比例
                - hold_amount: 持股市值
        """
        ...

    @abstractmethod
    def get_shareholder_changes(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取股东增减持数据

        Args:
            symbol: 股票代码
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，列包括:
                - date: 变动日期
                - holder_name: 股东名称
                - change_type: 变动类型 (增持/减持)
                - change_shares: 变动数量
                - change_ratio: 变动比例
                - price_range: 价格区间
                - after_hold_shares: 变动后持股
                - after_hold_ratio: 变动后持股比例
        """
        ...
