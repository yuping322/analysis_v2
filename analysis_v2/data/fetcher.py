"""
统一数据获取函数

这是 analysis_v2 的"需求方"接口：
- 定义所有指标计算需要的数据获取方式
- 提供便捷函数，内部通过 DataSourceContext 路由到具体实现
- 调用方不需要知道数据从哪里来

使用方式:
    from analysis_v2.data.fetcher import get_stock_daily, get_valuation
    
    # 获取日线数据
    df = get_stock_daily("000001.SZ", count=100)
    
    # 获取估值数据
    df = get_valuation("000001.SZ")
"""
from typing import List, Optional, Union, Dict, Literal
from datetime import datetime
import pandas as pd

from .abstract_data_source import DataSourceContext, FinancialTable, ReportPeriod
from ..core.utils import normalize_date
from ..core.cache import cached_fetch


# ==================== 1. 行情数据 ====================

@cached_fetch
def get_stock_daily(
    symbol: str,
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
    count: Optional[int] = None,
    adjust: Literal["qfq", "hfq", "none"] = "qfq",
) -> pd.DataFrame:
    """
    获取单只股票的日线行情数据

    用途: 技术因子、Barra因子、RSRS、所有需要 OHLCV 的计算

    Args:
        symbol: 股票代码，如 "000001.SZ" 或 "000001.XSHE"
        start_date: 开始日期，格式 "YYYY-MM-DD"
        end_date: 结束日期，格式 "YYYY-MM-DD"
        count: 获取最近 count 个交易日的数据，与 start_date/end_date 互斥
        adjust: 复权类型，"qfq"=前复权，"hfq"=后复权，"none"=不复权

    Returns:
        DataFrame，index 为 DatetimeIndex，包含:
            - open: 开盘价
            - high: 最高价
            - low: 最低价
            - close: 收盘价
            - volume: 成交量
            - amount: 成交额
            - turnover_rate: 换手率
    """
    ds = DataSourceContext.get_data_source()
    start = normalize_date(start_date)
    end = normalize_date(end_date)
    return ds.get_stock_daily(symbol, start, end, count, adjust)


@cached_fetch
def get_stock_daily_batch(
    symbols: List[str],
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
    count: Optional[int] = None,
    adjust: Literal["qfq", "hfq", "none"] = "qfq",
) -> Dict[str, pd.DataFrame]:
    """
    批量获取多只股票的日线行情数据

    用途: 多股票因子计算、截面分析、股票池批量处理

    Args:
        symbols: 股票代码列表
        start_date: 开始日期，格式 "YYYY-MM-DD"
        end_date: 结束日期，格式 "YYYY-MM-DD"
        count: 获取最近 count 个交易日的数据，与 start_date/end_date 互斥
        adjust: 复权类型，"qfq"=前复权，"hfq"=后复权，"none"=不复权

    Returns:
        Dict[str, DataFrame]，key 为股票代码，value 为日线行情 DataFrame，
        列结构与 get_stock_daily 相同:
            - open: 开盘价
            - high: 最高价
            - low: 最低价
            - close: 收盘价
            - volume: 成交量
            - amount: 成交额
            - turnover_rate: 换手率
    """
    ds = DataSourceContext.get_data_source()
    start = normalize_date(start_date)
    end = normalize_date(end_date)
    return ds.get_stock_daily_batch(symbols, start, end, count, adjust)


def get_stock_minute(
    symbol: str,
    date: str,
    freq: Literal["1min", "5min", "15min", "30min", "60min"] = "1min",
) -> pd.DataFrame:
    """
    获取单只股票的分时行情数据

    用途: 高频信号、盘中分析、日内动量/反转因子

    Args:
        symbol: 股票代码
        date: 交易日期，格式 "YYYY-MM-DD"
        freq: 分钟频率，"1min"|"5min"|"15min"|"30min"|"60min"

    Returns:
        DataFrame，index 为 DatetimeIndex，包含:
            - open: 开盘价
            - high: 最高价
            - low: 最低价
            - close: 收盘价
            - volume: 成交量
            - amount: 成交额
    """
    ds = DataSourceContext.get_data_source()
    return ds.get_stock_minute(symbol, date, freq)


def get_call_auction(
    symbol: str,
    date: str,
) -> pd.DataFrame:
    """
    获取单只股票的集合竞价数据

    用途: 开盘价分析、集合竞价信号、开盘异动检测

    Args:
        symbol: 股票代码
        date: 交易日期，格式 "YYYY-MM-DD"

    Returns:
        DataFrame，index 为时间戳，包含:
            - price: 价格
            - volume: 成交量
            - amount: 成交额
            - bid_volume: 买盘量
            - ask_volume: 卖盘量
    """
    ds = DataSourceContext.get_data_source()
    return ds.get_call_auction(symbol, date)


# ==================== 2. 估值数据 ====================

@cached_fetch
def get_valuation(
    symbol: str,
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
) -> pd.DataFrame:
    """
    获取单只股票的估值数据

    用途: 估值因子（PE/PB/PS/PCF/市值）、FED模型、格雷厄姆指数

    Args:
        symbol: 股票代码
        start_date: 开始日期，格式 "YYYY-MM-DD"
        end_date: 结束日期，格式 "YYYY-MM-DD"

    Returns:
        DataFrame，index 为 DatetimeIndex，包含:
            - pe_ratio: 市盈率
            - pb_ratio: 市净率
            - ps_ratio: 市销率
            - pcf_ratio: 市现率
            - market_cap: 总市值
            - circulating_market_cap: 流通市值
    """
    ds = DataSourceContext.get_data_source()
    start = normalize_date(start_date)
    end = normalize_date(end_date)
    return ds.get_valuation(symbol, start, end)


@cached_fetch
def get_index_valuation(
    index_symbol: str,
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
) -> pd.DataFrame:
    """
    获取指数的估值数据

    用途: 指数PE/PB、FED模型、市场整体估值水平、股债性价比

    Args:
        index_symbol: 指数代码，如 "000300.XSHG"
        start_date: 开始日期，格式 "YYYY-MM-DD"
        end_date: 结束日期，格式 "YYYY-MM-DD"

    Returns:
        DataFrame，index 为 DatetimeIndex，包含:
            - pe: 指数市盈率
            - pb: 指数市净率
    """
    ds = DataSourceContext.get_data_source()
    start = normalize_date(start_date)
    end = normalize_date(end_date)
    return ds.get_index_valuation(index_symbol, start, end)


# ==================== 3. 财务数据 ====================

@cached_fetch
def get_financial(
    symbol: str,
    table: FinancialTable,
    period: ReportPeriod = "quarterly",
) -> pd.DataFrame:
    """
    获取单只股票的财务报表数据

    用途: 财务因子、质量因子、成长因子、盈利质量分析

    Args:
        symbol: 股票代码，如 "000001.SZ"
        table: 报表类型
            - "income": 利润表
            - "balance": 资产负债表
            - "cashflow": 现金流量表
        period: 报告周期
            - "quarterly": 单季度
            - "annual": 年度
            - "ttm": 滚动12个月

    Returns:
        DataFrame，index 为 DatetimeIndex（报告期），列因 table 类型而异:

        table="income" 时:
            - revenue: 营业收入
            - cost_of_goods: 营业成本
            - operating_profit: 营业利润
            - net_profit: 净利润
            - net_profit_attributable: 归属母公司股东的净利润
            - eps: 每股收益

        table="balance" 时:
            - total_assets: 总资产
            - total_liabilities: 总负债
            - total_equity: 所有者权益
            - cash_and_equivalents: 货币资金
            - accounts_receivable: 应收账款
            - inventory: 存货
            - fixed_assets: 固定资产

        table="cashflow" 时:
            - operating_cash_flow: 经营活动产生的现金流量净额
            - investing_cash_flow: 投资活动产生的现金流量净额
            - financing_cash_flow: 筹资活动产生的现金流量净额
            - free_cash_flow: 自由现金流
    """
    ds = DataSourceContext.get_data_source()
    return ds.get_financial(symbol, table, period)


@cached_fetch
def get_finance_indicators(
    symbol: str,
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
) -> pd.DataFrame:
    """
    获取单只股票的预计算财务指标数据

    用途: 财务因子直接使用（无需自行从报表计算）、质量因子、成长因子、
         偿债能力分析、营运能力分析

    Args:
        symbol: 股票代码，如 "000001.SZ"
        start_date: 开始日期，格式 "YYYY-MM-DD"
        end_date: 结束日期，格式 "YYYY-MM-DD"

    Returns:
        DataFrame，index 为 DatetimeIndex，包含:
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
    ds = DataSourceContext.get_data_source()
    start = normalize_date(start_date)
    end = normalize_date(end_date)
    return ds.get_finance_indicators(symbol, start, end)


@cached_fetch
def get_dividend(
    symbol: str,
) -> pd.DataFrame:
    """
    获取单只股票的分红送转数据

    用途: 分红因子、股息率计算、红利策略、分红历史分析

    Args:
        symbol: 股票代码，如 "000001.SZ"

    Returns:
        DataFrame，index 为 DatetimeIndex（除权除息日），包含:
            - cash_dividend: 现金分红（每股税前）
            - stock_dividend: 股票股利（每股送股数）
            - stock_split: 转增股本（每股转增数）
            - ex_date: 除权除息日
            - record_date: 股权登记日
            - dividend_yield: 股息率
    """
    ds = DataSourceContext.get_data_source()
    return ds.get_dividend(symbol)


# ==================== 4. 指数与行业数据 ====================

@cached_fetch
def get_index_daily(
    symbol: str,
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
    count: Optional[int] = None,
) -> pd.DataFrame:
    """
    获取指数的日线行情数据

    用途: 市场基准收益率、Beta计算、RSRS择时、残差波动率、
         市场情绪分析、指数技术分析

    Args:
        symbol: 指数代码，如 "000300.XSHG"（沪深300）、"000001.XSHG"（上证指数）
        start_date: 开始日期，格式 "YYYY-MM-DD"
        end_date: 结束日期，格式 "YYYY-MM-DD"
        count: 获取最近 count 个交易日的数据，与 start_date/end_date 互斥

    Returns:
        DataFrame，index 为 DatetimeIndex，包含:
            - open: 开盘价
            - high: 最高价
            - low: 最低价
            - close: 收盘价
            - volume: 成交量
            - amount: 成交额
            - change_pct: 涨跌幅
    """
    ds = DataSourceContext.get_data_source()
    start = normalize_date(start_date)
    end = normalize_date(end_date)
    return ds.get_index_daily(symbol, start, end, count)


@cached_fetch
def get_index_components(
    index_symbol: str,
    date: str,
) -> List[str]:
    """
    获取指数在指定日期的成分股列表

    用途: 股票池筛选、截面分析、指数复制、成分股轮动分析

    Args:
        index_symbol: 指数代码，如 "000300.XSHG"（沪深300）、"000905.XSHG"（中证500）
        date: 查询日期，格式 "YYYY-MM-DD"，默认为最新可用日期

    Returns:
        List[str]，成分股股票代码列表
    """
    ds = DataSourceContext.get_data_source()
    return ds.get_index_components(index_symbol, date)


@cached_fetch
def get_industry_daily(
    industry_name: str,
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
) -> pd.DataFrame:
    """
    获取行业指数的日线行情数据

    用途: GSISI投资者情绪指数、行业轮动分析、行业动量/反转因子、
         行业相对强弱分析

    Args:
        industry_name: 行业名称，如 "银行"、"电子"、"医药生物"
        start_date: 开始日期，格式 "YYYY-MM-DD"
        end_date: 结束日期，格式 "YYYY-MM-DD"

    Returns:
        DataFrame，index 为 DatetimeIndex，包含:
            - open: 开盘价
            - high: 最高价
            - low: 最低价
            - close: 收盘价
            - volume: 成交量
            - amount: 成交额
            - change_pct: 涨跌幅
    """
    ds = DataSourceContext.get_data_source()
    start = normalize_date(start_date)
    end = normalize_date(end_date)
    return ds.get_industry_daily(industry_name, start, end)


@cached_fetch
def get_industry_list(
    level: Literal["sw_l1", "sw_l2", "sw_l3"] = "sw_l1",
) -> List[str]:
    """
    获取行业分类列表

    用途: 行业中性化、行业轮动、行业分组分析、构建行业股票池

    Args:
        level: 行业分类级别
            - "sw_l1": 申万一级行业（如 银行、电子、医药生物）
            - "sw_l2": 申万二级行业
            - "sw_l3": 申万三级行业

    Returns:
        List[str]，行业名称列表
    """
    ds = DataSourceContext.get_data_source()
    return ds.get_industry_list(level)


@cached_fetch
def get_industry_classification(
    symbols: List[str],
    level: Literal["sw_l1", "sw_l2", "sw_l3"] = "sw_l1",
) -> pd.DataFrame:
    """
    获取股票的行业分类信息

    用途: 行业中性化、行业分组、截面分析时按行业分组统计、
         构建行业等权/市值加权组合

    Args:
        symbols: 股票代码列表，如 ["000001.SZ", "000002.SZ"]，
                 为 None 时返回全部股票的行业分类
        level: 行业分类级别
            - "sw_l1": 申万一级行业
            - "sw_l2": 申万二级行业
            - "sw_l3": 申万三级行业

    Returns:
        DataFrame，包含:
            - symbol: 股票代码
            - industry: 行业名称
            - industry_code: 行业代码
    """
    ds = DataSourceContext.get_data_source()
    return ds.get_industry_classification(symbols, level)


# ==================== 5. 宏观与情绪数据 ====================

@cached_fetch
def get_bond_yield(
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
) -> pd.DataFrame:
    """
    获取国债收益率数据
    
    用途: FED模型、格雷厄姆指数、股债性价比
    
    Returns:
        DataFrame，包含 yield_1y, yield_5y, yield_10y, yield_30y
    """
    ds = DataSourceContext.get_data_source()
    start = normalize_date(start_date)
    end = normalize_date(end_date)
    return ds.get_bond_yield(start, end)


@cached_fetch
def get_market_spot(
    date: Optional[str] = None,
) -> pd.DataFrame:
    """
    获取全市场实时行情快照
    
    用途: 拥挤率、破净占比、创新高占比等情绪指标
    
    Returns:
        DataFrame，index 为股票代码，包含：
        name, close, change_pct, volume, amount, market_cap,
        pe_ratio, pb_ratio, turnover_rate
    """
    ds = DataSourceContext.get_data_source()
    return ds.get_market_spot(date)


@cached_fetch
def get_money_flow(
    symbol: str,
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
) -> pd.DataFrame:
    """
    获取个股资金流向数据
    
    用途: 资金流因子、主力净流入分析
    
    Returns:
        DataFrame，包含 net_inflow, net_inflow_small/medium/large/super
    """
    ds = DataSourceContext.get_data_source()
    start = normalize_date(start_date)
    end = normalize_date(end_date)
    return ds.get_money_flow(symbol, start, end)


@cached_fetch
def get_north_money(
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
) -> pd.DataFrame:
    """
    获取北向资金数据
    
    用途: 北向资金流向分析、外资偏好
    
    Returns:
        DataFrame，包含 net_inflow, buy_amount, sell_amount
    """
    ds = DataSourceContext.get_data_source()
    start = normalize_date(start_date)
    end = normalize_date(end_date)
    return ds.get_north_money(start, end)


@cached_fetch
def get_north_money_holdings(
    symbol: str,
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
) -> pd.DataFrame:
    """
    获取北向资金持股数据
    
    用途: 北向资金持股变化、外资偏好个股
    
    Returns:
        DataFrame，包含 hold_shares, hold_ratio, hold_amount
    """
    ds = DataSourceContext.get_data_source()
    start = normalize_date(start_date)
    end = normalize_date(end_date)
    return ds.get_north_money_holdings(symbol, start, end)


# ==================== 6. 辅助数据 ====================

@cached_fetch
def get_trading_calendar(
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
) -> pd.DatetimeIndex:
    """
    获取交易日历
    
    用途: 日期计算、交易日判断
    """
    ds = DataSourceContext.get_data_source()
    start = normalize_date(start_date)
    end = normalize_date(end_date)
    return ds.get_trading_calendar(start, end)


@cached_fetch
def get_stock_info(
    symbol: str,
) -> Dict:
    """
    获取股票基本信息
    
    用途: 股票名称、行业、上市日期、退市日期等
    
    Returns:
        字典，包含 name, industry, list_date, delist_date, special_name
    """
    ds = DataSourceContext.get_data_source()
    return ds.get_stock_info(symbol)


@cached_fetch
def get_ah_premium(
    symbol: str,
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
) -> pd.DataFrame:
    """
    获取AH股溢价数据
    
    用途: AH股溢价因子、跨境套利
    
    Returns:
        DataFrame，包含 a_price, h_price, exchange_rate, premium_rate
    """
    ds = DataSourceContext.get_data_source()
    start = normalize_date(start_date)
    end = normalize_date(end_date)
    return ds.get_ah_premium(symbol, start, end)


@cached_fetch
def get_margin_trading(
    symbol: str,
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
) -> pd.DataFrame:
    """
    获取融资融券数据
    
    用途: 杠杆资金情绪、融资余额变化
    
    Returns:
        DataFrame，包含 margin_balance, margin_buy, margin_repay,
        short_balance, short_sell
    """
    ds = DataSourceContext.get_data_source()
    start = normalize_date(start_date)
    end = normalize_date(end_date)
    return ds.get_margin_trading(symbol, start, end)


@cached_fetch
def get_limit_list(
    symbol: str,
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
) -> pd.DataFrame:
    """
    获取涨跌停数据
    
    用途: 涨停因子、连板分析
    
    Returns:
        DataFrame，包含 limit_type, limit_count, open_times, limit_amount
    """
    ds = DataSourceContext.get_data_source()
    start = normalize_date(start_date)
    end = normalize_date(end_date)
    return ds.get_limit_list(symbol, start, end)


@cached_fetch
def get_shareholder_data(
    symbol: str,
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
) -> pd.DataFrame:
    """
    获取股东人数及户均持股数据
    
    用途: 股东人数变化因子、筹码分布分析
    
    Returns:
        DataFrame，包含 date, num_shareholders, num_shareholders_change, avg_hold_shares
    """
    ds = DataSourceContext.get_data_source()
    start = normalize_date(start_date)
    end = normalize_date(end_date)
    return ds.get_shareholder_data(symbol, start, end)


@cached_fetch
def get_analyst_forecast(
    symbol: str,
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
) -> pd.DataFrame:
    """
    获取分析师盈利预测数据（一致预期）

    用途: 分析师因子、盈利预期变化、评级调整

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
    ds = DataSourceContext.get_data_source()
    start = normalize_date(start_date)
    end = normalize_date(end_date)
    return ds.get_analyst_forecast(symbol, start, end)


# ==================== 别名函数 (向后兼容) ====================

def get_ohlcv(
    symbol: str,
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
    count: Optional[int] = None,
    adjust: Literal["qfq", "hfq", "none"] = "qfq",
) -> pd.DataFrame:
    """
    获取股票日线行情数据 (get_stock_daily 的别名)
    
    用途: 技术因子、Barra因子、RSRS、所有需要 OHLCV 的计算
    """
    return get_stock_daily(symbol, start_date, end_date, count, adjust)


@cached_fetch
def get_macro_indicator(
    indicator_type: str,
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
) -> pd.DataFrame:
    """
    获取宏观经济指标数据

    Args:
        indicator_type: 指标类型，如 "shibor", "cpi", "ppi", "pmi"
        start_date: 开始日期
        end_date: 结束日期

    Returns:
        DataFrame，index 为 DatetimeIndex，列为对应指标值
    """
    ds = DataSourceContext.get_data_source()
    start = normalize_date(start_date)
    end = normalize_date(end_date)
    return ds.get_macro_indicator(indicator_type, start, end)


def get_ohlcv_batch(
    symbols: List[str],
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
    count: Optional[int] = None,
    adjust: Literal["qfq", "hfq", "none"] = "qfq",
) -> Dict[str, pd.DataFrame]:
    """
    批量获取股票日线数据 (get_stock_daily_batch 的别名)
    """
    return get_stock_daily_batch(symbols, start_date, end_date, count, adjust)


# ==================== 扩展数据接口 ====================


# --- 交易事件 ---

@cached_fetch
def get_dragon_tiger_list(date: Optional[str] = None) -> pd.DataFrame:
    """龙虎榜明细"""
    ds = DataSourceContext.get_data_source()
    if date is None:
        date = pd.Timestamp.today().strftime("%Y-%m-%d")
    return ds.get_dragon_tiger_list(date)


@cached_fetch
def get_dragon_tiger_summary(symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """龙虎榜统计"""
    ds = DataSourceContext.get_data_source()
    return ds.get_dragon_tiger_summary(symbol, start_date, end_date)


@cached_fetch
def get_limit_up_pool(date: Optional[str] = None) -> pd.DataFrame:
    """涨停股池"""
    ds = DataSourceContext.get_data_source()
    if date is None:
        date = pd.Timestamp.today().strftime("%Y-%m-%d")
    return ds.get_limit_up_pool(date)


@cached_fetch
def get_limit_down_pool(date: Optional[str] = None) -> pd.DataFrame:
    """跌停股池"""
    ds = DataSourceContext.get_data_source()
    if date is None:
        date = pd.Timestamp.today().strftime("%Y-%m-%d")
    return ds.get_limit_down_pool(date)


@cached_fetch
def get_limit_stats(start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """涨跌停统计"""
    ds = DataSourceContext.get_data_source()
    return ds.get_limit_stats(start_date, end_date)


@cached_fetch
def get_block_deal(symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """大宗交易"""
    ds = DataSourceContext.get_data_source()
    return ds.get_block_deal(symbol, start_date, end_date)


@cached_fetch
def get_block_deal_summary(date: Optional[str] = None) -> pd.DataFrame:
    """大宗交易汇总"""
    ds = DataSourceContext.get_data_source()
    if date is None:
        date = pd.Timestamp.today().strftime("%Y-%m-%d")
    return ds.get_block_deal_summary(date)


# --- 公司事件 ---

@cached_fetch
def get_equity_pledge(symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """股权质押"""
    ds = DataSourceContext.get_data_source()
    return ds.get_equity_pledge(symbol, start_date, end_date)


@cached_fetch
def get_restricted_release(start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """限售解禁"""
    ds = DataSourceContext.get_data_source()
    return ds.get_restricted_release(start_date, end_date)


@cached_fetch
def get_goodwill_data(symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """商誉数据"""
    ds = DataSourceContext.get_data_source()
    return ds.get_goodwill_data(symbol, start_date, end_date)


@cached_fetch
def get_repurchase_data(symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """股票回购"""
    ds = DataSourceContext.get_data_source()
    return ds.get_repurchase_data(symbol, start_date, end_date)


@cached_fetch
def get_performance_forecast(symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """业绩预告"""
    ds = DataSourceContext.get_data_source()
    return ds.get_performance_forecast(symbol, start_date, end_date)


@cached_fetch
def get_performance_express(symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """业绩快报"""
    ds = DataSourceContext.get_data_source()
    return ds.get_performance_express(symbol, start_date, end_date)


@cached_fetch
def get_institutional_research(symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """机构调研"""
    ds = DataSourceContext.get_data_source()
    return ds.get_institutional_research(symbol, start_date, end_date)


# --- 板块与概念 ---

@cached_fetch
def get_concept_list() -> pd.DataFrame:
    """概念板块列表"""
    ds = DataSourceContext.get_data_source()
    return ds.get_concept_list()


@cached_fetch
def get_concept_constituents(concept_code: str) -> pd.DataFrame:
    """概念成分股"""
    ds = DataSourceContext.get_data_source()
    return ds.get_concept_constituents(concept_code)


@cached_fetch
def get_stock_industry(symbol: str) -> Dict:
    """个股行业信息"""
    ds = DataSourceContext.get_data_source()
    return ds.get_stock_industry(symbol)


@cached_fetch
def get_name_history(symbol: str) -> pd.DataFrame:
    """股票更名历史"""
    ds = DataSourceContext.get_data_source()
    return ds.get_name_history(symbol)


@cached_fetch
def get_st_stocks() -> List[str]:
    """ST股票列表"""
    ds = DataSourceContext.get_data_source()
    return ds.get_st_stocks()


# --- 基金与可转债 ---

@cached_fetch
def get_etf_list() -> pd.DataFrame:
    """ETF列表"""
    ds = DataSourceContext.get_data_source()
    return ds.get_etf_list()


@cached_fetch
def get_etf_hist(symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """ETF历史行情"""
    ds = DataSourceContext.get_data_source()
    return ds.get_etf_hist(symbol, start_date, end_date)


@cached_fetch
def get_fund_nav(symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """基金净值历史"""
    ds = DataSourceContext.get_data_source()
    return ds.get_fund_nav(symbol, start_date, end_date)


@cached_fetch
def get_convert_bond_list() -> pd.DataFrame:
    """可转债列表"""
    ds = DataSourceContext.get_data_source()
    return ds.get_convert_bond_list()


@cached_fetch
def get_convert_bond_hist(symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """可转债历史行情"""
    ds = DataSourceContext.get_data_source()
    return ds.get_convert_bond_hist(symbol, start_date, end_date)


@cached_fetch
def get_fund_portfolio(fund_code: str) -> pd.DataFrame:
    """基金持仓"""
    ds = DataSourceContext.get_data_source()
    return ds.get_fund_portfolio(fund_code)


@cached_fetch
def get_lof_list() -> pd.DataFrame:
    """LOF基金列表"""
    ds = DataSourceContext.get_data_source()
    return ds.get_lof_list()


# --- 宏观扩展 ---

@cached_fetch
def get_cpi_data(start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """CPI数据"""
    ds = DataSourceContext.get_data_source()
    return ds.get_cpi_data(start_date, end_date)


@cached_fetch
def get_ppi_data(start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """PPI数据"""
    ds = DataSourceContext.get_data_source()
    return ds.get_ppi_data(start_date, end_date)


@cached_fetch
def get_pmi_index(start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """PMI指数"""
    ds = DataSourceContext.get_data_source()
    return ds.get_pmi_index(start_date, end_date)


@cached_fetch
def get_m2_supply(start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """M2货币供应量"""
    ds = DataSourceContext.get_data_source()
    return ds.get_m2_supply(start_date, end_date)


@cached_fetch
def get_gdp(start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """GDP数据"""
    ds = DataSourceContext.get_data_source()
    return ds.get_gdp(start_date, end_date)


@cached_fetch
def get_gold_price(start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """黄金价格"""
    ds = DataSourceContext.get_data_source()
    return ds.get_gold_price(start_date, end_date)


@cached_fetch
def get_crude_oil(start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """原油价格"""
    ds = DataSourceContext.get_data_source()
    return ds.get_crude_oil(start_date, end_date)


@cached_fetch
def get_shibor_rate(start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """Shibor利率"""
    ds = DataSourceContext.get_data_source()
    return ds.get_shibor_rate(start_date, end_date)


@cached_fetch
def get_social_financing(start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """社会融资规模"""
    ds = DataSourceContext.get_data_source()
    return ds.get_social_financing(start_date, end_date)


@cached_fetch
def get_foreign_trade(start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """外贸数据"""
    ds = DataSourceContext.get_data_source()
    return ds.get_foreign_trade(start_date, end_date)


@cached_fetch
def get_currency_exchange_rate(start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """汇率数据"""
    ds = DataSourceContext.get_data_source()
    return ds.get_currency_exchange_rate(start_date, end_date)


@cached_fetch
def get_macro_series(indicators: List[str], start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """批量宏观数据"""
    ds = DataSourceContext.get_data_source()
    return ds.get_macro_series(indicators, start_date, end_date)


# --- 股东深度 ---

@cached_fetch
def get_top_shareholders(symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """前十大股东"""
    ds = DataSourceContext.get_data_source()
    return ds.get_top_shareholders(symbol, start_date, end_date)


@cached_fetch
def get_top10_float_shareholders(symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """前十大流通股东"""
    ds = DataSourceContext.get_data_source()
    return ds.get_top10_float_shareholders(symbol, start_date, end_date)


@cached_fetch
def get_institution_holdings(symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """机构持仓"""
    ds = DataSourceContext.get_data_source()
    return ds.get_institution_holdings(symbol, start_date, end_date)


@cached_fetch
def get_shareholder_changes(symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """股东增减持"""
    ds = DataSourceContext.get_data_source()
    return ds.get_shareholder_changes(symbol, start_date, end_date)
