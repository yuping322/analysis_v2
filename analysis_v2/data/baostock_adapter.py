"""BaoStock 数据源实现

通过 BaoStock 库提供数据，侧重：财务数据、宏观指标、交易日历、长历史行情。
BaoStock 需要登录后才能使用，使用前会自动调用 bs.login()。
"""

import logging
from typing import Optional, List, Dict

import pandas as pd

from .abstract_data_source import (
    AbstractDataSource,
    AdjustType,
    FinancialTable,
    ReportPeriod,
    MinuteFreq,
    IndustryLevel,
)

logger = logging.getLogger(__name__)


def _bs_result_to_df(result) -> pd.DataFrame:
    """将 BaoStock 查询结果转为 DataFrame"""
    data_list = []
    while result.error_code == '0' and result.next():
        data_list.append(result.get_row_data())
    if not data_list:
        return pd.DataFrame()
    df = pd.DataFrame(data_list, columns=result.fields)
    return df


class BaoStockDataSource(AbstractDataSource):
    """BaoStock 数据源实现"""

    def __init__(self):
        self._bs = None
        self._connected = False

    def _ensure_connected(self):
        if not self._connected:
            try:
                import baostock as bs
                self._bs = bs
                bs.login()
                self._connected = True
            except ImportError:
                raise RuntimeError("baostock is not installed. Run: pip install baostock")
            except Exception as e:
                raise RuntimeError(f"baostock login failed: {e}")

    # ==================== 辅助方法 ====================

    def _normalize_symbol(self, symbol: str) -> str:
        """标准化为 BaoStock 格式: sh.600000 / sz.000001"""
        code = symbol
        if "." in code:
            code = code.split(".")[0]
        if code.startswith("6"):
            return f"sh.{code}"
        elif code.startswith("0") or code.startswith("3"):
            return f"sz.{code}"
        return code

    def _normalize_index_symbol(self, symbol: str) -> str:
        """指数代码标准化"""
        code = symbol
        if "." in code:
            code = code.split(".")[0]
        return f"sh.{code}"

    def _set_datetime_index(self, df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        df = df.copy()
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col])
            df = df.set_index(date_col)
        df.index = pd.DatetimeIndex(df.index)
        return df.sort_index()

    def _to_numeric_cols(self, df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        for col in cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    # ==================== 1. 行情数据 ====================

    def get_stock_daily(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None, count: Optional[int] = None, adjust: AdjustType = "qfq") -> pd.DataFrame:
        try:
            self._ensure_connected()
            bs_symbol = self._normalize_symbol(symbol)
            adjust_map = {"qfq": "2", "hfq": "1", "none": "3"}
            adj = adjust_map.get(adjust, "2")
            fields = "date,open,high,low,close,volume,amount,turn"
            start = start_date
            end = end_date
            if count is not None and start_date is None:
                end = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
                start_est = pd.Timestamp(end) - pd.offsets.BDay(count * 2)
                start = start_est.strftime("%Y-%m-%d")
            result = self._bs.query_history_k_data_plus(
                bs_symbol, fields,
                start_date=start or "1990-01-01",
                end_date=end or "2050-01-01",
                frequency="d", adjustflag=adj,
            )
            df = _bs_result_to_df(result)
            if df.empty:
                return pd.DataFrame()
            df = self._set_datetime_index(df, "date")
            df = df.rename(columns={"turn": "turnover_rate"})
            df = self._to_numeric_cols(df, ["open", "high", "low", "close", "volume", "amount", "turnover_rate"])
            if count is not None:
                df = df.tail(count)
            return df
        except Exception as e:
            logger.error(f"get_stock_daily for {symbol}: {e}")
            return pd.DataFrame()

    def get_stock_daily_batch(self, symbols: List[str], start_date: Optional[str] = None, end_date: Optional[str] = None, count: Optional[int] = None, adjust: AdjustType = "qfq") -> Dict[str, pd.DataFrame]:
        result = {}
        for symbol in symbols:
            result[symbol] = self.get_stock_daily(symbol, start_date, end_date, count, adjust)
        return result

    def get_stock_minute(self, symbol: str, date: str, freq: MinuteFreq = "5min") -> pd.DataFrame:
        try:
            self._ensure_connected()
            bs_symbol = self._normalize_symbol(symbol)
            freq_map = {"1min": "1", "5min": "5", "15min": "15", "30min": "30", "60min": "60"}
            frequency = freq_map.get(freq, "5")
            fields = "date,open,high,low,close,volume,amount"
            result = self._bs.query_history_k_data_plus(
                bs_symbol, fields,
                start_date=date, end_date=date,
                frequency=frequency, adjustflag="3",
            )
            df = _bs_result_to_df(result)
            if df.empty:
                return pd.DataFrame()
            df = self._set_datetime_index(df, "date")
            return df
        except Exception as e:
            logger.error(f"get_stock_minute for {symbol}: {e}")
            return pd.DataFrame()

    def get_call_auction(self, symbol: str, date: str) -> pd.DataFrame:
        logger.warning(f"BaoStock does not support call auction data")
        return pd.DataFrame()

    # ==================== 2. 估值数据 ====================

    def get_valuation(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        try:
            self._ensure_connected()
            bs_symbol = self._normalize_symbol(symbol)
            fields = "date,peTTM,pb,psTTM,pcfTTM"
            result = self._bs.query_history_k_data_plus(
                bs_symbol, fields,
                start_date=start_date or "1990-01-01",
                end_date=end_date or "2050-01-01",
                frequency="d", adjustflag="3",
            )
            df = _bs_result_to_df(result)
            if df.empty:
                return pd.DataFrame()
            df = self._set_datetime_index(df, "date")
            df = df.rename(columns={"peTTM": "pe_ratio", "pb": "pb_ratio", "psTTM": "ps_ratio", "pcfTTM": "pcf_ratio"})
            df = self._to_numeric_cols(df, ["pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio"])
            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]
            return df
        except Exception as e:
            logger.error(f"get_valuation for {symbol}: {e}")
            return pd.DataFrame()

    def get_valuation_batch(self, symbols: List[str], start_date: Optional[str] = None, end_date: Optional[str] = None) -> Dict[str, pd.DataFrame]:
        return {s: self.get_valuation(s, start_date, end_date) for s in symbols}

    def get_index_valuation(self, index_symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        raise NotImplementedError("BaoStock does not support get_index_valuation")

    # ==================== 3. 财务数据 ====================

    def get_financial(self, symbol: str, table: FinancialTable, period: ReportPeriod = "quarterly") -> pd.DataFrame:
        try:
            self._ensure_connected()
            bs_symbol = self._normalize_symbol(symbol)
            now = pd.Timestamp.today()
            year = now.year
            quarter = 4
            if table == "income":
                result = self._bs.query_profit_data(code=bs_symbol, year=year, quarter=quarter)
            elif table == "balance":
                result = self._bs.query_balance_data(code=bs_symbol, year=year, quarter=quarter)
            elif table == "cashflow":
                result = self._bs.query_cash_flow_data(code=bs_symbol, year=year, quarter=quarter)
            else:
                return pd.DataFrame()
            df = _bs_result_to_df(result)
            if df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            logger.error(f"get_financial for {symbol}, table={table}: {e}")
            return pd.DataFrame()

    def get_finance_indicators(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        raise NotImplementedError("BaoStock does not support get_finance_indicators")

    def get_dividend(self, symbol: str) -> pd.DataFrame:
        try:
            self._ensure_connected()
            bs_symbol = self._normalize_symbol(symbol)
            result = self._bs.query_dividend_data(bs_symbol, year="", yearType="report", dividend_type="")
            df = _bs_result_to_df(result)
            if df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            logger.error(f"get_dividend for {symbol}: {e}")
            return pd.DataFrame()

    # ==================== 4. 指数与行业 ====================

    def get_index_daily(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None, count: Optional[int] = None) -> pd.DataFrame:
        try:
            self._ensure_connected()
            bs_symbol = self._normalize_index_symbol(symbol)
            fields = "date,open,high,low,close,volume,amount"
            result = self._bs.query_history_k_data_plus(
                bs_symbol, fields,
                start_date=start_date or "1990-01-01",
                end_date=end_date or "2050-01-01",
                frequency="d", adjustflag="3",
            )
            df = _bs_result_to_df(result)
            if df.empty:
                return pd.DataFrame()
            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, ["open", "high", "low", "close", "volume", "amount"])
            if count is not None:
                df = df.tail(count)
            return df
        except Exception as e:
            logger.error(f"get_index_daily for {symbol}: {e}")
            return pd.DataFrame()

    def get_index_components(self, index_symbol: str, date: str) -> List[str]:
        raise NotImplementedError("BaoStock does not support get_index_components")

    def get_industry_daily(self, industry_name: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        raise NotImplementedError("BaoStock does not support get_industry_daily")

    def get_industry_list(self, level: IndustryLevel = "sw_l1") -> List[str]:
        raise NotImplementedError("BaoStock does not support get_industry_list")

    def get_industry_classification(self, symbols: List[str], level: IndustryLevel = "sw_l1") -> pd.DataFrame:
        raise NotImplementedError("BaoStock does not support get_industry_classification")

    # ==================== 5. 宏观与情绪 ====================

    def get_bond_yield(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        raise NotImplementedError("BaoStock does not support get_bond_yield")

    def get_market_spot(self, date: str) -> pd.DataFrame:
        raise NotImplementedError("BaoStock does not support get_market_spot")

    def get_money_flow(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        raise NotImplementedError("BaoStock does not support get_money_flow")

    def get_north_money(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        raise NotImplementedError("BaoStock does not support get_north_money")

    def get_north_money_holdings(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        raise NotImplementedError("BaoStock does not support get_north_money_holdings")

    def get_analyst_forecast(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        raise NotImplementedError("BaoStock does not support get_analyst_forecast")

    def get_shareholder_data(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        raise NotImplementedError("BaoStock does not support get_shareholder_data")

    def get_macro_indicator(self, indicator_type: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        raise NotImplementedError("BaoStock does not support get_macro_indicator")

    # ==================== 6. 辅助数据 ====================

    def get_trading_calendar(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DatetimeIndex:
        try:
            self._ensure_connected()
            result = self._bs.query_trade_dates(
                start_date=start_date or "1990-01-01",
                end_date=end_date or "2050-01-01",
            )
            df = _bs_result_to_df(result)
            if df.empty:
                return pd.DatetimeIndex([])
            # BaoStock: 1=trading day, 0=non-trading
            trading_days = df[df["is_trading_day"] == "1"]["calendar_date"]
            dates = pd.to_datetime(trading_days)
            dates = dates.sort_values()
            if start_date:
                dates = dates[dates >= pd.Timestamp(start_date)]
            if end_date:
                dates = dates[dates <= pd.Timestamp(end_date)]
            return pd.DatetimeIndex(dates)
        except Exception as e:
            logger.error(f"get_trading_calendar: {e}")
            return pd.DatetimeIndex([])

    def get_stock_info(self, symbol: str) -> Dict:
        try:
            self._ensure_connected()
            bs_symbol = self._normalize_symbol(symbol)
            result = self._bs.query_stock_basic(bs_symbol)
            df = _bs_result_to_df(result)
            if df.empty:
                return {}
            info = df.iloc[0].to_dict()
            return {
                "name": info.get("code_name"),
                "industry": info.get("industry"),
                "list_date": info.get("ipoDate"),
                "delist_date": info.get("outDate"),
                "special_name": None,
            }
        except Exception as e:
            logger.error(f"get_stock_info for {symbol}: {e}")
            return {}

    def get_ah_premium(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        raise NotImplementedError("BaoStock does not support get_ah_premium")

    def get_margin_trading(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        raise NotImplementedError("BaoStock does not support get_margin_trading")

    # ==================== 7-12. 扩展方法 ====================

    def get_dragon_tiger_list(self, date: str) -> pd.DataFrame: return pd.DataFrame()
    def get_dragon_tiger_summary(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_limit_up_pool(self, date: str) -> pd.DataFrame: return pd.DataFrame()
    def get_limit_down_pool(self, date: str) -> pd.DataFrame: return pd.DataFrame()
    def get_limit_stats(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_limit_list(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_block_deal(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_block_deal_summary(self, date: str) -> pd.DataFrame: return pd.DataFrame()
    def get_equity_pledge(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_restricted_release(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_goodwill_data(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_repurchase_data(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_performance_forecast(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_performance_express(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_institutional_research(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_concept_list(self) -> pd.DataFrame: return pd.DataFrame()
    def get_concept_constituents(self, concept_code: str) -> pd.DataFrame: return pd.DataFrame()
    def get_stock_industry(self, symbol: str) -> Dict: return {}
    def get_name_history(self, symbol: str) -> pd.DataFrame: return pd.DataFrame()
    def get_st_stocks(self) -> List[str]: return []
    def get_etf_list(self) -> pd.DataFrame: return pd.DataFrame()
    def get_etf_hist(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_fund_nav(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_convert_bond_list(self) -> pd.DataFrame: return pd.DataFrame()
    def get_convert_bond_hist(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_fund_portfolio(self, fund_code: str) -> pd.DataFrame: return pd.DataFrame()
    def get_lof_list(self) -> pd.DataFrame: return pd.DataFrame()
    def get_cpi_data(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_ppi_data(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_pmi_index(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_m2_supply(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_gdp(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_gold_price(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_crude_oil(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_shibor_rate(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_social_financing(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_foreign_trade(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_currency_exchange_rate(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_macro_series(self, indicators: List[str], start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_top_shareholders(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_top10_float_shareholders(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_institution_holdings(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()
    def get_shareholder_changes(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: return pd.DataFrame()


def init_baostock_data_source() -> None:
    from .abstract_data_source import DataSourceContext
    DataSourceContext.set_data_source(BaoStockDataSource())
