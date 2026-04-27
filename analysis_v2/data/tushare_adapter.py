"""Tushare Pro 数据源实现

通过 Tushare Pro API 提供数据。
需要配置环境变量 TUSHARE_TOKEN 或 TUSHARE_API_TOKEN。
"""

import logging
import time
import os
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
from ..core.config import TUSHARE_TOKEN

logger = logging.getLogger(__name__)


class TushareDataSource(AbstractDataSource):
    """Tushare Pro 数据源实现"""

    def __init__(self):
        self._token = os.environ.get("TUSHARE_TOKEN") or os.environ.get("TUSHARE_API_TOKEN") or TUSHARE_TOKEN
        self._pro = None
        self._available = bool(self._token)

    def _ensure_pro(self):
        if self._pro is not None:
            return
        if not self._token:
            raise RuntimeError("TUSHARE_TOKEN 环境变量未设置")
        try:
            import tushare as ts
            ts.set_token(self._token)
            self._pro = ts.pro_api()
        except ImportError:
            raise RuntimeError("tushare 未安装。运行: pip install tushare")

    def _normalize_symbol(self, symbol: str) -> str:
        """转为 Tushare 格式: 600000.SH / 000001.SZ"""
        code = symbol
        if "." in code:
            code = code.split(".")[0]
        if code.startswith("6"):
            return f"{code}.SH"
        elif code.startswith("0") or code.startswith("3"):
            return f"{code}.SZ"
        return f"{code}.SZ"

    def _normalize_date(self, date: str) -> str:
        if date is None:
            return None
        return date.replace("-", "")

    # ==================== 1. 行情数据 ====================

    def get_stock_daily(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None, count: Optional[int] = None, adjust: AdjustType = "qfq") -> pd.DataFrame:
        try:
            self._ensure_pro()
            ts_symbol = self._normalize_symbol(symbol)
            adj_map = {"qfq": "qfq", "hfq": "hfq", "none": ""}
            df = self._pro.daily(
                ts_code=ts_symbol,
                start_date=self._normalize_date(start_date) if start_date else None,
                end_date=self._normalize_date(end_date) if end_date else None,
            )
            if df is None or df.empty:
                return pd.DataFrame()
            df = df.rename(columns={"trade_date": "date", "vol": "volume"})
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            df.index = pd.DatetimeIndex(df.index)
            df = df.sort_index()
            for col in ["open", "high", "low", "close", "volume", "amount"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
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
            time.sleep(0.2)
        return result

    def get_stock_minute(self, symbol: str, date: str, freq: MinuteFreq = "5min") -> pd.DataFrame:
        raise NotImplementedError("Tushare does not support get_stock_minute")

    def get_call_auction(self, symbol: str, date: str) -> pd.DataFrame:
        raise NotImplementedError("Tushare does not support get_call_auction")

    # ==================== 2. 估值数据 ====================

    def get_valuation(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        try:
            self._ensure_pro()
            ts_symbol = self._normalize_symbol(symbol)
            df = self._pro.daily_basic(
                ts_code=ts_symbol,
                start_date=self._normalize_date(start_date) if start_date else None,
                end_date=self._normalize_date(end_date) if end_date else None,
                fields="trade_date,pe,pe_ttm,pb,ps,ps_ttm,total_mv,circ_mv,turnover_rate",
            )
            if df is None or df.empty:
                return pd.DataFrame()
            df = df.rename(columns={"trade_date": "date", "pe_ttm": "pe_ratio", "pb": "pb_ratio", "ps_ttm": "ps_ratio", "total_mv": "market_cap", "circ_mv": "circulating_market_cap"})
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            df.index = pd.DatetimeIndex(df.index)
            df = df.sort_index()
            return df
        except Exception as e:
            logger.error(f"get_valuation for {symbol}: {e}")
            return pd.DataFrame()

    def get_valuation_batch(self, symbols: List[str], start_date: Optional[str] = None, end_date: Optional[str] = None) -> Dict[str, pd.DataFrame]:
        return {s: self.get_valuation(s, start_date, end_date) for s in symbols}

    def get_index_valuation(self, index_symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        raise NotImplementedError("Tushare does not support get_index_valuation")

    # ==================== 3. 财务数据 ====================

    def get_financial(self, symbol: str, table: FinancialTable, period: ReportPeriod = "quarterly") -> pd.DataFrame:
        try:
            self._ensure_pro()
            ts_symbol = self._normalize_symbol(symbol)
            if table == "income":
                df = self._pro.income(ts_code=ts_symbol)
            elif table == "balance":
                df = self._pro.balancesheet(ts_code=ts_symbol)
            elif table == "cashflow":
                df = self._pro.cashflow(ts_code=ts_symbol)
            else:
                return pd.DataFrame()
            if df is None or df.empty:
                return pd.DataFrame()
            if "end_date" in df.columns:
                df = df.rename(columns={"end_date": "date"})
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            df.index = pd.DatetimeIndex(df.index)
            return df.sort_index()
        except Exception as e:
            logger.error(f"get_financial for {symbol}, table={table}: {e}")
            return pd.DataFrame()

    def get_finance_indicators(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        try:
            self._ensure_pro()
            ts_symbol = self._normalize_symbol(symbol)
            df = self._pro.fina_indicator(ts_code=ts_symbol)
            if df is None or df.empty:
                return pd.DataFrame()
            if "end_date" in df.columns:
                df = df.rename(columns={"end_date": "date"})
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            df.index = pd.DatetimeIndex(df.index)
            df = df.sort_index()
            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]
            return df
        except Exception as e:
            logger.error(f"get_finance_indicators for {symbol}: {e}")
            return pd.DataFrame()

    def get_dividend(self, symbol: str) -> pd.DataFrame:
        try:
            self._ensure_pro()
            ts_symbol = self._normalize_symbol(symbol)
            df = self._pro.dividend(ts_code=ts_symbol)
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            logger.error(f"get_dividend for {symbol}: {e}")
            return pd.DataFrame()

    # ==================== 4. 指数与行业 ====================

    def get_index_daily(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None, count: Optional[int] = None) -> pd.DataFrame:
        try:
            self._ensure_pro()
            ts_symbol = self._normalize_symbol(symbol)
            df = self._pro.index_daily(ts_code=ts_symbol, start_date=self._normalize_date(start_date), end_date=self._normalize_date(end_date))
            if df is None or df.empty:
                return pd.DataFrame()
            df = df.rename(columns={"trade_date": "date"})
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            df.index = pd.DatetimeIndex(df.index)
            df = df.sort_index()
            if count is not None:
                df = df.tail(count)
            return df
        except Exception as e:
            logger.error(f"get_index_daily for {symbol}: {e}")
            return pd.DataFrame()

    def get_index_components(self, index_symbol: str, date: str) -> List[str]:
        try:
            self._ensure_pro()
            ts_symbol = self._normalize_symbol(index_symbol)
            df = self._pro.index_weight(index_code=ts_symbol, start_date=self._normalize_date(date), end_date=self._normalize_date(date))
            if df is None or df.empty:
                return []
            return df["con_code"].tolist()
        except Exception as e:
            logger.error(f"get_index_components for {index_symbol}: {e}")
            return []

    def get_industry_daily(self, industry_name: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        raise NotImplementedError("Tushare does not support get_industry_daily")

    def get_industry_list(self, level: IndustryLevel = "sw_l1") -> List[str]:
        raise NotImplementedError("Tushare does not support get_industry_list")

    def get_industry_classification(self, symbols: List[str], level: IndustryLevel = "sw_l1") -> pd.DataFrame:
        raise NotImplementedError("Tushare does not support get_industry_classification")

    # ==================== 5. 宏观与情绪 ====================

    def get_bond_yield(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        raise NotImplementedError("Tushare does not support get_bond_yield")

    def get_market_spot(self, date: str) -> pd.DataFrame:
        raise NotImplementedError("Tushare does not support get_market_spot")

    def get_money_flow(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        raise NotImplementedError("Tushare does not support get_money_flow")

    def get_north_money(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        try:
            self._ensure_pro()
            df = self._pro.moneyflow_hsgt(start_date=self._normalize_date(start_date), end_date=self._normalize_date(end_date))
            if df is None or df.empty:
                return pd.DataFrame()
            if "trade_date" in df.columns:
                df = df.rename(columns={"trade_date": "date"})
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            df.index = pd.DatetimeIndex(df.index)
            return df.sort_index()
        except Exception as e:
            logger.error(f"get_north_money: {e}")
            return pd.DataFrame()

    def get_north_money_holdings(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        raise NotImplementedError("Tushare does not support get_north_money_holdings")

    def get_analyst_forecast(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        raise NotImplementedError("Tushare does not support get_analyst_forecast")

    def get_shareholder_data(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        raise NotImplementedError("Tushare does not support get_shareholder_data")

    def get_macro_indicator(self, indicator_type: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        raise NotImplementedError("Tushare does not support get_macro_indicator")

    # ==================== 6. 辅助数据 ====================

    def get_trading_calendar(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DatetimeIndex:
        try:
            self._ensure_pro()
            df = self._pro.trade_cal(exchange="SSE", start_date=self._normalize_date(start_date), end_date=self._normalize_date(end_date))
            if df is None or df.empty:
                return pd.DatetimeIndex([])
            trading_days = df[df["is_open"] == 1]["cal_date"]
            dates = pd.to_datetime(trading_days)
            dates = dates.sort_values()
            return pd.DatetimeIndex(dates)
        except Exception as e:
            logger.error(f"get_trading_calendar: {e}")
            return pd.DatetimeIndex([])

    def get_stock_info(self, symbol: str) -> Dict:
        try:
            self._ensure_pro()
            ts_symbol = self._normalize_symbol(symbol)
            df = self._pro.stock_basic(ts_code=ts_symbol, fields="ts_code,name,industry,list_date,delist_date")
            if df is None or df.empty:
                return {}
            row = df.iloc[0]
            return {
                "name": row.get("name"),
                "industry": row.get("industry"),
                "list_date": row.get("list_date"),
                "delist_date": row.get("delist_date", None),
                "special_name": None,
            }
        except Exception as e:
            logger.error(f"get_stock_info for {symbol}: {e}")
            return {}

    def get_ah_premium(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        raise NotImplementedError("Tushare does not support get_ah_premium")

    def get_margin_trading(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        try:
            self._ensure_pro()
            ts_symbol = self._normalize_symbol(symbol)
            df = self._pro.margin(ts_code=ts_symbol, start_date=self._normalize_date(start_date), end_date=self._normalize_date(end_date))
            if df is None or df.empty:
                return pd.DataFrame()
            if "trade_date" in df.columns:
                df = df.rename(columns={"trade_date": "date"})
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            df.index = pd.DatetimeIndex(df.index)
            return df.sort_index()
        except Exception as e:
            logger.error(f"get_margin_trading for {symbol}: {e}")
            return pd.DataFrame()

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


def init_tushare_data_source() -> None:
    from .abstract_data_source import DataSourceContext
    DataSourceContext.set_data_source(TushareDataSource())
