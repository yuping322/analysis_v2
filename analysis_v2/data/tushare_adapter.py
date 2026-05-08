"""Tushare Pro 数据源实现

通过 Tushare Pro API 提供数据。
需要配置环境变量 TUSHARE_TOKEN 或 TUSHARE_API_TOKEN。
"""
from __future__ import annotations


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
        self._ts = None
        self._available = bool(self._token)

    def _ensure_pro(self):
        if self._pro is not None:
            return
        if not self._token:
            raise RuntimeError("TUSHARE_TOKEN 环境变量未设置")
        try:
            import tushare as ts
            self._ts = ts
            ts.set_token(self._token)
            self._pro = ts.pro_api()
        except ImportError:
            raise RuntimeError("tushare 未安装。运行: pip install tushare")

    def is_available(self) -> bool:
        """检查 Tushare Pro 是否可用"""
        if not self._token:
            return False
        try:
            import tushare
            return True
        except ImportError:
            return False

    def _normalize_symbol(self, symbol: str) -> str:
        """转为 Tushare 格式: 600000.SH / 000001.SZ"""
        code = symbol
        if "." in code:
            parts = code.split(".")
            if len(parts) == 2:
                prefix, suffix = parts[0].lower(), parts[1].upper()
                if prefix in ("sz", "sh"):
                    code = suffix if suffix not in ("SH", "SZ") else parts[0]
                    if suffix not in ("SH", "SZ"):
                        suffix = "SH" if prefix == "sh" else "SZ"
                        return f"{code}.{suffix}"
                elif prefix == "xshe":
                    return f"{parts[0]}.SZ"
                elif prefix == "xshg":
                    return f"{parts[0]}.SH"
                elif suffix in ("SH", "SZ"):
                    return f"{parts[0]}.{suffix}"
                else:
                    code = parts[1] if parts[1].isdigit() else parts[0]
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

    def get_stock_daily(
        self,
        symbol: str | List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        adjust: AdjustType = "qfq",
    ) -> pd.DataFrame | Dict[str, pd.DataFrame]:
        if isinstance(symbol, list):
            result = {}
            for s in symbol:
                result[s] = self.get_stock_daily(s, start_date, end_date, count, adjust)
                time.sleep(2.0)
            return result
        try:
            self._ensure_pro()
            ts_symbol = self._normalize_symbol(symbol)
            adj_map = {"qfq": "qfq", "hfq": "hfq", "none": ""}
            adj = adj_map.get(adjust, "qfq")

            # 先尝试 pro_bar（兼容旧版 tushare）
            try:
                df = self._ts.pro_bar(
                    ts_code=ts_symbol,
                    start_date=self._normalize_date(start_date) if start_date else None,
                    end_date=self._normalize_date(end_date) if end_date else None,
                    adj=adj,
                )
            except Exception as e:
                # pro_bar 失败，回退到 daily + adj_factor
                logger.debug("pro_bar failed for %s, falling back to daily+adj_factor: %s", ts_symbol, e)
                df = self._pro.daily(
                    ts_code=ts_symbol,
                    start_date=self._normalize_date(start_date) if start_date else None,
                    end_date=self._normalize_date(end_date) if end_date else None,
                )
                if df is not None and not df.empty and adj in ("qfq", "hfq"):
                    try:
                        adj_df = self._pro.adj_factor(
                            ts_code=ts_symbol,
                            start_date=self._normalize_date(start_date) if start_date else None,
                            end_date=self._normalize_date(end_date) if end_date else None,
                        )
                        if adj_df is not None and not adj_df.empty:
                            df = df.merge(adj_df[["trade_date", "adj_factor"]], on="trade_date", how="left")
                            df["adj_factor"] = df["adj_factor"].astype(float)
                            if adj == "qfq":
                                latest_factor = df["adj_factor"].iloc[-1]
                                for col in ["open", "high", "low", "close"]:
                                    if col in df.columns:
                                        df[col] = df[col].astype(float) * df["adj_factor"] / latest_factor
                            else:  # hfq
                                for col in ["open", "high", "low", "close"]:
                                    if col in df.columns:
                                        df[col] = df[col].astype(float) * df["adj_factor"]
                    except Exception as adj_e:
                        logger.debug("adj_factor failed for %s: %s", ts_symbol, adj_e)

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
            # Tushare 的 amount 单位为千元，统一转换为元
            if "amount" in df.columns:
                df["amount"] = df["amount"] * 1000
            if count is not None:
                df = df.tail(count)
            return df
        except Exception as e:
            logger.error(f"get_stock_daily for {symbol}: {e}")
            return pd.DataFrame()

    def get_stock_minute(self, symbol: str, date: str, freq: MinuteFreq = "5min") -> pd.DataFrame:
        try:
            self._ensure_pro()
            ts_symbol = self._normalize_symbol(symbol)
            freq_map = {"1min": "1", "5min": "5", "15min": "15", "30min": "30", "60min": "60"}
            period = freq_map.get(freq, "5")
            df = self._pro.mindex_bar(ts_code=ts_symbol, start_date=self._normalize_date(date), end_date=self._normalize_date(date), period=period)
            if df is None or df.empty:
                return pd.DataFrame()
            df = df.rename(columns={"trade_time": "date"})
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            df.index = pd.DatetimeIndex(df.index)
            return df.sort_index()
        except Exception as e:
            logger.error(f"get_stock_minute for {symbol}: {e}")
            return pd.DataFrame()

    def get_call_auction(self, symbol: str, date: str) -> pd.DataFrame:
        try:
            self._ensure_pro()
            ts_symbol = self._normalize_symbol(symbol)
            df = self._pro.stock_opening_price(symbol=ts_symbol, trade_date=self._normalize_date(date))
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            logger.error(f"get_call_auction for {symbol}: {e}")
            return pd.DataFrame()

    # ==================== 2. 估值数据 ====================

    def get_valuation(
        self,
        symbol: str | List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame | Dict[str, pd.DataFrame]:
        if isinstance(symbol, list):
            return {s: self.get_valuation(s, start_date, end_date) for s in symbol}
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

    def get_index_valuation(self, index_symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        try:
            self._ensure_pro()
            ts_symbol = self._normalize_symbol(index_symbol)
            df = self._pro.index_dailybasic(ts_code=ts_symbol, start_date=self._normalize_date(start_date), end_date=self._normalize_date(end_date))
            if df is None or df.empty:
                return pd.DataFrame()
            df = df.rename(columns={"trade_date": "date"})
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            df.index = pd.DatetimeIndex(df.index)
            return df.sort_index()
        except Exception as e:
            logger.error(f"get_index_valuation for {index_symbol}: {e}")
            return pd.DataFrame()

    # ==================== 3. 财务数据 ====================

    # 标准列名映射 - income表
    _INCOME_COL_MAP = {
        "revenue": "operating_revenue",
        "total_revenue": "total_revenue",
        "cost": "operating_cost",
        "operate_cost": "operating_cost",
        "operate_profit": "operating_profit",
        "total_profit": "total_profit",
        "net_profit": "net_profit",
        "net_profit_parent": "net_profit_parent",
        "parent_netprofit": "net_profit_parent",
        "sale_expense": "sale_expense",
        "admin_expense": "admin_expense",
        "manage_expense": "admin_expense",
        "financial_expense": "financial_expense",
        "rd_expense": "research_expense",
        "invest_income": "invest_income",
        "eps": "eps",
        "diluted_eps": "diluted_eps",
        "basic_eps": "eps",
        "income_tax": "income_tax_expense",
        "income_tax_expense": "income_tax_expense",
        "adjusted_net_profit": "adjusted_net_profit",
        "deduct_parent_netprofit": "adjusted_net_profit",
    }

    # 标准列名映射 - balance表
    _BALANCE_COL_MAP = {
        "total_assets": "total_assets",
        "total_liabilities": "total_liabilities",
        "total_equity": "total_equity",
        "parent_equity": "equity_parent",
        "current_assets": "current_assets",
        "current_liabilities": "current_liabilities",
        "noncurrent_assets": "non_current_assets",
        "noncurrent_liabilities": "non_current_liabilities",
        "inventory": "inventory",
        "accounts_receivable": "accounts_receivable",
        "accounts_payable": "accounts_payable",
        "cash_equivalents": "cash_equivalents",
        "fixed_assets": "fixed_assets",
        "intangible_assets": "intangible_assets",
        "total_shares": "total_shares",
    }

    # 标准列名映射 - cashflow表
    _CASHFLOW_COL_MAP = {
        "net_operate_cash_flow": "net_operate_cash_flow",
        "operate_cash_flow": "net_operate_cash_flow",
        "goods_sale_cash": "goods_service_cash",
        "sales_goods_cash": "goods_service_cash",
        "net_invest_cash_flow": "net_invest_cash_flow",
        "net_finance_cash_flow": "net_finance_cash_flow",
        "change_in_cash": "change_in_cash",
    }

    # 财务指标列名映射
    _INDICATOR_COL_MAP = {
        "roe": "roe",
        "roe_avg": "roe",
        "roa": "roa",
        "roa_avg": "roa",
        "gross_profit_margin": "gross_profit_margin",
        "net_profit_margin": "net_profit_margin",
        "debt_to_asset": "debt_to_asset",
        "current_ratio": "current_ratio",
        "quick_ratio": "quick_ratio",
        "asset_turnover": "asset_turnover",
        "inventory_turnover": "inventory_turnover",
        "receivables_turnover": "receivables_turnover",
        "eps": "eps",
        "basic_eps": "eps",
        "bps": "bps",
        "revenue": "revenue",
        "operating_revenue": "revenue",
        "net_profit": "net_profit",
    }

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

            # 选择性映射：只转换存在的列
            if table == "income":
                col_map = self._INCOME_COL_MAP
            elif table == "balance":
                col_map = self._BALANCE_COL_MAP
            else:
                col_map = self._CASHFLOW_COL_MAP

            rename_dict = {k: v for k, v in col_map.items() if k in df.columns}
            df = df.rename(columns=rename_dict)

            if "end_date" in df.columns:
                df = df.rename(columns={"end_date": "date"})
            if "date" in df.columns:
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

            rename_dict = {k: v for k, v in self._INDICATOR_COL_MAP.items() if k in df.columns}
            df = df.rename(columns=rename_dict)

            if "end_date" in df.columns:
                df = df.rename(columns={"end_date": "date"})
            if "date" in df.columns:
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

            col_map = {
                "ex_date": "ex_date",
                "div_listed_date": "ex_date",
                "pay_date": "pay_date",
                "cash_dividend": "cash_dividend",
                "stock_dividend": "stock_dividend",
                "stock_split": "stock_split",
                "stk_ew_ratio": "stock_dividend",
                "stk_coverage": "stock_split",
            }
            rename_dict = {k: v for k, v in col_map.items() if k in df.columns}
            df = df.rename(columns=rename_dict)

            if "ex_date" in df.columns:
                df["ex_date"] = pd.to_datetime(df["ex_date"])
                df = df.set_index("ex_date")
                df.index = pd.DatetimeIndex(df.index)
            return df.sort_index()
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
        try:
            self._ensure_pro()
            df = self._pro.sw_daily(start_date=self._normalize_date(start_date), end_date=self._normalize_date(end_date))
            if df is None or df.empty:
                return pd.DataFrame()
            df = df.rename(columns={"trade_date": "date"})
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            df.index = pd.DatetimeIndex(df.index)
            return df.sort_index()
        except Exception as e:
            logger.error(f"get_industry_daily for {industry_name}: {e}")
            return pd.DataFrame()

    def get_industry_list(self, level: IndustryLevel = "sw_l1") -> List[str]:
        try:
            self._ensure_pro()
            df = self._pro.index_classify(level=level.split("_")[0].upper())
            if df is None or df.empty:
                return []
            return df["index_code"].tolist()
        except Exception as e:
            logger.error(f"get_industry_list: {e}")
            return []

    def get_industry_classification(self, symbols: List[str], level: IndustryLevel = "sw_l1") -> pd.DataFrame:
        try:
            self._ensure_pro()
            results = []
            for symbol in symbols:
                ts_symbol = self._normalize_symbol(symbol)
                df = self._pro.index_classify(level=level.split("_")[0].upper())
                if df is not None and not df.empty:
                    df["symbol"] = symbol
                    results.append(df)
            if not results:
                return pd.DataFrame()
            return pd.concat(results, ignore_index=True)
        except Exception as e:
            logger.error(f"get_industry_classification: {e}")
            return pd.DataFrame()

    # ==================== 5. 宏观与情绪 ====================

    def get_bond_yield(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        try:
            self._ensure_pro()
            df = self._pro.china_bond_yield(start_date=self._normalize_date(start_date), end_date=self._normalize_date(end_date))
            if df is None or df.empty:
                return pd.DataFrame()
            if "trade_date" in df.columns:
                df = df.rename(columns={"trade_date": "date"})
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            df.index = pd.DatetimeIndex(df.index)
            return df.sort_index()
        except Exception as e:
            logger.error(f"get_bond_yield: {e}")
            return pd.DataFrame()

    def get_market_spot(self, date: str) -> pd.DataFrame:
        try:
            self._ensure_pro()
            df = self._pro.daily(trade_date=self._normalize_date(date))
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            logger.error(f"get_market_spot for {date}: {e}")
            return pd.DataFrame()

    def get_money_flow(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        try:
            self._ensure_pro()
            ts_symbol = self._normalize_symbol(symbol)
            df = self._pro.moneyflow_hsgt(ts_code=ts_symbol, start_date=self._normalize_date(start_date), end_date=self._normalize_date(end_date))
            if df is None or df.empty:
                return pd.DataFrame()

            col_map = {
                "trade_date": "date",
                "buy_amount": "buy_amount",
                "sell_amount": "sell_amount",
                "net_inflow": "net_inflow",
                "north_netbuy": "net_inflow",
                "south_netbuy": "net_inflow",
            }
            rename_dict = {k: v for k, v in col_map.items() if k in df.columns}
            df = df.rename(columns=rename_dict)

            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            df.index = pd.DatetimeIndex(df.index)
            return df.sort_index()
        except Exception as e:
            logger.error(f"get_money_flow for {symbol}: {e}")
            return pd.DataFrame()

    def get_north_money(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        try:
            self._ensure_pro()
            df = self._pro.moneyflow_hsgt(start_date=self._normalize_date(start_date), end_date=self._normalize_date(end_date))
            if df is None or df.empty:
                return pd.DataFrame()

            col_map = {
                "trade_date": "date",
                "ggt_ss_netbuy": "net_inflow",
                "ggt_sz_netbuy": "net_inflow",
                "hgt_netbuy": "buy_amount",
                "sgt_netbuy": "sell_amount",
                "north_netbuy": "net_inflow",
                "south_netbuy": "net_inflow",
            }
            rename_dict = {k: v for k, v in col_map.items() if k in df.columns}
            df = df.rename(columns=rename_dict)

            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            df.index = pd.DatetimeIndex(df.index)
            return df.sort_index()
        except Exception as e:
            logger.error(f"get_north_money: {e}")
            return pd.DataFrame()

    def get_north_money_holdings(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        try:
            self._ensure_pro()
            ts_symbol = self._normalize_symbol(symbol)
            df = self._pro.hk_hold(ts_code=ts_symbol, start_date=self._normalize_date(start_date), end_date=self._normalize_date(end_date))
            if df is None or df.empty:
                return pd.DataFrame()
            if "trade_date" in df.columns:
                df = df.rename(columns={"trade_date": "date"})
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            elif "ann_date" in df.columns:
                df = df.rename(columns={"ann_date": "date"})
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            df.index = pd.DatetimeIndex(df.index)
            return df.sort_index()
        except Exception as e:
            logger.error(f"get_north_money_holdings for {symbol}: {e}")
            return pd.DataFrame()

    def get_analyst_forecast(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        try:
            self._ensure_pro()
            ts_symbol = self._normalize_symbol(symbol)
            df = self._pro.forecast(ts_code=ts_symbol, start_date=self._normalize_date(start_date), end_date=self._normalize_date(end_date))
            if df is None or df.empty:
                return pd.DataFrame()
            if "end_date" in df.columns:
                df = df.rename(columns={"end_date": "date"})
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            df.index = pd.DatetimeIndex(df.index)
            return df.sort_index()
        except Exception as e:
            logger.error(f"get_analyst_forecast for {symbol}: {e}")
            return pd.DataFrame()

    def get_shareholder_data(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        try:
            self._ensure_pro()
            ts_symbol = self._normalize_symbol(symbol)
            df = self._pro.stk_holdernum(ts_code=ts_symbol, start_date=self._normalize_date(start_date), end_date=self._normalize_date(end_date))
            if df is None or df.empty:
                return pd.DataFrame()
            if "trade_date" in df.columns:
                df = df.rename(columns={"trade_date": "date"})
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            df.index = pd.DatetimeIndex(df.index)
            return df.sort_index()
        except Exception as e:
            logger.error(f"get_shareholder_data for {symbol}: {e}")
            return pd.DataFrame()

    def get_macro_indicator(self, indicator_type: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        try:
            self._ensure_pro()
            indicator_map = {
                "cpi": "cpi",
                "ppi": "ppi",
                "pmi": "pmi",
                "shibor": "shibor",
                "gdp": "gdp",
                "m2": "m2",
                "social_financing": "tfinancing",
                "gold": "gold",
                "crude_oil": "crude_oil",
                "currency": "currency",
            }
            api_field = indicator_map.get(indicator_type.lower(), indicator_type)
            if api_field == "cpi":
                df = self._pro.cpi(start_month=self._normalize_date(start_date)[:6] if start_date else None, end_month=self._normalize_date(end_date)[:6] if end_date else None)
            elif api_field == "ppi":
                df = self._pro.ppi(start_month=self._normalize_date(start_date)[:6] if start_date else None, end_month=self._normalize_date(end_date)[:6] if end_date else None)
            elif api_field == "pmi":
                df = self._pro.pmi(start_month=self._normalize_date(start_date)[:6] if start_date else None, end_month=self._normalize_date(end_date)[:6] if end_date else None)
            elif api_field == "shibor":
                df = self._pro.shibor(start_date=self._normalize_date(start_date), end_date=self._normalize_date(end_date))
            elif api_field == "gdp":
                df = self._pro.gdp(start_year=self._normalize_date(start_date)[:4] if start_date else None, end_year=self._normalize_date(end_date)[:4] if end_date else None)
            elif api_field == "m2":
                df = self._pro.m2(start_month=self._normalize_date(start_date)[:6] if start_date else None, end_month=self._normalize_date(end_date)[:6] if end_date else None)
            elif api_field == "tfinancing":
                df = self._pro.tfinancing(start_month=self._normalize_date(start_date)[:6] if start_date else None, end_month=self._normalize_date(end_date)[:6] if end_date else None)
            elif api_field == "gold":
                df = self._pro.gold(start_date=self._normalize_date(start_date), end_date=self._normalize_date(end_date))
            elif api_field == "crude_oil":
                df = self._pro.crude_oil(start_date=self._normalize_date(start_date), end_date=self._normalize_date(end_date))
            elif api_field == "currency":
                df = self._pro.currency(start_date=self._normalize_date(start_date), end_date=self._normalize_date(end_date))
            else:
                return pd.DataFrame()
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            logger.error(f"get_macro_indicator for {indicator_type}: {e}")
            return pd.DataFrame()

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
        try:
            self._ensure_pro()
            ts_symbol = self._normalize_symbol(symbol)
            df = self._pro.ah_daily(ts_code=ts_symbol, start_date=self._normalize_date(start_date), end_date=self._normalize_date(end_date))
            if df is None or df.empty:
                return pd.DataFrame()
            if "trade_date" in df.columns:
                df = df.rename(columns={"trade_date": "date"})
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            df.index = pd.DatetimeIndex(df.index)
            return df.sort_index()
        except Exception as e:
            logger.error(f"get_ah_premium for {symbol}: {e}")
            return pd.DataFrame()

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

    def get_dragon_tiger_list(self, date: str) -> pd.DataFrame: raise NotImplementedError("get_dragon_tiger_list not available from TuShare")
    def get_dragon_tiger_summary(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_dragon_tiger_summary not available from TuShare")
    def get_limit_up_pool(self, date: str) -> pd.DataFrame: raise NotImplementedError("get_limit_up_pool not available from TuShare")
    def get_limit_down_pool(self, date: str) -> pd.DataFrame: raise NotImplementedError("get_limit_down_pool not available from TuShare")
    def get_limit_stats(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_limit_stats not available from TuShare")
    def get_limit_list(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_limit_list not available from TuShare")
    def get_block_deal(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_block_deal not available from TuShare")
    def get_block_deal_summary(self, date: str) -> pd.DataFrame: raise NotImplementedError("get_block_deal_summary not available from TuShare")
    def get_equity_pledge(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_equity_pledge not available from TuShare")
    def get_restricted_release(self, symbol: Optional[str] = None, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_restricted_release not available from TuShare")
    def get_goodwill_data(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_goodwill_data not available from TuShare")
    def get_repurchase_data(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_repurchase_data not available from TuShare")
    def get_performance_forecast(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_performance_forecast not available from TuShare")
    def get_performance_express(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_performance_express not available from TuShare")
    def get_institutional_research(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_institutional_research not available from TuShare")
    def get_concept_list(self) -> pd.DataFrame: raise NotImplementedError("get_concept_list not available from TuShare")
    def get_concept_constituents(self, concept_code: str) -> pd.DataFrame: raise NotImplementedError("get_concept_constituents not available from TuShare")
    def get_stock_industry(self, symbol: str) -> Dict: raise NotImplementedError("get_stock_industry not available from TuShare")
    def get_name_history(self, symbol: str) -> pd.DataFrame: raise NotImplementedError("get_name_history not available from TuShare")
    def get_st_stocks(self) -> List[str]: raise NotImplementedError("get_st_stocks not available from TuShare")
    def get_etf_list(self) -> pd.DataFrame: raise NotImplementedError("get_etf_list not available from TuShare")
    def get_etf_hist(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_etf_hist not available from TuShare")
    def get_fund_nav(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_fund_nav not available from TuShare")
    def get_convert_bond_list(self) -> pd.DataFrame: raise NotImplementedError("get_convert_bond_list not available from TuShare")
    def get_convert_bond_hist(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_convert_bond_hist not available from TuShare")
    def get_fund_portfolio(self, fund_code: str) -> pd.DataFrame: raise NotImplementedError("get_fund_portfolio not available from TuShare")
    def get_lof_list(self) -> pd.DataFrame: raise NotImplementedError("get_lof_list not available from TuShare")
    def get_cpi_data(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_cpi_data not available from TuShare")
    def get_ppi_data(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_ppi_data not available from TuShare")
    def get_pmi_index(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_pmi_index not available from TuShare")
    def get_m2_supply(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_m2_supply not available from TuShare")
    def get_gdp(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_gdp not available from TuShare")
    def get_gold_price(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_gold_price not available from TuShare")
    def get_crude_oil(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_crude_oil not available from TuShare")
    def get_shibor_rate(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_shibor_rate not available from TuShare")
    def get_social_financing(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_social_financing not available from TuShare")
    def get_foreign_trade(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_foreign_trade not available from TuShare")
    def get_currency_exchange_rate(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_currency_exchange_rate not available from TuShare")
    def get_macro_series(self, indicators: List[str], start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_macro_series not available from TuShare")
    def get_top_shareholders(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_top_shareholders not available from TuShare")
    def get_top10_float_shareholders(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_top10_float_shareholders not available from TuShare")
    def get_institution_holdings(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_institution_holdings not available from TuShare")
    def get_shareholder_changes(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame: raise NotImplementedError("get_shareholder_changes not available from TuShare")


def init_tushare_data_source() -> None:
    from .abstract_data_source import DataSourceContext
    DataSourceContext.set_data_source(TushareDataSource())
