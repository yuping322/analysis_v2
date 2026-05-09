"""
补齐 3 个阻塞因子:
  - price_no_fq:   不复权价格 (原始发行价, 无前复权调整)
  - is_limit:      涨跌停标记
  - market_leverage: 非流动负债/(非流动负债+市值) — 补齐 non_current_liabilities

数据源说明:
  - stock_daily 中 adjust='none' 行即为不复权价
  - daily/limit_data/ 包含涨跌停标记
  - balance sheet 有 total_liabilities, current_liabilities, 但缺 non_current_liabilities
    用 total_liabilities - current_liabilities 近似
"""
from __future__ import annotations
from typing import Optional
import pandas as pd
import numpy as np

from analysis_v2.factors.base import FactorBase, FactorRegistry
from analysis_v2.core.utils import safe_divide


def _get_balance_with_non_current(data_source, symbol: str, end_date: Optional[str] = None):
    """获取资产负债表, 自动补齐 non_current_liabilities 字段"""
    balance = data_source.get_financial(symbol, table="balance", period="quarterly")
    if balance.empty:
        return pd.DataFrame()

    # 字段映射
    field_map = {
        "资产总计": "total_assets", "负债合计": "total_liabilities",
        "股东权益合计": "total_equity", "所有者权益合计": "total_equity",
        "流动资产合计": "current_assets", "流动资产": "current_assets",
        "流动负债合计": "current_liabilities", "流动负债": "current_liabilities",
        "存货": "inventory", "应收账款": "accounts_receivable",
        "货币资金": "cash_equivalents", "长期借款": "long_term_debt",
        "应付债券": "bonds_payable",
    }
    for old, new in field_map.items():
        if old in balance.columns:
            balance[new] = pd.to_numeric(balance[old], errors="coerce")

    # 补齐 non_current_liabilities: 总负债 - 流动负债
    tl = balance.get("total_liabilities", balance.get("负债合计"))
    cl = balance.get("current_liabilities", balance.get("流动负债合计"))
    if tl is not None and cl is not None:
        tl_s = pd.to_numeric(tl, errors="coerce")
        cl_s = pd.to_numeric(cl, errors="coerce")
        balance["non_current_liabilities"] = (tl_s - cl_s).clip(lower=0)

    return balance.sort_index()


def _get_valuation(data_source, symbol: str, end_date: Optional[str] = None):
    """获取估值数据"""
    val = data_source.get_valuation(symbol, end_date=end_date)
    if val.empty:
        return pd.DataFrame()
    if "market_cap" in val.columns:
        val["market_cap"] = pd.to_numeric(val["market_cap"], errors="coerce")
    return val.sort_index()


# ================================================================
# 1. price_no_fq: 不复权价格
# ================================================================
@FactorRegistry.register("price_no_fq", aliases=["不复权价格", "原始价格"])
class PriceNoFQFactor(FactorBase):
    """不复权价格 — 读取 stock_daily 中 adjust='none' 行的 close"""

    name = "price_no_fq"
    category = "technical"
    description = "不复权价格: stock_daily adjust=none close"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", 300)
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=count, adjust="none")
        if df.empty:
            return pd.Series(dtype=float)
        close = pd.to_numeric(df["close"], errors="coerce")
        close.index = pd.to_datetime(df["date"]) if "date" in df.columns else close.index
        if end_date:
            close = close[close.index <= pd.Timestamp(end_date)]
        return close


# ================================================================
# 2. is_limit: 涨跌停标记
# ================================================================
@FactorRegistry.register("is_limit", aliases=["涨跌停", "limit_status"])
class IsLimitFactor(FactorBase):
    """涨跌停标记 — 通过 data_source.get_limit_list() 获取"""

    name = "is_limit"
    category = "technical"
    description = "涨跌停标记: 1=涨跌停, 0=正常"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        try:
            count = kwargs.get("count", 60)
            df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=count)
            if df.empty:
                return pd.Series(dtype=float)
            result = pd.Series(0.0, index=pd.to_datetime(df["date"]), dtype=float)

            limit_df = self.data_source.get_limit_list(symbol, end_date=end_date)
            if limit_df is not None and not limit_df.empty:
                limit_dates = pd.to_datetime(limit_df["trade_date" if "trade_date" in limit_df.columns else "date"])
                result.loc[limit_dates] = 1.0

            if end_date:
                result = result[result.index <= pd.Timestamp(end_date)]
            return result
        except Exception:
            return pd.Series(dtype=float)


# ================================================================
# 3. market_leverage: 非流动负债/(非流动负债+市值)
# ================================================================
@FactorRegistry.register("market_leverage", aliases=["市场杠杆", "MLEV_alt"])
class MarketLeverageFactor(FactorBase):
    """市场杠杆 — 非流动负债/(非流动负债+总市值)
    
    non_current_liabilities 从 balance sheet 通过 total_liabilities - current_liabilities 近似
    """

    name = "market_leverage"
    category = "financial"
    description = "市场杠杆: non_current_liabilities / (non_current_liabilities + market_cap)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = _get_balance_with_non_current(self.data_source, symbol, end_date)
        if balance.empty or "non_current_liabilities" not in balance.columns:
            return pd.Series(dtype=float)

        ncl = balance["non_current_liabilities"].astype(float)

        valuation = _get_valuation(self.data_source, symbol, end_date)
        if valuation.empty or "market_cap" not in valuation.columns:
            mcap = pd.Series(np.nan, index=ncl.index)
        else:
            mcap = valuation["market_cap"].astype(float)
            mcap = mcap.reindex(ncl.index, method="ffill")

        common = ncl.index.intersection(mcap.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        ncl = ncl.loc[common]
        mcap = mcap.loc[common]
        result = safe_divide(ncl, ncl + mcap)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result
