"""f_score, cfp, tata, gs_ret_std_20, fifty_two_week_close_rank 因子。
从 stock_valuation 面板或 OHLCV 读取，不依赖 _vectorize。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry


@FactorRegistry.register("f_score", aliases=["F_SCORE", "fscore"])
class FScoreFactor(FactorBase):
    name = "f_score"
    category = "quality"
    description = "Piotroski F-Score (0-13)"

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs: Any
    ) -> pd.Series:
        ds = self.data_source
        val = ds.get_valuation(symbol, end_date=end_date)
        if val is None or val.empty or "f_score" not in val.columns:
            return pd.Series(dtype=float)
        return val["f_score"].astype(float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, **kwargs
    ):
        ds = self.data_source
        panels = {}
        for sym in symbols:
            val = ds.get_valuation(sym, end_date=end_date)
            if val is not None and not val.empty and "f_score" in val.columns:
                panels[sym] = val["f_score"].astype(float)
        if not panels:
            return pd.DataFrame()
        result = pd.concat(panels, axis=1).sort_index()
        result.index = pd.to_datetime(result.index)
        return result


@FactorRegistry.register("cfp", aliases=["CFP", "cash_flow_to_price"])
class CFPFactor(FactorBase):
    name = "cfp"
    category = "value"
    description = "Cash-Flow-to-Price: operating_cf / market_cap"

    def compute(self, symbol, end_date=None, **kwargs):
        ds = self.data_source
        val = ds.get_valuation(symbol, end_date=end_date)
        if (
            val is None
            or val.empty
            or "operating_cf" not in val.columns
            or "market_cap" not in val.columns
        ):
            return pd.Series(dtype=float)
        oc = val["operating_cf"].astype(float)
        mc = val["market_cap"].astype(float).replace(0, np.nan)
        return (oc / mc).replace([np.inf, -np.inf], np.nan)


@FactorRegistry.register("tata", aliases=["TATA", "total_accruals_to_ta"])
class TATAFactor(FactorBase):
    name = "tata"
    category = "quality"
    description = "Total Accruals / Total Assets"

    def compute(self, symbol, end_date=None, **kwargs):
        ds = self.data_source
        val = ds.get_valuation(symbol, end_date=end_date)
        if val is not None and not val.empty and "tata" in val.columns:
            return val["tata"].astype(float)
        bal = ds.get_financial(symbol, table="balance", period="quarterly")
        inc = ds.get_financial(symbol, table="income", period="quarterly")
        cf = ds.get_financial(symbol, table="cashflow", period="quarterly")
        if bal.empty or inc.empty or cf.empty:
            return pd.Series(dtype=float)
        ca = bal.get("current_assets", pd.Series(dtype=float))
        cash = bal.get("cash_and_cash_equivalents", pd.Series(dtype=float))
        cl = bal.get("current_liabilities", pd.Series(dtype=float))
        std = bal.get("short_term_borrowing", pd.Series(dtype=float))
        dp = inc.get("depreciation_and_amortization", pd.Series(dtype=float))
        ta = bal.get("total_assets", pd.Series(dtype=float))
        if ta is None or ta.empty:
            return pd.Series(dtype=float)
        if dp is None:
            dp = pd.Series(0.0, index=ta.index)
        acc = (
            ca.diff() - cash.diff() - cl.diff() + std.diff() - dp.fillna(0)
        ) / ta.replace(0, np.nan)
        return acc.replace([np.inf, -np.inf], np.nan).fillna(0)


@FactorRegistry.register("gs_ret_std_20", aliases=["GS_RET_STD_20", "ret_std_20"])
class GSRetStd20Factor(FactorBase):
    name = "gs_ret_std_20"
    category = "risk"
    description = "20日收益波动率: ts_std(return, 20)"

    def compute(self, symbol, end_date=None, **kwargs):
        ds = self.data_source
        df = ds.get_stock_daily(symbol, end_date=end_date, count=300, adjust="qfq")
        if df is None or df.empty:
            return pd.Series(dtype=float)
        ret = df["close"].pct_change(fill_method=None)
        return ret.rolling(20, min_periods=5).std(ddof=0)


@FactorRegistry.register(
    "fifty_two_week_close_rank", aliases=["FIFTY_TWO_WEEK_CLOSE_RANK", "52w_close_rank"]
)
class FiftyTwoWeekCloseRankFactor(FactorBase):
    name = "fifty_two_week_close_rank"
    category = "technical"
    description = "52周收盘价位置: close / 252日最高价"

    def compute(self, symbol, end_date=None, **kwargs):
        ds = self.data_source
        df = ds.get_stock_daily(symbol, end_date=end_date, count=500, adjust="qfq")
        if df is None or df.empty:
            return pd.Series(dtype=float)
        high_252 = df["close"].rolling(252, min_periods=60).max()
        return (df["close"] / high_252).replace([np.inf, -np.inf], np.nan)
