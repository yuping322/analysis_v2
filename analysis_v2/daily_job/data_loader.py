"""批量数据加载器 - 加载全部数据源

每次调用实时加载，不在本层缓存。
"""

import logging
from datetime import datetime
from typing import List, Optional

import pandas as pd

from ..data import (
    get_stock_daily_batch,
    get_valuation,
    get_index_daily,
    get_market_spot,
    get_financial,
    get_finance_indicators,
    get_dividend,
    get_index_components,
    get_industry_classification,
    get_money_flow,
    get_north_money,
    get_north_money_holdings,
    get_stock_info,
    get_bond_yield,
    get_trading_calendar,
)
from .config import LOOKBACK_DAYS, INDICES

logger = logging.getLogger(__name__)


class DataLoader:
    """批量数据加载器

    每次调用实时加载所有数据，不在本层做缓存。
    """

    def __init__(self):
        pass

    def load_all(self, date: str, symbols: List[str]) -> dict:
        """加载所有需要的数据

        Returns:
            {
                "daily": DataFrame,               # 日线行情
                "valuation": DataFrame,            # 估值快照
                "index_daily": DataFrame,         # 指数日线
                "index_components": DataFrame,    # 指数成分
                "money_flow": DataFrame,          # 资金流向
                "north_money": DataFrame,         # 北向资金
                "north_holdings": DataFrame,      # 北向持股
                "industry": DataFrame,             # 行业分类
                "financial": DataFrame,            # 财务报表
                "finance_indicators": DataFrame,  # 财务指标
                "dividend": DataFrame,            # 分红送转
                "stock_info": DataFrame,          # 股票信息
                "bond_yield": DataFrame,          # 国债收益率
                "trading_calendar": DatetimeIndex, # 交易日历
            }
        """
        logger.info("Loading all data sources for date=%s, symbols=%d", date, len(symbols))

        data = {}
        data["daily"] = self._load_daily(symbols)
        data["valuation"] = self._load_valuation(date, symbols)
        data["index_daily"] = self._load_index_daily()
        data["index_components"] = self._load_index_components(date)
        data["money_flow"] = self._load_money_flow(symbols)
        data["north_money"] = self._load_north_money()
        data["north_holdings"] = self._load_north_holdings(symbols)
        data["industry"] = self._load_industry(symbols)
        data["financial"] = self._load_financial(symbols)
        data["finance_indicators"] = self._load_finance_indicators(symbols)
        data["dividend"] = self._load_dividend(symbols)
        data["stock_info"] = self._load_stock_info(symbols)
        data["bond_yield"] = self._load_bond_yield()
        data["trading_calendar"] = self._load_trading_calendar()

        for key, df in data.items():
            if isinstance(df, pd.DataFrame):
                logger.info("  %s: %d rows", key, len(df))
            elif isinstance(df, pd.DatetimeIndex):
                logger.info("  %s: %d dates", key, len(df))
            else:
                logger.info("  %s: %s", key, type(df).__name__)

        return data

    def _load_daily(self, symbols: List[str]) -> pd.DataFrame:
        """加载日线行情"""
        logger.info("Loading daily data for %d symbols", len(symbols))
        try:
            result = get_stock_daily_batch(symbols, count=LOOKBACK_DAYS)
        except Exception as e:
            logger.error("Failed to load daily data: %s", e)
            return pd.DataFrame()

        rows = []
        for symbol, df in result.items():
            if df is None or df.empty:
                continue
            df = df.copy()
            df["symbol"] = symbol
            rows.append(df)

        if not rows:
            return pd.DataFrame()

        combined = pd.concat(rows, ignore_index=True)
        if combined.index.name == "date" or "date" not in combined.columns:
            combined = combined.reset_index()
            if "date" not in combined.columns and combined.columns[0] == "index":
                combined = combined.rename(columns={"index": "date"})
        return combined

    def _load_valuation(self, date: str, symbols: List[str]) -> pd.DataFrame:
        """加载估值数据"""
        logger.info("Loading valuation data for %d symbols", len(symbols))
        try:
            spot = get_market_spot(date=date)
            if spot is not None and not spot.empty:
                spot = spot.reset_index()
                if "symbol" not in spot.columns and "index" in spot.columns:
                    spot = spot.rename(columns={"index": "symbol"})
                spot["date"] = date
                if "symbol" in spot.columns:
                    spot = spot[spot["symbol"].isin(symbols)]
                return spot
        except Exception as e:
            logger.warning("market_spot failed: %s", e)

        rows = []
        for symbol in symbols:
            try:
                df = get_valuation(symbol, end_date=date)
                if df is not None and not df.empty:
                    df = df.copy()
                    df["symbol"] = symbol
                    rows.append(df)
            except Exception as e:
                logger.debug("Failed to load valuation for %s: %s", symbol, e)

        if not rows:
            return pd.DataFrame()
        return pd.concat(rows, ignore_index=True)

    def _load_index_daily(self) -> pd.DataFrame:
        """加载指数日线"""
        logger.info("Loading index daily data for %d indices", len(INDICES))
        rows = []
        for idx in INDICES:
            try:
                df = get_index_daily(idx, count=LOOKBACK_DAYS)
                if df is not None and not df.empty:
                    df = df.copy()
                    df["index_symbol"] = idx
                    rows.append(df)
            except Exception as e:
                logger.debug("Failed to load index %s: %s", idx, e)

        if not rows:
            return pd.DataFrame()
        return pd.concat(rows, ignore_index=True)

    def _load_index_components(self, date: str) -> pd.DataFrame:
        """加载指数成分股"""
        logger.info("Loading index components for %d indices", len(INDICES))
        rows = []
        for idx in INDICES:
            try:
                components = get_index_components(idx, date)
                for symbol in components:
                    rows.append({"index_symbol": idx, "symbol": symbol})
            except Exception as e:
                logger.debug("Failed to load index components for %s: %s", idx, e)

        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows)

    def _load_money_flow(self, symbols: List[str]) -> pd.DataFrame:
        """加载资金流向"""
        logger.info("Loading money flow for %d symbols", len(symbols))
        rows = []
        for symbol in symbols:
            try:
                df = get_money_flow(symbol)
                if df is not None and not df.empty:
                    df = df.copy()
                    df["symbol"] = symbol
                    rows.append(df)
            except Exception as e:
                logger.debug("Failed to load money flow for %s: %s", symbol, e)

        if not rows:
            return pd.DataFrame()
        return pd.concat(rows, ignore_index=True)

    def _load_north_money(self) -> pd.DataFrame:
        """加载北向资金"""
        logger.info("Loading north money")
        try:
            df = get_north_money()
            if df is not None and not df.empty:
                return df.copy()
        except Exception as e:
            logger.warning("Failed to load north money: %s", e)
        return pd.DataFrame()

    def _load_north_holdings(self, symbols: List[str]) -> pd.DataFrame:
        """加载北向持股"""
        logger.info("Loading north holdings for %d symbols", len(symbols))
        rows = []
        for symbol in symbols:
            try:
                df = get_north_money_holdings(symbol)
                if df is not None and not df.empty:
                    df = df.copy()
                    df["symbol"] = symbol
                    rows.append(df)
            except Exception as e:
                logger.debug("Failed to load north holdings for %s: %s", symbol, e)

        if not rows:
            return pd.DataFrame()
        return pd.concat(rows, ignore_index=True)

    def _load_industry(self, symbols: List[str]) -> pd.DataFrame:
        """加载行业分类"""
        logger.info("Loading industry classification for %d symbols", len(symbols))
        try:
            df = get_industry_classification(symbols)
            if df is not None and not df.empty:
                return df.copy()
        except Exception as e:
            logger.warning("Failed to load industry classification: %s", e)
        return pd.DataFrame()

    def _load_financial(self, symbols: List[str]) -> pd.DataFrame:
        """加载财务报表（三张表）"""
        logger.info("Loading financial data for %d symbols", len(symbols))
        rows = []
        tables = ["income", "balance", "cashflow"]
        for symbol in symbols:
            for table in tables:
                try:
                    df = get_financial(symbol, table=table, period="quarterly")
                    if df is not None and not df.empty:
                        df = df.copy()
                        df["symbol"] = symbol
                        df["table"] = table
                        rows.append(df)
                except Exception as e:
                    logger.debug("Failed to load financial %s for %s: %s", table, symbol, e)

        if not rows:
            return pd.DataFrame()
        return pd.concat(rows, ignore_index=True)

    def _load_finance_indicators(self, symbols: List[str]) -> pd.DataFrame:
        """加载财务指标"""
        logger.info("Loading finance indicators for %d symbols", len(symbols))
        rows = []
        for symbol in symbols:
            try:
                df = get_finance_indicators(symbol)
                if df is not None and not df.empty:
                    df = df.copy()
                    df["symbol"] = symbol
                    rows.append(df)
            except Exception as e:
                logger.debug("Failed to load finance indicators for %s: %s", symbol, e)

        if not rows:
            return pd.DataFrame()
        return pd.concat(rows, ignore_index=True)

    def _load_dividend(self, symbols: List[str]) -> pd.DataFrame:
        """加载分红送转"""
        logger.info("Loading dividend for %d symbols", len(symbols))
        rows = []
        for symbol in symbols:
            try:
                df = get_dividend(symbol)
                if df is not None and not df.empty:
                    df = df.copy()
                    df["symbol"] = symbol
                    rows.append(df)
            except Exception as e:
                logger.debug("Failed to load dividend for %s: %s", symbol, e)

        if not rows:
            return pd.DataFrame()
        return pd.concat(rows, ignore_index=True)

    def _load_stock_info(self, symbols: List[str]) -> pd.DataFrame:
        """加载股票信息"""
        logger.info("Loading stock info for %d symbols", len(symbols))
        rows = []
        for symbol in symbols:
            try:
                info = get_stock_info(symbol)
                if info:
                    info["symbol"] = symbol
                    rows.append(info)
            except Exception as e:
                logger.debug("Failed to load stock info for %s: %s", symbol, e)

        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows)

    def _load_bond_yield(self) -> pd.DataFrame:
        """加载国债收益率"""
        logger.info("Loading bond yield")
        try:
            df = get_bond_yield()
            if df is not None and not df.empty:
                return df.copy()
        except Exception as e:
            logger.warning("Failed to load bond yield: %s", e)
        return pd.DataFrame()

    def _load_trading_calendar(self) -> pd.DatetimeIndex:
        """加载交易日历"""
        logger.info("Loading trading calendar")
        try:
            return get_trading_calendar()
        except Exception as e:
            logger.warning("Failed to load trading calendar: %s", e)
            return pd.DatetimeIndex([])