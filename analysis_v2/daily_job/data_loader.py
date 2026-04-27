"""批量数据加载器 - 加载并持有全部数据

加载后提供 get_* 访问方法，供因子计算直接从内存读取，不发 API 请求。
"""

import logging
from datetime import datetime
from typing import Dict, List, Optional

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
    get_shareholder_data,
    get_analyst_forecast,
)
from ..data.abstract_data_source import AbstractDataSource
from ..core.utils import filter_by_date
from .config import LOOKBACK_DAYS, INDICES

logger = logging.getLogger(__name__)


class DataLoader(AbstractDataSource):
    """批量数据加载器 - 加载并持有全部数据

    load_all() 后持有所有数据，并提供 get_* 方法供因子计算直接读取。
    """

    def __init__(self):
        self._data: dict = {}
        self._daily_by_symbol: Dict[str, pd.DataFrame] = {}
        self._daily_adjust: str = "qfq"

    @property
    def has_data(self) -> bool:
        """是否已加载数据"""
        return bool(self._daily_by_symbol)

    def load_all(self, date: str, symbols: List[str], adjust: str = "qfq") -> dict:
        """加载所有需要的数据并建立索引

        Args:
            date: 基准日期
            symbols: 股票代码列表
            adjust: 日线复权类型，"qfq"=前复权，"hfq"=后复权，""或"none"=不复权

        Returns:
            完整数据字典
        """
        valid_adjust = ("", "none", "qfq", "hfq")
        if adjust not in valid_adjust:
            logger.warning("Invalid adjust='%s', using default 'qfq'. Valid: %s", adjust, valid_adjust)
            adjust = "qfq"
        if adjust == "none":
            adjust = ""

        logger.info("Loading all data sources for date=%s, symbols=%d, adjust=%s", date, len(symbols), adjust)

        self._data = {}
        self._daily_adjust = adjust
        load_stats = {"success": 0, "partial": 0, "failed": 0, "details": []}

        self._data["daily"] = self._load_daily(symbols, adjust)
        self._track_load(load_stats, "daily", self._data["daily"], len(symbols))

        self._data["valuation"] = self._load_valuation(date, symbols)
        self._track_load(load_stats, "valuation", self._data["valuation"], len(symbols))

        self._data["index_daily"] = self._load_index_daily()
        self._track_load(load_stats, "index_daily", self._data["index_daily"], len(INDICES))

        self._data["index_components"] = self._load_index_components(date)
        self._track_load(load_stats, "index_components", self._data["index_components"], len(INDICES))

        self._data["money_flow"] = self._load_money_flow(symbols)
        self._track_load(load_stats, "money_flow", self._data["money_flow"], len(symbols))

        self._data["north_money"] = self._load_north_money()
        self._track_load(load_stats, "north_money", self._data["north_money"], 1)

        self._data["north_holdings"] = self._load_north_holdings(symbols)
        self._track_load(load_stats, "north_holdings", self._data["north_holdings"], len(symbols))

        self._data["industry"] = self._load_industry(symbols)
        self._track_load(load_stats, "industry", self._data["industry"], len(symbols))

        self._data["financial"] = self._load_financial(symbols)
        self._track_load(load_stats, "financial", self._data["financial"], len(symbols) * 3)

        self._data["finance_indicators"] = self._load_finance_indicators(symbols)
        self._track_load(load_stats, "finance_indicators", self._data["finance_indicators"], len(symbols))

        self._data["dividend"] = self._load_dividend(symbols)
        self._track_load(load_stats, "dividend", self._data["dividend"], len(symbols))

        self._data["stock_info"] = self._load_stock_info(symbols)
        self._track_load(load_stats, "stock_info", self._data["stock_info"], len(symbols))

        self._data["bond_yield"] = self._load_bond_yield()
        self._track_load(load_stats, "bond_yield", self._data["bond_yield"], 1)

        self._data["trading_calendar"] = self._load_trading_calendar()
        self._track_load(load_stats, "trading_calendar", self._data["trading_calendar"], 1)

        self._data["shareholder"] = self._load_shareholder_data(symbols)
        self._track_load(load_stats, "shareholder", self._data["shareholder"], len(symbols))

        self._data["analyst_forecast"] = self._load_analyst_forecast(symbols)
        self._track_load(load_stats, "analyst_forecast", self._data["analyst_forecast"], len(symbols))

        self._build_daily_index()
        self._log_load_summary(load_stats)

        for key, df in self._data.items():
            if isinstance(df, pd.DataFrame):
                logger.info("  %s: %d rows", key, len(df))
            elif isinstance(df, pd.DatetimeIndex):
                logger.info("  %s: %d dates", key, len(df))
            else:
                logger.info("  %s: %s", key, type(df).__name__)

        return self._data

    def _track_load(self, stats: dict, name: str, data, expected_count: int) -> None:
        """跟踪数据加载状态"""
        if isinstance(data, pd.DataFrame):
            if data.empty:
                stats["failed"] += 1
                stats["details"].append(f"  {name}: 0/{expected_count} (empty)")
            else:
                actual = len(data["symbol"].unique()) if "symbol" in data.columns else 1
                if actual < expected_count:
                    stats["partial"] += 1
                    stats["details"].append(f"  {name}: {actual}/{expected_count} (partial)")
                else:
                    stats["success"] += 1
                    stats["details"].append(f"  {name}: {actual}/{expected_count} (ok)")
        elif isinstance(data, pd.DatetimeIndex):
            if len(data) == 0:
                stats["failed"] += 1
                stats["details"].append(f"  {name}: empty")
            else:
                stats["success"] += 1
                stats["details"].append(f"  {name}: {len(data)} dates")
        else:
            stats["failed"] += 1
            stats["details"].append(f"  {name}: invalid type")

    def _log_load_summary(self, stats: dict) -> None:
        """输出加载汇总报告"""
        total = stats["success"] + stats["partial"] + stats["failed"]
        logger.info(
            "Data loading complete: %d/%d sources loaded "
            "(%d success, %d partial, %d failed)",
            stats["success"] + stats["partial"],
            total,
            stats["success"],
            stats["partial"],
            stats["failed"]
        )
        if stats["failed"] > 0 or stats["partial"] > 0:
            logger.info("Load details:\n%s", "\n".join(stats["details"]))

    def _build_daily_index(self):
        """从合并的 daily DataFrame 建立按 symbol 索引的字典"""
        self._daily_by_symbol = {}
        daily = self._data.get("daily")
        if daily is None or daily.empty:
            return
        if "symbol" not in daily.columns:
            return
        for symbol, group in daily.groupby("symbol"):
            df = group.drop(columns=["symbol"], errors="ignore").copy()
            if "date" in df.columns:
                df = df.set_index("date")
            elif df.index.name == "date":
                pass
            else:
                df = df.reset_index()
                if "date" in df.columns:
                    df = df.set_index("date")
            self._daily_by_symbol[symbol] = df

    # =========================================================================
    # 数据访问方法（供因子计算使用）
    # =========================================================================

    def get_stock_daily(
        self,
        symbol: str,
        start_date=None,
        end_date=None,
        count=None,
        adjust="qfq",
    ) -> pd.DataFrame:
        """从缓存数据返回日线

        Note: 复权类型在 load_all() 时确定，此处 adjust 参数仅用于校验。
              如果请求的 adjust 与加载时不同，会返回警告日志。
        """
        valid_adjust = ("", "none", "qfq", "hfq")
        if adjust not in valid_adjust:
            logger.warning("Invalid adjust='%s' in get_stock_daily, valid: %s", adjust, valid_adjust)
        if adjust == "none":
            adjust = ""
        if adjust != self._daily_adjust:
            logger.warning(
                "get_stock_daily requested adjust='%s' but data was loaded with adjust='%s'. "
                "Returning cached data as-is.",
                adjust,
                self._daily_adjust,
            )
        df = self._daily_by_symbol.get(symbol)
        if df is None or df.empty:
            return pd.DataFrame()
        if count is not None and count > 0:
            df = df.tail(count)
        return df

    def get_stock_daily_batch(
        self,
        symbols: List[str],
        start_date=None,
        end_date=None,
        count=None,
        adjust="qfq",
    ) -> Dict[str, pd.DataFrame]:
        """批量返回日线

        Note: 复权类型在 load_all() 时确定，此处 adjust 参数仅用于校验。
        """
        if adjust != self._daily_adjust:
            logger.warning(
                "get_stock_daily_batch requested adjust='%s' but data was loaded with adjust='%s'.",
                adjust,
                self._daily_adjust,
            )
        result = {}
        for symbol in symbols:
            df = self.get_stock_daily(symbol, start_date, end_date, count, adjust)
            if not df.empty:
                result[symbol] = df
        return result

    def get_valuation(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        """从缓存数据返回估值"""
        df = self._data.get("valuation")
        if df is None or df.empty or "symbol" not in df.columns:
            return pd.DataFrame()
        mask = df["symbol"] == symbol
        result = df.loc[mask].copy()
        if start_date is not None:
            result = result[result.index >= pd.Timestamp(start_date)]
        if end_date is not None:
            result = filter_by_date(result, end_date)
        if "symbol" in result.columns:
            result = result.drop(columns=["symbol"])
        return result

    def get_valuation_batch(self, symbols: List[str], start_date=None, end_date=None) -> Dict[str, pd.DataFrame]:
        """批量获取多只股票的估值数据"""
        return {s: self.get_valuation(s, start_date=start_date, end_date=end_date) for s in symbols}

    def get_financial(self, symbol, table, period="quarterly") -> pd.DataFrame:
        """从缓存数据返回财务报表"""
        df = self._data.get("financial")
        if df is None or df.empty:
            return pd.DataFrame()
        mask = (df["symbol"] == symbol) & (df["table"] == table)
        result = df.loc[mask].copy()
        result = result.drop(columns=["symbol", "table"], errors="ignore")
        if "date" in result.columns and not isinstance(result.index, pd.DatetimeIndex):
            result = result.set_index("date")
        return result

    def get_finance_indicators(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        """从缓存数据返回财务指标"""
        df = self._data.get("finance_indicators")
        if df is None or df.empty or "symbol" not in df.columns:
            return pd.DataFrame()
        result = df[df["symbol"] == symbol].copy()
        if "symbol" in result.columns:
            result = result.drop(columns=["symbol"])
        return result

    def get_dividend(self, symbol) -> pd.DataFrame:
        """从缓存数据返回分红"""
        df = self._data.get("dividend")
        if df is None or df.empty or "symbol" not in df.columns:
            return pd.DataFrame()
        result = df[df["symbol"] == symbol].copy()
        if "symbol" in result.columns:
            result = result.drop(columns=["symbol"])
        return result

    def get_index_daily(self, index_symbol, start_date=None, end_date=None, count=None) -> pd.DataFrame:
        """从缓存数据返回指数日线"""
        df = self._data.get("index_daily")
        if df is None or df.empty or "index_symbol" not in df.columns:
            return pd.DataFrame()
        result = df[df["index_symbol"] == index_symbol].copy()
        if result.empty:
            return pd.DataFrame()
        result = result.drop(columns=["index_symbol"], errors="ignore")
        if count is not None and count > 0:
            result = result.tail(count)
        return result

    def get_index_components(self, index_symbol, date) -> List[str]:
        """从缓存数据返回指数成分"""
        df = self._data.get("index_components")
        if df is None or df.empty:
            return []
        mask = df["index_symbol"] == index_symbol
        result = df.loc[mask]
        if "symbol" in result.columns:
            return result["symbol"].tolist()
        return []

    def get_industry_classification(self, symbols: List[str], level=None) -> pd.DataFrame:
        """从缓存数据返回行业分类"""
        df = self._data.get("industry")
        if df is None or df.empty:
            return pd.DataFrame()
        if "symbol" in df.columns:
            return df[df["symbol"].isin(symbols)].copy()
        return df.copy()

    def get_stock_minute(self, symbol, date, freq="5min") -> pd.DataFrame:
        """分时数据未加载"""
        return pd.DataFrame()

    def get_call_auction(self, symbol, date) -> pd.DataFrame:
        """集合竞价数据未加载"""
        return pd.DataFrame()

    def get_market_spot(self, date: str) -> pd.DataFrame:
        """全市场行情快照未加载"""
        return pd.DataFrame()

    def get_north_money_holdings(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        """从缓存数据返回北向持股"""
        df = self._data.get("north_holdings")
        if df is None or df.empty or "symbol" not in df.columns:
            return pd.DataFrame()
        result = df[df["symbol"] == symbol].copy()
        if "symbol" in result.columns:
            result = result.drop(columns=["symbol"])
        return result

    def get_shareholder_data(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        """从缓存数据返回股东数据"""
        df = self._data.get("shareholder")
        if df is None or df.empty or "symbol" not in df.columns:
            return pd.DataFrame()
        result = df[df["symbol"] == symbol].copy()
        if "symbol" in result.columns:
            result = result.drop(columns=["symbol"])
        return result

    def get_analyst_forecast(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        """从缓存数据返回分析师预测数据"""
        df = self._data.get("analyst_forecast")
        if df is None or df.empty or "symbol" not in df.columns:
            return pd.DataFrame()
        result = df[df["symbol"] == symbol].copy()
        if "symbol" in result.columns:
            result = result.drop(columns=["symbol"])
        return result

    def get_macro_indicator(self, indicator_type, start_date=None, end_date=None) -> pd.DataFrame:
        """宏观指标数据未加载"""
        return pd.DataFrame()

    def get_raw_data(self, date: str, symbols: List[str]) -> pd.DataFrame:
        """获取指定日期的原始数据（用于缓存，方便后续调试）

        Returns:
            DataFrame with columns: date, symbol, raw_open, raw_high, raw_low,
            raw_close, raw_volume, raw_amount, raw_turnover_rate, and other raw fields
        """
        rows = []
        for symbol in symbols:
            daily = self.get_stock_daily(symbol, count=1)
            if daily is not None and not daily.empty:
                row = daily.iloc[-1].to_dict()
                row["symbol"] = symbol
                row["date"] = date
                for k in list(row.keys()):
                    if k not in ("date", "symbol"):
                        row[f"raw_{k}"] = row.pop(k)
                rows.append(row)

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        raw_cols = ["date", "symbol"] + sorted([c for c in df.columns if c.startswith("raw_")])
        return df[raw_cols]

    def get_trading_calendar(self, start_date=None, end_date=None) -> pd.DatetimeIndex:
        """从缓存数据返回交易日历"""
        cal = self._data.get("trading_calendar")
        if cal is None:
            return pd.DatetimeIndex([])
        return cal

    def get_stock_info(self, symbol) -> Dict:
        """从缓存数据返回股票信息"""
        df = self._data.get("stock_info")
        if df is None or df.empty:
            return {}
        mask = df["symbol"] == symbol
        result = df.loc[mask]
        if result.empty:
            return {}
        return result.iloc[0].drop("symbol").to_dict()

    def get_bond_yield(self, start_date=None, end_date=None) -> pd.DataFrame:
        """从缓存数据返回国债收益率"""
        df = self._data.get("bond_yield")
        if df is None or df.empty:
            return pd.DataFrame()
        return df.copy()

    def get_money_flow(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        """从缓存数据返回资金流向"""
        df = self._data.get("money_flow")
        if df is None or df.empty or "symbol" not in df.columns:
            return pd.DataFrame()
        result = df[df["symbol"] == symbol].copy()
        if "symbol" in result.columns:
            result = result.drop(columns=["symbol"])
        return result

    def get_north_money(self, start_date=None, end_date=None) -> pd.DataFrame:
        """从缓存数据返回北向资金"""
        df = self._data.get("north_money")
        if df is None or df.empty:
            return pd.DataFrame()
        return df.copy()

    def get_index_valuation(self, index_symbol, start_date=None, end_date=None) -> pd.DataFrame:
        """指数估值未加载"""
        return pd.DataFrame()

    def get_industry_daily(self, industry_name, start_date=None, end_date=None) -> pd.DataFrame:
        """行业日线未加载"""
        return pd.DataFrame()

    def get_industry_list(self, level="sw_l1") -> List[str]:
        """行业列表未加载"""
        return []

    def get_margin_trading(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        """融资融券数据未加载"""
        return pd.DataFrame()

    # =========================================================================
    # 内部加载方法
    # =========================================================================

    def _load_daily(self, symbols: List[str], adjust: str = "qfq") -> pd.DataFrame:
        """加载日线行情"""
        logger.info("Loading daily data for %d symbols, adjust=%s", len(symbols), adjust)
        try:
            result = get_stock_daily_batch(symbols, count=LOOKBACK_DAYS, adjust=adjust)
        except Exception as e:
            logger.error("Failed to load daily data: %s", e)
            return pd.DataFrame()

        rows = []
        for symbol, df in result.items():
            if df is None or df.empty:
                continue
            df = df.copy()
            df["symbol"] = symbol
            if df.index.name == "date" and "date" not in df.columns:
                df = df.reset_index()
            elif "date" not in df.columns:
                df = df.reset_index()
                if df.columns[0] == "index":
                    df.rename(columns={"index": "date"}, inplace=True)
            rows.append(df)

        if not rows:
            return pd.DataFrame()

        combined = pd.concat(rows, ignore_index=False)
        if "date" not in combined.columns and combined.columns[0] == "index":
            combined = combined.rename(columns={"index": "date"})
        return combined

    def _load_valuation(self, date: str, symbols: List[str]) -> pd.DataFrame:
        """加载估值数据 - 使用 get_valuation 获取每只股票的完整估值数据"""
        logger.info("Loading valuation data for %d symbols", len(symbols))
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
        return pd.concat(rows, ignore_index=False)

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

    def _load_shareholder_data(self, symbols: List[str]) -> pd.DataFrame:
        """加载股东数据"""
        logger.info("Loading shareholder data for %d symbols", len(symbols))
        rows = []
        for symbol in symbols:
            try:
                df = get_shareholder_data(symbol)
                if df is not None and not df.empty:
                    df = df.copy()
                    df["symbol"] = symbol
                    rows.append(df)
            except Exception as e:
                logger.debug("Failed to load shareholder data for %s: %s", symbol, e)

        if not rows:
            return pd.DataFrame()
        return pd.concat(rows, ignore_index=True)

    def _load_analyst_forecast(self, symbols: List[str]) -> pd.DataFrame:
        """加载分析师盈利预测数据"""
        logger.info("Loading analyst forecast for %d symbols", len(symbols))
        rows = []
        for symbol in symbols:
            try:
                df = get_analyst_forecast(symbol)
                if df is not None and not df.empty:
                    df = df.copy()
                    df["symbol"] = symbol
                    rows.append(df)
            except Exception as e:
                logger.debug("Failed to load analyst forecast for %s: %s", symbol, e)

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

    def _load_macro_indicator(self) -> pd.DataFrame:
        """加载宏观指标数据（SHIBOR、CPI等）"""
        logger.info("Loading macro indicators")
        try:
            shibor_df = get_macro_indicator("shibor")
            cpi_df = get_macro_indicator("cpi")

            if shibor_df is None and cpi_df is None:
                return pd.DataFrame()

            result = pd.DataFrame()

            if shibor_df is not None and not shibor_df.empty:
                shibor_df = shibor_df.rename(columns={"shibor": "SHIBOR"})
                result = shibor_df

            if cpi_df is not None and not cpi_df.empty:
                cpi_df = cpi_df.rename(columns={"cpi": "CPI"})
                if result.empty:
                    result = cpi_df
                else:
                    result = result.join(cpi_df, how="outer")

            return result
        except Exception as e:
            logger.warning("Failed to load macro indicator: %s", e)
        return pd.DataFrame()

    def _load_trading_calendar(self) -> pd.DatetimeIndex:
        """加载交易日历"""
        logger.info("Loading trading calendar")
        try:
            return get_trading_calendar()
        except Exception as e:
            logger.warning("Failed to load trading calendar: %s", e)
            return pd.DatetimeIndex([])
