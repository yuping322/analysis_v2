"""Mootdx 通达信实时数据源实现

基于 mootdx (pytdx 封装) 直连通达信行情服务器，
提供实时行情数据，无 API 频率限制。

依赖安装:
    pip install mootdx

核心优势:
- 实时直连通达信行情服务器，数据延迟最低
- 无 HTTP API 频率限制，适合批量数据获取
- 自动选择最优服务器 (bestip)
- 支持 A 股全市场实时快照

mootdx 文档: https://github.com/mootdx/mootdx
"""

import logging
import threading
import time
from datetime import datetime, timedelta
from typing import Callable, Optional, List, Dict

import pandas as pd
import numpy as np

from .abstract_data_source import (
    AbstractDataSource,
    AdjustType,
    MinuteFreq,
    RealTimeMixin,
)

logger = logging.getLogger(__name__)

# mootdx frequency 常量
# 0=5min, 1=15min, 2=30min, 3=60min, 4=日线(百), 5=周, 6=月
# 7=1min, 8=1min, 9=日线, 10=季, 11=年
_FREQ_MAP: dict[str, int] = {
    "1min": 8,
    "5min": 0,
    "15min": 1,
    "30min": 2,
    "60min": 3,
}

# 深圳/上海市场代码
MARKET_SZ = 0
MARKET_SH = 1


def _get_market_code(symbol: str) -> int:
    """根据股票代码判断市场代码

    6xxxxx -> 上海 (1)
    0/3xxxxx -> 深圳 (0)
    """
    code = symbol
    if "." in code:
        code = code.split(".")[0]
    if code.startswith("6"):
        return MARKET_SH
    return MARKET_SZ


def _normalize_symbol(symbol: str) -> str:
    """标准化股票代码：去掉交易所后缀"""
    if "." in symbol:
        return symbol.split(".")[0]
    return symbol


def _has_market_prefix(symbol: str) -> bool:
    """检查是否已有 SH/SZ 前缀"""
    return symbol.upper().startswith("SH") or symbol.upper().startswith("SZ")


class MootdxClient:
    """mootdx Quotes 客户端

    管理 mootdx 连接实例。
    """

    def __init__(self, bestip: bool = True, timeout: int = 15, multithread: bool = True,
                 server: Optional[tuple] = None):
        self._client = None
        self._bestip = bestip
        self._server = server
        self._timeout = timeout
        self._multithread = multithread
        self._available = False
        self._init_error: Optional[str] = None

    def ensure(self):
        if self._client is not None:
            return
        try:
            from mootdx.quotes import Quotes  # type: ignore[import-untyped]

            if self._server is not None:
                self._client = Quotes.factory(
                    market="std",
                    multithread=self._multithread,
                    heartbeat=True,
                    bestip=self._bestip,
                    timeout=self._timeout,
                    server=self._server,
                )
            else:
                self._client = Quotes.factory(
                    market="std",
                    multithread=self._multithread,
                    heartbeat=True,
                    bestip=self._bestip,
                    timeout=self._timeout,
                )
            self._available = True
        except Exception as e:
            self._available = False
            self._init_error = str(e)
            logger.error("Failed to initialize mootdx Quotes: %s", e)

    @property
    def client(self):
        self.ensure()
        return self._client

    @property
    def available(self) -> bool:
        if self._client is None:
            self.ensure()
        return self._available

    @property
    def init_error(self) -> Optional[str]:
        return self._init_error

    def close(self):
        """关闭底层 mootdx 连接，停止心跳线程。"""
        if self._client is not None:
            try:
                api = getattr(self._client, 'client', None)
                if api is not None:
                    api.disconnect()
            except Exception:
                pass
            self._client = None


class MootdxDataSource(AbstractDataSource, RealTimeMixin):
    """通达信实时数据源（基于 mootdx）

    核心特性:
    - 直连通达信行情服务器，实时性最佳
    - 无频率限制，适合批量获取
    - 支持 A 股 K线、分钟线、指数、实时快照

    不支持的方法将通过 NotImplementedError 回退到 AutoDataSource 的其他数据源。
    """

    def __init__(
        self,
        bestip: bool = True,
        timeout: int = 15,
        multithread: bool = True,
        server: Optional[tuple] = None,
    ):
        self._client_mgr = MootdxClient(
            bestip=bestip,
            timeout=timeout,
            multithread=multithread,
            server=server,
        )
        self._server = server
        self._bestip = bestip
        self._timeout = timeout
        # Real-time polling state
        self._connected = False
        self._polling_threads: Dict[str, threading.Thread] = {}
        self._polling_callbacks: Dict[str, Callable] = {}
        self._poll_stop_events: Dict[str, threading.Event] = {}
        self._poll_lock = threading.Lock()
        self._poll_interval = 1.5  # seconds between polls
        self._quote_interval = 3.0  # seconds between quote polls

    # =====================================================================
    # 辅助方法
    # =====================================================================

    def _ensure_client(self):
        """确保客户端已初始化"""
        self._client_mgr.ensure()
        if not self._client_mgr.available:
            err = self._client_mgr.init_error or "未知错误"
            raise RuntimeError(f"mootdx 客户端不可用: {err}")

    def _get_client(self):
        """获取 mootdx Quotes 实例"""
        self._ensure_client()
        client = self._client_mgr.client
        if client is None:
            raise RuntimeError("mootdx 客户端为 None")
        return client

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

    def _barchart_to_df(self, bars) -> pd.DataFrame:
        """将 mootdx bars() 返回的 DataFrame 转为标准格式

        mootdx 0.11.7 bars() 返回:
            - index: DatetimeIndex (datetime 列)
            - columns: open, close, high, low, vol, amount, year, month, day, hour, minute, datetime, volume
        """
        if bars is None:
            return pd.DataFrame()
        if isinstance(bars, (list, tuple)) and len(bars) == 0:
            return pd.DataFrame()

        df = pd.DataFrame(bars)
        if df.empty:
            return pd.DataFrame()

        if "vol" in df.columns and "volume" not in df.columns:
            df = df.rename(columns={"vol": "volume"})

        keep_cols = [c for c in ["open", "high", "low", "close", "volume", "amount"] if c in df.columns]
        if not keep_cols:
            return pd.DataFrame()
        df = pd.DataFrame(df[keep_cols])

        df.index = pd.DatetimeIndex(df.index)
        df = self._to_numeric_cols(df, keep_cols)
        return df.sort_index()

    # =====================================================================
    # 1. 行情数据 (MarketDataMixin)
    # =====================================================================

    def get_stock_daily(
        self,
        symbol: str | List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        adjust: AdjustType = "qfq",
    ) -> pd.DataFrame | Dict[str, pd.DataFrame]:
        """获取股票日线行情数据

        通过 mootdx Quotes.bars(frequency=9) 获取日线数据，
        直连通达信服务器，无频率限制。

        Args:
            symbol: 股票代码，如 "000001" 或 "000001.SZ"
            start_date: 开始日期 "YYYY-MM-DD"
            end_date: 结束日期 "YYYY-MM-DD"
            count: 获取最近 count 个交易日数据
            adjust: 复权类型，"qfq"=前复权，"hfq"=后复权，"none"=不复权

        Returns:
            DataFrame 含 open/high/low/close/volume/amount
        """
        batch = isinstance(symbol, list)
        symbols = symbol if batch else [symbol]

        result = {}
        for sym in symbols:
            try:
                df = self._fetch_daily(sym, start_date, end_date, count, adjust)
                result[sym] = df
            except Exception as e:
                logger.error("mootdx get_stock_daily failed for %s: %s", sym, e)
                result[sym] = pd.DataFrame()

        if batch:
            return result
        return result.get(symbols[0], pd.DataFrame())

    def _fetch_daily(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        adjust: AdjustType = "qfq",
    ) -> pd.DataFrame:
        client = self._get_client()
        code = _normalize_symbol(symbol)
        market = _get_market_code(code)

        # mootdx 复权参数
        adj_arg = None if adjust == "none" else adjust

        # 计算需要的 K 线数量
        if count is not None:
            offset = min(count, 800)  # mootdx 单次最大 800 根
        else:
            offset = 800  # 获取足够数据再过滤

        try:
            bars = client.bars(
                symbol=code,
                frequency=9,  # 日线
                market=market,
                adjust=adj_arg,
                offset=offset,
            )
        except Exception as e:
            # 部分版本 adjust 参数不同
            logger.debug("mootdx bars with adjust failed, trying without: %s", e)
            bars = client.bars(
                symbol=code,
                frequency=9,
                market=market,
                offset=offset,
            )

        df = self._barchart_to_df(bars)
        if df.empty:
            return pd.DataFrame()

        if start_date:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        if end_date:
            df = df.loc[df.index <= pd.Timestamp(end_date)]
        if count is not None:
            df = pd.DataFrame(df.tail(count))

        return pd.DataFrame(df)

    def get_stock_minute(
        self,
        symbol: str,
        date: str,
        freq: MinuteFreq = "5min",
    ) -> pd.DataFrame:
        """获取股票分钟线数据

        通过 mootdx Quotes.bars() 获取分钟K线。
        frequency 映射: 1min=8, 5min=0, 15min=1, 30min=2, 60min=3

        Args:
            symbol: 股票代码
            date: 交易日期 "YYYY-MM-DD"
            freq: 分钟频率

        Returns:
            DataFrame 含 open/high/low/close/volume/amount
        """
        client = self._get_client()
        code = _normalize_symbol(symbol)
        market = _get_market_code(code)

        tdx_freq = _FREQ_MAP.get(freq, 0)

        try:
            bars = client.bars(
                symbol=code,
                frequency=tdx_freq,
                market=market,
                offset=240,  # 分钟线 240 条足够一天
            )
        except Exception as e:
            logger.error("mootdx get_stock_minute failed for %s: %s", symbol, e)
            return pd.DataFrame()

        df = self._barchart_to_df(bars)
        if df.empty:
            return pd.DataFrame()

        target_date = pd.Timestamp(date).strftime("%Y-%m-%d")
        df_idx = pd.DatetimeIndex(df.index)
        mask = df_idx.strftime("%Y-%m-%d") == target_date
        df = df.loc[mask]
        return pd.DataFrame(df)

    def get_call_auction(self, symbol: str, date: str) -> pd.DataFrame:
        """集合竞价数据（mootdx 不支持，走备用源）"""
        raise NotImplementedError("mootdx does not support call auction data")

    # =====================================================================
    # 2. 估值数据 (ValuationMixin) - 不支持
    # =====================================================================

    def get_valuation(
        self,
        symbol: str | List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame | Dict[str, pd.DataFrame]:
        raise NotImplementedError("mootdx does not support valuation data")

    def get_index_valuation(self, index_symbol: str, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support index valuation data")

    # =====================================================================
    # 3. 财务数据 (FinancialMixin) - 不支持
    # =====================================================================

    def get_financial(self, symbol, table, period="quarterly") -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support financial data")

    def get_finance_indicators(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support financial indicators")

    def get_dividend(self, symbol) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support dividend data")

    # =====================================================================
    # 4. 指数与行业 (IndexIndustryMixin)
    # =====================================================================

    def get_index_daily(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
    ) -> pd.DataFrame:
        """获取指数日线行情数据

        通过 mootdx Quotes.index() 获取指数数据。

        Args:
            symbol: 指数代码，如 "000001" (上证指数)
            start_date: 开始日期
            end_date: 结束日期
            count: 最近 count 条

        Returns:
            DataFrame 含 open/high/low/close/volume/amount
        """
        client = self._get_client()
        code = _normalize_symbol(symbol)
        market = _get_market_code(code)

        offset = min(count, 800) if count else 800

        try:
            bars = client.index(
                symbol=code,
                frequency=9,
                market=market,
                offset=offset,
            )
        except Exception as e:
            logger.error("mootdx get_index_daily failed for %s: %s", symbol, e)
            return pd.DataFrame()

        df = self._barchart_to_df(bars)
        if df.empty:
            return pd.DataFrame()

        if start_date:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        if end_date:
            df = df.loc[df.index <= pd.Timestamp(end_date)]
        if count is not None:
            df = pd.DataFrame(df.tail(count))

        return pd.DataFrame(df)


    def get_index_components(self, index_symbol: str, date: str) -> List[str]:
        raise NotImplementedError("mootdx does not support index components")

    def get_industry_daily(self, industry_name, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support industry data")

    def get_industry_list(self, level="sw_l1") -> List[str]:
        raise NotImplementedError("mootdx does not support industry list")

    def get_industry_classification(self, symbols, level="sw_l1") -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support industry classification")

    # =====================================================================
    # 5. 宏观与情绪 (MacroMixin) - 部分支持
    # =====================================================================

    def get_market_spot(self, date: str) -> pd.DataFrame:
        """获取全市场实时行情快照

        通过 mootdx Quotes.quotes() 获取全市场实时行情。
        由于需要全市场股票列表，此处先返回空（由路由层 fallback 到其他源）。
        如需使用，请调用 get_quotes(symbols=[...]) 查询指定股票。

        mootdx 的 quotes() 支持批量查询，但没有"全市场"接口，
        建议通过路由层的其他数据源（如 akshare）获取全市场快照。
        """
        raise NotImplementedError(
            "mootdx get_market_spot requires a stock list. "
            "Use AutoDataSource for full market spot, or call quotes() for specific stocks."
        )

    def get_bond_yield(self, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support bond yield")

    def get_macro_indicator(self, indicator_type, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support macro indicators")

    def get_cpi_data(self, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support CPI data")

    def get_ppi_data(self, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support PPI data")

    def get_pmi_index(self, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support PMI data")

    def get_m2_supply(self, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support M2 data")

    def get_gdp(self, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support GDP data")

    def get_gold_price(self, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support gold price data")

    def get_crude_oil(self, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support crude oil data")

    def get_shibor_rate(self, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support SHIBOR data")

    def get_social_financing(self, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support social financing data")

    def get_foreign_trade(self, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support foreign trade data")

    def get_currency_exchange_rate(self, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support exchange rate data")

    def get_macro_series(self, indicators, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support macro series data")

    # =====================================================================
    # 6. 资金流向 (MoneyFlowMixin) - 不支持
    # =====================================================================

    def get_money_flow(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support money flow data")

    def get_north_money(self, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support northbound money data")

    def get_north_money_holdings(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support northbound holdings data")

    def get_analyst_forecast(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support analyst forecast data")

    def get_shareholder_data(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support shareholder data")

    # =====================================================================
    # 7. 辅助数据 (AuxiliaryMixin) - 部分支持
    # =====================================================================

    def get_trading_calendar(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
    ) -> pd.DatetimeIndex:
        """获取交易日历

        使用 pandas 交易日历（仅排除周末，不包含中国节假日）。
        如需完整日历请使用其他数据源。
        """
        if end_date is None:
            end_date = datetime.today().strftime("%Y-%m-%d")
        if start_date is None and count is not None:
            start_dt = pd.Timestamp(end_date) - timedelta(days=count * 2 + 10)
            start_date = start_dt.strftime("%Y-%m-%d")
        elif start_date is None:
            start_date = "2000-01-01"

        cal = pd.bdate_range(start=start_date, end=end_date)
        return cal

    def get_stock_info(self, symbol: str) -> Dict:
        """获取股票基本信息

        通过 mootdx Quotes.quotes() 获取实时行情信息中包含的基本数据。

        Args:
            symbol: 股票代码

        Returns:
            Dict 包含 name, code, market 等
        """
        client = self._get_client()
        code = _normalize_symbol(symbol)

        try:
            quotes = client.quotes(symbol=[code])
            if quotes is not None and not quotes.empty:
                row = quotes.iloc[0]
                name = row.get("name", row.get("code", code))
                return {
                    "name": str(name),
                    "code": code,
                    "market": "SH" if code.startswith("6") else "SZ",
                }
        except Exception as e:
            logger.debug("mootdx get_stock_info via quotes failed: %s", e)

        return {"name": code, "code": code}

    def get_ah_premium(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support AH premium data")

    def get_margin_trading(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support margin trading data")

    # =====================================================================
    # 8. 交易事件 (TradingEventMixin) - 不支持
    # =====================================================================

    def get_dragon_tiger_list(self, date) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support dragon tiger list")

    def get_dragon_tiger_summary(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support dragon tiger summary")

    def get_limit_up_pool(self, date) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support limit up pool")

    def get_limit_down_pool(self, date) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support limit down pool")

    def get_limit_stats(self, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support limit stats")

    def get_limit_list(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support limit list")

    def get_block_deal(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support block deal data")

    def get_block_deal_summary(self, date) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support block deal summary")

    # =====================================================================
    # 9. 公司事件 (CorporateEventMixin) - 不支持
    # =====================================================================

    def get_equity_pledge(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support equity pledge data")

    def get_restricted_release(self, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support restricted release data")

    def get_goodwill_data(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support goodwill data")

    def get_repurchase_data(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support repurchase data")

    def get_performance_forecast(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support performance forecast")

    def get_performance_express(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support performance express")

    def get_institutional_research(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support institutional research")

    # =====================================================================
    # 10. 板块与概念 (ConceptMixin) - 不支持
    # =====================================================================

    def get_concept_list(self) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support concept list")

    def get_concept_constituents(self, concept_code) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support concept constituents")

    def get_stock_industry(self, symbol) -> Dict:
        raise NotImplementedError("mootdx does not support stock industry")

    def get_name_history(self, symbol) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support name history")

    def get_st_stocks(self) -> List[str]:
        raise NotImplementedError("mootdx does not support ST stock list")

    # =====================================================================
    # 11. 基金与可转债 (FundMixin) - 不支持
    # =====================================================================

    def get_etf_list(self) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support ETF list")

    def get_etf_hist(self, symbol, start_date=None, end_date=None, count=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support ETF history")

    def get_fund_nav(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support fund NAV")

    def get_convert_bond_list(self) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support convertible bond list")

    def get_convert_bond_hist(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support convertible bond history")

    def get_fund_portfolio(self, fund_code) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support fund portfolio")

    def get_lof_list(self) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support LOF list")

    # =====================================================================
    # 12. 股东数据 (ShareholderMixin) - 不支持
    # =====================================================================

    def get_top_shareholders(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support top shareholders")

    def get_top10_float_shareholders(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support top10 float shareholders")

    def get_institution_holdings(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support institution holdings")

    def get_shareholder_changes(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support shareholder changes")

    # =====================================================================
    # 13. 新闻 (NewsMixin) - 不支持
    # =====================================================================

    def get_news_sources(self) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support news data")

    def get_news_data(self, source_id: str, limit: int = 50) -> pd.DataFrame:
        raise NotImplementedError("mootdx does not support news data")

    # =====================================================================
    # 可用性检查
    # =====================================================================

    def is_available(self) -> bool:
        """检查 mootdx 是否可用并连通达信服务器"""
        try:
            return self._client_mgr.available
        except Exception:
            return False

    # =====================================================================
    # 实时行情扩展方法 (非 AbstractDataSource 标配，但对实时场景很有用)
    # =====================================================================

    def get_quotes(self, symbols: List[str]) -> pd.DataFrame:
        """批量获取多只股票的实时行情

        直连通达信服务器获取当前行情快照。

        Args:
            symbols: 股票代码列表，如 ["000001", "600036", "000300"]

        Returns:
            DataFrame，列含: code, price, last_close, open, high, low, vol, amount, bid/ask 等
        """
        client = self._get_client()
        codes = [_normalize_symbol(s) for s in symbols]

        try:
            df = client.quotes(symbol=codes)
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            logger.error("mootdx get_quotes failed: %s", e)
            return pd.DataFrame()

    def get_realtime_ticks(self, symbol: str, date: str, start: int = 0, offset: int = 100) -> pd.DataFrame:
        """获取历史分笔成交数据

        Args:
            symbol: 股票代码
            date: 日期 "YYYY-MM-DD"
            start: 起始位置
            offset: 数量

        Returns:
            DataFrame 包含逐笔成交数据
        """
        client = self._get_client()
        code = _normalize_symbol(symbol)
        market = _get_market_code(code)
        tdx_date = date.replace("-", "")

        try:
            txs = client.transactions(
                symbol=code,
                market=market,
                start=start,
                offset=offset,
                date=tdx_date,
            )
            if txs is None or (isinstance(txs, (list, tuple)) and len(txs) == 0):
                return pd.DataFrame()
            df = pd.DataFrame(txs)
            return df
        except Exception as e:
            logger.error("mootdx get_realtime_ticks failed for %s: %s", symbol, e)
            return pd.DataFrame()

    # =====================================================================
    # 14. 实时行情 (RealTimeMixin implementation)
    # =====================================================================

    @staticmethod
    def _is_market_hours() -> bool:
        """判断当前是否在 A 股交易时段（含集合竞价）"""
        now = datetime.now()
        weekday = now.weekday()
        if weekday >= 5:
            return False
        t = now.hour * 100 + now.minute
        return (925 <= t <= 1130) or (1300 <= t <= 1505)

    def poll_transactions(self, symbol: str, start: int = 0, offset: int = 50) -> pd.DataFrame:
        """获取最新逐笔成交（供后台轮询线程使用）

        Args:
            symbol: 股票代码
            start: 起始位置
            offset: 获取数量

        Returns:
            DataFrame 包含逐笔成交数据
        """
        client = self._get_client()
        code = _normalize_symbol(symbol)
        market = _get_market_code(code)

        try:
            result = client.transaction(symbol=code, market=market, start=start, offset=offset)
            if result is None:
                return pd.DataFrame()
            if isinstance(result, (list, tuple)):
                return pd.DataFrame(result)
            return pd.DataFrame(result)
        except Exception as e:
            logger.debug("poll_transactions failed for %s: %s", symbol, e)
            return pd.DataFrame()

    def connect(self) -> bool:
        """建立实时数据连接"""
        try:
            self._ensure_client()
            self._connected = True
            return True
        except Exception as e:
            logger.error("mootdx connect failed: %s", e)
            self._connected = False
            return False

    def disconnect(self) -> None:
        """断开实时数据连接，停止所有轮询线程"""
        with self._poll_lock:
            for symbol in list(self._poll_stop_events.keys()):
                self._poll_stop_events[symbol].set()
            self._polling_threads.clear()
            self._polling_callbacks.clear()
            self._poll_stop_events.clear()
        self._connected = False

    def close(self):
        """关闭底层 mootdx 连接，释放资源。"""
        self._client_mgr.close()

    def is_connected(self) -> bool:
        """检查实时连接状态"""
        return self._connected

    def _reconnect_if_needed(self) -> bool:
        """自动重连：检测到客户端不可用时尝试重连"""
        if not self._client_mgr.available:
            self._client_mgr = MootdxClient(
                bestip=self._bestip,
                timeout=self._timeout,
                multithread=False,
                server=self._server,
            )
            try:
                self._client_mgr.ensure()
                return self._client_mgr.available
            except Exception:
                return False
        return True

    def subscribe_ticks(
        self,
        symbols: List[str],
        on_tick: Callable[[str, pd.DataFrame], None],
    ) -> None:
        """订阅逐笔成交数据

        Args:
            symbols: 股票代码列表
            on_tick: 回调函数，参数为 (symbol, tick_df)
        """
        if not self._connected:
            self.connect()

        for symbol in symbols:
            code = _normalize_symbol(symbol)

            with self._poll_lock:
                if code in self._polling_threads:
                    continue

                stop_event = threading.Event()
                self._poll_stop_events[code] = stop_event
                self._polling_callbacks[code] = on_tick

                thread = threading.Thread(
                    target=self._tick_worker,
                    args=(code, stop_event, on_tick),
                    daemon=True,
                    name=f"tick-poll-{code}",
                )
                self._polling_threads[code] = thread
                thread.start()
                logger.info("Started tick polling for %s", code)

    def _tick_worker(self, symbol: str, stop: threading.Event,
                     callback: Callable[[str, pd.DataFrame], None]) -> None:
        """后台线程：轮询逐笔成交"""
        last_ts = None

        while not stop.is_set():
            try:
                if not self._is_market_hours():
                    stop.wait(30)
                    continue

                if not self._reconnect_if_needed():
                    logger.warning("Reconnect failed for %s, retrying in 10s", symbol)
                    stop.wait(10)
                    continue

                df = self.poll_transactions(symbol, start=0, offset=50)
                if df is not None and not df.empty:
                    # Filter by newer timestamps
                    if last_ts is not None and "time" in df.columns:
                        df = df[df["time"] > last_ts]
                    if not df.empty:
                        if "time" in df.columns:
                            last_ts = df["time"].max()
                        callback(symbol, pd.DataFrame(df))

                stop.wait(self._poll_interval)

            except Exception as e:
                logger.error("tick_worker error for %s: %s", symbol, e)
                stop.wait(5)

    def subscribe_quotes(
        self,
        symbols: List[str],
        on_quote: Callable[[str, pd.DataFrame], None],
    ) -> None:
        """订阅实时快照（5档行情）

        Args:
            symbols: 股票代码列表
            on_quote: 回调函数，参数为 (symbol, quote_df)
        """
        if not self._connected:
            self.connect()

        for symbol in symbols:
            code = _normalize_symbol(symbol)

            with self._poll_lock:
                if code in self._polling_threads and code in self._poll_stop_events:
                    pass  # already subscribed as tick — we can share

                qkey = f"{code}_quote"
                if qkey in self._polling_threads:
                    continue

                stop_event = threading.Event()
                self._poll_stop_events[qkey] = stop_event
                self._polling_callbacks[qkey] = on_quote

                thread = threading.Thread(
                    target=self._quote_worker,
                    args=(code, stop_event, on_quote),
                    daemon=True,
                    name=f"quote-poll-{code}",
                )
                self._polling_threads[qkey] = thread
                thread.start()
                logger.info("Started quote polling for %s", code)

    def _quote_worker(self, symbol: str, stop: threading.Event,
                      callback: Callable[[str, pd.DataFrame], None]) -> None:
        """后台线程：轮询实时快照"""
        while not stop.is_set():
            try:
                if not self._is_market_hours():
                    stop.wait(30)
                    continue

                if not self._reconnect_if_needed():
                    logger.warning("Quote reconnect failed for %s, retrying in 10s", symbol)
                    stop.wait(10)
                    continue

                df = self.get_quotes([symbol])
                if df is not None and not df.empty:
                    callback(symbol, df)

                stop.wait(self._quote_interval)

            except Exception as e:
                logger.error("quote_worker error for %s: %s", symbol, e)
                stop.wait(5)

    def unsubscribe(self, symbols: Optional[List[str]] = None) -> None:
        """取消订阅

        Args:
            symbols: 股票代码列表，None 表示取消全部
        """
        with self._poll_lock:
            if symbols is None:
                for ev in self._poll_stop_events.values():
                    ev.set()
                self._polling_threads.clear()
                self._polling_callbacks.clear()
                self._poll_stop_events.clear()
                logger.info("All polling stopped")
                return

            for symbol in symbols:
                code = _normalize_symbol(symbol)
                for key in [code, f"{code}_quote"]:
                    if key in self._poll_stop_events:
                        self._poll_stop_events[key].set()
                        self._polling_threads.pop(key, None)
                        self._polling_callbacks.pop(key, None)
                        self._poll_stop_events.pop(key, None)
                        logger.info("Stopped polling for %s", key)
