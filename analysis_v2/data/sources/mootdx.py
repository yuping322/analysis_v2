"""Mootdx 通达信实时数据源——从 `analysis_v2/data/mootdx_adapter.py` 迁出
（P6-Mootdx，2026-08-07，用户明确要求真正迁移，不是原地修补）。

基于 mootdx（pytdx 封装）直连通达信行情服务器，无 API 频率限制。这是
`data_v2/sources/` 里唯一的"实时行情"源——`tushare.py`/`akshare.py` 覆盖
的是日频/静态数据，mootdx 的价值在于逐笔成交/实时快照的低延迟直连，跟
`tushare_date`/`akshare` 两个主力源不是竞争关系。

跟旧栈 `mootdx_adapter.py::MootdxDataSource` 的关键差异：**不再继承
`AbstractDataSource`**，只实现真正会被调用的方法。旧栈那个类要满足
"可以被 `AutoDataSource` 路由到"的契约，所以有约 60 个
`raise NotImplementedError` 的桩方法（`get_valuation`/`get_financial`
等，mootdx 根本不支持的表，只是为了不让 `AutoDataSource` 的 fallback
链在 `hasattr` 检查时出错）。`data_v2` 没有这种路由机制——`View` 从
tushare/akshare 覆盖这些表，mootdx 的角色收窄成"仅供实时场景显式使用"
（`DataSourceContext.create_realtime_source("mootdx")`），不需要伪装成
万能数据源。真正会被调用的方法（核实自 `cli_commands/timing.py`/
`timing_engine/{replay_verifier,cli,signal_runner}.py`/
`core/data_context.py::create_realtime_source` 的真实调用点）：
`is_available`/`connect`/`disconnect`/`is_connected`/`subscribe_ticks`/
`subscribe_quotes`/`unsubscribe`（`RealTimeMixin` 接口）、`_get_client`
（`replay_verifier.py` 直接用）、`get_stock_daily`/`get_stock_minute`
（`HybridDataSource` 用于给历史数据拼接最新实时 bar）、`get_quotes`/
`get_realtime_ticks`/`poll_transactions`（实时行情扩展方法）。

`RealTimeMixin` 从 `core.data_context` 引入（P6-A3 已经把它从
`abstract_data_source.py` 搬到那里，零 legacy 依赖），不是旧栈版本
——`DataSourceContext.create_realtime_source` 的 `isinstance(ds,
RealTimeMixin)` 检查用的就是这一份。
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from datetime import datetime
from typing import Any

import pandas as pd

from ...core.data_context import RealTimeMixin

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
        return symbol.split(".", maxsplit=1)[0]
    return symbol


class MootdxClient:
    """mootdx Quotes 客户端

    管理 mootdx 连接实例。
    """

    def __init__(
        self,
        bestip: bool = True,
        timeout: int = 15,
        multithread: bool = True,
        server: tuple | None = None,
    ):
        self._client = None
        self._bestip = bestip
        self._server = server
        self._timeout = timeout
        self._multithread = multithread
        self._available = False
        self._init_error: str | None = None

    def ensure(self):
        if self._client is not None:
            return
        try:
            from mootdx.quotes import (
                Quotes,  # type: ignore[import-untyped]
            )

            # heartbeat 需要 multithread=True，否则会阻塞连接
            _heartbeat = self._multithread

            if self._server is not None:
                self._client = Quotes.factory(
                    market="std",
                    multithread=self._multithread,
                    heartbeat=_heartbeat,
                    bestip=self._bestip,
                    timeout=self._timeout,
                    server=self._server,
                )
            else:
                self._client = Quotes.factory(
                    market="std",
                    multithread=self._multithread,
                    heartbeat=_heartbeat,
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
    def init_error(self) -> str | None:
        return self._init_error

    def close(self):
        """关闭底层 mootdx 连接，停止心跳线程。"""
        if self._client is not None:
            try:
                api = getattr(self._client, "client", None)
                if api is not None:
                    api.disconnect()
            except Exception:
                pass
            self._client = None


class MootdxLiveSource(RealTimeMixin):
    """通达信实时数据源（基于 mootdx）

    核心特性:
    - 直连通达信行情服务器，实时性最佳
    - 无频率限制，适合批量获取
    - 支持 A 股 K线、分钟线、实时快照、逐笔成交

    只供 `DataSourceContext.create_realtime_source("mootdx")` 显式创建，
    不参与 `View`/`AutoDataSource` 式的多源自动路由。
    """

    def __init__(
        self,
        bestip: bool = True,
        timeout: int = 15,
        multithread: bool = True,
        server: tuple | None = None,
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
        # 旧栈 mootdx_adapter.py 里 __init__ 没存这个属性，但
        # _reconnect_if_needed 引用了 self._multithread——一直是个潜伏 bug
        # （只要真的触发重连就会 AttributeError），这里顺手修：既然要迁移
        # 就存成一致的状态，不是"照抄行为"该保留的旧栈缺陷。
        self._multithread = multithread
        # Real-time polling state
        self._connected = False
        self._max_poll_workers = 20
        self._tick_callbacks: dict[str, list[Callable]] = {}
        self._quote_callbacks: dict[str, list[Callable]] = {}
        self._tick_last_ts: dict[str, str] = {}
        self._poll_lock = threading.Lock()
        self._poll_interval = 1.5  # seconds between polls
        self._quote_interval = 3.0  # seconds between quote polls
        self._poll_stop = threading.Event()
        self._poll_workers: list[threading.Thread] = []
        for i in range(self._max_poll_workers):
            t = threading.Thread(
                target=self._poll_worker_loop,
                args=(i,),
                daemon=True,
                name=f"poll-worker-{i}",
            )
            t.start()
            self._poll_workers.append(t)

    # =====================================================================
    # 辅助方法
    # =====================================================================

    def _ensure_client(self):
        """确保客户端已初始化"""
        self._client_mgr.ensure()
        if not self._client_mgr.available:
            err = self._client_mgr.init_error or "未知错误"
            msg = f"mootdx 客户端不可用: {err}"
            raise RuntimeError(msg)

    def _get_client(self):
        """获取 mootdx Quotes 实例"""
        self._ensure_client()
        client = self._client_mgr.client
        if client is None:
            msg = "mootdx 客户端为 None"
            raise RuntimeError(msg)
        return client

    def _to_numeric_cols(self, df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        for col in cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def _barchart_to_df(self, bars: Any) -> pd.DataFrame:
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

        keep_cols = [
            c
            for c in ["open", "high", "low", "close", "volume", "amount"]
            if c in df.columns
        ]
        if not keep_cols:
            return pd.DataFrame()
        df = pd.DataFrame(df[keep_cols])

        df.index = pd.DatetimeIndex(df.index)
        df = self._to_numeric_cols(df, keep_cols)
        return df.sort_index()

    # =====================================================================
    # 行情数据
    # =====================================================================

    def get_stock_daily(
        self,
        symbol: str | list[str],
        start_date: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
        adjust: str = "qfq",
    ) -> pd.DataFrame | dict[str, pd.DataFrame]:
        """获取股票日线行情数据

        通过 mootdx Quotes.bars(frequency=9) 获取日线数据，
        直连通达信服务器，无频率限制。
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
        start_date: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        client = self._get_client()
        code = _normalize_symbol(symbol)
        market = _get_market_code(code)

        # mootdx 复权参数
        adj_arg = None if adjust == "none" else adjust

        # 计算需要的 K 线数量
        offset = min(count, 800) if count is not None else 800  # mootdx 单次最大 800 根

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
        freq: str = "5min",
    ) -> pd.DataFrame:
        """获取股票分钟线数据

        通过 mootdx Quotes.bars() 获取分钟K线。
        frequency 映射: 1min=8, 5min=0, 15min=1, 30min=2, 60min=3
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

    # =====================================================================
    # 可用性检查
    # =====================================================================

    def is_available(self) -> bool:
        """Check if mootdx package is available (import-level)."""
        try:
            import mootdx  # noqa: F401, PLC0415

            return True
        except ImportError:
            return False

    # =====================================================================
    # 实时行情扩展方法
    # =====================================================================

    def get_quotes(self, symbols: list[str]) -> pd.DataFrame:
        """批量获取多只股票的实时行情

        直连通达信服务器获取当前行情快照。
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

    def get_realtime_ticks(
        self, symbol: str, date: str, start: int = 0, offset: int = 100
    ) -> pd.DataFrame:
        """获取历史分笔成交数据"""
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
            return pd.DataFrame(txs)
        except Exception as e:
            logger.error("mootdx get_realtime_ticks failed for %s: %s", symbol, e)
            return pd.DataFrame()

    # =====================================================================
    # 实时行情 (RealTimeMixin implementation)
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

    def poll_transactions(
        self, symbol: str, start: int = 0, offset: int = 50
    ) -> pd.DataFrame:
        """获取最新逐笔成交（供后台轮询线程使用）"""
        client = self._get_client()
        code = _normalize_symbol(symbol)
        market = _get_market_code(code)

        try:
            result = client.transaction(
                symbol=code, market=market, start=start, offset=offset
            )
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
        self._poll_stop.set()
        with self._poll_lock:
            self._tick_callbacks.clear()
            self._quote_callbacks.clear()
            self._tick_last_ts.clear()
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
                multithread=self._multithread,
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
        symbols: list[str],
        on_tick: Callable[[str, pd.DataFrame], None],
    ) -> None:
        """订阅逐笔成交数据"""
        if not self._connected:
            self.connect()

        with self._poll_lock:
            for symbol in symbols:
                code = _normalize_symbol(symbol)
                if code not in self._tick_callbacks:
                    self._tick_callbacks[code] = []
                if on_tick not in self._tick_callbacks[code]:
                    self._tick_callbacks[code].append(on_tick)
                    logger.info("Subscribed tick polling for %s", code)

    def _poll_tick_symbol(self, symbol: str) -> None:
        """轮询一只股票的逐笔成交"""
        try:
            if not self._is_market_hours():
                return

            if not self._reconnect_if_needed():
                logger.warning("Reconnect failed for %s", symbol)
                return

            df = self.poll_transactions(symbol, start=0, offset=50)
            if df is not None and not df.empty:
                prev_ts = self._tick_last_ts.get(symbol)
                if prev_ts is not None and "time" in df.columns:
                    df = df[df["time"] > prev_ts]
                if not df.empty:
                    if "time" in df.columns:
                        self._tick_last_ts[symbol] = df["time"].max()
                    with self._poll_lock:
                        cbs = self._tick_callbacks.get(symbol, [])
                    for cb in cbs:
                        cb(symbol, pd.DataFrame(df))
        except Exception as e:
            logger.error("tick poll error for %s: %s", symbol, e)

    def _poll_quote_symbol(self, symbol: str) -> None:
        """轮询一只股票的实时快照"""
        try:
            if not self._is_market_hours():
                return

            if not self._reconnect_if_needed():
                logger.warning("Quote reconnect failed for %s", symbol)
                return

            df = self.get_quotes([symbol])
            if df is not None and not df.empty:
                with self._poll_lock:
                    cbs = self._quote_callbacks.get(symbol, [])
                for cb in cbs:
                    cb(symbol, df)
        except Exception as e:
            logger.error("quote poll error for %s: %s", symbol, e)

    def _poll_worker_loop(self, worker_id: int) -> None:
        """后台线程：按区间分配所有已订阅的股票进行轮询"""
        while not self._poll_stop.is_set():
            with self._poll_lock:
                tick_symbols = list(self._tick_callbacks.keys())
                quote_symbols = list(self._quote_callbacks.keys())

            all_symbols = list(set(tick_symbols + quote_symbols))
            if not all_symbols:
                self._poll_stop.wait(1)
                continue

            chunk = all_symbols[worker_id :: self._max_poll_workers]
            for code in chunk:
                if self._poll_stop.is_set():
                    return
                if code in tick_symbols:
                    self._poll_tick_symbol(code)
                if code in quote_symbols:
                    self._poll_quote_symbol(code)
                self._poll_stop.wait(self._poll_interval)

    def subscribe_quotes(
        self,
        symbols: list[str],
        on_quote: Callable[[str, pd.DataFrame], None],
    ) -> None:
        """订阅实时快照（5档行情）"""
        if not self._connected:
            self.connect()

        with self._poll_lock:
            for symbol in symbols:
                code = _normalize_symbol(symbol)
                if code not in self._quote_callbacks:
                    self._quote_callbacks[code] = []
                if on_quote not in self._quote_callbacks[code]:
                    self._quote_callbacks[code].append(on_quote)
                    logger.info("Subscribed quote polling for %s", code)

    def unsubscribe(self, symbols: list[str] | None = None) -> None:
        """取消订阅"""
        with self._poll_lock:
            if symbols is None:
                self._tick_callbacks.clear()
                self._quote_callbacks.clear()
                self._tick_last_ts.clear()
                logger.info("All polling stopped")
                return

            for symbol in symbols:
                code = _normalize_symbol(symbol)
                self._tick_callbacks.pop(code, None)
                self._quote_callbacks.pop(code, None)
                self._tick_last_ts.pop(code, None)
                logger.info("Stopped polling for %s", code)
