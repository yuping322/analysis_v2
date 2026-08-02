"""批量信号扫描服务。

该模块只负责把已注册的 ``SignalBase`` 实例批量运行并返回结构化诊断，
不负责股票池解析、CLI 展示或结果持久化。

性能策略：

* symbol 级并发，避免为每个 symbol 再创建一层 signal 线程池；
* 同一批次共享数据源缓存，合并同一 symbol 的重复日线/分钟线读取；
* 只在命令层按 recent_days 过滤结果，信号实现无需为“最新事件”重复计算。
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from analysis_v2.core.types import SignalResult
from analysis_v2.data.abstract_data_source import DataSourceContext

from .base import SignalBase, SignalRegistry

logger = logging.getLogger(__name__)

# These implementations calculate market state and ignore the requested
# security.  Running them once per symbol is both redundant and, for signals
# backed by FactorCache or market APIs, prohibitively expensive.
_MARKET_SCOPED_SIGNALS = frozenset(
    {"fear_index", "market_event_density", "sentiment_cycle_regime"}
)


@dataclass(frozen=True)
class SignalFailure:
    """单个 signal 的失败诊断。"""

    symbol: str
    signal_name: str
    error_type: str
    message: str
    elapsed_ms: int


@dataclass
class SymbolScan:
    """单个 symbol 的批量扫描结果。"""

    symbol: str
    results: list[SignalResult] = field(default_factory=list)
    failures: list[SignalFailure] = field(default_factory=list)
    elapsed_ms: int = 0


def _freeze(value: Any) -> Any:
    """把常见调用参数转换成可 hash 的值。"""
    if isinstance(value, dict):
        return tuple(sorted((str(k), _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple, set, frozenset)):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


class MemoizingDataSource:
    """对一次批量扫描内的只读数据调用做并发安全 memoize。

    当前绝大多数信号会对同一 symbol 重复请求相同的 60/100/120 日数据。
    用 Future 作为 in-flight 值，既避免重复请求，又不把所有 symbol 串行化。
    其余方法通过 ``__getattr__`` 原样转发，不缓存可能代表实时状态的方法。
    """

    _CACHE_METHODS = frozenset({"get_stock_daily", "get_stock_minute"})

    def __init__(self, base: Any):
        self._base = base
        self._lock = threading.Lock()
        self._futures: dict[tuple[Any, ...], Future[Any]] = {}
        self._hits = 0
        self._misses = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def _call_cached(self, method: str, *args: Any, **kwargs: Any) -> Any:
        key = (method, _freeze(args), _freeze(kwargs))
        owner = False
        with self._lock:
            future = self._futures.get(key)
            if future is None:
                future = Future()
                self._futures[key] = future
                self._misses += 1
                owner = True
            else:
                self._hits += 1

        if owner:
            try:
                value = getattr(self._base, method)(*args, **kwargs)
                future.set_result(value)
            except BaseException as exc:
                future.set_exception(exc)
        return future.result()

    def get_stock_daily(self, *args: Any, **kwargs: Any) -> Any:
        return self._call_cached("get_stock_daily", *args, **kwargs)

    def get_stock_minute(self, *args: Any, **kwargs: Any) -> Any:
        return self._call_cached("get_stock_minute", *args, **kwargs)

    @property
    def cache_stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "entries": len(self._futures),
            }


class RateLimitedDataSource:
    """Limit expensive upstream requests shared by scanner worker threads.

    Tushare's ``daily`` endpoint is commonly capped at 500 calls/minute.  A
    symbol-level executor can otherwise hit that limit immediately.  The
    limiter is deliberately narrow: only daily/minute history calls are
    throttled; all other data-source methods are forwarded unchanged.
    """

    def __init__(self, base: Any, *, min_interval_seconds: float = 0.15) -> None:
        self._base = base
        self._interval = max(0.0, min_interval_seconds)
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def _throttled(self, method: str, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next_allowed - now)
            self._next_allowed = max(now, self._next_allowed) + self._interval
        if wait:
            time.sleep(wait)
        return getattr(self._base, method)(*args, **kwargs)

    def get_stock_daily(self, *args: Any, **kwargs: Any) -> Any:
        return self._throttled("get_stock_daily", *args, **kwargs)

    def get_stock_minute(self, *args: Any, **kwargs: Any) -> Any:
        return self._throttled("get_stock_minute", *args, **kwargs)


class TushareBatchDataSource:
    """In-memory daily source populated with one Tushare call per trade day.

    Calling ``pro_bar`` once per symbol is both slow and subject to the
    endpoint's request quota.  Tushare's ``daily(trade_date=...)`` endpoint
    returns the whole market in one call, so a history window for thousands of
    symbols can be fetched with roughly one request per trading day and then
    reused by every signal.
    """

    def __init__(
        self,
        source: Any,
        symbols: list[str],
        *,
        end_date: str | None = None,
        history_bars: int = 320,
    ) -> None:
        self._source = source
        self._frames: dict[str, pd.DataFrame] = {}
        self._index_frames: dict[str, pd.DataFrame] = {}
        self._failed_dates: list[str] = []
        self._requested_symbols = frozenset(str(s).upper() for s in symbols)
        self._loaded_dates = 0
        self._loaded_rows = 0
        self._load(end_date=end_date, history_bars=history_bars)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._source, name)

    def _load(  # noqa: C901, PLR0912, PLR0915
        self, *, end_date: str | None, history_bars: int
    ) -> None:
        if not self._requested_symbols:
            return
        pro = getattr(self._source, "_pro", None)
        ensure = getattr(self._source, "_ensure_pro", None)
        if pro is None and callable(ensure):
            ensure()
            pro = getattr(self._source, "_pro", None)
        if pro is None:
            message = "Tushare source has no initialized pro client"
            raise RuntimeError(message)

        end = pd.Timestamp(end_date) if end_date else pd.Timestamp.now().normalize()
        bars = max(1, int(history_bars))
        start = end - pd.Timedelta(days=max(120, bars * 2))
        self._load_start = start
        self._load_end = end
        calendar = pro.trade_cal(
            exchange="SSE",
            start_date=start.strftime("%Y%m%d"),
            end_date=end.strftime("%Y%m%d"),
        )
        if calendar is None or calendar.empty:
            message = "Tushare trade_cal returned no dates"
            raise RuntimeError(message)
        dates = pd.to_datetime(
            calendar.loc[calendar["is_open"].astype(int) == 1, "cal_date"],
            errors="coerce",
        ).dropna()
        dates = sorted(dates.sort_values().tail(bars).dt.strftime("%Y%m%d").tolist())

        chunks: list[pd.DataFrame] = []
        for position, trade_date in enumerate(dates, start=1):
            try:
                daily = pro.daily(trade_date=trade_date)
            except Exception as exc:
                self._failed_dates.append(trade_date)
                logger.warning("Tushare daily batch failed for %s: %s", trade_date, exc)
                continue
            if daily is None or daily.empty or "ts_code" not in daily.columns:
                continue
            daily = daily[daily["ts_code"].isin(self._requested_symbols)]
            if daily.empty:
                continue
            daily = daily.rename(
                columns={
                    "trade_date": "date",
                    "vol": "volume",
                    "pct_chg": "change_pct",
                }
            )
            daily["date"] = pd.to_datetime(daily["date"], errors="coerce")
            daily["symbol"] = daily["ts_code"].astype(str).str.upper()
            for col in ["open", "high", "low", "close", "volume", "amount"]:
                if col in daily.columns:
                    daily[col] = pd.to_numeric(daily[col], errors="coerce")
            # Match the units returned by the existing data-source contract.
            daily["volume"] = daily["volume"] * 100
            daily["amount"] = daily["amount"] * 1000
            daily["adjust"] = "none"
            chunks.append(daily)
            self._loaded_dates += 1
            if position == 1 or position == len(dates) or position % 25 == 0:
                logger.info(
                    "Tushare batch history: %d/%d trade days",
                    position,
                    len(dates),
                )

        if not chunks:
            message = "Tushare daily batch returned no rows for requested pool"
            raise RuntimeError(message)
        merged = pd.concat(chunks, ignore_index=True)
        merged = merged.dropna(subset=["symbol", "date"])
        merged = merged.sort_values(["symbol", "date"])
        merged = merged.drop_duplicates(subset=["symbol", "date"], keep="last")
        for symbol, group in merged.groupby("symbol", sort=False):
            frame = group.copy()
            frame.index = pd.DatetimeIndex(frame["date"])
            self._frames[str(symbol).upper()] = frame.sort_index()
        self._loaded_rows = len(merged)
        self._load_index_frames(pro, start=start, end=end)

    def _load_index_frames(
        self, pro: Any, *, start: pd.Timestamp, end: pd.Timestamp
    ) -> None:
        """Load the broad-index series used by timing signals in one call each."""
        for index_code in ("000300.SH", "000852.SH", "399303.SZ"):
            try:
                frame = pro.index_daily(
                    ts_code=index_code,
                    start_date=start.strftime("%Y%m%d"),
                    end_date=end.strftime("%Y%m%d"),
                )
            except Exception as exc:
                logger.warning("Tushare index batch failed for %s: %s", index_code, exc)
                continue
            if frame is None or frame.empty:
                continue
            frame = frame.rename(
                columns={"trade_date": "date", "vol": "volume", "pct_chg": "change_pct"}
            )
            frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
            frame = frame.dropna(subset=["date"]).sort_values("date")
            for col in ["open", "high", "low", "close", "volume", "amount"]:
                if col in frame.columns:
                    frame[col] = pd.to_numeric(frame[col], errors="coerce")
            if "volume" in frame.columns:
                frame["volume"] = frame["volume"] * 100
            if "amount" in frame.columns:
                frame["amount"] = frame["amount"] * 1000
            frame["symbol"] = index_code
            frame["adjust"] = "none"
            frame.index = pd.DatetimeIndex(frame["date"])
            self._index_frames[index_code] = frame

    def get_stock_daily(
        self,
        symbol: str | list[str],
        start_date: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
        adjust: str = "qfq",
    ) -> pd.DataFrame | dict[str, pd.DataFrame]:
        symbols = [symbol] if isinstance(symbol, str) else symbol
        result: dict[str, pd.DataFrame] = {}
        for item in symbols:
            frame = self._frames.get(str(item).upper(), pd.DataFrame()).copy()
            if frame.empty:
                result[str(item)] = frame
                continue
            if start_date:
                frame = frame.loc[frame.index >= pd.Timestamp(start_date)]
            if end_date:
                frame = frame.loc[frame.index <= pd.Timestamp(end_date)]
            if count is not None:
                frame = frame.tail(int(count))
            result[str(item)] = frame
        return result if not isinstance(symbol, str) else result[str(symbol)]

    def get_index_daily(
        self,
        symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
    ) -> pd.DataFrame:
        """Serve preloaded broad-index data; unknown symbols fail closed."""
        code = str(symbol).upper()
        if code.isdigit():
            code = f"{code}.SH" if code.startswith("0") else f"{code}.SZ"
        frame = self._index_frames.get(code, pd.DataFrame()).copy()
        if frame.empty:
            return frame
        if start_date:
            frame = frame.loc[frame.index >= pd.Timestamp(start_date)]
        if end_date:
            frame = frame.loc[frame.index <= pd.Timestamp(end_date)]
        return frame.tail(int(count)) if count is not None else frame

    @property
    def batch_stats(self) -> dict[str, Any]:
        return {
            "loaded_dates": self._loaded_dates,
            "loaded_rows": self._loaded_rows,
            "loaded_symbols": len(self._frames),
            "loaded_indices": len(self._index_frames),
            "failed_dates": self._failed_dates,
        }


class BatchSignalScanner:
    """并发运行一组已注册信号，并保留失败诊断。"""

    def __init__(
        self,
        signal_names: list[str],
        *,
        data_source: Any | None = None,
        max_workers: int = 16,
    ) -> None:
        base = data_source or DataSourceContext.get_data_source()
        self.data_source = MemoizingDataSource(base)
        self.max_workers = max(1, max_workers)
        self.signals: dict[str, SignalBase] = {}
        self.initialization_failures: list[SignalFailure] = []
        self._market_frames: dict[str, pd.DataFrame] = {}
        self._market_failures: dict[str, SignalFailure] = {}

        for name in dict.fromkeys(signal_names):
            started = time.perf_counter()
            try:
                cls = SignalRegistry.get(name)
                self.signals[name] = cls(data_source=self.data_source)
            except Exception as exc:
                self.initialization_failures.append(
                    SignalFailure(
                        symbol="*",
                        signal_name=name,
                        error_type=type(exc).__name__,
                        message=str(exc)[:500],
                        elapsed_ms=int((time.perf_counter() - started) * 1000),
                    )
                )

    def scan(
        self,
        symbols: list[str],
        *,
        end_date: str | None = None,
        recent_days: int | None = 5,
        min_strength: float = 0.0,
    ) -> dict[str, SymbolScan]:
        """扫描 symbols，返回 symbol → 结果。

        ``recent_days`` 只过滤输出事件，不改变信号计算所需的历史数据窗口。
        ``None`` 表示保留信号实现返回的全部事件。
        """
        unique_symbols = list(dict.fromkeys(s for s in symbols if s))
        if not unique_symbols:
            return {}

        self._prepare_market_signals(end_date=end_date)

        workers = min(self.max_workers, len(unique_symbols))
        out: dict[str, SymbolScan] = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    self._scan_symbol,
                    symbol,
                    end_date,
                    recent_days,
                    min_strength,
                ): symbol
                for symbol in unique_symbols
            }
            for future in as_completed(futures):
                symbol = futures[future]
                try:
                    out[symbol] = future.result()
                except Exception as exc:
                    logger.exception("Batch scan crashed for %s", symbol)
                    out[symbol] = SymbolScan(
                        symbol=symbol,
                        failures=[
                            SignalFailure(
                                symbol=symbol,
                                signal_name="*",
                                error_type=type(exc).__name__,
                                message=str(exc)[:500],
                                elapsed_ms=0,
                            )
                        ],
                    )
        return {symbol: out[symbol] for symbol in unique_symbols if symbol in out}

    def _prepare_market_signals(self, *, end_date: str | None) -> None:
        """Evaluate market-scoped signals once for the whole batch."""
        self._market_frames.clear()
        self._market_failures.clear()
        for name in self.signals:
            if name not in _MARKET_SCOPED_SIGNALS:
                continue
            started = time.perf_counter()
            try:
                frame = self.signals[name].detect(symbol="", end_date=end_date)
                if frame is not None and not frame.empty:
                    self._market_frames[name] = frame
            except Exception as exc:
                self._market_failures[name] = SignalFailure(
                    symbol="*",
                    signal_name=name,
                    error_type=type(exc).__name__,
                    message=str(exc)[:500],
                    elapsed_ms=int((time.perf_counter() - started) * 1000),
                )

    def _scan_symbol(  # noqa: C901, PLR0912
        self,
        symbol: str,
        end_date: str | None,
        recent_days: int | None,
        min_strength: float,
    ) -> SymbolScan:
        started = time.perf_counter()
        results: list[SignalResult] = []
        failures: list[SignalFailure] = []

        for name, signal in self.signals.items():
            sig_started = time.perf_counter()
            try:
                if name in self._market_failures:
                    failure = self._market_failures[name]
                    failures.append(
                        SignalFailure(
                            symbol=symbol,
                            signal_name=failure.signal_name,
                            error_type=failure.error_type,
                            message=failure.message,
                            elapsed_ms=failure.elapsed_ms,
                        )
                    )
                    continue
                frame = self._market_frames.get(name)
                if frame is None:
                    frame = signal.detect(symbol=symbol, end_date=end_date)
                if frame is None or frame.empty:
                    continue
                if not isinstance(frame, pd.DataFrame):
                    message = f"expected DataFrame, got {type(frame).__name__}"
                    raise TypeError(message)  # noqa: TRY301
                if "date" not in frame.columns:
                    frame = frame.reset_index().rename(columns={"index": "date"})
                if "date" not in frame.columns:
                    message = "signal output has no date column"
                    raise ValueError(message)  # noqa: TRY301

                dates = pd.to_datetime(frame["date"], errors="coerce")
                valid_dates = dates.dropna()
                if valid_dates.empty:
                    continue
                reference = (
                    pd.Timestamp(end_date)
                    if end_date is not None
                    else valid_dates.max()
                )
                cutoff = (
                    reference - pd.Timedelta(days=recent_days)
                    if recent_days is not None
                    else None
                )

                for position, (_, row) in enumerate(frame.iterrows()):
                    # Signal implementations may return duplicate/non-unique
                    # indexes.  Positional lookup avoids ``dates.loc``
                    # returning a Series for duplicate labels.
                    event_date = dates.iloc[position]
                    if pd.isna(event_date):
                        continue
                    if event_date > reference:
                        continue
                    if cutoff is not None and event_date < cutoff:
                        continue
                    direction = str(row.get("direction", "hold"))
                    try:
                        strength = float(row.get("strength", 0.0) or 0.0)
                    except (TypeError, ValueError):
                        strength = 0.0
                    if strength < min_strength:
                        continue
                    metadata = row.get("metadata", {})
                    results.append(
                        SignalResult(
                            symbol=symbol,
                            signal_name=name,
                            signal_type=str(row.get("type", "")),
                            direction=direction,
                            strength=max(0.0, min(1.0, strength)),
                            date=event_date,
                            metadata=metadata if isinstance(metadata, dict) else {},
                        )
                    )
            except Exception as exc:
                failures.append(
                    SignalFailure(
                        symbol=symbol,
                        signal_name=name,
                        error_type=type(exc).__name__,
                        message=str(exc)[:500],
                        elapsed_ms=int((time.perf_counter() - sig_started) * 1000),
                    )
                )

        results.sort(
            key=lambda item: (
                pd.Timestamp(item.date),
                item.strength,
                item.signal_name,
            ),
            reverse=True,
        )
        return SymbolScan(
            symbol=symbol,
            results=results,
            failures=failures,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        )


__all__ = [
    "BatchSignalScanner",
    "MemoizingDataSource",
    "RateLimitedDataSource",
    "SignalFailure",
    "SymbolScan",
    "TushareBatchDataSource",
]
