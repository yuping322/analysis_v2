"""Source registry and parallel data fetcher."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, TimeoutError, as_completed
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


def _list_available_adapters() -> dict[str, Callable[[], Any]]:
    registry: dict[str, Callable[[], Any]] = {}

    try:
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        registry["akshare"] = lambda: AKShareDataSource()
    except Exception as e:
        logger.debug("akshare not available: %s", e)

    try:
        from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource

        registry["eastmoney"] = lambda: EastMoneyDataSource()
    except Exception as e:
        logger.debug("eastmoney not available: %s", e)

    try:
        from analysis_v2.data.baostock_adapter import BaoStockDataSource

        registry["baostock"] = lambda: BaoStockDataSource()
    except Exception as e:
        logger.debug("baostock not available: %s", e)

    try:
        from analysis_v2.data.tushare_adapter import TushareDataSource

        registry["tushare"] = lambda: TushareDataSource()
    except Exception as e:
        logger.debug("tushare not available: %s", e)

    try:
        from analysis_v2.data.lixinger_adapter import LixingerDataSource

        registry["lixinger"] = lambda: LixingerDataSource()
    except Exception as e:
        logger.debug("lixinger not available: %s", e)

    try:
        from analysis_v2.data.efinance_adapter import EFinanceDataSource

        registry["efinance"] = lambda: EFinanceDataSource()
    except Exception as e:
        logger.debug("efinance not available: %s", e)

    return registry


_ADAPTER_CACHE: dict[str, Callable[[], Any]] | None = None


def available_sources() -> list[str]:
    global _ADAPTER_CACHE
    if _ADAPTER_CACHE is None:
        _ADAPTER_CACHE = _list_available_adapters()
    return sorted(_ADAPTER_CACHE.keys())


def create_source(name: str):
    global _ADAPTER_CACHE
    if _ADAPTER_CACHE is None:
        _ADAPTER_CACHE = _list_available_adapters()
    constructor = _ADAPTER_CACHE.get(name)
    if constructor is None:
        raise ValueError(
            f"Unknown source '{name}'. Available: {', '.join(available_sources())}"
        )
    return constructor()


class FetchResult:
    """Result from a single source fetch attempt."""

    __slots__ = ("data", "elapsed", "error", "source")

    def __init__(
        self,
        source: str,
        data: pd.DataFrame | None,
        error: str | None = None,
        elapsed: float = 0.0,
    ):
        self.source = source
        self.data = data
        self.error = error
        self.elapsed = elapsed


def fetch_from_sources(
    sources: list[str],
    method: str,
    *args,
    timeout: int = 60,
    per_source_timeout: int = 25,
    **kwargs,
) -> dict[str, FetchResult]:
    """Fetch data from multiple sources in parallel."""
    results: dict[str, FetchResult] = {}

    def _fetch_one(src_name: str) -> tuple[str, FetchResult]:
        t0 = time.monotonic()
        try:
            from concurrent.futures import ThreadPoolExecutor as InnerPool
            from concurrent.futures import TimeoutError as InnerTimeout

            def _init_and_call():
                try:
                    ds = create_source(src_name)
                    if not ds.is_available():
                        return None, f"Source '{src_name}' reports unavailable"
                    fn = getattr(ds, method, None)
                    if fn is None:
                        return None, f"Method '{method}' not implemented"
                    return fn(*args, **kwargs), None
                except NotImplementedError:
                    return None, "Not implemented"
                except ValueError as e:
                    err_str = str(e)
                    if (
                        "truth value" in err_str.lower()
                        or "ambiguous" in err_str.lower()
                    ):
                        return None, f"DataFrameTruthError: {e}"
                    return None, f"{type(e).__name__}: {e}"
                except Exception as e:
                    return None, f"{type(e).__name__}: {e}"

            inner = InnerPool(max_workers=1)
            inner_fut = inner.submit(_init_and_call)
            try:
                data, err_msg = inner_fut.result(timeout=per_source_timeout)
            except InnerTimeout:
                inner_fut.cancel()
                inner.shutdown(wait=False)
                elapsed = time.monotonic() - t0
                return src_name, FetchResult(
                    src_name, None, f"Timeout ({per_source_timeout}s)", elapsed
                )

            inner.shutdown(wait=False)
            elapsed = time.monotonic() - t0
            if err_msg:
                return src_name, FetchResult(src_name, None, err_msg, elapsed)
            if data is None or (isinstance(data, pd.DataFrame) and data.empty):
                return src_name, FetchResult(
                    src_name, data or pd.DataFrame(), "Empty result", elapsed
                )
            return src_name, FetchResult(src_name, data, elapsed=elapsed)
        except Exception as e:
            elapsed = time.monotonic() - t0
            return src_name, FetchResult(
                src_name, None, f"Internal: {type(e).__name__}: {e}", elapsed
            )

    max_workers = min(len(sources), 4)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        fut_map = {pool.submit(_fetch_one, s): s for s in sources}
        try:
            for fut in as_completed(fut_map, timeout=timeout):
                src_name = fut_map[fut]
                try:
                    _, result = fut.result()
                    results[src_name] = result
                except Exception as e:
                    results[src_name] = FetchResult(
                        src_name, None, f"Executor error: {e}"
                    )
            for fut in fut_map:
                if not fut.done():
                    fut.cancel()
        except TimeoutError:
            for fut in fut_map:
                if not fut.done():
                    fut.cancel()

    for s in sources:
        if s not in results:
            results[s] = FetchResult(s, None, "No result (timeout or skipped)")

    return results
