"""Source registry and parallel data fetcher."""

from __future__ import annotations

import importlib
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)


def _discover_adapters() -> list[tuple[str, str]]:
    """自动发现所有数据源适配器。

    Returns:
        List of (source_name, class_name) tuples
    """
    discovered: list[tuple[str, str]] = []

    try:
        import analysis_v2.data

        data_path = Path(analysis_v2.data.__file__).parent
    except (ImportError, TypeError):
        data_path = Path(__file__).resolve().parent.parent / "data"

    if not data_path.exists():
        logger.debug("data directory not found at %s", data_path)
        return discovered

    for item in data_path.iterdir():
        if not item.is_file() or not item.name.endswith("_adapter.py"):
            continue

        module_name = item.stem
        source_name = module_name.replace("_adapter", "").replace("_data", "")
        if source_name in {"mock", "data"}:
            continue

        try:
            module = importlib.import_module(f"analysis_v2.data.{module_name}")
            for attr_name in dir(module):
                if attr_name.endswith(("DataSource", "DataAdapter")):
                    cls = getattr(module, attr_name)
                    if isinstance(cls, type) and not attr_name.startswith("_"):
                        _source = attr_name.lower()
                        for suffix in ("datasource", "dataadapter"):
                            if _source.endswith(suffix):
                                _source = _source[: -len(suffix)]
                                break
                        _source = _source.replace("_cli", "")
                        discovered.append((_source, attr_name))
                        break
        except Exception as exc:
            logger.debug("Failed to inspect adapter module %s: %s", module_name, exc)

    return discovered


def _list_available_adapters() -> dict[str, Callable[[], Any]]:
    """动态发现并注册所有数据源适配器。"""
    registry: dict[str, Callable[[], Any]] = {}

    try:
        from ._new_stack_shim import build_new_stack_sources

        registry.update(build_new_stack_sources())
    except Exception as e:
        logger.debug("new-stack sources unavailable: %s", e)

    for source_name, class_name in _discover_adapters():
        try:
            module = importlib.import_module(f"analysis_v2.data.{source_name}_adapter")
            cls = getattr(module, class_name)
            registry[source_name] = lambda c=cls: c()
            logger.debug("Registered data source: %s", source_name)
        except Exception as e:
            logger.debug("%s not available: %s", source_name, e)

    return registry


_ADAPTER_CACHE_LOCK = threading.Lock()
_ADAPTER_CACHE_STATE: dict[str, dict[str, Callable[[], Any]] | None] = {"cache": None}


def _get_adapter_cache() -> dict[str, Callable[[], Any]]:
    cache = _ADAPTER_CACHE_STATE["cache"]
    if cache is None:
        with _ADAPTER_CACHE_LOCK:
            cache = _ADAPTER_CACHE_STATE["cache"]
            if cache is None:
                cache = _list_available_adapters()
                _ADAPTER_CACHE_STATE["cache"] = cache
    return cache


def available_sources() -> list[str]:
    return sorted(_get_adapter_cache().keys())


def get_token_env_var(source_name: str) -> str | None:
    """获取数据源的 token 环境变量名。"""
    return f"ANALYSIS_{source_name.upper()}_TOKEN"


def sources_requiring_token() -> set[str]:
    """返回需要 token 但尚未配置的数据源集合。"""
    known_token_sources = {"tushare"}
    missing_token = set()
    for src in available_sources():
        if src in known_token_sources:
            env_var = get_token_env_var(src)
            if env_var and not os.environ.get(env_var, "").strip():
                missing_token.add(src)
    return missing_token


def create_source(name: str):
    cache = _get_adapter_cache()
    constructor = cache.get(name)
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


def _call_source_method(
    src_name: str, method: str, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[Any, str | None]:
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
    except Exception as e:
        if isinstance(e, ValueError) and (
            "truth value" in str(e).lower() or "ambiguous" in str(e).lower()
        ):
            return None, f"DataFrameTruthError: {e}"
        return None, f"{type(e).__name__}: {e}"


def fetch_from_sources(
    sources: list[str],
    method: str,
    *args,
    timeout: int = 60,
    per_source_timeout: int = 25,
    **kwargs,
) -> dict[str, FetchResult]:
    """Fetch data from multiple sources in parallel."""
    if not sources:
        return {}

    results: dict[str, FetchResult] = {}

    def _fetch_one(src_name: str) -> tuple[str, FetchResult]:
        t0 = time.monotonic()
        try:
            result_holder: dict[str, tuple[Any, str | None]] = {}

            def _wrapper() -> None:
                result_holder["result"] = _call_source_method(
                    src_name, method, args, kwargs
                )

            t = threading.Thread(target=_wrapper, daemon=True)
            t.start()
            t.join(timeout=per_source_timeout)

            if t.is_alive():
                elapsed = time.monotonic() - t0
                return src_name, FetchResult(
                    src_name, None, f"Timeout ({per_source_timeout}s)", elapsed
                )

            elapsed = time.monotonic() - t0
            data, err_msg = result_holder.get("result", (None, "Unknown error"))
            if err_msg:
                return src_name, FetchResult(src_name, None, err_msg, elapsed)
            if data is None or (isinstance(data, pd.DataFrame) and data.empty):
                empty_df = pd.DataFrame() if data is None else data
                return src_name, FetchResult(
                    src_name, empty_df, "Empty result", elapsed
                )
            if not isinstance(data, pd.DataFrame):
                return src_name, FetchResult(
                    src_name,
                    None,
                    f"Unexpected return type: {type(data).__name__}",
                    elapsed,
                )
            return src_name, FetchResult(src_name, data, elapsed=elapsed)
        except Exception as e:
            elapsed = time.monotonic() - t0
            return src_name, FetchResult(
                src_name, None, f"Internal: {type(e).__name__}: {e}", elapsed
            )

    max_workers = min(len(sources), 4)
    pool = ThreadPoolExecutor(max_workers=max_workers)
    timed_out = False
    try:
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
        except TimeoutError:
            timed_out = True
            for fut in fut_map:
                if not fut.done():
                    fut.cancel()
    finally:
        pool.shutdown(wait=not timed_out, cancel_futures=timed_out)

    for s in sources:
        if s not in results:
            results[s] = FetchResult(s, None, "No result (timeout or skipped)")

    return results
