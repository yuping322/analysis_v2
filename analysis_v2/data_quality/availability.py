"""唯一的数据源可用性检测实现（PR-2）。"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass
class SourceStatus:
    available: bool
    error: str | None
    elapsed: float
    #: 仅 fetch_test=True 时填充：真实取数是否成功。
    fetch_pass: bool | None = None


def _check_one_is_available(name: str, timeout: float) -> tuple[str, SourceStatus]:
    """`is_available()` 探活——轻量，不实际取数。"""
    from .sources import create_source

    t0 = time.monotonic()
    ds_holder: list[Any] = [None]
    err_holder: list[str | None] = [None]
    create_done = threading.Event()

    def _create() -> None:
        try:
            ds_holder[0] = create_source(name)
        except Exception as e:
            err_holder[0] = str(e)
        create_done.set()

    t = threading.Thread(target=_create, daemon=True)
    t.start()
    t.join(timeout=timeout)

    if not create_done.is_set():
        return name, SourceStatus(
            available=False,
            error=f"timeout ({timeout}s)",
            elapsed=round(time.monotonic() - t0, 2),
        )
    if err_holder[0]:
        return name, SourceStatus(
            available=False,
            error=err_holder[0],
            elapsed=round(time.monotonic() - t0, 2),
        )

    ds = ds_holder[0]
    ok_holder: list[bool] = [False]
    call_err_holder: list[str | None] = [None]
    call_done = threading.Event()

    def _call() -> None:
        try:
            ok_holder[0] = bool(ds.is_available())
        except Exception as exc:
            ok_holder[0] = False
            call_err_holder[0] = f"is_available() error: {exc}"
        call_done.set()

    call_t = threading.Thread(target=_call, daemon=True)
    call_t.start()
    call_t.join(timeout=timeout)

    ok = ok_holder[0]
    err = call_err_holder[0]
    if not call_done.is_set():
        ok = False
        err = f"is_available() timeout ({timeout}s)"
    return name, SourceStatus(
        available=ok, error=err, elapsed=round(time.monotonic() - t0, 2)
    )


def _check_one_fetch_test(name: str, timeout: float) -> tuple[str, SourceStatus]:
    """真实取数测试——对 stock_daily 拉最近区间数据，拉到才算真可用。"""
    from .comparator import ALL_CONFIGS
    from .sources import fetch_from_sources

    t0 = time.monotonic()
    config = ALL_CONFIGS["stock_daily"]()
    now_utc = datetime.now(timezone.utc)
    end = now_utc.strftime("%Y-%m-%d")
    start = (now_utc - timedelta(days=14)).strftime("%Y-%m-%d")
    per_timeout = max(1, int(timeout))
    try:
        results = fetch_from_sources(
            [name],
            config.method,
            "000001.SZ",
            start_date=start,
            end_date=end,
            count=1,
            per_source_timeout=per_timeout,
            timeout=per_timeout + 5,
        )
        elapsed = time.monotonic() - t0
        fr = results.get(name)
        if fr is not None and fr.data is not None and not fr.data.empty:
            return name, SourceStatus(
                available=True, error=None, elapsed=round(elapsed, 3), fetch_pass=True
            )
        err = fr.error if fr is not None else "no result"
        return name, SourceStatus(
            available=False, error=err, elapsed=round(elapsed, 3), fetch_pass=False
        )
    except Exception as e:
        elapsed = time.monotonic() - t0
        return name, SourceStatus(
            available=False,
            error=str(e),
            elapsed=round(elapsed, 3),
            fetch_pass=False,
        )


def check_sources(
    sources: list[str] | None = None,
    *,
    per_source_timeout: float = 30.0,
    max_workers: int = 4,
    timeout: float | None = None,
    fetch_test: bool = False,
) -> dict[str, SourceStatus]:
    """检测数据源可用性——唯一实现。"""
    from .sources import available_sources

    resolved = sources if sources is not None else available_sources()
    if not resolved:
        return {}

    check_fn: Callable[[str, float], tuple[str, SourceStatus]] = (
        _check_one_fetch_test if fetch_test else _check_one_is_available
    )

    results: dict[str, SourceStatus] = {}
    worker_count = max(1, min(max_workers, len(resolved)))
    pool = ThreadPoolExecutor(max_workers=worker_count)
    timed_out = False
    try:
        fut_map = {pool.submit(check_fn, s, per_source_timeout): s for s in resolved}
        try:
            iterator = (
                as_completed(fut_map, timeout=timeout)
                if timeout is not None
                else as_completed(fut_map)
            )
            for fut in iterator:
                name = fut_map[fut]
                try:
                    _, status = fut.result()
                    results[name] = status
                except Exception as e:
                    results[name] = SourceStatus(
                        available=False,
                        error=f"executor error: {e}",
                        elapsed=0.0,
                        fetch_pass=False if fetch_test else None,
                    )
        except TimeoutError:
            timed_out = True
            for fut in fut_map:
                if not fut.done():
                    fut.cancel()
    finally:
        pool.shutdown(wait=not timed_out, cancel_futures=timed_out)

    for s in resolved:
        if s not in results:
            results[s] = SourceStatus(
                available=False,
                error="timeout or skipped",
                elapsed=0.0,
                fetch_pass=False if fetch_test else None,
            )

    return dict(sorted(results.items()))
