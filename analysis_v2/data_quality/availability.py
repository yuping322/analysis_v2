"""唯一的数据源可用性检测实现（PR-2）。

在此之前有两套独立实现：

- `source_check.check_availability`：自己扫 `analysis_v2.data.{name}_adapter`
  找 adapter 类，调 `is_available()`。**这套扫描逻辑不知道
  `_new_stack_shim.py` 的存在**——旧栈 adapter 于 2026-08-12 全部退役后，
  它对 akshare/tushare 一律报 "no adapter class found"，把实际可用的源
  误报成不可用（`sources.py::available_sources()` 经由 shim 能正确发现，
  两边不一致）。见 `_new_stack_shim.py` 模块 docstring 记录的同类事故。
- `scoring_rules.score_availability`：走 `sources.create_source` +
  `fetch_from_sources` 做真实取数测试（更贵，但天然感知 shim）。

统一到这里后两处的输出都会变化：`source_check`（因而 `data qa
availability`）会把此前误报的 akshare/tushare 改成如实报告——这是修 bug，
不是引入回归。见 docs/plans/data_quality_refactor_plan_20260805.md
"实际执行记录" §3。
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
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
    from .sources import create_source  # noqa: PLC0415

    t0 = time.monotonic()
    ds_holder: list[Any] = [None]
    err_holder: list[str | None] = [None]
    create_done = threading.Event()

    def _create() -> None:
        try:
            ds_holder[0] = create_source(name)
        except Exception as e:
            # 用 repr 而不是 str：异常消息可能是空串（`raise ValueError()`），
            # 那样下面 `err_holder[0] is not None` 判到了、报告里却是空的，
            # 排查时看到"不可用，无错误信息"。repr 至少给出异常类型。
            err_holder[0] = str(e) or repr(e)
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
    # `is not None` 而不是真值判断：见 _create 里的注释，空错误消息会让真值
    # 判断走空，接着拿 None 当 data source 去调 is_available()，报成
    # "不可用且无错误"。
    if err_holder[0] is not None:
        return name, SourceStatus(
            available=False,
            error=err_holder[0],
            elapsed=round(time.monotonic() - t0, 2),
        )

    ds = ds_holder[0]
    if ds is None:
        return name, SourceStatus(
            available=False,
            error=f"create_source({name!r}) 返回 None",
            elapsed=round(time.monotonic() - t0, 2),
        )
    ok_holder: list[bool] = [False]
    call_done = threading.Event()

    def _call() -> None:
        try:
            ok_holder[0] = bool(ds.is_available())
        except Exception:
            ok_holder[0] = False
        call_done.set()

    call_t = threading.Thread(target=_call, daemon=True)
    call_t.start()
    call_t.join(timeout=timeout)

    ok = ok_holder[0]
    err = None
    if not call_done.is_set():
        ok = False
        err = f"is_available() timeout ({timeout}s)"
    return name, SourceStatus(
        available=ok, error=err, elapsed=round(time.monotonic() - t0, 2)
    )


def _check_one_fetch_test(name: str, timeout: float) -> tuple[str, SourceStatus]:
    """真实取数测试——对 stock_daily 拉 1 条记录，拉到才算真可用。

    2026-08-17：`timeout` 以前叫 `_timeout` 且**从头到尾没用过**。
    `check_sources(per_source_timeout=5, fetch_test=True)` 里那个 5 完全不起
    作用，`fetch_from_sources` 用的是它自己的默认值（25s）——一个写在签名和
    文档里、就是不生效的参数。现在透传下去。
    """
    from .comparator import ALL_CONFIGS  # noqa: PLC0415
    from .sources import fetch_from_sources  # noqa: PLC0415

    t0 = time.monotonic()
    config = ALL_CONFIGS["stock_daily"]()
    end = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    try:
        results = fetch_from_sources(
            [name],
            config.method,
            "000001.SZ",
            end_date=end,
            count=1,
            per_source_timeout=int(timeout),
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
    """检测数据源可用性——唯一实现。

    Args:
        sources: 待检测的源。None 时用 `sources.available_sources()`
            （经 `_new_stack_shim` 能看到 akshare/tushare）。
        per_source_timeout: 单源超时秒数。
        max_workers: 并发数。
        timeout: 整批墙钟超时（秒）；None 表示不设整体上限，逐个等到
            `per_source_timeout`（匹配 source_check 原行为）。
        fetch_test: False（默认）= 只探活 `is_available()`；True = 真实
            取数测试（匹配 scoring_rules.score_availability 原行为）。
    """
    from .sources import available_sources  # noqa: PLC0415

    resolved = sources if sources is not None else available_sources()
    check_fn: Callable[[str, float], tuple[str, SourceStatus]] = (
        _check_one_fetch_test if fetch_test else _check_one_is_available
    )

    results: dict[str, SourceStatus] = {}
    # 2026-08-17：这里原来是 `with ThreadPoolExecutor(...) as pool:`。
    # `as_completed(timeout=...)` 超时后只是停止收结果，而 `with` 退出时会调
    # `shutdown(wait=True)`，仍然阻塞到所有线程跑完——那个 `timeout` 参数
    # 实际上限不住任何墙钟时间（`score_availability` 传的 timeout=25 形同虚设）。
    # 改成手动 shutdown(wait=False, cancel_futures=True)：超时就真的不等了。
    # 探活线程本身是 daemon，进程退出时不会被它们吊住。
    pool = ThreadPoolExecutor(max_workers=max_workers)
    try:
        fut_map = {pool.submit(check_fn, s, per_source_timeout): s for s in resolved}
        try:
            for fut in as_completed(fut_map, timeout=timeout):
                name = fut_map[fut]
                try:
                    _, status = fut.result()
                    results[name] = status
                except Exception as e:
                    results[name] = SourceStatus(
                        available=False, error=f"executor error: {e}", elapsed=0.0
                    )
        except TimeoutError:
            pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    for s in resolved:
        if s not in results:
            results[s] = SourceStatus(
                available=False, error="timeout or skipped", elapsed=0.0
            )

    return dict(sorted(results.items()))
