"""生产级编排：在 `download_and_write` 的最小契约上加增量跳过/并发/重试。

不变量（与 engine.py 共享，见 test_engine_invariants.py）：本文件不得出现
任何具体表名或源名——增量跳过依赖的交易日历数据由调用方传入
（`trading_days` 参数），不在这里读某张具体的日历表。

`download_and_write`（engine.py）本身保持不变——它是已经被
test_domain_dispatch.py 等测试锁定的最小契约，这里只是在它外面包一层，
不重新实现 fetch/write 逻辑。

**已知限制，故意不掩盖**：`should_skip` 只按"这个分区值是否存在任何数据"
判断（`manager.has_partition`），不知道某张表的一个分区里可能要求"多个
维度都齐全才算完整"这种语义（例如某张行情表的 domain 覆盖按多个复权维度
分别取数分别写，主键含维度列——只要其中一个维度成功落盘，这个分区就
"存在"了，但其它维度可能还缺，见 `data_v2/domains/market.py`）。对这类表，
`download_and_write_managed` 的增量跳过会在只有部分维度到位时就误判为
"已完整"而跳过。这类表暂时不要接这个包装函数（继续用裸的
`download_and_write`，每次都全量重新编排，不做增量判断），或者等
`should_skip` 支持按 domain 传入自定义完整性判断再接——不是"以后优化"，
是现在就不安全，接了会丢数据缺口，如实标注。
"""

from __future__ import annotations

import dataclasses
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TYPE_CHECKING, TypeVar

from .engine import download_and_write
from .incremental import incremental_range, should_skip
from .retry import is_retryable

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ..core.store.manager import StoreManager
    from ..schemas.base import TableDef
    from .context import FetchContext
    from .source import DownloadSource

logger = logging.getLogger(__name__)

_T = TypeVar("_T")


def _call_with_retry(fn: Callable[[], _T], max_retries: int, label: str) -> _T:
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as e:  # noqa: PERF203
            last_exc = e
            if is_retryable(e) and attempt < max_retries:
                delay = 1.0 + attempt
                logger.debug(
                    "%s failed (attempt %d/%d), retrying in %.1fs: %s",
                    label, attempt + 1, max_retries + 1, delay, e,
                )
                time.sleep(delay)
                continue
            break
    assert last_exc is not None  # noqa: S101 - loop always sets it before falling through
    raise last_exc


def download_and_write_managed(  # noqa: PLR0913
    td: TableDef,
    source: DownloadSource | None,
    manager: StoreManager,
    ctx: FetchContext,
    domains: Sequence[type] = (),
    *,
    force: bool = False,
    trading_days: set[str] | None = None,
    max_workers: int = 1,
    batch_size: int = 500,
    max_retries: int = 2,
) -> int:
    """`download_and_write` 的生产编排包装：增量跳过 + 按 symbol 分批并发 +
    瞬态错误重试。不改 `download_and_write` 本身，只是在调用它之前/之外做
    这三件事。

    Args:
        force: 跳过增量判断，强制全量重拉（同旧 fetcher.py::FetchContext.force）
        trading_days: 调用方预先读好的交易日集合（YYYY-MM-DD），用于增量
            缺口检测；不传时退化为工作日历（`pd.bdate_range`），跟旧代码
            "日历不可用时退化为工作日" 是同一条兜底路径
        max_workers: symbol 级并发线程数，<=1 时不建线程池，单线程顺序执行
        batch_size: 并发模式下每批 symbol 数量
        max_retries: 每批请求的瞬态错误重试次数（网络/限频；解析类错误不重试）

    某一批在重试耗尽后仍失败：记录警告、跳过这一批，不让其它已成功批次的
    结果作废——同旧 `_fetch_and_store` 的"部分 symbol 失败不影响整体"语义。
    全部批次都失败时才向上抛最后一个异常。
    """
    if should_skip(manager, td, ctx, force=force, trading_days=trading_days):
        logger.info("table=%s: 范围内数据已完整，跳过", td.name)
        return 0

    start, end = incremental_range(manager, td, ctx, force=force, trading_days=trading_days)
    if start is None and end is None:
        logger.info("table=%s: 已是最新，无需增量补数", td.name)
        return 0
    ctx = dataclasses.replace(ctx, start=start, end=end)

    symbols = list(ctx.symbols) if ctx.symbols else None
    if not symbols or max_workers <= 1 or len(symbols) <= 1:
        return _call_with_retry(
            lambda: download_and_write(td, source, manager, ctx, domains),
            max_retries,
            label=f"table={td.name}",
        )

    batches = [symbols[i : i + batch_size] for i in range(0, len(symbols), batch_size)]
    total = 0
    failures: list[Exception] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                _call_with_retry,
                lambda b=batch: download_and_write(
                    td, source, manager, dataclasses.replace(ctx, symbols=b), domains
                ),
                max_retries,
                f"table={td.name} batch_size={len(batch)}",
            ): batch
            for batch in batches
        }
        for future in as_completed(futures):
            batch = futures[future]
            try:
                future.result()
                # 不能直接累加 download_and_write 的返回值：那是"这次写完后
                # 该分区的总行数"（write_table -> manager.upsert_write 的既有
                # 语义），多批并发写同一个分区值时会重复计入已经在里面的行。
                # 用批大小近似"成功处理的 symbol 数"——大部分表一个 symbol
                # 一天一行，分钟级等高频表这个数字会低估，是已知的近似
                # （只影响这里打印的统计，不影响实际写入的数据本身）。
                total += len(batch)
            except Exception as e:
                failures.append(e)
                logger.warning(
                    "table=%s: 一批（%d 个 symbol）重试耗尽后仍失败: %s",
                    td.name, len(batch), e,
                )
    if failures and len(failures) == len(batches):
        raise failures[0]
    return total
