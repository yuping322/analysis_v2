"""生产级编排：在 `download_and_write` 的最小契约上加增量跳过/并发/重试。

不变量（与 engine.py 共享，见 test_engine_invariants.py）：本文件不得出现
任何具体表名或源名——增量跳过依赖的交易日历数据由调用方传入
（`trading_days` 参数），不在这里读某张具体的日历表。

`download_and_write`（engine.py）本身保持不变——它是已经被
test_domain_dispatch.py 等测试锁定的最小契约，这里只是在它外面包一层，
不重新实现 fetch/write 逻辑。

**曾经的已知限制，P6-A1（2026-08-07）已解决**：`should_skip` 默认只按
"这个分区值是否存在任何数据"判断，对"一个分区由多次调用分别写入多个
维度"的表（如某张行情表的多种复权维度分别取数分别写进
同一个 date 分区，见 data/domains/ 具体表的 fetch_* 覆盖实现）
会在只有一个维度到位时就误判为"已完整"而跳过，永久漏掉另外两个维度。
`incremental.py::should_skip`/`incremental_range` 新增了 `is_complete`
可插拔完整性判断参数（不传时保持原来的默认行为，不影响其余 92 张只有
一次 fetch+write、本来就不存在这个问题的表），本文件的
`download_and_write_managed` 透传这个参数给调用方——调用方（CLI/domain
装配层）对已知的多维度表显式传入真正的完整性判断，其余表不传，用默认
即可。不再需要"这类表暂时不要接这个包装函数"的规避。
"""

from __future__ import annotations

import dataclasses
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TYPE_CHECKING, TypeVar

from .engine import download_and_write
from .incremental import incremental_range, should_skip
from .retry import is_environment_error, is_retryable

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ..core.store.manager import StoreManager
    from ..schemas.base import TableDef
    from .context import FetchContext
    from .source import DownloadSource

    _IsComplete = Callable[[StoreManager, TableDef, str], bool]

logger = logging.getLogger(__name__)

_T = TypeVar("_T")


def _call_with_retry(fn: Callable[[], _T], max_retries: int, label: str) -> _T:
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as e:  # noqa: PERF203
            last_exc = e
            if is_environment_error(e):
                logger.exception(
                    "%s failed with an environment/quota error, not retrying "
                    "(需要人工介入：换固定出口 IP 的环境，或检查 token 权限档位/日配额)",
                    label,
                )
                break
            if is_retryable(e) and attempt < max_retries:
                delay = 1.0 + attempt
                logger.debug(
                    "%s failed (attempt %d/%d), retrying in %.1fs: %s",
                    label,
                    attempt + 1,
                    max_retries + 1,
                    delay,
                    e,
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
    is_complete: _IsComplete | None = None,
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
        is_complete: 可选的分区完整性判断（见 `incremental.py` 模块
            docstring），不传时退化为"该分区有任意文件即完整"；只有
            这类一个分区由多次调用分别写入多个维度的表才需要显式传

    某一批在重试耗尽后仍失败：记录警告、跳过这一批，不让其它已成功批次的
    结果作废——同旧 `_fetch_and_store` 的"部分 symbol 失败不影响整体"语义。
    全部批次都失败时才向上抛最后一个异常。
    """
    if should_skip(
        manager,
        td,
        ctx,
        force=force,
        trading_days=trading_days,
        is_complete=is_complete,
    ):
        logger.info("table=%s: 范围内数据已完整，跳过", td.name)
        return 0

    start, end = incremental_range(
        manager,
        td,
        ctx,
        force=force,
        trading_days=trading_days,
        is_complete=is_complete,
    )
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
                written = future.result()
                # 不能直接累加 download_and_write 的返回值：那是"这次写完后
                # 该分区的总行数"（write_table -> manager.upsert_write 的既有
                # 语义），多批并发写同一个分区值时会重复计入已经在里面的行。
                # 用批大小近似"成功处理的 symbol 数"——大部分表一个 symbol
                # 一天一行，分钟级等高频表这个数字会低估，是已知的近似
                # （只影响这里打印的统计，不影响实际写入的数据本身）。
                #
                # 2026-08-11 修复：上面这条近似原来无条件执行——一批全部
                # 拉到空数据（write_table 对空 DataFrame 返回 0，不抛异常，
                # 走的是这条 try 分支而不是下面的 except）时，也会把整批
                # symbol 数计入 total，造成"这批 symbol 全部没数据"被上报成
                # "成功写入 N 行"，而磁盘上实际什么都没写（真实事故：某张
                # 表一个 17 symbol 的批次全部返回空 DataFrame，日志却打印
                # "写入行数: 17"）。只有这批确实写出过至少一行时才计入批
                # 大小，真正的 0 行批次不再虚报为成功。
                if written > 0:
                    total += len(batch)
            except Exception as e:
                failures.append(e)
                logger.warning(
                    "table=%s: 一批（%d 个 symbol）重试耗尽后仍失败: %s",
                    td.name,
                    len(batch),
                    e,
                )
    if failures and len(failures) == len(batches):
        raise failures[0]
    return total
