"""增量跳过：判断一次下载请求是不是已经有数据了，不用重新拉。

逻辑照抄旧 `data_download/fetcher.py::_should_skip`/`_incremental_range`
（同一套"范围内全量缺口检查"语义，防止历史缺口被当成"已完成"永远不修
——见两个函数各自的 docstring），但只调用 `StoreManager` 已经暴露的
`list_partitions`/`has_partition`/`exists` 这几个通用方法，不重新实现
分区扫描。

交易日历：旧代码里有一个专门读日历数据源的私有方法，直接调用对应 adapter
拿到交易日集合。这里不能那么做——`data_download` 不认识任何具体表名
（见 `tests/data_download/test_engine_invariants.py`），"日历数据来自
哪张表"是调用方（domain/CLI）的知识，不是引擎的。改成调用方可选传入
`trading_days`（一个 YYYY-MM-DD 字符串集合，通常是调用方自己读了日历表
之后传进来的），不传时退化为 `pd.bdate_range`（跟旧代码"日历不可用时退化
为工作日"是同一条兜底路径，不是新行为）。

**`is_complete` 参数（P6-A1，2026-08-07 新增）**：补上模块顶部注释曾经
标注的"已知限制"——默认的完整性判断是`manager.has_partition`，只看"这个
分区值下有没有任意文件"，对"一个分区由多次调用分别写入多个维度"的表
（如某张行情表的多种复权维度分别取数分别写进同一个 date
分区，见 data/domains/ 具体表的 fetch_* 覆盖实现）会在只有一个
维度到位时就误判成"已完整"而跳过，永久漏掉另外两个维度。

`should_skip`/`incremental_range` 都新增可选的 `is_complete: Callable[
[StoreManager, TableDef, str], bool] | None` 参数——不传时保持原来的
"任意文件即完整"行为（99% 的表只有一次 fetch+write，本来就是完整的，
不需要动它们）；调用方对已知的多维度表显式
传入一个真正检查"该维度是否全部落盘"的判断函数。这个参数本身仍然是
通用的、跟具体表名无关的扩展点，不违反本文件"不认识任何具体表名"的
不变量——`test_engine_invariants.py::test_engine_contains_no_table_names`
锁定的是这一点，不是"不能有可插拔的完整性判断"。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..core.store.manager import StoreManager
    from ..schemas.base import TableDef
    from .context import FetchContext

    _IsComplete = Callable[[StoreManager, TableDef, str], bool]


def _default_is_complete(ctx: FetchContext) -> _IsComplete:
    """默认完整性判断。

    没有指定 symbols 时：沿用"该分区有任意文件即完整"（`has_partition`）。

    **指定了 symbols 时必须看这些 symbol 在不在**（2026-08-12 修）：
    按 symbol 分批跑是常规做法（全市场几千只分批下载、断点续传、补历史
    缺口）。原来无条件用"分区有没有文件"判断，第 1 批写完分区就非空了，
    第 2 批往后全部被整个跳过——每批都打印"写入 0 行"、退出码还是 0，
    实际数据从没拉过。这是静默丢数据，比多拉一次严重得多。

    代价是每个分区多读一列（只投影主键里的 symbol 列），换来的是分批
    下载不再丢数据；判断不出来时一律返回 False（宁可重拉，不可漏拉）。
    """
    wanted = {s for s in (ctx.symbols or []) if s}
    if not wanted:
        return lambda m, t, d: m.has_partition(t.name, d)

    def _check(manager: StoreManager, td: TableDef, day: str) -> bool:
        if not manager.has_partition(td.name, day):
            return False
        pk = td.primary_key or []
        pk_cols = [pk] if isinstance(pk, str) else list(pk)
        # 主键里除分区列之外的那一列就是"实体"维度（symbol / index_code /
        # concept_code / ts_code ...）。不写死列名，避免本文件沾上表知识。
        sym_col = next((c for c in pk_cols if c != td.partition_by), None)
        if sym_col is None:
            # 没有 symbol 维度的表，退化回原判据。
            return True
        try:
            got = manager.read(
                td.name,
                columns=[sym_col],
                where={td.partition_by: day},
                partition_value=day,
            )
        except Exception:
            return False
        if got is None or got.empty or sym_col not in got.columns:
            return False
        return wanted.issubset(set(got[sym_col].dropna().astype(str)))

    return _check


def expected_partition_set(
    ctx: FetchContext, trading_days: set[str] | None = None
) -> set[str]:
    """区间内预期应该存在的分区值集合（YYYY-MM-DD）。"""
    if ctx.start is None or ctx.end is None:
        return set()
    if trading_days:
        return {d for d in trading_days if ctx.start <= d <= ctx.end}
    import pandas as pd  # noqa: PLC0415

    expected = pd.bdate_range(ctx.start, ctx.end)
    return {d.strftime("%Y-%m-%d") for d in expected}


def should_skip(  # noqa: PLR0913
    manager: StoreManager,
    td: TableDef,
    ctx: FetchContext,
    *,
    force: bool = False,
    trading_days: set[str] | None = None,
    is_complete: _IsComplete | None = None,
) -> bool:
    """范围内所有预期分区都已存在 → 跳过；只要有一个缺口（含最新日缺失）
    → 不跳过，交给调用方重新拉（可能是全量重拉，也可能配合
    `incremental_range` 只拉缺的那一段）。

    `is_complete` 见模块 docstring——不传时退化为
    `manager.has_partition`（"该分区有任意文件"）。
    """
    if force or td.source != "remote":
        return False
    if not td.partition_by:
        return manager.exists(td.name)
    check: _IsComplete = is_complete or _default_is_complete(ctx)
    if ctx.start is not None and ctx.start == ctx.end:
        return check(manager, td, ctx.end) if ctx.end else False
    if ctx.start is None:
        return False
    expected = expected_partition_set(ctx, trading_days)
    if not expected:
        return False
    return all(check(manager, td, d) for d in expected)


def incremental_range(  # noqa: PLR0913
    manager: StoreManager,
    td: TableDef,
    ctx: FetchContext,
    *,
    force: bool = False,
    trading_days: set[str] | None = None,
    is_complete: _IsComplete | None = None,
) -> tuple[str | None, str | None]:
    """算出实际该请求的 [start, end]：历史连续无缺口时只拉 latest+1 之后的
    增量；历史有缺口时返回原始区间整段重拉修复（不是只补最新，防止把缺口
    当成"已完成"）。single-day / force / 无 start / 无 partition_by 原样
    返回，不做任何裁剪。

    `is_complete` 见模块 docstring——传入时 `latest_existing`（决定增量
    起点）只认"完整"的分区，不完整的最新分区会被当成缺口，连同它一起
    重新整段拉，不会因为"文件存在但维度不全"就把增量起点定在它之后，
    永久漏掉缺的那部分维度。
    """
    if force or not td.partition_by or ctx.start is None or ctx.start == ctx.end:
        return ctx.start, ctx.end
    raw_existing = set(manager.list_partitions(td.name))
    if not raw_existing:
        return ctx.start, ctx.end
    # 与 should_skip 用同一套判据：指定了 symbols 时，"分区存在"不等于
    # "这些 symbol 已经在里面"，否则分批下载时增量起点会被算到已写入的
    # 第一批那里，后面的批次整段被裁掉。
    check = is_complete or _default_is_complete(ctx)
    complete_existing = {d for d in raw_existing if check(manager, td, d)}
    if not complete_existing:
        return ctx.start, ctx.end
    latest_existing = max(complete_existing)
    expected_hist = {d for d in expected_partition_set(ctx, trading_days) if d <= latest_existing}
    if expected_hist and not expected_hist.issubset(complete_existing):
        return ctx.start, ctx.end
    import pandas as pd  # noqa: PLC0415

    next_day = (pd.Timestamp(latest_existing) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    incremental_start = max(ctx.start, next_day)
    if ctx.end is not None and incremental_start > ctx.end:
        return None, None
    return incremental_start, ctx.end
