"""Data source availability check — test each source's is_available().

Usage:
    result = check_availability()
    print(to_table(result))
"""

from __future__ import annotations

from .availability import check_sources
from .source_registry import registry as source_registry


def check_availability(
    sources: list[str] | None = None,
    per_source_timeout: float = 30.0,
    max_workers: int = 4,
) -> dict[str, dict]:
    """Check each data source's availability by calling is_available().

    薄包装 `availability.check_sources`（PR-2）——此前这里自己扫
    `analysis_v2.data.{name}_adapter` 找 adapter 类，不知道
    `_new_stack_shim.py` 的存在，旧栈 adapter 退役后会把实际可用的
    akshare/tushare 误报成不可用。改走 `sources.create_source`（经 shim
    能正确发现）后修复了这个问题——`data qa availability` 的输出会随之
    改变，见 docs/plans/data_quality_refactor_plan_20260805.md
    "实际执行记录" §3。

    默认源列表仍是 `source_registry.SOURCES` 的全量登记（含 mootdx 这种
    没有实现的），不是 `available_sources()`——后者会让 mootdx 从报告里
    直接消失，丢失"这是个已知但未接线的源"这条信息。

    Args:
        sources: Source names to check. None = all registered sources.
        per_source_timeout: Per-source timeout in seconds.
        max_workers: Max parallel checks.

    Returns:
        {source_name: {available: bool, error: str | None, elapsed: float}}
    """
    if sources is None:
        sources = sorted(source_registry.SOURCES.keys())

    statuses = check_sources(
        sources,
        per_source_timeout=per_source_timeout,
        max_workers=max_workers,
        fetch_test=False,
    )
    return {
        name: {"available": s.available, "error": s.error, "elapsed": s.elapsed}
        for name, s in statuses.items()
    }


def _fmt(available: bool) -> str:
    return "OK" if available else "✗"


def to_table(results: dict[str, dict]) -> str:
    """Render availability results as a text table."""
    lines: list[str] = []
    p = lines.append

    p("Data source availability check")
    p("")
    ok_count = sum(1 for info in results.values() if info["available"])

    p(f"{'Source':<20} {'Available':<12} {'Elapsed':<10} Note")
    p(f"{'------':<20} {'---------':<12} {'-------':<10} ----")
    for name, info in results.items():
        avail = info["available"]
        err = info.get("error") or ""
        p(f"{name:<20} {_fmt(avail):<12} {info.get('elapsed', 0):<8.1f}s  {err}")
    p("")
    total = len(results)
    p(f"Summary: {ok_count}/{total} available")
    return "\n".join(lines)
