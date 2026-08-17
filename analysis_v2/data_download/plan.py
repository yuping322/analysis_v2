"""从 TableDef.sync 直接派生下载计划——不经过 AutoRegistry/Mixin 注册。

旧 `data_download/plans.py` 需要的同一份信息（plan -> 按 stage 排序的
tables/symbols/start/end/workers/force）现在只依赖 `TableDef` 本身，
`AutoRegistry._build_sync_plan_stages()` 的算法原样搬过来（未简化，同样的
"同一 (plan, stage) 被不一致复用即报错"校验），只是不再要求先把全部
Mixin 类体执行一遍才能拿到表清单。

见 docs/plans/data_v2_migration_plan_20260803.md P0.3 执行记录：这是
P0.3 verify 条款（"plans.py 不触发 adapter discovery"）在 data_download_v2
一侧的真正解法；旧 `data_download/plans.py` 仍然依赖 AutoRegistry，直到
P6 切换。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ..schemas.base import TableDef


class PlanConflictError(ValueError):
    """同一 (plan, stage) 被不一致的 SyncSpec 复用。"""


def build_sync_plan_stages(
    table_defs: Iterable[TableDef],
) -> dict[str, list[dict[str, Any]]]:
    raw: dict[str, dict[int, dict[str, Any]]] = {}
    for td in table_defs:
        for spec in td.sync:
            stage_map = raw.setdefault(spec.plan, {})
            existing = stage_map.get(spec.stage)
            fields = {
                "symbols": spec.symbols,
                "start_date": spec.start,
                "end_date": spec.end,
                "workers": spec.workers,
                "force": spec.force,
            }
            if existing is None:
                stage_map[spec.stage] = {"tables": [td.name], **fields}
            else:
                for key, value in fields.items():
                    if existing[key] != value:
                        msg = (
                            f"plan={spec.plan!r} stage={spec.stage} 被不一致地复用："
                            f"{key} 既有 {existing[key]!r} 又有 {value!r}（表 {td.name!r}）"
                        )
                        raise PlanConflictError(msg)
                existing["tables"].append(td.name)

    return {
        plan: [stage_map[k] for k in sorted(stage_map.keys())]
        for plan, stage_map in raw.items()
    }
