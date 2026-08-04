"""统一写入：transform → 按 TableDef.schema 落分区。

下载来的数据和本地计算的数据走同一条链——引擎不区分两者，只看
TableDef.source 决定输入从哪来（见 engine.py），落盘逻辑完全一样。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

    from ..core.store.manager import StoreManager
    from ..schemas.base import TableDef


def write_table(manager: StoreManager, td: TableDef, raw: pd.DataFrame) -> int:
    """应用 `td.transform`（如有）后按 `td.partition_by` 落分区，返回写入行数。"""
    if raw is None or raw.empty:
        return 0
    df = td.transform(raw) if td.transform is not None else raw
    if df is None or df.empty:
        return 0
    if td.partition_by and td.partition_by in df.columns:
        total = 0
        for value, group in df.groupby(td.partition_by):
            manager.write(td.name, group, partition_value=str(value))
            total += len(group)
        return total
    manager.write(td.name, df, partition_value=None)
    return len(df)
