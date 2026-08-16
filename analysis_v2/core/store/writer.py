"""统一写入：transform → 按 TableDef.schema 落分区。

下载来的数据和本地计算的数据走同一条链——引擎不区分两者，只看
TableDef.source 决定输入从哪来（见 `data_download/engine.py`），
落盘逻辑完全一样。

2026-08-15 从 `data_download/writer.py` 下沉到 `core/store/`。这段代码
只碰 `StoreManager` 和 `TableDef`，跟"下载"没有任何关系，却因为住在
data_download 里，逼着 `data/` 侧的 live_cached 写穿路径
（`data/domains/market.py`、`data/mixin.py`）反向 import Layer 0 里
更靠后的 data_download——tach 判违规。搬到 core/store 后，data 与
data_download 都是正向依赖。

`analysis_v2.data_download.write_table` 这个公开名保持可用
（`data_download/__init__.py` 继续导出）。注意别和
`core/utils.py::write_table(df, path)` 搞混，那是另一个函数。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

    from ...schemas.base import TableDef
    from .manager import StoreManager


def write_table(manager: StoreManager, td: TableDef, raw: pd.DataFrame) -> int:
    """应用 `td.transform`（如有）后按 `td.partition_by` 落分区，返回写入行数。

    走 `upsert_write`（读已有分区 → 合并去重 → 写回），不是整分区覆盖的
    `write`——同一分区被多次调用（例如某张价格表按多个复权维度各写一次、
    或者分批下载同一天的不同 symbol）必须累加，不能后一次覆盖前一次。这是
    用真实数据验证一张多复权表的自定义取数编排时抓到的真实 bug，见
    docs/plans/data_v2_migration_plan_20260803.md P2 执行记录。
    """
    if raw is None or raw.empty:
        return 0
    df = td.transform(raw) if td.transform is not None else raw
    if df is None or df.empty:
        return 0
    # `fill_missing_ohlc_derived` 是 schemas 侧的**声明**，计算在这里做。
    # 2026-08-15 从 schemas 搬过来：原先它是一个写在
    # `schemas/contracts/market_data.py` 里的 transform 回调，内部 import
    # `core.store.normalize`，把 schemas 这个「零依赖契约层」拽成了依赖 core
    # （tach.toml 对该层的约束是 depends_on 必须永远为空）。
    if getattr(td, "fill_missing_ohlc_derived", False):
        from analysis_v2.core.store.normalize import (  # noqa: PLC0415
            compute_missing_derived_fields,
        )

        df = compute_missing_derived_fields(df)
        if df is None or df.empty:
            return 0
    if td.partition_by and td.partition_by in df.columns:
        total = 0
        for value, group in df.groupby(td.partition_by):
            total += manager.upsert_write(td.name, group, partition_value=str(value))
        return total
    return manager.upsert_write_meta(td.name, df)
