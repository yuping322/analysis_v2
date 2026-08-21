"""PIT Provider 共享的底层存储访问 helper（T5）。

Provider 只读取已有表（`index_weight` / `stock_info` / `industry` /
`daily_basic`，见各 Provider 模块 docstring），不重新实现数据获取逻辑，
也不新建存储层——统一走 `StoreManager.read`（`core/store/manager.py`），
跟仓库其余数据读取路径共用同一份 Parquet/DuckDB 引擎。

关键约束（任务文档 §3.2）：所有 as-of 查询在各 Provider 里都做**精确
日期匹配**（`where={"date": d}` 或 `where={"fetch_date": d}`）——命中即
真实落过盘的快照，不命中直接判定"缺数据"并抛 `ProviderDataMissing`，
不做任何前向/后向填充或"取最近一条"兜底。
"""

from __future__ import annotations

from typing import Any, Protocol

import pandas as pd


class ReadableStore(Protocol):
    """Provider 对底层存储的最小需求——`StoreManager.read` 的形状。

    用 `Protocol` 而不是直接依赖 `StoreManager` 类型，方便测试注入只实现
    `read()` 的轻量假对象（不需要真实构造 TableRegistry/parquet 目录）。
    """

    def read(
        self,
        table: str,
        where: dict[str, Any] | None = None,
        columns: list[str] | None = None,
        order_by: list[str] | None = None,
        limit: int | None = None,
        partition_value: str | None = None,
    ) -> pd.DataFrame: ...


def default_store() -> ReadableStore:
    """生产环境默认存储：`data/production.py::build_production_view()` 的
    `.manager`（真实 `data_cache/market_data`，全量 `TableDef` 注册表）。

    惰性 import：避免 Provider 模块顶层拖入整条 `domains/` 装配链
    （多数调用方——尤其是测试——只需要注入一个轻量假 store，不应该为此
    付出装配全部 domain mixin 的代价）。
    """
    from ..production import build_production_view

    return build_production_view().manager


def to_date_str(date: pd.Timestamp | str) -> str:
    """把日期归一化成 `StoreManager.read` 惯用的 "YYYY-MM-DD" 字符串。"""
    return pd.Timestamp(date).strftime("%Y-%m-%d")


__all__ = ["ReadableStore", "default_store", "to_date_str"]
