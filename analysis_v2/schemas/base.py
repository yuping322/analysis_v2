from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd

# 本文件是零依赖层（不 import pandas/core），供 data/data_download/factors 等
# 多个上层直接引用；TableDef.result_type 因此用字符串枚举而非 pandas 类型本身。
# TableDef.transform 的类型注解只在 TYPE_CHECKING 下引用 pandas，运行时不触发导入。


@dataclass(frozen=True)
class CacheTable:
    name: str
    partition_by: str | None
    ttl_hours: int
    schema: dict[str, str]
    primary_key: list[str]
    priority: str = "P0"
    storage_layer: str = "daily"
    frequency: str = "daily"
    provider_method: str | None = None
    concurrent_fetch: bool = False
    fetch_workers: int = 8
    fetch_batch_size: int = 500
    storage_entity_col: str | None = "symbol"
    custom_storage: bool = False
    session_cache_enabled: bool = False
    session_cache_extra_where: str = ""
    universe: str = "stocks"
    flatten_enabled: bool = False
    flatten_max_lag: int = 0
    flatten_fields: list | None = None
    session_cache_flat_file: bool = False
    merge_enabled: bool = False


@dataclass(frozen=True)
class RetrySpec:
    max_retries: int
    backoff: float
    backoff_factor: float

    def as_dict(self) -> dict[str, float]:
        return {
            "max_retries": self.max_retries,
            "backoff": self.backoff,
            "backoff_factor": self.backoff_factor,
        }


@dataclass(frozen=True)
class SyncSpec:
    """一张表在某个同步计划里的一个 DownloadStage 片段。

    与 DownloadStage 字段一一对应（tables 由 registry 按 SyncSpec 分组聚合），
    保留 stage 序号是为了让同一 plan 内多个 SyncSpec 按 stage 合并成有序阶段。
    """

    plan: str
    stage: int
    symbols: str | None = "all"
    start: str | None = None
    end: str | None = None
    workers: int = 2
    force: bool = False


@dataclass(frozen=True)
class OperationDef:
    """不落表的方法契约（is_available、实时查询等）。"""

    method: str
    route_category: str | None = None
    result_type: str = "dataframe"  # dataframe | dict | list | datetime_index
    skip_cache: bool = True
    timeout: float | None = None
    retry: RetrySpec | None = None
    api_expose: bool = True  # 是否进入 data/__init__.py 的 _API_METHODS


@dataclass(frozen=True)
class TableDef:
    """嵌入在 Mixin 中的公共表契约，是 CacheTable 的超集。

    table_def_to_cache_table() 把其中与 CacheTable 重叠的字段原样搬过去；
    route_category/result_type/skip_cache/timeout/retry/provider_method/aliases
    这些字段专供 data/_registry.py 的 AutoRegistry 派生 router.py 的等价 dict。
    """

    name: str
    schema: dict[str, str]
    primary_key: list[str]
    partition_by: str | None = "date"
    sync: tuple[SyncSpec, ...] = ()
    route_category: str = ""

    ttl_hours: int = 0
    storage_layer: str = "daily"
    frequency: str = "daily"
    priority: str = "P0"

    concurrent_fetch: bool = False
    fetch_workers: int = 8
    fetch_batch_size: int = 500
    storage_entity_col: str | None = "symbol"
    custom_storage: bool = False
    session_cache_enabled: bool = False
    session_cache_extra_where: str = ""
    session_cache_flat_file: bool = False
    universe: str = "stocks"
    merge_enabled: bool = False

    flatten_enabled: bool = False
    flatten_max_lag: int = 0
    flatten_fields: list[str] | None = None
    flatten_key: str = ""  # schemas/__init__._FLATTEN_NAME_MAP 的替代；空则取 name

    result_type: str = "dataframe"  # dataframe | dict | list | datetime_index
    skip_cache: bool = False
    timeout: float | None = None
    retry: RetrySpec | None = None
    # ""(默认) = 自动推导 f"get_{name}" 作为 route method 和 CacheTable.provider_method；
    # 非空字符串 = 显式覆盖两者；
    # None = 该表没有可自动调用的 provider 方法（CacheTable.provider_method 强制为 None，
    #   只能走自定义 fetch handler）——但 route method 若在 Mixin 里另有同名方法定义，
    #   仍可被路由（例：industry_news_sentiment 无自动 handler，但 get_industry_news_sentiment
    #   作为实时查询方法仍可路由）。
    provider_method: str | None = ""
    aliases: tuple[str, ...] = ()  # 额外映射到同一张表的方法名
    api_expose: bool = True  # 是否进入 data/__init__.py 的 _API_METHODS

    # data_v2/data_download_v2 专用（见 docs/design/data_v2_and_data_download_v2_20260803.md
    # §5）；旧 AutoRegistry/CacheTable 路径不读取这两个字段。
    source: str = "remote"  # "remote" = 走 DownloadSource；否则是上游表名（本地计算/转换）
    transform: Callable[[pd.DataFrame], pd.DataFrame] | None = None


def resolve_route_method(td: TableDef) -> str:
    """路由用的方法名：始终能推导出一个名字（哪怕 provider_method 是 None 语义）。"""
    if td.provider_method:
        return td.provider_method
    return f"get_{td.name}"


def resolve_provider_method(td: TableDef) -> str | None:
    """喂给 CacheTable.provider_method 的方法名。

    provider_method is None 时显式返回 None（该表只能走自定义 fetch handler）。
    """
    if td.provider_method is None:
        return None
    return resolve_route_method(td)


def table_def_to_cache_table(td: TableDef, method: str | None) -> CacheTable:
    """把 TableDef 转换成与手写 CacheTable 完全等价的对象。

    method 由调用方传入（= td.provider_method 或自动推导值），
    因为 CacheTable.provider_method 语义是"实际使用的方法名"而不是"是否显式指定"。
    """
    return CacheTable(
        name=td.name,
        partition_by=td.partition_by,
        ttl_hours=td.ttl_hours,
        schema=td.schema,
        primary_key=td.primary_key,
        priority=td.priority,
        storage_layer=td.storage_layer,
        frequency=td.frequency,
        provider_method=method,
        concurrent_fetch=td.concurrent_fetch,
        fetch_workers=td.fetch_workers,
        fetch_batch_size=td.fetch_batch_size,
        storage_entity_col=td.storage_entity_col,
        custom_storage=td.custom_storage,
        session_cache_enabled=td.session_cache_enabled,
        session_cache_extra_where=td.session_cache_extra_where,
        universe=td.universe,
        flatten_enabled=td.flatten_enabled,
        flatten_max_lag=td.flatten_max_lag,
        flatten_fields=td.flatten_fields,
        session_cache_flat_file=td.session_cache_flat_file,
        merge_enabled=td.merge_enabled,
    )


class TableRegistry:
    def __init__(self):
        self._tables: dict[str, CacheTable] = {}

    def register(self, table: CacheTable):
        self._tables[table.name] = table

    def get(self, name: str) -> CacheTable:
        return self._tables[name]

    def get_or_none(self, name: str) -> CacheTable | None:
        return self._tables.get(name)

    def list_all(self) -> dict[str, CacheTable]:
        return dict(self._tables)

    def has(self, name: str) -> bool:
        return name in self._tables


TABLES = TableRegistry()
