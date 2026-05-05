from .base import CacheTable, TableRegistry, TABLES

from . import daily
from . import monthly
from . import quarterly
from . import event
from . import meta
from . import snapshot


def get_table_schema(name: str) -> CacheTable | None:
    return TABLES.get_or_none(name)


def list_tables() -> list[str]:
    return sorted(TABLES.list_all().keys())


def list_tables_by_frequency(freq: str) -> list[str]:
    return sorted(name for name, t in TABLES.list_all().items() if t.frequency == freq)


def list_tables_by_ttl(ttl_hours: int, op: str = ">") -> list[str]:
    results = []
    for name, t in TABLES.list_all().items():
        if op == ">" and t.ttl_hours > ttl_hours:
            results.append(name)
        elif op == "==" and t.ttl_hours == ttl_hours:
            results.append(name)
        elif op == "<" and t.ttl_hours < ttl_hours:
            results.append(name)
        elif op == ">=" and t.ttl_hours >= ttl_hours:
            results.append(name)
        elif op == "<=" and t.ttl_hours <= ttl_hours:
            results.append(name)
    return sorted(results)


def get_provider_method(table_name: str) -> str | None:
    """查询表对应的数据源方法名。

    返回 None 表示该表需要自定义 handler（逻辑复杂，非标准模式）。
    """
    schema = TABLES.get_or_none(table_name)
    if schema is None:
        return None
    return schema.provider_method
