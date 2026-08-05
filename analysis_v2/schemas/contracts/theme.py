"""ThemeMixin 的 TableDef/OperationDef 契约（由 mixin_schema_unification 迁移生成）。"""

from __future__ import annotations

from analysis_v2.schemas.base import OperationDef, TableDef

TABLES = [
    # theme_meta/theme_stock 两张表都没有 data_v2 Source：旧
    # tushare_adapter.py::get_theme_list/get_theme_basket 实际调的是
    # ThemeLocalProvider（data/theme_provider.py），纯本地文件读取
    # （data_cache/themes/themes.parquet + 一份 JSON 定义），从未发起任何
    # 网络请求——挂在"tushare adapter"类体下面，但和 Tushare API 没有关系。
    # 包装成 Source 要么违反"Source 不读 data_cache"的硬约束，要么要编造
    # 网络数据，两条路都不对。这属于现有 TableDef.source（"remote" /
    # "<table>+transform"）两种模式都表达不了的第三种情况（本地文件输入），
    # 是否扩展设计需要架构层决定，不是单张表能决定的。见
    # tests/data_v2/test_theme_sources.py、
    # docs/plans/data_v2_migration_plan_20260803.md P4 执行记录。
    TableDef(
        name="theme_meta",
        schema={
            "name": "string",
            "description": "string",
            "keywords": "string",
            "source": "string",
        },
        primary_key=["name"],
        partition_by=None,
        route_category="industry",
        ttl_hours=720,
        storage_layer="meta",
        frequency="none",
        custom_storage=True,
        provider_method="get_theme_list",
        api_expose=False,
    ),
    TableDef(
        name="theme_stock",
        schema={"theme_name": "string", "symbol": "string", "weight": "float64"},
        primary_key=["theme_name", "symbol"],
        partition_by=None,
        route_category="industry",
        ttl_hours=720,
        storage_layer="meta",
        frequency="none",
        custom_storage=True,
        provider_method="get_theme_basket",
        api_expose=False,
    ),
]

OPERATIONS = [
    OperationDef(
        method="resolve_symbol_themes",
        route_category="industry",
        result_type="list",
        skip_cache=False,
        api_expose=False,
    ),
]
