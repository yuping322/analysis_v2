"""Schema 注册表完整性常驻测试（事件 1 universe 回归锁）。

背景：docs/reference/adapter_change_retrospective.md 事件 1 —— pipeline 引入
universe 路由时假设所有 schema 已标注 universe，但 commodity_futures_daily 缺失
导致期货用股票代码拉数（P0）。本测试把 docs/design/adapter_column_contract_plan_20260726.md
§5.3 的四项断言固化为 CI 常驻检查：

1. 每张表的 universe 在 get_symbols_for_universe 支持集合内（不触发静默 fallback）
2. partition_by 列在 schema 中
3. 无 provider_method 的表必须有 custom handler / custom_storage / 显式豁免

（原第 2 项"provider_method 至少在 5 个主 adapter 之一上实现"已于
2026-08-10 退役，见下方 TestProviderMethodIntegrity 处注释。）
"""

from __future__ import annotations

import pytest

from analysis_v2.schemas import TABLES
from analysis_v2.core.symbols import SUPPORTED_UNIVERSES

# 无 provider_method 但有合法带外写入路径的表（显式台账，新增需附理由）
# - news_raw: 由 analysis_v2/data/news/raw_collector.py 独立采集写入
NO_PROVIDER_ALLOWLIST = {"news_raw"}


class TestUniverseIntegrity:
    def test_all_tables_have_valid_universe(self) -> None:
        """事件 1 回归锁：universe 必须在支持集合内，否则静默 fallback 到 stocks。"""
        bad = [
            (name, t.universe)
            for name, t in TABLES.list_all().items()
            if t.universe not in SUPPORTED_UNIVERSES
        ]
        assert not bad, f"invalid universes: {bad}"

    def test_every_supported_universe_resolves(self) -> None:
        """每个被表引用的 universe 调用 get_symbols_for_universe 不抛异常。"""
        from analysis_v2.core.symbols import get_symbols_for_universe

        used = {t.universe for t in TABLES.list_all().values()}
        for universe in sorted(used):
            result = get_symbols_for_universe(universe)
            assert isinstance(result, list), f"{universe} -> {type(result)}"


# P6-B1（2026-08-07）：test_no_provider_tables_have_write_path 删除——
# 依赖 `data_download/fetcher.py::_table_handlers`（已删除）判断"无
# provider_method 的表是否有带外写入路径"，legacy fetcher 的 handler
# 登记表不再存在，这条检查失去了数据来源。新栈侧的等价覆盖度
# 追踪见 cli_commands/data.py::_v2_supported_tables()。
#
# 2026-08-10：TestProviderMethodIntegrity::
# test_provider_method_implemented_somewhere 同样删除——检查的是
# "provider_method 是否在 5 个主 adapter（tushare/akshare/baostock/
# eastmoney/efinance）之一上实现"，其中 tushare/akshare/eastmoney 三个
# 按用户指示直接删除，不迁移；只留 baostock/efinance 两个会让检查名不
# 副实（大部分 provider_method 现在实际由新栈 data/sources/ 提供，不在
# 这两个仅剩的旧 adapter 上），同样"失去了数据来源"，与上面 P6-B1 的
# 理由一致，一并退役。


class TestSchemaShape:
    def test_partition_col_in_schema(self) -> None:
        bad = [
            (name, t.partition_by)
            for name, t in TABLES.list_all().items()
            if t.partition_by and t.partition_by not in t.schema
        ]
        assert not bad, f"partition_by not in schema: {bad}"

    def test_schema_nonempty(self) -> None:
        bad = [name for name, t in TABLES.list_all().items() if not t.schema]
        assert not bad, f"empty schema: {bad}"
