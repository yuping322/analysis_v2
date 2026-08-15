# 107 张表迁移清单

> 生成方式：一次性静态分析脚本（AST 扫描，未签入，见
> `docs/plans/data_v2_migration_plan_20260803.md` P0.2），产出
> `table_inventory.csv`。用途：驱动 P4 逐 domain 迁移时判断每张表的复杂度，
> 不是运行时依赖，过期后重新生成即可。

## 列说明

| 列 | 含义 |
|---|---|
| `table` / `domain` | 表名 / 所属 domain（= `schemas/contracts/<domain>.py`） |
| `provider_method` | `TableDef.provider_method`（`(none)` = 只能走自定义 handler） |
| `has_custom_fetch_handler` | `fetcher.py` 是否有 `@register_handler` 覆盖，True 的 67 张里 |
| `likely_local_compute` | handler 调用链里出现 `_compute_*`（本地计算，非远程下载） |
| `reads_other_table_as_dependency` | handler 调用链里出现 `self._manager.read(...)`，但不是本地计算，而是读别的表拿 symbol/主键列表再去远程请求（见下） |
| `sources_implementing` | 有哪些 `*_adapter.py` 非平凡实现了 `provider_method` 同名方法（AST 检查，排除纯 `raise NotImplementedError` 占位）。`mock` 是测试用 adapter，统计口径里刻意留着但不代表真实覆盖 |
| `storage_read_generic` | `storage.py::_manual_methods` 里没有这个方法名，即读取由 `_auto_generate_storage_readers()` 自动生成 |

## 三类需要人工确认的表

**本地计算（3 张）**：`limit_data`、`limit_up_pool`、`limit_down_pool`。
迁移到 `data_v2` 时用设计文档 §5 的 `source="stock_daily" + transform=...`，
不是远程下载。

**依赖查表后再远程请求（3 张）**：`concept_member`、`convert_bond_hist`、
`stock_daily`（复权类型探测）。这是一个第三种模式，设计文档目前没有专门命名——
不是本地计算，是"取数前先读本地另一张表决定请求范围"。P1 建 `mixin.py` 时
`fetch_*` 自定义编排需要覆盖这个模式，不能只有 `source="remote"` 和
`source="<上游表>"` 两档。

**provider_method 为空、只能走自定义 handler（3 张）**：`concept_sentiment`、
`industry_news_sentiment`、`news_raw`。

**AST 检查不出任何 adapter 实现（9 张）**：`balance_detailed`、
`cashflow_detailed`、`concept_sentiment`、`income_detailed`、
`index_daily_basic`、`industry_news_sentiment`、`news_raw`、
`stk_limit_price`、`stock_suspend`——与 `cli_commands/schema_cmds.py` 里
`SOURCELESS_TABLES` 部分重叠，迁移前需要确认这些表当前到底怎么写入
（可能走的是与 `provider_method` 不同名的方法，静态扫描按名字匹配会漏检）。

## 已知局限

这是启发式静态分析，不是可执行的运行时验证：
- 调用链深度限制在 3 层，更深的间接调用可能漏检
- `sources_implementing` 只按方法名匹配，`block_trade` 的 `provider_method`
  是 `get_block_deal` 而不是 `get_block_trade`——这类命名不对齐在 CSV 里能看到，
  但脚本本身不做归一化
- 不代表某个 adapter 的实现是否可用（是否会抛错、返回空、还是真实可用）
