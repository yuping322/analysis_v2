# ADR-0014: OperationDef 与 domains 覆盖的边界

## 状态

2026-09-02 已实施

## 背景

`schemas/base.py::OperationDef` 的设计意图是"没有本地表意义、每次调用都
真实联网的方法"（如实时新闻、热度榜）。`data/domains/<domain>.py` 里的
`DomainMixin` 覆盖则是"某张本地表的默认三参读取形状不够用，需要自定义
读取编排"。两者语义不重叠，但 `View.__getattr__` 的查找顺序是
domains 覆盖 → `TableDef` 直配 → `provider_method` 兜底 → `OperationDef`
转发——domains 覆盖永远排在最前面。

2026-08 期间 `get_esg_rating` 曾被错误分进 `UnimplementedDataMixin` 的
"从未实现过"空壳类，而它实际上在 `NewStackLiveOperations` 里有真实的
网络实现、且契约层正确声明成了 `OperationDef`——但因为
`UnimplementedDataMixin` 的空壳覆盖排在查找顺序最前面，永远抢先命中，
调用方拿到的是静默的空结果，不是真实数据（见
`data/domains/unimplemented.py` 模块 docstring 的详细记录）。

2026-09-02 复核 `table_contract_dispatch_consolidation_20260902.md`
Step 1 时，系统性核实了全部 `OperationDef` 声明与全部 domains 覆盖的重名
情况，发现同型问题的另外 8 处存量（详见该设计文档 §3 B1、Step 1）：

| 方法 | domains 覆盖的真实行为 |
|---|---|
| `get_financial_batch` | 读 3 张 financial 表 |
| `get_industry_list` | 读 `industry` 表 |
| `get_stock_industry` | 读 `industry` 表 |
| `get_below_net_asset_stat` | 返回空 DataFrame（从未实现） |
| `get_peer_comparison` | 返回空 DataFrame（从未实现） |
| `get_limit_up_pool_detailed` | 抛 `NotImplementedError`（从未实现） |
| `get_index_implied_vol` | 返回空 DataFrame（从未实现） |
| `get_management_holdings` | 返回空 DataFrame（从未实现） |

其中 `get_index_implied_vol`（`factors/macro.py:321` 调用，经
`_make_derived` 不包 try）和 `get_management_holdings`
（`signals/events.py:498` 调用，包在 `try/except` 内）都有真实调用点：
若改走 `OperationDef`（走 `live_source.call()`），两者都会从"返回空
Series/DataFrame"变成抛 `ValueError`——`get_index_implied_vol` 会直接
破坏因子计算（该因子的 `detail` 明确承诺"数据源不可用时返回空 Series"）。

## 决策

**读本地表的方法不是 `OperationDef`；从未真正实现过的方法也不是
`OperationDef`。** 判据：

- 会不会发起真实网络请求？不会（读本地表/返回固定空值/抛错）→ 不是
  `OperationDef`。
- 删掉 domains 覆盖后，`OperationDef` 声明会不会改变现有调用点看到的
  行为？会（哪怕只是空结果 → 异常）→ 保留现状（domains 覆盖），不能
  为了"契约声明更规范"牺牲调用方已经依赖的行为。

上述 8 个方法的 `OperationDef` 声明已全部删除，domains 覆盖原样保留。
被删声明进入 `_API_METHODS` 需要的名字补进
`data/__init__.py::_ORPHAN_LEGACY_API_METHODS`（模块级 API 表面零变化，
见 `tests/data/test_api_surface_stable.py`）。

`View` 装配时新增 `_assert_unambiguous_dispatch`（`data/mixin.py`）：
domains 覆盖与 `OperationDef` 同名时装配期直接报错（`get_financial` 这类
"一对多 provider_method 由 domains 显式分派"的真实情况登记进
`_INTENTIONAL_SHADOWS` 白名单豁免）——把"查找顺序前面的段悄悄赢了、后面
的声明变成死代码"这类问题从运行时隐患变成装配期报错，防止 `get_esg_rating`
式的 bug 再次发生而不被发现。

## 理由

1. `OperationDef` 声明本身不执行任何代码——它只有在没有更高优先级覆盖
   命中时才会被 `_operation_live_reader` 使用。一旦有更高优先级的 domains
   覆盖，声明就是纯文档、且是会撒谎的文档（暗示"这个方法会联网"，实际
   永远不会）。
2. 装配期断言比"等下次有人往 `live_source` 里补实现时才发现被覆盖"更早
   暴露问题，成本几乎为零（一次 O(表数+方法数) 的启动时校验）。
3. 不引入新的抽象层——`_INTENTIONAL_SHADOWS` 是一个纯数据白名单，不是
   新的派发机制。

见 `docs/design/table_contract_dispatch_consolidation_20260902.md`
（完整方案，含 Step 0-6 的执行顺序与验收标准）。
