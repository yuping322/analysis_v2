# 冻结内核 + 插件化扩展架构方案

> **状态**: **已作废（2026-07-28 当日）** | **类别**: 架构基础设施 | **创建**: 2026-07-28
>
> **作废原因**：需求方明确否决插件框架方向——"不要加太多 plugins，就是正常能扫到
> 因子、数据，手动导入一下。不要层层的自动发现，包一层一层的"。本文的
> entry-points × 目录扫描 × yaml spec 三通道发现机制、`PluginReport` 失败降级、
> 懒发现等设计一律不采纳。
>
> **另有一处事实错误**：§1.1 称 `FactorRegistry.auto_discover()` "可复用"。
> 实测该方法 `from ..mining.plugin import ...`，而 `analysis_v2/mining/` 已退役且
> 被 `test_no_mining_module` 强制不得存在——**它一调用就 ImportError，是坏死代码**。
>
> **替代文档**：`install_and_extension_research_20260728.md`（调研报告，含实测结论）。
> 本文仅保留三处仍然成立的判断供参考：§4.3 `column_since` 字段上线时间、
> §4.4 schema 快照锁、§11 风险列表。
>

> 关联：ADR-0003（分层）、ADR-0006（api 门面边界）、ADR-0007（策略正则形式）、
> `docs/design/adapter_column_contract_plan_20260726.md`（列契约收敛——本方案是它的
> 上层延伸：那份文档把列契约收敛到 schema 注册表这一个事实源，本方案让这个事实源
> 可以由插件扩展且只增不改）、`docs/reference/factor_file_contract.md`

## 0. 目标

**`analysis_v2` 打包安装后作为只读内核，不再修改。** 之后所有的迭代——新数据源、
新字段、新因子、新策略、新评测方法——都以插件形式加入，内核代码零 diff。

四条具体要求（来自需求方）：

1. 数据源层因字段/口径反复迭代，必须做到**加字段不影响旧代码**；前提是
   **只追加、不删改、不重命名**——这条前提要用机制强制，不能靠自觉。
2. 下载以**表为最小单元**，一次把整表拉全，后续怎么用是消费侧的事。
3. 新数据源、新因子、新策略、新评测方法，**四类都用插件方式加**。
4. 内核冻结这件事本身要**可验证**，不能是口号。

## 1. 现状盘点

### 1.1 已有资产（本方案只接线，不另起炉灶）

| 设施 | 位置 | 现状 | 本方案角色 |
|---|---|---|---|
| 表注册表 | `core/schemas/base.py::CacheTable` / `TABLES` | 109 张表，含 `schema` / `primary_key` / `partition_by` / `provider_method` | **表插件的目标注册表**；表已经是最小单元 |
| 因子注册表 | `factors/base.py::FactorRegistry` | 有 `auto_discover()`（:1147）扫目录，有 miss 回调（:1182） | 因子插件的目标注册表 |
| 外部因子导入 | `factors/external/importer.py::register_external_factors` | 已能从 JSON 读 spec 注册（`expression` / `panel` / `stored` 三型） | **因子插件的声明式通道，直接复用** |
| 评测门 | `evaluation/gates/base.py::Gate` (ABC) + `GateRegistry` | 16 个 gate，已是标准插件形态 | 评测插件的目标注册表，最干净 |
| 策略编译器 | `strategies/compiler.py::build_strategy` | 明确自称 "the single seam between StrategyMeta and runtime" | 策略插件的唯一入口 |
| 策略 spec | `strategies/config.py::StrategyMeta` | 24 字段，声明式外壳已冻结（I7 v2 上限 42） | 策略插件的数据结构 |
| 评估协议 | `evaluation/protocol/v1.yaml` + `load_protocol()` | 阈值口径已外置为 yaml | 评测插件可覆盖版本 |
| 执行核心 | `backtesting/strategy_runner.py::execute_weights` | 唯一执行原语（ADR-0005 强制） | 冻结面，插件不得重实现 |
| 面板契约 | `api.evaluate_factors(factor_panels, close_panel)` | 只认 `{name: DataFrame(date×symbol)}`，**不认因子名字** | 已经对新因子闭合，是全仓库最正确的样板 |
| 存储层额外列 | `core/store/manager.py:241` | "schema 外列不再静默丢弃，保留后写入" | **append-only 的地基已具备**，需加测试锁死 |
| Schema 校验 | `core/store/validator.py::SchemaValidator.validate` | 只遍历 `schema.items()` 检查声明列，**不拒绝额外列** | 同上，行为正确，需锁死 |

### 1.2 缺口（导致"必须改内核"的四个点）

| # | 缺口 | 证据 | 后果 |
|---|---|---|---|
| G1 | 插件发现机制不存在 | `pyproject.toml` 有 `[project.entry-points."analysis_v2.factors"]` **空组**；全仓库 grep `entry_points` / `importlib.metadata` **零命中** | 钩子声明了但无人读，插件无法接入 |
| G2 | 表定义硬编码在 `.py` | `core/schemas/daily.py` 等 8 个模块手写 `CacheTable(...)` | 加表/加字段 = 改内核源码 |
| G3 | 策略枚举硬编码 | `strategies/registry.py` 794 行手写 `StrategyMeta` 字典；`config/strategies/industry_rotation_v1.yaml` **存在但无任何代码读取**（仅 `risk_drawdown.py:259` 注释提及） | 加策略 = 改内核源码 |
| G4 | 因子模块枚举硬编码 | `factors/__init__.py::_LAZY_FACTOR_MODULES` 手写 180+ 条 | 加因子模块 = 改内核源码 |
| G5 | schema 演进无约束 | 无快照、无 append-only 测试 | "只追加不删改"这条前提无机制保障，迟早被违反 |
| G6 | 字段上线时间无记录 | `CacheTable` 无字段级元数据 | 新增字段回填后，历史区间的 NaN 无法区分"字段当时还不存在"和"数据缺失"→ 污染回测 |

> G6 是本方案最容易被忽略、但代价最高的一条，详见 §4.3。

## 2. 设计原则

**内核只认协议，不认名字。** 凡是"有哪些 X"的枚举，一律从代码搬到数据。

冻结面 = 五个契约 + 一个发现机制 + 一个执行核心。这七样东西一旦发布就只允许
**追加可选字段**，与数据表遵守同一条规则。

只在四个点插件化：**表/数据源、因子、策略、评测门**。其余一律不插件化——
插件化的代价是调试变难、错误信息变差、IDE 跳转失效，不能滥用。

## 3. 冻结面：五个契约

全部落在 `analysis_v2/core/contracts.py`（已存在，扩充）。

| 契约 | 形态 | 现状 | 冻结后规则 |
|---|---|---|---|
| `TableSpec` | dataclass（= 现有 `CacheTable`） | 已有 28 字段 | 只加带默认值的可选字段 |
| `DataProvider` | Protocol（鸭子类型 `get_*`） | 已有 `discover_methods()` | 方法只增不减 |
| `FactorSpec` | dataclass（= `external/schema.py::ExternalFactorSpec`） | 已有，三型 | 只加可选字段 |
| `StrategySpec` | dataclass（= `StrategyMeta`） | 已有 24 字段，上限 42 | 只加可选字段，不超上限 |
| `Gate` | ABC | 已有 | 只加带默认实现的方法 |

冻结的判定标准写成测试（§8），不是文档约定。

## 4. 数据层：表为最小单元 + append-only 契约

### 4.1 表插件

新表以 yaml 声明，落 `<plugin_dir>/tables/*.yaml`：

```yaml
# ~/.analysis_v2/plugins/tables/broker_rating.yaml
table: broker_rating
partition_by: date
primary_key: [symbol, date, broker]
provider_method: get_broker_rating
frequency: daily
storage_layer: daily
universe: stocks
schema:
  symbol: string
  date: date
  broker: string
  rating: string
  target_price: float64
download:
  plan: bulk          # daily | bulk | event，决定进哪个 DownloadPlan
  start_date: "2020-01-01"
  workers: 2
```

Loader 把它 `TABLES.register(CacheTable(**spec))`。因为
`data_download/plans.py::DownloadStage` 本来就以 `tables: list[str]` 为单位，
新表注册后自动进入下载计划——**"下载把整表下全"这条已经是现成语义，无需改造**。

内核自带的 109 张表**保持 `.py` 不动**（迁移无收益且有风险），新表走 yaml，
两者进同一个 `TABLES`。

### 4.2 给已有表加字段

这是最高频的迭代，必须零改内核：

```yaml
# ~/.analysis_v2/plugins/tables/stock_daily_ext.yaml
extends: stock_daily
add_columns:
  vwap:         {type: float64, since: "2026-08-01"}
  limit_status: {type: string,  since: "2026-08-01"}
```

Loader 取出已注册的 `CacheTable`，`dataclasses.replace` 出一个 schema 并集的新实例
重新注册。**只允许 add，`extends` 文件里出现删除/改类型/重命名一律报错拒绝加载。**

写侧已经就绪：`SchemaValidator.validate` 只检查声明列存在（额外列放行），
`manager.py:241` 保留 schema 外列。读侧的旧代码只按名字取自己要的列，
新列对它不可见——**加字段天然不影响旧代码**，本方案要做的是把这个性质**锁住**（§8）。

### 4.3 字段上线时间（`since`）—— 关键设计

给 `CacheTable` 增加一个可选字段（这是本方案对冻结面唯一的改动，且符合
append-only 自身的规则）：

```python
column_since: dict[str, str] | None = None   # {列名: "YYYY-MM-DD"}
```

**为什么必须有**：新增字段时，历史分区没有这一列，读出来是 NaN。如果不区分
"该日字段尚未上线"和"该日数据缺失"，会产生两类错误：

- 回测把 NaN 当缺失做填充/剔除 → 引入前视或幸存者偏差；
- 因子覆盖度审计（`evaluation/statistics/data_quality/coverage.py`）把正常的
  历史空洞报成数据质量事故，噪声淹没真问题。

`since` 让消费侧能正确回答"这个字段在 T 日是否本就不该有值"。这是
`factor_file_contract.md` 里 as-of 纪律在 schema 层的自然延伸。

### 4.4 Schema 快照锁（G5 的机制保障）

新增 `analysis_v2/core/schemas/schema_lock.json`：全部已注册表的
`{table: {columns: {...}, primary_key: [...]}}` 快照。

测试 `test_schema_append_only` 断言当前注册表相对锁文件：

1. **表只增不减**——锁里的表必须仍存在；
2. **列只增不减**——锁里的列必须仍存在；
3. **类型不变**——交集列的 dtype 字符串必须完全一致；
4. **主键不变**——`primary_key` 必须完全一致。

更新锁文件必须显式执行 `analysis-v2 schema lock --update`，diff 出现在 review 里。
这样"只追加不删改"从口头前提变成**合并前拦截**。

**重命名怎么办**：禁止。要改名 = 新增新列 + 旧列保留 + 在 yaml 标
`deprecated: true`（只影响文档和 `schema list` 输出，不影响读写）。读侧用别名解析
——`factors/aliases_v2.py` 已有先例，同一套做法。

### 4.5 数据源插件

`DataProvider` 已是鸭子类型（`data/provider_registry.py::discover_methods` 靠
`get_*` 前缀发现）。插件提供一个类并声明它能服务哪些方法：

```python
# 插件包内
class BrokerRatingProvider:
    provides = ["get_broker_rating"]
    def get_broker_rating(self, symbols, start, end): ...
```

Loader 将其注册进 `router.py::_METHOD_SOURCE_STRATEGY`（:314）的对应条目。

**这里要诚实**：router 的熔断、超时、多源 fallback 与交叉校验是**表级/方法级策略**，
不是插件能自由发挥的地方。插件只提供"我能取这个方法"+ 优先级，
调度语义仍归内核。这是有意的边界——把调度也插件化会毁掉数据质量防线。

字段级多源合并（`data/merge_configs.py::TableMergeConfig`）同理：插件可以在表
yaml 里声明 `trust_order` 和 `field_configs`，语义由内核解释。

> **2026-08-13 更新**：`merge_configs.py` / `field_merge.py` 已删除。这套字段级
> 合并只服务于 `router.py::AutoDataSource`（多源 fallback 时按 trust_order 拼
> 字段），而 AutoDataSource 已在 P6-B1 随 router.py 退役——此后两个文件全仓库
> 零消费者。上面这段描述的是设计意图，不是现存实现；若将来要恢复字段级合并，
> 应在新栈 `data/sources/` 的调度层重做，而不是复活这两个文件。

## 5. 因子插件

三种形态，**90% 的新因子应落在第一种**：

| 形态 | 载体 | 通道 |
|---|---|---|
| `expression` | 一行表达式字符串 | yaml/json spec |
| `panel` | 外部算好的 parquet 面板 | 落 `data_cache/factors/` 按文件契约，`ext_` 前缀 |
| `python` | 需要新算法时的逃生舱 | entry point 或插件目录里的 `.py` |

```yaml
# ~/.analysis_v2/plugins/factors/broker.yaml
factors:
  - name: ext_vwap_dev
    type: expression
    expression: "(close - vwap) / vwap"
    category: price_position
  - name: ext_target_upside
    type: expression
    expression: "rank(target_price / close - 1)"
    inputs: [target_price]        # 声明列依赖
```

`inputs` 让 `factor_batch` 知道该加载哪张表。**关键实现点**：因为每张表都在
`CacheTable.schema` 里声明了全部列，可以在 loader 里从 `TABLES` 反向构建
`{列名 → 表名}` 索引，`inputs: [target_price]` 自动解析到 `broker_rating` 表；
撞名时要求写全限定 `broker_rating.target_price`。`factor_batch/data.py:33` 已经是
`StorageDataSource(data_dir, table_registry=TABLES)`，接线成本低。

`FactorBase` 本身已有 `inputs` / `dependencies` 字段（`base.py:613,620`），
形状是对的。

`_LAZY_FACTOR_MODULES`（G4）**冻结不再增长**：它只服务内核自带因子；
新因子一律走 loader，由 `FactorRegistry` 的 miss 回调（`base.py:1182`）触发发现。

## 6. 策略插件

`StrategyMeta` + `compiler.build_strategy` 的架构**已经是对的**，只差 spec 住在
`.py` 里。补一个 loader 扫 `config/strategies/*.yaml` 与
`<plugin_dir>/strategies/*.yaml`：

```yaml
# ~/.analysis_v2/plugins/strategies/broker_momo.yaml
name: P_BrokerMomo
display: 券商上调动量
group: production
directional_weights:
  ext_target_upside: 0.6
  momentum_20: 0.4
standardize: zscore
weight_compose: {op: rolling_ic, window: 60}
top_k: 30
rebalance_days: 10
min_factors_required: 2
```

**逃生舱定价**（关键分界，不能含糊）：

- 权重/选股/调仓能表达的 → yaml，内核零改动；
- 需要**新算法**的 → 不是"写一个新策略类"，而是**注册一个新算子**
  （`ComposeOp` / `Selector`，进 `strategies/_runtime/registry.py`）。算子是一次性
  投入、被所有策略复用的资产；策略类是一次性消耗品。
- `strategy_class` 字段保留给确实无法拆成算子的情况，但要作为**例外**审视。

现有 794 行 `registry.py` 分批导出为 yaml（先 production，再 baseline，
legacy 可原地不动），registry.py 最终只剩"加载 + 合并"逻辑。

## 7. 评测插件

`Gate` ABC + `GateRegistry` 已是标准形态，只需补 entry point 通道：

```toml
[project.entry-points."analysis_v2.gates"]
my_ic_stability = "myplugin.gates:ICStabilityGate"
```

阈值口径：插件可提供 `protocol/v2.yaml` 并通过
`load_protocol(version="v2")` 选用，内核的 v1 不动。

`Gate.scope`（factor/batch）与 `severity`（blocking/advisory）已经覆盖了扩展所需的
表达力，无需新增字段。

## 8. 冻结的验证（本方案的验收标准）

在 `tests/test_architecture.py`（已有强制架构约束的先例：`test_no_qsearch_import`、
`test_ml_backtest_components_delegate_execution_core`）旁新增
`tests/test_frozen_core.py`：

| 测试 | 断言 |
|---|---|
| `test_new_table_via_plugin_no_source_edit` | 临时目录放表 yaml → `TABLES.has()` 为真 → 能写能读；断言 `analysis_v2/` 无需任何 import 变更 |
| `test_add_column_via_plugin_preserves_old_readers` | 给 `stock_daily` 加一列 → 旧读取路径返回结果与加列前逐值相等 |
| `test_unknown_columns_preserved` | schema 外列写入后能读回（锁死 `manager.py:241` 的行为，防回归） |
| `test_schema_append_only` | 对 `schema_lock.json` 做 §4.4 的四条断言 |
| `test_column_since_respected` | 带 `since` 的列，早于该日的 NaN 被标为 "not-yet-available" 而非 "missing" |
| `test_new_factor_via_plugin_no_source_edit` | 临时 factor yaml → 能算出、能进 `api.evaluate_factors` |
| `test_new_strategy_via_yaml_no_source_edit` | 临时 strategy yaml → `compiler.build_strategy` → 跑通回测 |
| `test_new_gate_via_entrypoint_no_source_edit` | 注册一个假 gate → 出现在评估结果里 |
| `test_kernel_enumerations_frozen` | `_LAZY_FACTOR_MODULES` 与 `registry.py` 内联字典的**条目数**不得增长（防止有人图省事又往里加） |

最后一条是"防倒退"的关键：没有它，插件通道建好了大家还是会走老路。

## 9. 插件加载的失败策略

内核装完不改代码，意味着**插件坏了不能让整个 CLI 起不来**。

- 单个插件加载失败 → 记录进 `PluginReport`，跳过，继续加载其余；
- `analysis-v2 plugins list` 显示每个插件的状态与失败原因；
- 但**表插件的 schema 冲突是硬错误**（会导致数据写坏），必须 fail fast；
- 因子/策略/gate 插件失败降级为警告——它们只影响自己。

发现时机：懒加载。`discover()` 幂等，由各注册表的首次 miss 触发，
避免 CLI 冷启动被插件拖慢。

## 10. 分期

| 阶段 | 内容 | 内核 diff | 验收 |
|---|---|---|---|
| **P0** | `analysis_v2/plugins/loader.py` + 5 个 entry point 组 + `plugins list` CLI + §8 测试骨架 | 新增 1 个模块，其余零改 | 四条 `*_no_source_edit` 测试通过 |
| **P1** | 表 yaml 通道 + `extends` + `column_since` + `schema_lock.json` + append-only 测试 | `CacheTable` 加 1 个可选字段 | 加字段全流程零改内核 |
| **P2** | 策略 yaml loader + production 组导出为 yaml | `registry.py` 减行 | `test_kernel_enumerations_frozen` 通过 |
| **P3** | 因子 spec 统一（复用 `external/importer`）+ `_LAZY_FACTOR_MODULES` 冻结 + 列→表反查索引 | 零改 | 新因子零改内核 |
| **P4** | 发布 `analysis_v2==2.1.0`，之后内核只做 bugfix | — | 一个真实插件包端到端跑通 |

P0 是**内核唯一一次结构性改动**，之后的 P1-P3 都在收敛存量。

## 11. 明确不做 / 风险

**不做**：

- 内核自带的 109 张表不迁 yaml（无收益、有风险）；
- router 的调度语义不插件化（毁数据质量防线）；
- 执行核心 `execute_weights` 不开放替换（ADR-0005）；
- 不为插件做沙箱/权限——插件是自己写的代码，不是不可信输入。

**风险（诚实列出）**：

1. **真正会逼你改内核的不是新因子，是新数据形态**——分钟级、事件流、期权链，
   会打破 `date × symbol` 面板契约。这类无法靠插件化规避。对策：把面板契约的
   **适用边界**写进文档，边界外的东西另立契约，而不是硬塞。
2. **`inputs` 列→表反查存在撞名**（109 张表，`close`/`amount` 等必然重名）。
   对策：全限定名 `table.column`，反查索引只做无歧义列的便利糖。
3. **插件化会让报错变难读**（"因子 X 不存在"可能是插件没装、yaml 写错、
   entry point 没注册）。对策：`plugins list` 必须显示每个来源的加载结果，
   miss 时的报错要打印"已扫描的通道"。
4. **`schema_lock.json` 会成为 merge 冲突热点**。可接受——冲突本身就是提醒
   "你在动 schema"。
5. **"永不改代码"是方向不是承诺**。合理的验收目标是：**一次常规研究迭代
   （新数据源 + 新因子 + 新策略 + 新评测）的 `analysis_v2/**/*.py` diff 为空**。
   做到这个，剩下的改动都是真正的内核演进，值得改。
