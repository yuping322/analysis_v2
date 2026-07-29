# 打包安装 + 下游扩展：变更前调研报告

> **状态**: 调研（无代码改动） | **类别**: 架构基础设施 | **创建**: 2026-07-28
>
> 关联：ADR-0006（api 门面边界）、`docs/design/adapter_column_contract_plan_20260726.md`
>
> **本报告只陈述事实与实测结果，不含实现。** 方案在调研确认后另开。

## 0. 调研目标

需求方向已收敛为：

1. `analysis_v2` **打包安装到系统**，作为稳定能力库；
2. 后续研究在**别的项目**里做，基于本项目能力；本项目做不了的，就在下游项目里做完；
3. 下游写扩展（**数据源、因子**为主）时遵守一定规范，**将来有用就能简单复制回来**；
4. **不要插件框架**——不要多层自动发现、不要包一层层。正常能扫到因子/数据，
   **手动导入一下**即可；
5. 代码清晰。

因此调研要回答三个问题：**A. 现在能不能装？ B. 下游能 import 到什么？
C. 下游怎么写才能原样复制回来？**

---

## A. 打包安装现状：**当前装不了**（四个阻断）

> 实测方式：`uv build --wheel` 产出 `analysis_v2-2.0.0-py3-none-any.whl`（1100 个文件），
> 再 `uv pip install --no-deps --target ./site` 解开检查。

### A1【阻断】wheel 里**零个数据文件**

包内共 34 个非 `.py` 文件，**wheel 中一个都没有**：

```
wheel 内非 .py 文件 = 仅 dist-info/{METADATA,RECORD,WHEEL,entry_points.txt,top_level.txt}
包内实际存在但丢失的 34 个，包括：
  analysis_v2/evaluation/protocol/v1.yaml               ← 评估协议阈值
  analysis_v2/evaluation/statistics/discipline/*.yaml    ← 5 个纪律 spec
  analysis_v2/core/all_symbols.txt
  analysis_v2/data/news/sources.json
  analysis_v2/cli_commands/factor/cluster_patterns.json
  analysis_v2/ml/platform/**/*.yaml
  analysis_v2/data/*-field-mapping.md                    ← 15 个
```

**根因**：

```toml
[tool.setuptools.package-data]
analysis_v2 = ["*.yaml", "*.yml"]
```

setuptools 的 `package-data` 键是**包名**，`analysis_v2` 只匹配顶层包目录，
不递归到 `analysis_v2.evaluation.protocol` 等子包。而顶层目录里本来就没有 yaml
——**这条配置当前完全空转**。且 `.txt` / `.json` / `.md` 连 glob 都未覆盖。

**后果（实测路径存在性）**：

```
<site>/analysis_v2/evaluation/protocol/v1.yaml   exists: False
<site>/analysis_v2/core/all_symbols.txt          exists: False
```

`evaluation/protocol/__init__.py::load_protocol()` 显式 `raise FileNotFoundError`，
即**安装态下整条评估发证链不可用**。

### A2【阻断】`PROJECT_ROOT` 安装后指向 site-packages

`core/config.py:27`：

```python
PROJECT_ROOT = Path(__file__).parent.parent.parent
```

源码树下 = 仓库根；安装后 `<site>/analysis_v2/core/config.py` 的三级父目录 = `<site>`。
实测：

| 常量 | 安装后解析结果 | 后果 |
|---|---|---|
| `PROJECT_ROOT` | `<site-packages>` | — |
| `CACHE_DIR` | `<site-packages>/data_cache` | **数据写进 site-packages** |
| `LOG_DIR` | `<site-packages>/logs` | 日志写进 site-packages |
| `OUTPUT_DIR` | `<site-packages>/output` | 报告写进 site-packages |
| `ALL_SYMBOLS_FILE` | `<site-packages>/analysis_v2/core/all_symbols.txt` | 路径**恰好正确**，但文件被 A1 丢了 |

且 `CACHE_DIR` **没有环境变量覆盖**——`config.py` 里的 `get_env()` 只服务于非路径
配置（`ENV`、`TRUST_ENV`、`DATA_CACHE_MAX_ITEMS` 等），`grep getenv` 在路径段零命中。
下游项目**无法把数据目录指到自己的工作区**。

### A3【阻断】`.env` 的加载点也在 `PROJECT_ROOT`

`core/config.py:28`：`load_dotenv(PROJECT_ROOT / ".env", override=True)`
→ 安装后去读 `<site-packages>/.env`，**下游项目自己的 `.env` 永远读不到**，
所有数据源 token 失效。

### A4【非阻断】系统 setuptools 构建失败

`pip install --no-build-isolation` 用系统 setuptools 构建时抛
`AttributeError`（setuptools 自身 `install_lib.finalize_options` 内）。
`uv build` 正常。**结论：构建必须走 build isolation 或 uv，需在安装文档中写明**，
不是仓库代码问题。

---

## B. 下游能 import 到什么

### B1 已有规矩：ADR-0006 —— 外部项目**只允许 import `analysis_v2.api`**

ADR-0006 为 qsearch 立的边界完全适用于新的下游项目，且已有配套设施：

- `analysis_v2.api.__api_version__ = "1.0.0"`，参数名集合被
  `tests/api/test_api_contract.py::test_facade_signature_locked` 锁定；
- 门面之外（`core/`、`evaluation/statistics/` 内部、`backtesting/` 细节）
  明确"不承诺稳定，可随时重构/改名/删除"；
- 反向规则由 `tests/test_architecture.py::test_no_qsearch_import` 强制。

**这是现成的、已验证的下游协作模型，新项目直接沿用即可，不需要新概念。**

### B2 缺口：`api` 有"用"的能力，**没有"注册"的能力**

现有门面约 30 个函数（`load_factors` / `compute_factors` / `evaluate_factors` /
`backtest_weights` / `screen_factors` / `certify_factor` / `custom_factor` /
`eval_expression` / `factor_manifest` …），覆盖**消费**侧。

但下游要"写一个新因子/新表/新数据源"时，门面**没有对应入口**——只能越过 api
直接 import 内部模块，这恰恰是 ADR-0006 要禁止的。

**这是本次唯一的真实缺口。** 它的解法是给 `api` 补三个注册函数，
不是建插件框架。

### B3 `api.__all__` 不完整（次要）

`api/__init__.py:1609` 的 `__all__` 只列了 `IndustrySignal` / `HumanPick` 等 9 个符号，
中间一句注释 `# ... existing API functions are exported implicitly (no __all__)`。
`from analysis_v2.api import *` 拿不到主力函数。直接 `from analysis_v2.api import do`
不受影响。

---

## C. 四类扩展的现有接入点（下游写、将来回迁）

### C1 因子 —— 三条现成路径，都不需要新框架

| 路径 | 调用 | 适用 |
|---|---|---|
| 表达式 | `FactorRegistry.register_expression(name, expression, ...)`（`base.py:1046`） | 绝大多数新因子 |
| 声明式文件 | `factors/external/importer.py::register_external_factors(json)`，支持 `expression`/`panel`/`stored` 三型（`external/schema.py::VALID_TYPES`） | 批量、跨项目搬运 |
| Python 类 | `@FactorRegistry.register("name")` 装饰 `FactorBase` 或 `PanelFactorBase` 子类 | 需要新算法 |

`PanelFactorBase` 子类只需覆写 `produce(panel) -> DataFrame(date×symbol)`，
`compute` / `compute_batch` 自动继承——**这就是"正常能扫到因子"想要的最小契约**。

### C2【重要更正】`FactorRegistry.auto_discover()` 是**坏死代码**

`base.py:1156`：

```python
from ..mining.plugin import auto_discover as _plugin_autodiscover
```

`analysis_v2/mining/` **已于 2026-07-17 退役且不存在**，并由
`tests/test_architecture.py::test_no_mining_module` 强制不得复活。
默认扫描目录 `analysis_v2/plugins/` **同样不存在**。

→ **`auto_discover()` 一调用就 ImportError。**
（上一轮方案文档 `frozen_core_plugin_architecture_20260728.md` §1.1 称其"可复用"，
以此为准更正。）

这条反而与"不要自动发现"的方向一致：**该删，改为显式注册**。

### C3【空转】`[project.entry-points."analysis_v2.factors"]` 是空组

`pyproject.toml` 声明了该组但无任何条目，且全仓库 `grep entry_points` /
`importlib.metadata` **零命中**。实测 wheel 的 `entry_points.txt` 里只有
`console_scripts`（空组被构建工具丢弃）。

→ 纯装饰，**可直接删除**，与"不要 plugins 那套"一致。

### C4 数据表 —— 已经是最小单元，接入点已足够简单

`core/schemas/base.py::TableRegistry.register()` 是公开方法（无下划线），
`CacheTable` 为 frozen dataclass，含 `schema` / `primary_key` / `partition_by` /
`provider_method` / `frequency` / `universe` 等 28 个字段。

当前 **107 张表**分布：`daily.py` 43、`meta.py` 17、`news_event.py` 14、
`quarterly.py` 14、`event.py` 13、`monthly.py` 4、`snapshot.py` 2（另有 `theme.py`）。

下载侧 `data_download/plans.py::DownloadStage(tables=[...])` 本来就以**表**为单位，
**"下载把整表拉全"是现成语义**，无需改造。

### C5 数据源 —— 唯一没有公开注册函数的地方

- 适配器基类：`data/abstract_data_source.py` 的 Mixin ABC 群
  （`MarketDataMixin` / `ValuationMixin` / `FinancialMixin` …）；
- 能力发现：`data/provider_registry.py::discover_methods()` 靠 `get_*` 前缀，鸭子类型；
- **路由选择：`data/router.py:314::_METHOD_SOURCE_STRATEGY`** —— 手写 dict，
  形如 `{"get_stock_daily": {"primary": [...], "backup": [...], "degrade_gracefully": True}}`。

新增一个数据源必须往这个 dict 里加条目，**目前没有对应的注册函数**。
这是四类扩展中接入成本最高的一类。

### C6 加字段确实已经安全，但**无测试锁定**

- `core/store/validator.py::SchemaValidator.validate` 只遍历 `schema.items()`
  检查声明列是否存在，**不拒绝额外列**；
- `core/store/manager.py:241` 注释明确："检测额外列：schema 外列不再静默丢弃，保留后写入"。

→ **"加字段不影响旧代码"当前成立。** 但没有任何测试锁住这两个行为，
一次无心重构就能改回去。

### C7 回迁必须通过的既有架构测试

`tests/test_architecture.py` 现有约 20 条强制规则，回迁代码必须满足，
其中与扩展直接相关的：

| 规则 | 约束 |
|---|---|
| `test_no_mining_module` | 不得出现 `analysis_v2/mining/` |
| `test_no_qsearch_import` | 不得 import 外部项目 |
| `test_no_new_spearmanr_ic` | 不得自己实现 spearman IC |
| `test_cli_deep_imports_frozen` | `cli_commands/` 不得新增深 import |
| `test_scoring_no_evaluation_internals` | 不得跨层 import 内部实现 |
| `test_backtesting_does_not_import_strategies_or_ml` | 分层单向 |
| `test_no_parallel_cli_entrypoints` | 不得新增平行 `cli.py`/`__main__.py` |

---

## D. 调研结论

### D1 必须先做的（否则"打包安装"不成立）

| # | 事项 | 性质 |
|---|---|---|
| P0-1 | `package-data` 改为递归覆盖全部 34 个数据文件，并加"wheel 内容完整性"测试 | 阻断 |
| P0-2 | `PROJECT_ROOT` / `CACHE_DIR` / `LOG_DIR` / `OUTPUT_DIR` 支持 `ANALYSIS_*` 环境变量覆盖，安装态默认落用户目录而非 site-packages | 阻断 |
| P0-3 | `.env` 查找改为「当前工作目录 → 用户配置目录」，不再绑定 `PROJECT_ROOT` | 阻断 |
| P0-4 | 安装文档写明构建需 build isolation / uv | 文档 |

这四项**与扩展机制无关，纯粹是"能不能装"**，且都是小改动。

### D2 扩展机制：只需补三个注册函数，不建框架

调研支持一个非常小的结论：**四类扩展的注册能力都已存在，缺的只是把它们
暴露到 `api` 门面上**（B2）。建议新增且仅新增：

```
analysis_v2.api.register_factor(...)   # 包装 register_expression / FactorRegistry.register
analysis_v2.api.register_table(...)    # 包装 TABLES.register(CacheTable(...))
analysis_v2.api.register_source(...)   # 包装 _METHOD_SOURCE_STRATEGY 写入（C5 的缺口）
```

配套：**删除** `auto_discover()`（C2 坏死）与空 entry-points 组（C3 空转）。
下游扩展的加载方式就是**在自己的入口显式 `import` 一下自己的模块**——
装饰器/注册调用在 import 时执行，不需要任何发现机制。

### D3 回迁规范的落点（待确认）

调研已确定各类扩展在主仓库的对口位置，回迁 = **挪文件 + 在一处加一行**：

| 扩展类型 | 下游写法 | 回迁落点 | 需要改的那"一行" |
|---|---|---|---|
| 表达式因子 | JSON/CSV spec | 因子 spec 文件 | 无（数据文件追加） |
| Python 因子 | `PanelFactorBase` 子类 + `@FactorRegistry.register` | `analysis_v2/factors/<name>.py` | `factors/__init__.py::_LAZY_FACTOR_MODULES` 加一条 |
| 数据表 | `CacheTable(...)` 字面量 | `analysis_v2/core/schemas/<freq>.py` | `TABLES.register(...)` 一行 |
| 数据源 | Mixin 子类 | `analysis_v2/data/<name>_adapter.py` | `router.py::_METHOD_SOURCE_STRATEGY` 加条目 |
| 评测门 | `Gate` 子类 | `analysis_v2/evaluation/gates/<name>.py` | `@register_gate` 装饰器（已自足） |

每类回迁后必须过 C7 的架构测试。**待确认：是否接受"回迁要手改一行"**——
这是"不要自动发现"的必然代价，换来的是 import 链清晰、报错可读、IDE 可跳转。

### D4 建议补的三个锁定测试（防倒退）

| 测试 | 锁住什么 |
|---|---|
| `test_wheel_contains_data_files` | A1 不再复发 |
| `test_unknown_columns_preserved` | C6 的 `manager.py:241` 行为 |
| `test_installed_paths_respect_env` | P0-2 的环境变量覆盖生效 |

`schema_lock.json`（只追加不删改的快照锁）保留为**后续可选项**——
它解决的是"别人改坏你的 schema"，与本轮"能装 + 能扩展"是两件事，不必捆绑。

---

## E. 未决问题（需求方确认后再动手）

1. **安装态的数据目录默认落在哪？** `~/.analysis_v2/data_cache`、
   `$ANALYSIS_DATA_HOME`、还是要求下游必须显式设置（不给默认值，缺失即报错）？
   —— 影响 P0-2 的具体形态。
2. **下游是否严格遵守 ADR-0006（只 import `api`）？** 若允许下游直接
   `from analysis_v2.factors.base import PanelFactorBase`，则 D2 的三个注册函数
   可以更薄；若严格，则 `api` 还需转出 `PanelFactorBase` / `CacheTable` 等基类符号。
3. **回迁"手改一行"是否接受？**（D3）
4. **`_LAZY_FACTOR_MODULES` 是否继续增长？** 若接受它继续加行，则因子回迁最简单；
   若要冻结，就需要一个目录扫描——与"不要自动发现"冲突，需权衡。
