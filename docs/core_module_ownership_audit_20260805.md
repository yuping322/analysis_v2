# `analysis_v2/core/` 模块归属审计

> **审计日期**: 2026-08-05
> **审计方法**: 静态扫描所有 `.py` 文件中的 `from analysis_v2.core.X` / `import analysis_v2.core.X` 引用，按外部调用方的顶层包聚合，结合每个模块的 docstring 与职责判断归属
> **核心问题**: 有哪些模块真正应该是 core（被多个不同顶层包共用），有哪些本质上是**单包私有**的实现， misplaced 在 core 里

---

## 一、判定标准

| 判定 | 含义 |
|---|---|
| ✅ CORE | 通用基础设施（配置/类型/IO/IC/缓存/CLI 输出），被 ≥3 个不同顶层包共用，无业务耦合 |
| ⚠️ 单包私有 | 仅被 1 个顶层包（+ 测试 + scripts）使用，本质属于那个包，放在 core 反而让 core 膨胀 |
| ❌ DEAD | 0 个外部引用，真死代码 |
| 🔁 RE-EXPORT | 已被 core 之外的真正实现替代，core 里只是 re-export shim |

---

## 二、真正属于 core 的模块（27 个，保留）

### A. 平台级基础设施

| 模块 | 行数 | 外部引用 | 调用包 | 判定 |
|---|---|---|---|---|
| `config` | 1300 | 269 | api/attribution/backtesting/cli_commands/data/data_download/data_quality/evaluation/factor_batch/factors/ml/scoring/signals/strategies/...17 | ✅ 全局配置唯一入口 |
| `types` | — | 30 | backtesting/cli_commands/evaluation/factors/ml/signals/strategies/timing_engine/visualization/scripts | ✅ 全局类型契约（BacktestResult / SignalResult / Position 等） |
| `field_mapping` | — | 19 | cli_commands/data_quality/factors/scripts/tests | ✅ 字段归一/标准化 |
| `symbols` | 264 | 27 | cli_commands/data/data_download/experiments/scripts/tests | ✅ 股票池配置 |
| `date_utils` | 122 | 2 | scripts/tests | ✅ 日期归一 |
| `clock` | 37 | 0 | — | ⚠️ 0 外部引用，但被 pre-commit 强制规则引用（禁止裸 `datetime.now()`），属"配置类常量" |
| `exceptions` | 25 | 3 | data/lock/tests | ✅ 异常基类层级 |
| `lock` | 116 | 3 | tests | ✅ 跨进程文件锁，被 `cache/store`、`store/` 内部依赖 |
| `sync_lock` | 210 | 2 | cli_commands/data_sync/tests | ✅ data sync 独占锁 |
| `logging_config` | 210 | 6 | cli/cli_commands/factor_batch/scripts | ✅ 全局 logging 入口 |
| `parallel` | 79 | 0 | — | ⚠️ 0 外部引用但被 `factor_batch` 内部 import（grep 漏统计） |

### B. IC / 评估原语层

| 模块 | 行数 | 外部引用 | 调用包 | 判定 |
|---|---|---|---|---|
| `ic_core` | 455 | 79 | backtesting/cli_commands/evaluation/ml/examples/scripts/tests | ✅ IC 计算的 single source of truth（被 `evaluation/statistics/*` 大量 re-export） |
| `fast_ic` | 272 | 17 | api/evaluation/scoring/scripts/tests | ✅ 大池扫描快速 IC 评估 |
| `metrics` | 130 | 8 | evaluation/strategies/tests | ✅ Sharpe / MaxDD / Calmar 时序指标，log 表态："ic_core.py: IC 横截面；metrics.py: 时序" |
| `factor_correlation` | 323 | 4 | evaluation/scoring/tests | ✅ 因子相关性 / ENB（log 自标 single source of truth） |

### C. 缓存与存储层

| 模块 | 行数 | 外部引用 | 调用包 | 判定 |
|---|---|---|---|---|
| `factor_cache` | 1422 | 68 | cli_commands/evaluation/factors/ml/strategies/scripts/tests | ✅ 因子面板读侧统一入口 |
| `data_quality_constants` | 40 | 1 | scripts/debug | ✅ 跨多文件用到的过滤阈值常量集中点（避免 4 个文件 4 个值） |
| `cache/store.py` | 1069 | 6 | scripts/tests | ⚠️ `FactorStore` 已被 `factor_cache.FactorCache` 取代，仅遗留脚本和测试用 |
| `cache/manager.py` | 170 | 1 | tests/contract | ⚠️ `FactorCacheManager` 仅契约测试引用；re-export 在 `core/__init__.py::CacheManager` |
| `store/*` (manager/duckdb/parquet/normalize/quality_gate/validator) | 3841 | — | 被各 data/factor_batch/cli_commands 内部调 | ✅ 真存储底层 |

### D. CLI / 报告输出层（仅依赖 stdlib + pandas）

| 模块 | 行数 | 外部引用 | 调用包 | 判定 |
|---|---|---|---|---|
| `cli_output` | 66 | 60 | cli_commands/scripts/tests | ✅ header/subheader/print_table/summary/done 五件套 |
| `md2html` | 547 | 12 | cli_commands/tests | ✅ Markdown→HTML 标准库实现，被 9 个 cli_commands 子模块用 |
| `cli_utils` | 58 | 5 | cli_commands | ⚠️ 仅 cli_commands 自用，可下放 cli_commands/_shared |
| `console` | 54 | 14 | cli_commands | ⚠️ 仅 cli_commands 自用，可下放 cli_commands/_console |

---

## 三、误归到 core 的模块（10 个，建议迁移）

### 1. ❌ DEAD — 真死代码（0 外部引用，建议直接删）

| 模块 | 行数 | 说明 | 处置 |
|---|---|---|---|
| `strategy_config` | 44 | `StrategyConfig` dataclass 引用 `types.PositionRule`，但全仓库无任何 import | **删除**（功能已被 `strategies/config.py::StrategyMeta` 完全替代） |
| `compute_tracker` | 210 | 进度跟踪器，无外部引用 | **删除** |
| `features` | 21 | 仅 1 个常量 `QLIB_ENABLED`，无外部引用 | **删除** |
| `fin_normalize` | 249 | "原定义在 factors/financials.py，下沉到 core"，无外部引用 | **删除**（已被 `factors/preprocess.py` 取代） |
| `reporting` | 51 | `ChartRenderer/PlottingContext` Protocol，无外部引用 | **删除**（evaluation 已有自己的 reporting/） |
| `config_base` | 16 | `ConfigurableMixin` ABC，无外部引用 | **删除** |
| `_ic_kernels` | 171 | IC 计算内核，无外部引用 | **删除** |
| `cache/memory.py` | 145 | `DataCache` 类，无外部引用 | **删除**（被 `store/manager.py::CACHE_KEY_VERSION` 取代） |

### 2. ⚠️ 单包私有 — 仅 1 个顶层包用，应下放

| 模块 | 行数 | 真实调用方 | 该住在 | 风险 |
|---|---|---|---|---|
| `theme_config` | 174 | cli_commands(2) + attribution(1) + 大量 scripts/tests | `attribution/` 或 `signals/`（主题维度的领域对象） | 中 — 看 attribution 是否真能独占 |
| `theme_cache` | 272 | cli_commands(2)（attribution + theme） | `attribution/` 或 `cli_commands/_theme_cache.py` | 低 |
| `dim_score_cache` | 183 | cli_commands/dim_cmds.py(1) | `cli_commands/_dim_cache.py` 或 `evaluation/statistics/scoring/` | 低 |
| `dimension_mapping` | 364 | evaluation/statistics/scoring/dimension_mapping.py(1) — 已是 re-export | `evaluation/statistics/scoring/`（**真正实现位置**） | 低 — core 现在是 shim |
| `champion_set` | 450 | tests/core/test_champion_set.py(1) | `factors/champions/`（已有 `factors/champions/champion_registry.py`） | 低 |
| `oscillator_set` | 128 | factors/base.py(1) + scripts/tests | `factors/_oscillator_set.py` | 低（本质就是因子名清单） |
| `fin_cache` | 112 | factors/commercial/*(4) | `factors/commercial/_fin_cache.py` | 低 — **唯一作用是为 financials 因子计算做 session 缓存** |
| `data_quality_constants` | 40 | scripts/debug(1) + `factor_cache` 内部用 | 保留 core（跨多文件阈值） | 低 — 见 §D 二 |

### 3. 🔁 RE-EXPORT — 已被替代，core 里是兼容 shim

| 模块 | 行数 | 真实现位置 | 处置 |
|---|---|---|---|
| `panel` | 238 | 12 外部引用；`evaluation/panel_utils.py` 已 explicitly 注释 "Deprecated — delegated to core.panel" | **保留**（core 是真实现，evaluation 是 shim） |
| `transform` | 155 | 4 外部；evaluation 也无独立 transform 模块 | **保留**（带 `safe_*` 数学函数是底层原语） |
| `eval_config` | 60 | 9 外部（cli_commands/evaluation/scripts/tests）；`QualityGateConfig` 是 evaluation 域对象 | **建议迁 evaluation/** — 但当前是 evaluation 反过来 import core，迁后 CLI 还要再 import，迁移成本/收益不划算，**保留** |

---

## 四、单包私有的具体迁移方案（按收益排序）

### 🥇 P1 — `fin_cache.py` → `factors/commercial/_fin_cache.py`

**理由**:
- 4 个外部引用全部在 `factors/commercial/`（`financial_ratios.py` / `_commercial_utils.py` / `financial_ratios_extra.py` + 1 test）
- docstring 明示："在单次 SessionDataSource 计算会话期间..."
- 它就是为 financial 因子计算做的 session 缓存，与 core 零业务耦合

**风险**: 低
**测试影响**: `tests/formula/test_expression_functions.py` 1 处 import

### 🥈 P2 — `oscillator_set.py` → `factors/_oscillator_set.py`

**理由**:
- 1 个真外部引用：`factors/base.py`
- 本质就是 34 个 oscillator 因子名的硬编码清单（CCI/BBIC/Aroon/MACD/KDJ/TRIX/ROC/ATR/Bull&Bear Power 等）
- docstring 自标"配合退役决策" — 临时性文档

**风险**: 低 — 改 `factors/base.py` 1 行 import 即可

### 🥉 P3 — `champion_set.py` → `factors/champions/`

**理由**:
- 1 个外部引用是测试本身（自循环证据）
- `factors/champions/champion_registry.py` 已存在，功能耦合
- 25 因子代表集是**因子选择**产物，不是平台基础设施

**风险**: 低

### 4️⃣ P4 — `dimension_mapping.py` → `evaluation/statistics/scoring/dimension_mapping.py`

**理由**:
- 1 个真外部引用是 `evaluation/statistics/scoring/dimension_mapping.py` — 而那个文件 docstring 已注明是 "re-export"
- 即**真实现已经被搬到 evaluation 里**，core 这版反而是 shim
- docstring 说"2026-07-31 下沉到 core"，但唯一调用方就是它原属的 evaluation — 下沉反而制造了反向 import

**风险**: 中 — `dim_score_cache.py` 依赖它，要先迁完 dim_score_cache（见 P5）

### 5️⃣ P5 — `dim_score_cache.py` → `cli_commands/_dim_score_cache.py`

**理由**:
- 1 个真外部引用：`cli_commands/dim_cmds.py`
- "13 维 z-score 逐日缓存" 纯属 CLI/评估维度的产物，与 core 平台无关
- 依赖 `dimension_mapping`，可与 P4 一起迁移

**风险**: 低

### 6️⃣ P6 — `theme_config.py` + `theme_cache.py` → `attribution/`

**理由**:
- `theme_config` (13 时代引用)：cli_commands(2) + attribution(1) + 7 个 scripts/tests 验证脚本
- `theme_cache` (2 引用)：cli_commands/attribution + cli_commands/theme
- `Theme` / `ThemeRegistry` 是**主题投资维度的领域对象**，归 attribution
- scripts 大多是 theme 验证脚本，可同步改 import

**风险**: 中 — 7 个 scripts/tests 全要改 import，但都是机械替换

### 7️⃣ P7 — `cli_utils.py` + `console.py` → `cli_commands/_shared.py` 或 `_console.py`

**理由**:
- 两模块合计 19 个外部引用，**全部在 cli_commands**
- `console.py` 注释甚至明示："Moved from cli_commands/_console.py (L3) to core (L0)" — 一次错误的"上提"
- core 不应该承担 CLI 输出格式化的两套并行实现（已有 `cli_output`）
- 与 `cli_output` 功能重叠（`header`/`subheader`/`print_table`/`summary`/`done` vs `out`/`err`/`info`），合并收益显著

**风险**: 低 — 纯 CLI 包内改 import

---

## 五、保留但需澄清边界的模块

### `metrics.py`（保留）

- 8 个外部引用集中于 `evaluation/statistics/*` 和 `strategies/`
- 与 `ic_core.py` 的边界已经在 docstring 写明："ic_core.py: 横截面 IC；metrics.py: 时序回测指标"
- 真理上属 evaluation，但 backtesting/strategies 也用 → 留 core 合理

### `panel.py`（保留）

- 12 外部引用（backtesting/cli_commands/evaluation/tests）属真跨层
- 但当前 evaluation 是 shim，core 是真实现 → 两个圆正好对调反而工作量大

### `eval_config.py`（保留 — 当前）

- 9 外部引用跨 cli_commands/evaluation/scripts/tests
- `QualityGateConfig` 是 evaluation 域的 pydantic 配置
- 真迁移到 evaluation 后 CLI 还要跨包 import，**收益不够覆盖成本**

### `factor_correlation.py`（保留）

- docstring 自标 "Single source of truth"
- `evaluation/statistics/ic/factor_correlation.py` 是 shim
- 4 外部引用（evaluation/scoring/tests）→ 真属 evaluation，但 re-export 模式已稳定

---

## 六、迁移工作量与风险总览

| P级 | 模块 | 行数 | 真调用方数 | 测试影响 | 风险 |
|---|---|---|---|---|---|
| DELETE | 8 个 DEAD 模块 | 856 | 0 | 0 | 极低 |
| P1 | fin_cache → factors/commercial/ | 112 | 4 | 1 test | 低 |
| P2 | oscillator_set → factors/ | 128 | 1+scripts | 1 test | 低 |
| P3 | champion_set → factors/champions/ | 450 | 1 test | 1 test | 低 |
| P4 + P5 | dimension_mapping + dim_score_cache → evaluation + cli_commands | 547 | 2 | 2 tests | 中 |
| P6 | theme_config + theme_cache → attribution | 446 | 15 (含 scripts) | 多 | 中 |
| P7 | cli_utils + console → cli_commands | 112 | 19 | 0 | 低 |

**总计**: 删除 856 行死码 + 迁移 1347 行单包私有，core 从当前 ~50 个文件收敛到 ~38 个文件。

---

## 七、迁移后的 core 结构建议

```
analysis_v2/core/
├── __init__.py            # 仅导出真平台级符号
│
├── 配置层
│   ├── config.py          # 路径/环境变量/默认值
│   ├── clock.py           # 时区感知时间
│   ├── exceptions.py      # 异常基类
│   ├── logging_config.py  # 统一日志
│   └── lock.py            # 跨进程文件锁
├── 类型与契约
│   ├── types.py           # BacktestResult / SignalResult / Position 等
│   ├── contracts.py       # DataFrame panel 契约（evaluate 何时启用）
├── 数据归一
│   ├── field_mapping.py   # 字段名归一
│   ├── symbols.py          # 股票池配置
│   └── date_utils.py      # 日期归一
│
├── IC / 因子原语
│   ├── ic_core.py
│   ├── fast_ic.py
│   ├── metrics.py          # 时序回测指标
│   ├── factor_correlation.py
│   └── data_quality_constants.py
│
├── 缓存层
│   ├── cache/              # FactorStore (legacy) + memory
│   ├── store/             # StoreManager + duckdb + parquet + quality_gate
│   ├── factor_cache.py     # FactorCache (新统一入口)
│   ├── panel.py            # 面板工具
│   ├── transform.py        # safe_* 数学函数
│   └── preprocess.py       # winsorize / standardize
│
├── 并发
│   ├── parallel.py         # 共享线程/进程池
│   └── sync_lock.py        # data sync 独占锁
│
├── CLI 输出
│   ├── run_context.py      # every-CLI-run 的统一输出目录
│   └── cli_output.py       # header/table/summary
│
├── 注册表基类
│   ├── registry.py         # 线程安全 Registry base
│   ├── component.py        # Component protocol（ml+strategies 共用）
│   └── eval_config.py      # QualityGateConfig（跨 cli/eval）

不再在 core 中的文件（共 13 个）:
  ❌ strategy_config.py        (DEAD)
  ❌ compute_tracker.py        (DEAD)
  ❌ features.py               (DEAD)
  ❌ fin_normalize.py          (DEAD)
  ❌ reporting.py              (DEAD)
  ❌ config_base.py            (DEAD)
  ❌ _ic_kernels.py            (DEAD)
  ❌ cache/memory.py           (DEAD)
  → factors/commercial/_fin_cache.py        (was fin_cache.py)
  → factors/_oscillator_set.py              (was oscillator_set.py)
  → factors/champions/champion_set.py       (was champion_set.py)
  → evaluation/statistics/scoring/dimension_mapping.py  (已迁)
  → cli_commands/_dim_score_cache.py        (was dim_score_cache.py)
  → attribution/theme_config.py             (was theme_config.py)
  → attribution/theme_cache.py              (was theme_cache.py)
  → cli_commands/_shared.py                (was cli_utils.py)
  → cli_commands/_console.py               (was console.py)
```

---

## 八、附录 — 完整数据表（38 个 core 模块）

按外部引用数排序，`ext_cnt` = core 之外的 import 文件数，`pkg_cnt` = 涉及的不同顶层包数。

| module | ext_cnt | pkg_cnt | packages |
|---|---|---|---|
| `_ic_kernels` | 0 | 0 | (dead) |
| `strategy_config` | 0 | 0 | (dead) |
| `clock` | 0 | 0 | (pre-commit rule only) |
| `features` | 0 | 0 | (dead) |
| `config_base` | 0 | 0 | (dead) |
| `compute_tracker` | 0 | 0 | (dead) |
| `fin_normalize` | 0 | 0 | (dead) |
| `parallel` | 0 | 0 | (factor_batch 内部用) |
| `reporting` | 0 | 0 | (dead) |
| `cache/store` | 0 | 0 | (legacy FactorStore) |
| `cache/memory` | 0 | 0 | (dead) |
| `cache/manager` | 1 | 1 | tests |
| `champion_set` | 1 | 1 | tests |
| `data_quality_constants` | 1 | 1 | scripts |
| `dimension_mapping` | 1 | 1 | evaluation |
| `dim_score_cache` | 1 | 1 | cli_commands |
| `theme_cache` | 2 | 1 | cli_commands |
| `preprocess` | 2 | 2 | data, factors |
| `date_utils` | 2 | 2 | scripts, tests |
| `sync_lock` | 2 | 2 | cli_commands, tests |
| `lock` | 3 | 1 | tests |
| `exceptions` | 3 | 2 | data, tests |
| `registry` | 3 | 3 | evaluation, signals, tests |
| `fin_cache` | 4 | 2 | factors, tests |
| `transform` | 4 | 2 | evaluation, tests |
| `contracts` | 4 | 2 | ml, tests |
| `oscillator_set` | 4 | 3 | factors, scripts, tests |
| `factor_correlation` | 4 | 3 | evaluation, scoring, tests |
| `cli_utils` | 5 | 1 | cli_commands |
| `logging_config` | 6 | 4 | cli, cli_commands, factor_batch, scripts |
| `metrics` | 8 | 3 | evaluation, strategies, tests |
| `eval_config` | 9 | 4 | cli_commands, evaluation, scripts, tests |
| `md2html` | 12 | 2 | cli_commands, tests |
| `panel` | 12 | 4 | backtesting, cli_commands, evaluation, tests |
| `theme_config` | 13 | 4 | attribution, cli_commands, scripts, tests |
| `console` | 14 | 1 | cli_commands |
| `utils` | 15 | 5 | data, factors, output, scripts, tests |
| `fast_ic` | 17 | 5 | api, evaluation, scoring, scripts, tests |
| `field_mapping` | 19 | 5 | cli_commands, data_quality, factors, scripts, tests |
| `symbols` | 27 | 7 | cli_commands, data, data_download, experiments, scripts, tests |
| `types` | 30 | 10 | backtesting, cli_commands, evaluation, factors, ml, signals, strategies, timing_engine, visualization, scripts |
| `component` | 35 | 3 | ml, strategies, tests |
| `run_context` | 40 | 8 | api, backtesting, cli_commands, factor_batch, ml, signals, scripts, tests |
| `cli_output` | 60 | 3 | cli_commands, scripts, tests |
| `factor_cache` | 68 | 8 | cli_commands, evaluation, factors, ml, strategies, scripts, tests, experiments |
| `ic_core` | 79 | 7 | backtesting, cli_commands, evaluation, ml, examples, scripts, tests |
| `config` | 269 | 17 | 几乎所有顶层包 |

---

## 九、决策建议

**立即删除**（8 个 DEAD，0 风险）:
- strategy_config / compute_tracker / features / fin_normalize / reporting / config_base / _ic_kernels / cache/memory

**第一波迁移**（P1 + P2 + P3 + P7，纯单包私有，低风险）:
- fin_cache → factors/commercial/
- oscillator_set → factors/
- champion_set → factors/champions/
- cli_utils + console → cli_commands/

**第二波迁移**（P4 + P5 + P6，需协调依赖）:
- dimension_mapping + dim_score_cache → evaluation + cli_commands
- theme_config + theme_cache → attribution/

**保留为真 core**（约 27 个模块，覆盖跨 ≥3 顶层包的基础设施）

—— 注：本文档为静态分析结果，迁移动作需另起 PR 执行，详见 §六 工作量表。
