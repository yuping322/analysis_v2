# tach 分层违规分诊与修复计划（2026-08-15）

## 背景

CI 的 `test` job 挂在 `tach check` 上，**main 自己也是红的**（从 2026-07-31 起每一次
run 都是 `failure`）。本文把当前 99 条违规逐条分诊，给出可执行的修复顺序。

口径：`uv run tach check` 原始输出 99 行（同一文件同一目标的不同 import 行分开计），
按「文件:目标模块」去重后 93 条。下文统一用 **99 条原始计数**。

> **2026-08-15 结项：99 → 0，`tach check` 全绿。**
> 执行过程与逐条结论见文末「执行结果」。有两处当初判为"这轮不做"的，实际做下来
> 发现判断错了（`core → data`、`reporting → backtesting`），弯路一并记在那里。
> 唯一的行为变更是 signal_* 因子的注册时机，见文末。

## 一句话结论

**99 条里有 33 条根本不是代码问题，是 `tach.toml` 漏声明了合法的下行/同层依赖**；
另有 36 条集中在**一个 171 行的零依赖文件放错了包**。这两项处理掉就是 69/99，
且都不改业务逻辑。剩下 30 条才是需要设计决策的真实层级倒置。

## 分层基准

来自 `CLAUDE.md` 的架构声明（tach.toml 是它的机器可执行版本）：

```
Layer 3   应用层    cli_commands, ml, scoring, visualization
Layer 2.5 策略层    strategies
Layer 2   执行层    backtesting, timing_engine, signals, factor_batch
Layer 1   计算层    factors, evaluation, indicators
Layer 0   基础层    core, data, data_download   （层内序：core < data < data_download）
Layer -1  契约层    schemas                     （depends_on 必须永远为空）
```

层内序很重要：`core → data` 虽然同在 L0，但 `data` 依赖 `core`，所以
`core → data` 是倒置而不是同层互引。

---

## 类别 A：`tach.toml` 漏声明（33 条，**零代码改动**）

这些依赖方向全部合法（下行或同层），只是 `tach.toml` 里对应模块的 `depends_on`
没写全。改配置即可。

| 源 → 目标 | 条数 | 方向 |
|---|---:|---|
| `ml → backtesting` | 14 | L3→L2 下行 |
| `ml → visualization` | 5 | L3→L3 同层 |
| `ml → signals` | 5 | L3→L2 下行 |
| `signals → factors` | 4 | L2→L1 下行 |
| `ml → attribution` | 1 | L3→L0 下行 |
| `scoring → indicators` | 1 | L3→L1 下行 |
| `signals → evaluation` | 1 | L2→L1 下行 |
| `timing_engine → attribution` | 1 | L2→L0 下行 |
| `visualization → evaluation` | 1 | L3→L1 下行 |

### A-1 `ml → backtesting`：tach.toml 与 CLAUDE.md 直接矛盾（最优先）

`tach.toml:97` 声明：

```toml
path = "analysis_v2.ml"
depends_on = [core, data, indicators, factors, evaluation]   # 没有 backtesting
```

而 `CLAUDE.md` 硬规则第 4 条**要求**这条依赖存在：

> `ml/` 不得自带执行核心……收益/turnover/成本/指标计算必须委托给
> `backtesting/strategy_runner.py::execute_weights`（唯一执行原语）……
> （见 ADR-0005；`tests/test_architecture.py::
> test_ml_backtest_components_delegate_execution_core` 强制执行）

而且那条测试**是绿的**（`tests/test_architecture.py` 27 passed）。所以现状是：
**一条测试强制要求的依赖，被另一个门禁判为违规。** 代码是对的，配置是错的。

**动作**：把 `backtesting` 加进 `ml` 的 `depends_on`，并在旁边注明「本条依赖由
ADR-0005 强制要求，不得删除」，避免以后有人"顺手清理"掉。

### A-2 其余 8 组

同样是 `depends_on` 补齐。逐条确认方向合法（上表）后一次性改完。

**验收**：`tach check` 从 99 降到 66；`pytest tests/test_architecture.py` 仍 27 passed。

**风险**：低。只放宽约束、不收紧，不可能让原本通过的检查失败。

---

## 类别 B：一个文件放错包（36 条，**搬一个文件**）

`signals → ml` 全部 36 条来自 5 个文件（`signals/quant_lab/s1..s5`），
它们 import 的是**同一个模块**：

```
analysis_v2/ml/platform/primitives/quant_lab_factors.py
```

这个文件 171 行，docstring 写着 *"pure functions on wide DataFrames (date x symbol)"*，
**内部依赖为零**（只 import numpy / pandas），导出的是
`ma_signal` / `macd_hist` / `momentum` / `rsi` / `amihud_illiquidity` /
`long_term_reversal` 这类纯计算函数。

对照 `CLAUDE.md` 对 `indicators/` 的定义——「技术指标（MA, MACD, RSI 等，**纯函数**）」
——这个文件本来就该在 `indicators/`，放在 `ml/platform/primitives/` 下是历史遗留。

**动作**：
1. `analysis_v2/ml/platform/primitives/quant_lab_factors.py`
   → `analysis_v2/indicators/quant_lab_factors.py`
2. 改 6 个 import（`signals/quant_lab/s1..s5` 共 5 个 + `ml` 侧若有引用）
3. 在原位置**不留** re-export shim——留了等于违规照旧

**验收**：`tach check` 再降 36（到 30）；`pytest tests/signals/ tests/ml/` 全绿。

**风险**：低。零依赖纯函数模块，搬家不涉及行为。唯一要注意的是别漏改 import。

**注**：`ml → signals`（5 条，A 类）是**另一个方向**——`ml/quant_lab_pipeline.py`
import `signals.quant_lab` 的 S1~S5 信号类。这是 L3→L2 的合法下行，搬完 B 之后
依然存在，由 A-2 的配置补齐解决。

---

## 类别 C：真实层级倒置（30 条，需要设计决策）

按「修的紧迫性 × 改动面」排序。

### C-1 `schemas → core`（1 条）——契约层被污染，**性质最严重**

`tach.toml:14-16` 对这个模块写了一条不容商量的约束：

> 约束：本模块的 depends_on 必须永远为空。**一旦它开始依赖别的模块，
> "零依赖契约"这个性质就没了，core 也就无法再依赖它。**

而现在 `analysis_v2/schemas/contracts/market_data.py:28` 有：

```python
from analysis_v2.core.store.normalize import compute_missing_derived_fields  # noqa: PLC0415
```

代码里已经用延迟 import + 注释解释了（「`core.store.normalize` 依赖 pandas，
本文件属于零依赖的……」）——说明作者知道这有问题，用延迟 import 绕过了**运行时**
的循环，但**静态依赖关系仍然成立**，`schemas` 不再是零依赖契约层。

**动作（三选一，需决策）**：
- (a) 把 `compute_missing_derived_fields` 需要的那部分下沉到 `schemas` 内（若它本质是
  契约的一部分）
- (b) 反转控制：`schemas` 只声明「该表有哪些派生列」，实际计算由调用方（`core`/
  `data_download`）负责
- (c) 承认 `schemas` 不再是零依赖层，改 `tach.toml` 并**同步改掉那段注释和
  ADR**——但这等于放弃这一层的设计意图，不推荐

**建议 (b)**，它保住了契约层的性质，且改动局限在一处。

### C-2 `data → data_download`（2 条）——**真循环依赖**

`tach.toml:46` 声明 `data_download → data`，而代码里反过来也有：

```
analysis_v2/data/domains/market.py:26   from ...data_download.writer import write_table
analysis_v2/data/mixin.py:306           from ..data_download.writer import write_table  （延迟 import）
```

`tach.toml:2` 开着 `forbid_circular_dependencies = true`，这是**环**。同样用延迟
import 绕开了运行时问题，静态环仍在。

语义上也别扭：`data` 是**读**路径，`data_download` 是**写**路径，读路径里出现
「没读到就现场下载并落盘」的兜底，是 §7 那类隐式联网 fallback 的残留形态。

**动作**：把 `write_table` 的调用从 `data` 侧移除，改由调用方（`data_download` 或
CLI 编排层）在读到空之后显式触发下载。这与本仓库已经做过的
「删除 router.py 隐式联网 fallback」是同一类改造，有先例可循。

### C-3 `core → data`(4) + `core → factors`(4)（8 条）——已被文档记录的存量倒置

`tach.toml:29-36` 的注释已经点名过这批：

> 这些是真实的层级倒置（最底层反过来依赖 Layer 0/Layer 2），不是本次迁移引入的。
> 此处刻意保留其可见性而不是退回"不声明"来掩盖：**修掉它们需要把被依赖的能力
> 下沉或改成依赖注入，属于独立工作项。**

涉及 `data/context.py`（→ `data.build_production_view` /
`data.session_cache.SessionDataSource` / `data.sources.mootdx.MootdxLiveSource`）
和 2 处 `core → factors.base`。

**动作**：依赖注入。`data/context.py` 不应自己 import 具体实现，而应只持有
一个协议类型（`core/types.py::DataSourceLike` 已经存在），由 `data` 侧或应用层在
启动时注入具体 View。这是本轮已经铺好一半的路——`build_production_view()` 已经是
独立装配入口，只差把 `data_context` 的默认构造挪出去。

#### 2026-08-15 执行结果：`core → factors` 4 条已清零，`core → data` 4 条不能这么修

**`core → factors`（4 条）已修**，切法是"清单留下、行为搬走"：

- `core/oscillator_set.py`：`OSCILLATOR_FACTOR_NAMES` / `is_oscillator()` 是零依赖
  数据，留在 core；`mark_oscillators_deprecated()` /
  `assert_all_oscillators_deprecated()` 要读写 FactorRegistry 里的因子实例，
  搬到 `factors/oscillator_sweep.py`。顺带消掉一个真实的环——
  `factors/base.py::_ensure_loaded()` 本来就在调 core 里的那个 sweep，
  两边各用延迟 import 错开，依赖图上是 `core ⇄ factors`。
- `core/champion_set.py`：25 代表清单和家族标签留下；`registered_factors()` /
  `missing_from_registry()` 搬到 `factors/champion_set_filter.py`。唯一的 core 侧
  消费者 `FactorCache.load_champion_panel` 改成注入
  （`only_registered: bool` → `registered: set[str] | None`）。

**`core → data`（4 条）也已修**，但**不是**用"依赖注入"修的——我先按上面写的
思路试了一遍，走不通，然后才找到对的解法。记录这个弯路，因为结论正相反。

第一版思路是把 4 处延迟 import 换成注册制（`data/__init__.py` 被 import 时注册
工厂）。实测证明不行：

```
$ python -c "import analysis_v2.factors.base; print('analysis_v2.data' in sys.modules)"
False
```

`DataSourceContext.get_data_source()` 的语义是"没有已设置的数据源就**按需把数据层
拉起来**"，那 4 处延迟 import 就是拉起动作本身。改注册制后，只 import factors 的
场景（也就是**所有因子的取数路径**）会拿不到默认源。

**对的解法是把 `DataSourceContext` 搬回 data 层**——因为它本来就属于那里。
线索写在 `data/stock_pools.py` 自己的 docstring 里：

> 原来放在 `data/` 是为了避开 `core → data` 的反向依赖（`get_stock_pool()` 当时
> 要靠 `analysis_v2.data` 的便捷 API 拉指数成份股）。P6 把 `DataSourceContext`
> 搬进 `core/data_context.py` 后，这个理由已经不成立

也就是说：**这 4 条违规正是 P6-A3 那一步引入的**，`stock_pools` 跟着搬进 core 是
连锁反应。本次是有据可依的回退：

- `core/data_context.py` → `data/context.py`
- `core/stock_pools.py` → `data/stock_pools.py`（覆盖那个 20 行的 re-export shim）
- 149 个文件的 import 路径机械替换

装配动作**一行没改**，只是整体挪进了 data 包内——原来的 `from ..data import
build_production_view` 变成同包的 `from . import build_production_view`，
跨层问题自然消失。实测 `get_data_source()` 照旧自动拉起 `SessionDataSource`，
`analysis_v2.data` 的公开 API（`DataSourceContext` / `get_data_source`）不变。

教训：**当一个底层模块"必须"依赖上层时，先问它是不是本来就该住在上层**，
而不是急着搭注入脚手架。

**改动面中等，风险中等**（碰的是全局 DataSourceContext 的初始化路径）。建议单独排期，
配全量回归。

### C-4 `evaluation → backtesting`（9 条）——L1 依赖 L2

9 条来自 6 个文件：

```
evaluation/gates/oos_gate.py:44              ← backtesting.walk_forward.PurgedWalkForwardConfig
evaluation/pool_filters.py:51                ← backtesting.execution.check_price_limit
evaluation/reporting/factor_report.py:120    ← backtesting.types.BacktestConfig
evaluation/reporting/factor_report.py:299    ← backtesting.runner.BacktestRunner
evaluation/reporting/oos_certificate.py:35   ← backtesting.walk_forward.PurgedWalkForwardConfig
evaluation/reporting/oos_certificate.py:77-78← backtesting.walk_forward.*
evaluation/reporting/unified.py:157-158      ← backtesting.runner / types
```

看得出两类：
- **`reporting/*`**（5 条）：报告要跑回测拿曲线——这类"评估报告"本质是应用层行为，
  放在 L1 的 `evaluation` 里就注定要向上依赖。
- **`gates/` 和 `pool_filters`**（4 条）：只用了 `PurgedWalkForwardConfig`（一个配置
  dataclass）和 `check_price_limit`（一个纯判断函数）——这两个**本身不该住在
  backtesting 里**，是可以下沉的。

**动作**：
- 先摘低垂果实：`PurgedWalkForwardConfig` 下沉到 `core/types.py` 或
  `evaluation/types.py`；`check_price_limit` 下沉到 `indicators/` 或 `core/`。
  这样 4 条直接消失。
- `reporting/*` 那 5 条单独决策：要么把 `evaluation/reporting/` 整体提到 L3
  （成为独立的 `reports` 包），要么承认它是 evaluation 的应用子层、比照
  `factors.champions` 的做法给一个显式的 tach 子模块豁免。

#### 2026-08-15 实测：子模块豁免这条路**走不通**，原因是真实的环

选了"比照 champions 给子模块豁免"之后实际改 `tach.toml` 验证，`tach check`
直接拒绝，报的不是违规而是环：

```
❌ Circular dependency detected for module 'analysis_v2.evaluation'
❌ Circular dependency detected for module 'analysis_v2.evaluation.reporting'
❌ Circular dependency detected for module 'analysis_v2.backtesting'
```

`champions` 之所以能豁免，是因为它是**叶子**——`factors` 不 import 它（本轮把
`factors/graduation.py` 搬进 `champions/` 之后更是彻底不 import）。`reporting`
不是叶子，两个方向的边都真实存在：

- `evaluation/__init__.py:31-32` 直接 `from .reporting.oos_certificate import ...`
  / `from .reporting.unified import UnifiedEvaluator`（`UnifiedEvaluator` 是
  文档里写明的"对外统一入口"），`pipeline/engine.py:23` 同理；
- `reporting/*` 反过来 import `..protocol` / `..unified_types` /
  `..panel_utils` / `..pool_filters` / `..gates`。

于是 `evaluation ⇄ evaluation.reporting`；再叠加 `backtesting → evaluation`
（`factor_gauntlet.py:50` 等 4 处）就形成三元环。

顺带验证了两个候选补救，都不划算：

1. **把 `backtesting → evaluation` 收窄成 `→ evaluation.statistics`**（那 4 处
   确实全指向 statistics，且 `statistics/__init__.py:5` 自己就写着"不能 import
   backtesting / evaluation.reporting"）。三元环确实断了，只剩
   `evaluation ⇄ reporting` 这个二元环。但把 `statistics` 声明成独立 tach 模块的
   代价是**违规数 27 → 76**：所有 `depends_on = evaluation` 的消费方（cli_commands
   / ml / scoring / ...）都得再补一条 `evaluation.statistics`。净亏。
2. **拆得更细**（把 `protocol`/`unified_types`/`panel_utils` 各自声明成模块，
   让 `evaluation` 根只出不进）理论上能消环，但那是为 5 条违规重写整个
   evaluation 的 tach 拓扑，收益比不成立。

**结论**：这 5 条不是配置能解决的，配置层面唯一诚实的表达就是**留着可见**——
与 `tach.toml:26-35` 对 `core → data`/`core → evaluation` 的处理同一原则
（"此处刻意保留其可见性而不是退回『不声明』来掩盖"）。真要清零只剩原方案的
另一半：把 `evaluation/reporting/` 提到 L3 独立成 `reports` 包，
同时把 `evaluation/__init__.py` 的 `UnifiedEvaluator` 出口一起搬走——
那是一次公开 API 迁移，应当单独排期，不该混在门禁清理里。

### C-5 `factors → evaluation`(3) + `factors → factors.champions`(4)（7 条）——豁免正在泄漏

`tach.toml:57-63` 刻意把 `factors.champions` 拆成独立子模块，让它单独持有
evaluation 豁免，**目的是让 `factors` 主层保持「不依赖 evaluation」的干净状态**。

但现在 `analysis_v2/factors/graduation.py:17-22` 反过来 import 了 champions，
于是 `factors` 又间接依赖上了 evaluation——**豁免的意义被抵消了**。
另有 3 条 `factors → evaluation` 是直接依赖（`evaluation.statistics.regime.classifier`）。

**动作**：把 `graduation.py` 移进 `factors/champions/`（它做的就是"冠军毕业"，
本来就属于那个子包）；`regime.classifier` 那条单独看是否可下沉。

### C-6 `factors → signals`(2) + `evaluation → factor_batch`(1)（3 条）

零散的 L1→L2 上行。`factors/synergy_factor.py` → `signals.breakthrough`、
`signals.signal_factors`；`evaluation` → `factor_batch.batch_engine`。
量小，逐条看是下沉还是反转即可，放在最后处理。

---

## 执行顺序

| 步骤 | 内容 | 消除条数 | 累计剩余 | 代码改动 | 风险 |
|---|---|---:|---:|---|---|
| 1 | 类别 A：补 `tach.toml` 的 `depends_on` | 33 | 66 | 无 | 低 |
| 2 | 类别 B：`quant_lab_factors.py` → `indicators/` | 36 | 30 | 搬 1 文件 + 6 处 import | 低 |
| 3 | C-1 `schemas → core`（需先决策 a/b/c） | 1 | 29 | 小 | 低 |
| 4 | C-5 `graduation.py` → `champions/` | 4~7 | 22~25 | 搬 1 文件 | 低 |
| 5 | C-4 低垂果实（下沉 2 个符号） | 4 | 18~21 | 小 | 低 |
| 6 | C-2 拆 `data → data_download` 环 | 2 | 16~19 | 中 | 中 |
| 7 | C-3 `core` 依赖注入 | 8 | 8~11 | 中 | 中 |
| 8 | C-4 `reporting/*` 归属决策 + C-6 零散 | 8~11 | **0** | 中 | 中 |

前两步就能把 99 → 30，且**不碰任何业务逻辑**。

## 验收

每一步之后：

```bash
uv run tach check                      # 条数只减不增
pytest tests/test_architecture.py -q   # 必须保持 27 passed
pytest tests/ -q --no-cov -n 4 \
  --ignore=tests/data/test_tushare_live_smoke.py \
  --ignore=tests/data/test_live_operations_smoke.py \
  --deselect "tests/perf/test_memory_smoke.py::test_peak_memory_below_baseline"
# 与 181 failed 基线逐条 diff，只减不增
```

> `test_memory_smoke` 必须 deselect：它是全市场 × 全年（`symbols=None` + 243 个
> 交易日），有完整交易日历时要跑数小时。见 `docs/reference/data_sync_runbook.md` §11。

## 两个必须先定的决策

1. **C-1 选哪个方案**——直接决定 `schemas` 这一层还要不要保持"零依赖契约"的定位。
2. **`evaluation/reporting/` 的归属**——提到 L3 独立成包，还是比照 `champions`
   给子模块豁免。这决定 C-4 那 5 条是"修"还是"承认"。

在这两点定下来之前，步骤 1、2、4、5 可以先做，它们互不依赖、也不受这两个决策影响。

### 决策结果（2026-08-15）

1. **选 (b) 反转控制** —— 已落地（commit `3456f0d`）：`schemas` 只声明
   `fill_missing_ohlc_derived=True`，计算搬到 `data_download/writer.py`。
   附带写了 `tests/test_schemas_zero_dependency.py`，用 AST 静态检查，
   **延迟 import 也躲不过**（上一次就是被延迟 import 蒙混过去的）。
2. **选"给子模块豁免"** —— **实测走不通**，见上文 C-4 小节的环。已把 5 条留在
   违规列表里保持可见，并把"提到 L3"作为唯一剩余方案单独排期。

### 执行结果

| 步骤 | 动作 | 预期消除 | 实际剩余 | 状态 |
|---|---|---|---|---|
| 1 | 配置补声明（含 `ml → backtesting` 这条被测试强制、却被 tach 判违规的） | 33 | 66 | ✅ `3b0f97e` |
| 2 | `quant_lab_factors.py` → `indicators/` | 36 | 30 | ✅ `3b0f97e` |
| 3 | C-1 (b) 反转控制 | 1 | 29 | ✅ `3456f0d` |
| 4 | `graduation.py` → `champions/` | 2 | 27 | ✅ `6294bb1` |
| 5 | 下沉 `PurgedWalkForwardConfig` + `check_price_limit` | 4 | 23 | ✅ `2f51bd0` |
| 6 | `cli_commands` 补声明 `factors.champions` + 突破检测器注入 | 3 | 20 | ✅ `7f00297` |
| 7 | 市场状态分类器 → `indicators/regime.py` | 3 | 17 | ✅ `4df4c36` |
| 8 | `core → factors`：清单留下、查注册表的搬到 factors | 4 | 13 | ✅ `c422933` |
| 9 | `write_table` → `core/store/` | 2 | 11 | ✅ `badac67` |
| 10 | 删 `FactorSpec.strategy_config` 死分支 | 1 | 10 | ✅ |

| 11 | `DataSourceContext` + `stock_pools` 搬回 data | 4 | 6 | ✅ |
| 12 | signal_* 桥接因子注册责任移到 signals | 1 | 5 | ✅ |
| 13 | 回测能力经 `core/backtest_hooks.py` 注入 | 5 | **0** | ✅ |

## 99 → 0，清零

最后三组当初都被判为"需要结构性迁移、这轮不做"，实际做下来有两组的判断是**错的**，
值得记下来：

**`core → data`（4 条）**——我先按计划里写的"依赖注入"试，走不通（那 4 处延迟
import 就是 `get_data_source()` 的装配动作本身）。正确解法是**把
`DataSourceContext` 搬回 data 层**，因为它本来就属于那里：`data/stock_pools.py`
的 docstring 白纸黑字记着这 4 条是 P6-A3 把它迁进 core 时引入的。装配动作一行
没改，只是整体挪进 data 包内，`from ..data import ...` 变成同包的
`from . import ...`，跨层问题自然消失。
**教训：当底层"必须"依赖上层时，先问它是不是本来就该住在上层。**

**`evaluation.reporting → backtesting`（5 条）**——"提到 L3 独立成包"这条路确实
走不通（`evaluation/__init__.py`、`pipeline/*`、`gates/oos_gate.py`、
`statistics/fast_batch_evaluator.py` 五处反向依赖 reporting，加上
`factors/champions`（L1）与 `strategies/risk`（L2.5）都在用
`reporting.oos_certificate`，整体上移会把这些全变成反向）。但**不需要**搬包：
越界的只有 3 个符号（`BacktestRunner` / `BacktestConfig` /
`purged_walk_forward_backtest`），它们是执行核心、按 ADR-0005 必须留在
backtesting，所以改由 `core/backtest_hooks.py` 注入。零 API 变更，5 条全消。

**`factors → signals`（1 条）**——这条的判断是对的，确实有行为变更，见下。

### 唯一的行为变更：signal_* 因子的注册时机

`factors/signal_factors.py` 存根已删，`signals/__init__.py` 改为自己触发注册。
代价是**只 import factors 时那 25 个 signal_* 因子不在 FactorRegistry 里**
（实测 0 vs 25）。为了让这个退化可诊断，`FactorRegistry.get()` 对
`signal_` 前缀的 miss 给了专门的提示：

```
Unknown factor: signal_ma_cross。signal_* 因子由 analysis_v2.signals 在被 import
时注册，请先 `import analysis_v2.signals` ... 后重试。
```

正常链路（CLI / api / 回测）都在 signals 之上，不受影响。

