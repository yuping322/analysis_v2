# 单策略平台收敛：合成收敛 / 接口重构 / 搬迁清单

> **状态**: 详细设计 · **日期**: 2026-09-01
> **依据**: ADR-0014《项目定位收敛为「单策略研究平台」》
> **范围**: 只给设计与契约，不含实现
> **配套**: `docs/research/single_strategy_scope_and_duplication_20260901.md`（背景与重复清单）

---

## 0. 三件事，一个顺序

```
S1  5 份因子合成收敛成 1 份        →  不改数学，逐值不变
S2  策略接口拆成 alpha/选股/执行   →  等权路径逐值不变
S3  一组参数 → 一行结果            →  对外唯一出口
S0  组合优化等模块整体搬去暂存包    →  可与 S1 并行，无依赖
```

风控（约束求解）**本期不做**。S2 的接口设计保证将来接入时只是"多一个建仓实现"，
不需要改上层签名——这是 S2 唯一的前瞻性要求，其余一律按当前需要设计。

---

## 1. S1：5 份合成收敛成 1 份

### 1.1 现状与根因

五份实现（行数为所在文件）：

| # | 位置 | 行数 | 会什么 |
|---|---|---|---|
| 1 | `strategies/_runtime/weight/compose.py` | 1196 | equal / ic_weighted / ir_weighted / rolling_ic / risk_parity / inverse_vol / corr_penalized / return_drawdown_ratio / cap_weights / decay_gated |
| 2 | `backtesting/strategy_compose.py:161 compose_factors` | 782 | equal / ic_weighted / rank_composite / **pc1_anchor** / **pca_ridge** / **regime_conditional** |
| 3 | `backtesting/multi_factor.py:20` | 121 | `weight_scheme` 字符串分派 |
| 4 | `ml/platform/components/fusion/weighted_combiners.py:143` | 259 | ICWeighted / IRWeighted / RollingICWeighted |
| 5 | `factors/cross_section_ops.py:88 build_composite` | — | rank 加权 |

**根因不是"没人抽函数"，是第 1 份的算子协议绑死了策略层的数据结构**：

```python
# strategies/_runtime/registry.py — 现协议
def __call__(self, factor_panels, returns_panel, close_panel, meta: Any, **kwargs) -> DataFrame
```

`meta` 是 `StrategyMeta`（策略层 Layer 2.5 的数据类）。算子一旦要求 `StrategyMeta`，
它就**不可能**下沉到 Layer 1，于是别处要用只能重抄一份。

**好消息**：实测这 10 个算子对 `meta` 的使用面极小——全文件只读了 3 个字段：

```
4 次  meta.directional_weights
3 次  meta.weights
3 次  meta.weight_compose
```

把这 3 个字段提成显式入参，算子就与策略层彻底无关，可以原样下沉。

### 1.2 目标包结构

```
analysis_v2/factors/combine/
├── __init__.py        公开 API：combine / list_ops / CombineSpec / CombineOp
├── spec.py            CombineSpec（现 WeightComposeSpec 的层无关版本）
├── registry.py        CombineOp 协议 + 注册表（从 _runtime/registry.py 拆出）
├── standardize.py     zscore / rank_pct / raw（从 _runtime/weight/standardize.py 平移）
└── ops/
    ├── linear.py      equal
    ├── ic.py          ic_weighted / ir_weighted / rolling_ic
    ├── vol.py         risk_parity / inverse_vol
    ├── corr.py        corr_penalized
    ├── perf.py        return_drawdown_ratio
    ├── decompose.py   pc1_anchor / pca_ridge          ← 从第 2 份迁入
    └── decorators.py  cap_weights / decay_gated
```

放 `factors/` 而不是 `core/`：合成要用到截面 rank/zscore/中性化，
这些已经在 `factors/cross_section_ops.py`；放 `core/` 会把 `core` 变成算法层。

### 1.3 唯一入口

```python
def combine(
    panels: Mapping[str, pd.DataFrame],          # 因子名 → date×symbol
    *,
    spec: CombineSpec,                           # 算法名 + 算法参数
    factor_weights: Mapping[str, float] | None = None,  # 先验权重/方向；None = 等权
    returns: pd.DataFrame | None = None,         # 前向收益；IC 族必需
    close: pd.DataFrame | None = None,           # 收盘价；vol 族必需
    standardize: str = "zscore",
) -> pd.DataFrame:                               # date×symbol 分数（不是权重）
```

```python
@dataclass(frozen=True)
class CombineSpec:
    op: str = "equal"
    window: int = 60
    min_periods: int = 20
    clip_ic: float = 0.05
    extra: Mapping[str, Any] = field(default_factory=dict)   # 算子专属参数
```

`extra` 是对现状的一处修补：T9 的四个算子（`corr_penalized` 的 `gamma`、
`cap_weights` 的 `cap` 等）现在只能"通过 `Strategy.generate(**kwargs)` 传"
（见 `strategies/config.py:69-72` 的注释），等于参数没有契约、无法序列化、
无法进参数扫描。收进 `extra` 后，一个 `CombineSpec` 就能完整描述一次合成。

### 1.4 算子协议（层无关）

```python
class CombineOp(Protocol):
    def __call__(
        self,
        panels: Mapping[str, pd.DataFrame],
        *,
        factor_weights: Mapping[str, float] | None,
        spec: CombineSpec,
        returns: pd.DataFrame | None,
        close: pd.DataFrame | None,
    ) -> pd.DataFrame: ...
```

四条约束（沿用现协议已有的、去掉不该有的）：

1. **无状态、可重入**：同样输入两次调用结果逐位相同 —— 保留
2. **不修改入参** —— 保留
3. **不落盘、无隐藏缓存** —— 保留
4. **不认识任何 Layer ≥ 2 的类型** —— 新增（这是这次收敛的全部意义）

**`decay_gated` 的反向依赖要切断**：它现在 import
`strategies.risk.decay_monitor.DecayMonitor`（Layer 1 → Layer 2.5，方向违规）。
处置：改为结构化协议注入，算子只声明它需要一个"能对因子给出衰减判定的东西"：

```python
class DecayVerdictSource(Protocol):
    def evaluate_against_value(self, ...) -> Any: ...
```

调用方（策略层）继续传 `DecayMonitor` 实例，运行时行为不变，方向违规消失。

### 1.5 五个旧家的处置

| 旧家 | 处置 | 数值影响 |
|---|---|---|
| 1 `strategies/_runtime/weight/compose.py` | 保留文件，改为**适配器薄壳**：把 `meta` 拆成 `factor_weights` / `spec` 三个字段后转发给 `combine()`。107 个存量调用点一行不改 | 无 |
| 2 `backtesting/strategy_compose.py::compose_factors` | `equal` / `ic_weighted` / `rank_composite` 直接映射到新 op；`pc1_anchor` / `pca_ridge` **迁入** `ops/decompose.py`（这是第 2 份独有的能力，不能丢）；`regime_conditional` 不是合成算法而是分支调度，留在原地改为调 `combine()` | 无 |
| 3 `backtesting/multi_factor.py` | `weight_scheme` 字符串直接映射成 `CombineSpec(op=...)` | 无 |
| 4 `ml/platform/components/fusion/weighted_combiners.py` | 三个 combiner 内部改调 `combine()`，删掉 fork 的算法体；**`_fusion_adapter.py` 漂移检测器整个删除**（分叉消失后它没有存在意义） | 无（若有差异说明本来就在漂，需在提交信息里逐值记录） |
| 5 `factors/cross_section_ops.py:88 build_composite` | 变成 `combine(spec=CombineSpec("equal"), standardize="rank_pct")` 的薄壳 | 无 |

### 1.6 验收

沿用 `tests/backtesting/test_engine_parity.py` 已经证明有效的**黄金快照**做法：

1. 迁移**前**：对 5 个入口各写一个固定种子的合成面板快照测试，冻结当前输出的具体数值
2. 迁移**后**：同一批快照必须逐值相同（`rtol=1e-9`）
3. 架构测试新增：`factors/combine/` 下不得出现 `from analysis_v2.strategies` /
   `backtesting` / `ml` 的 import
4. 架构测试新增：`strategies/` / `backtesting/` / `ml/` 内不得再出现新的合成实现
   （检测手法：这三个包内不得定义接收 `factor_panels`-like 参数并返回 composite 的
   新函数；机械判据用"不得 import `scipy.stats.spearmanr` 做因子加权"这类
   已有的棘轮式断言）

**任何一个快照对不上就停下来查，不要顺手接受新值**——这次迁移的全部价值就是
"数学一份、数值不变"。

---

## 2. S2：接口参数怎么设计最合理

### 2.1 现状问题

`strategies/protocol.py:45`：

```python
def generate(self, factor_panels, close_panel, **kwargs) -> DataFrame   # 权重
```

三个毛病：

1. **一个函数干三件事**：打分、选股、配权揉在一起（`protocol.py:244`
   `_row_topk_equal_weights(composite, meta.top_k)` 就是写死的等权买前 k 只）
2. **参数走 `**kwargs`**：算子专属参数没有契约，不能序列化，不能进参数扫描
3. **无法只测一段**：想验证"打分对不对"必须跑完整回测

### 2.2 目标：四个数据类，三段装配

```python
# ── 第 1 段：打分 ────────────────────────────────────────────
@dataclass(frozen=True)
class AlphaSpec:
    name: str
    factors: Mapping[str, float]          # 因子名 → 先验权重/方向（等权就全填 1.0）
    combine: CombineSpec = CombineSpec()  # 怎么合成（§1.3）
    standardize: str = "zscore"
    neutralize: tuple[str, ...] = ()      # ("industry", "size")

# ── 第 2 段：个股（选股 + 配权）──────────────────────────────
@dataclass(frozen=True)
class SelectionSpec:
    universe: str = "all"                 # all / csi300 / csi500 / csi1000 / top{N}
    exclude: tuple[str, ...] = ("st", "suspended", "new_listing")
    top_k: int = 30
    weighting: str = "equal"              # equal（当前唯一实现）
    rebalance_days: int = 5

# ── 第 3 段：执行与成本 ──────────────────────────────────────
@dataclass(frozen=True)
class RunSpec:
    start: str | None = None
    end: str | None = None
    costs: TradingCosts = DEFAULT_COSTS
    execution_lag: int = 1
    benchmark: str | None = None

# ── 合起来就是一条策略 ──────────────────────────────────────
@dataclass(frozen=True)
class StrategySpec:
    name: str
    alpha: AlphaSpec
    selection: SelectionSpec = SelectionSpec()
    run: RunSpec = RunSpec()
```

### 2.3 为什么是这四个而不是别的

| 设计选择 | 理由 |
|---|---|
| **三段各自是 frozen dataclass，不是 kwargs** | 可序列化 → 可落 YAML → 可进参数扫描 → 可做结果溯源。现在的 `**kwargs` 三样都做不到 |
| **`factors` 用 `Mapping[str, float]` 而不是 `tuple[str, ...]`** | 因子方向（正/负向）是因子的固有属性，等权也要能写 `-1.0`。用 tuple 就得再开一个 `directions` 字段，等于把一件事拆两处（现在 `StrategyMeta` 就同时有 `weights` 和 `directional_weights` 两个字段，正是这个毛病） |
| **`weighting` 现在只有 `"equal"` 一个取值** | **故意的**。这就是将来接约束求解的插座：加一个 `"optimized"` 实现即可，`AlphaSpec` / `SelectionSpec` / `RunSpec` 的签名一个字不改。本期不实现它，但位置留出来 |
| **`universe` / `exclude` 放第 2 段而不是第 3 段** | 股票池决定"能买什么"，属于选股；成本决定"买了亏多少"，属于执行。混在一起会导致"换个股票池要重跑执行层"这种无意义耦合 |
| **不设 `ConstraintSet` 字段** | ADR-0014 已把约束移出。留一个永远为 `None` 的字段就是重演 `StrategyMeta.constraints` 的死字段 |

### 2.4 执行接口

```python
def run(spec: StrategySpec, ctx: DataContext) -> StrategyReport: ...

@dataclass(frozen=True)
class StrategyReport:
    spec: StrategySpec                 # 原样带回，保证结果可溯源
    metrics: Mapping[str, float]       # 年化/夏普/最大回撤/换手/成本/胜率
    weights: pd.DataFrame              # date × symbol
    nav: pd.Series                     # 逐日净值
    alpha: pd.DataFrame                # date × symbol 分数（诊断用，可选落盘）
```

三段可以单独调用，这是与现状最大的差别：

```python
a = build_alpha(spec.alpha, ctx)          # 只想看分数
w = build_weights(a, spec.selection, ctx) # 只想看权重
r = execute(w, spec.run, ctx)             # 只想看收益（内部走 execute_weights）
```

### 2.5 与 `Strategy.generate()` / ADR-0007 的关系

`generate()` **保留**，但从"策略作者手写的算法"降级为"三段装配的固定实现"：

```python
def generate(self, factor_panels, close_panel, **kwargs) -> pd.DataFrame:
    a = build_alpha(self.spec.alpha, ...)
    return build_weights(a, self.spec.selection, ...)
```

ADR-0007"策略的唯一形态是 `Strategy` 协议"结论不变；变的是**策略作者写什么**
——从写 `generate()` 变成写 `StrategySpec`。需要一条 ADR 修订 ADR-0007 的这一条，
建议与 S2 实现一起提交。

### 2.6 迁移与兼容

`StrategyMeta` 有 107 个存量调用点，不能一次性换掉。做法：

1. 新增 `StrategySpec`，与 `StrategyMeta` 并存
2. 写 `StrategyMeta → StrategySpec` 的单向转换函数（字段是子集关系，可机械映射）
3. `WeightedCompositeStrategy` 内部改走新路径，外部构造签名不变
4. 存量策略逐个迁移，每迁一个跑一次逐值快照
5. 全部迁完后再删 `StrategyMeta`——**不在 S2 内做**

---

## 3. S0：整块搬迁清单与技术方案

### 3.1 暂存包的形态

```
仓库根/
├── analysis_v2/          ← 单策略平台（本项目）
└── portfolio_lab/        ← 暂存包，待迁出到独立项目
    ├── README.md         说明"这里的代码即将迁出，不要新增依赖"
    ├── portfolio/        ← backtesting/portfolio/
    ├── risk_model/       ← factors/risk_model/
    ├── optimization.py   ← backtesting/optimization.py
    ├── attribution/      ← backtesting/attribution.py + attribution_report.py
    └── diagnostics.py    ← backtesting/holdings_diagnostics.py
```

选平行顶层包而不是 `analysis_v2/_deprecated/`，理由：

- 迁出时是 `git mv portfolio_lab/ ../new_project/` + 改 import 前缀，**一步完成**
- 放在 `analysis_v2/` 内部则 tach / mypy / pytest 的配置都要写例外，且新代码
  很容易"顺手 import 一下"
- 与 ADR-0006 挖掘退役（直接删除 + git tag）的差别在于：那次是**不要了**，
  这次是**要搬走**，两种处置对应两种手法

### 3.2 搬迁清单（第一批，约 4900 行）

| 搬什么 | 行数 | 谁在用它 | 断链手法 |
|---|---|---|---|
| `backtesting/portfolio/`（6 文件） | 1330 | `ml/platform/components/portfolio/qp_optimizer.py`、`strategies/config.py`（TYPE_CHECKING）、`strategies/_runtime/fields.py` | qp_optimizer 一并搬；两处 strategies 引用随 `constraints` 字段一起删 |
| `factors/risk_model/`（8 文件） | 1204 | `backtesting/attribution.py:24`、`holdings_diagnostics.py:36`（**都是 TYPE_CHECKING**） | 两个消费方一并搬 |
| `backtesting/optimization.py`（MVO / 风险平价 / Black-Litterman / 有效前沿） | 506 | 需先扫调用点 | 见 §3.3 步骤 1 |
| `backtesting/attribution.py` + `attribution_report.py` | 793 | — | 随 risk_model 走（因子归因离开风险模型没有意义） |
| `backtesting/holdings_diagnostics.py` | — | — | 同上 |
| `ml/platform/components/portfolio/` | — | ml 内部 | 一并搬 |

**注意两处容易漏的引用**（都只是文档字符串，不是代码依赖，改文字即可）：

- `core/exceptions.py:56` 提到 `backtesting/portfolio/diagnostics.py::ConstraintDiagnostics`
- `core/utils.py:657` 提到 `factors/risk_model/factor_returns.py`

### 3.3 搬迁步骤（每步都可单独回滚）

1. **扫调用点**：对每个待搬模块跑
   `grep -rn "<模块路径>" --include=*.py analysis_v2 tests scripts`，
   产出一张完整的调用点表。**不允许凭印象搬**——`optimization.py` 的调用面
   目前未知，必须先扫。
2. **建包 + `git mv`**：一次搬一个模块，保持 git 的重命名追踪
   （`git mv` 而非删除后新建，否则 blame 断掉）。
3. **改 import 前缀**：`analysis_v2.backtesting.portfolio` → `portfolio_lab.portfolio`，
   机械替换。
4. **删死引用**：`StrategyMeta.constraints` 字段 + `_runtime/fields.py:188-201`
   的 T3 字段注册 + `strategies/config.py:54-55` 的 TYPE_CHECKING import。
5. **搬测试**：`tests/backtesting/test_portfolio_*.py`、`test_constraint_translation.py`、
   `tests/contract/test_constraint_set.py`、`tests/ml_platform/test_portfolio.py`
   一并移到 `portfolio_lab/tests/`，并从主 CI 的 pytest 路径中排除。
6. **加架构护栏**：`tests/test_architecture.py` 新增
   `test_no_portfolio_lab_import`——`analysis_v2/` 下任何文件不得出现
   `import portfolio_lab` / `from portfolio_lab`。这条是 ADR-0014 硬规则 1 的执行。
7. **改配置**：`tach.toml` 的 `exclude` 加 `portfolio_lab`；
   `pyproject.toml` 的 packages 不包含它（它不是本项目的发布产物）。
8. **标注失效文档**：在 `docs/design/alpha_backend_detailed_design_20260820.md`
   与三份九家管理人分析文档的文首加一行"已按 ADR-0014 移出主链"。

### 3.4 第二批（待定，不在本期）

以下**先不动**，但需要你在 S1/S2 完成后决定：

| 模块 | 行数 | 待定理由 |
|---|---|---|
| `ml/`（含 `ml/platform` 21150 行） | 27061 | ADR-0009 已把它定为"独立旁挂的分数工厂"，产物靠文件搬运，与主链零耦合。它产出的是 alpha，理论上在单策略范围内；但 21k 行的 platform 执行框架显然超出"最少的事"。建议 S3 之后单独评估 |
| `ml/models/torch_backend/`（T8） | — | ADR-0014 已列为范围外，但它在 `ml/` 内部，随 `ml/` 一起决定 |
| `data/providers/`（T5 PIT Provider） | 555 | 单策略也需要股票池与 ST 剔除（`SelectionSpec.universe` / `exclude` 就靠它），**建议留下** |
| `backtesting/risk_*.py`（8 个文件） | 1499 | 是回测诊断（回撤/波动/压力测试），不是组合优化，**建议留下** |
| `scoring/`（ETF/基金评分） | 5154 | 与个股单策略无关，但也不属于 `portfolio_lab`。属于第三个方向，单独决定 |

---

## 4. 关于 `engine.py::single_factor_backtest`（澄清）

你的直觉是对的：**单因子回测和单策略回测确实是两回事**，而且仓库自己早就写清楚了。
我上一轮把它和 `strategy_compose` 并列成"第三条重复执行路径"，这个说法**不准确**，
在此更正。

### 4.1 它到底是什么

`backtesting/engine.py:216`，849 行，是一个 **vectorbt 驱动的事件驱动回测器**：

- 输入是**一个因子**，按 `n_quantiles` 分档，**rank 越过阈值触发 entry / exit**
- 不是"每隔 N 天重算一次权重矩阵"，是"排名掉出分位就平仓"
- 自带 bootstrap 显著性检验、行业限仓、止损、涨跌停过滤

`execute_weights` 那条路是完全不同的范式：**输入权重矩阵，固定周期调仓**。
两者语义不同，**不能机械互换**——ADR-0005 的"已知缺口"一节专门论证过这件事：

> 语义上与 `run_strategy_backtest`/`unified_bt` 的"周期性重新算权重矩阵"模型不同，
> **不是**第二条可以机械替换的执行路径……机械替换会悄悄改变换手/持仓时间语义，
> 可能影响真实因子研究的排名结论。

所以：**它的存在本身不是问题**，ADR-0005 是有意保留的。

### 4.2 那真正的问题是什么

两条，都比"重复实现"具体：

**问题一：它被拿去回测多因子策略了。**
`backtesting/strategy_compose.py:497 _backtest_default` 把多因子合成出的
composite 当成"一个因子"喂给 `single_factor_backtest`，然后返回：

```python
"turnover": 0.0,      # ← 写死的常量
```

事件驱动引擎不产出周期换手率，于是这里直接填了 0。也就是说**走这条路回测出来的
策略，成本口径是不对的**（换手率恒为 0，成本被系统性低估）。这才是要修的。

**问题二：它依赖的 `vectorbt` 默认没装。**

```
$ python -c "import vectorbt"
ModuleNotFoundError: No module named 'vectorbt'
```

`pyproject.toml:83` 里 vectorbt 是可选 extra（`backtesting = ["vectorbt>=0.25.0"]`），
而 `single_factor_backtest` 第一行就是"没装就抛 ImportError"。它的调用点包括
`cli_commands/backtest.py`（6 处）、`runner.py`（6 处）、`comparison.py`（4 处）、
`walk_forward.py`、`sparse_signal.py`、`multi_factor.py`。也就是说
**默认安装下，这一大片功能是不可用的**，而使用者只会看到一个 ImportError。

### 4.3 处置建议（本期）

| 做什么 | 不做什么 |
|---|---|
| ✅ 修 `strategy_compose._backtest_default` 的换手率：多因子策略回测改走 `execute_weights` 路径（它本来就有权重表），不再借道事件驱动引擎 | ❌ 不删 `single_factor_backtest` |
| ✅ 在模块 docstring 和 CLI 帮助里写清"需要 `uv sync --extra backtesting`" | ❌ 不改它的语义 |
| ✅ 决定 vectorbt 是转正式依赖还是保持可选（建议：**保持可选**，但让缺失时的报错指明安装命令） | ❌ 不把它并进 `execute_weights` |

**顺带说明单因子研究的正路**：因子有没有预测力，用 `evaluation/` 的 IC / ICIR /
分层收益就够了，秒级、无需回测引擎、噪音也小。跑一遍事件驱动回测去看夏普，
是用高噪指标回答低噪问题。`single_factor_backtest` 更适合的定位是
"因子研究的补充验证"，不是主路径。

---

## 5. 执行顺序与验收

| 阶段 | 内容 | 验收判据 | 可并行 |
|---|---|---|---|
| **S0** | 组合优化/风险模型/因子归因搬去 `portfolio_lab/` | 架构测试 `test_no_portfolio_lab_import` 通过；主 CI 不再收集这些测试；`StrategyMeta.constraints` 死字段消失 | 与 S1 并行 |
| **S1** | 5 份合成收敛到 `factors/combine/` | 5 个入口的黄金快照逐值不变（rtol 1e-9）；`_fusion_adapter.py` 删除；`factors/combine/` 无上层 import | 与 S0 并行 |
| **S2** | `StrategySpec` 四段接口 + 三段可分别调用 | 等权路径逐值不变；`build_alpha` / `build_weights` / `execute` 各自可单测；`**kwargs` 参数全部收进 `CombineSpec.extra` | 依赖 S1 |
| **S2.5** | 修 `strategy_compose` 的换手率写死 0.0 | 多因子策略回测的换手率与 `execute_weights` 口径一致 | 依赖 S2 |
| **S3** | 参数 → 一行结果的对外出口 | `analysis-v2 strategy eval` 跑通；参数扫描出多行；结果带 `spec` 可溯源 | 依赖 S2 |

**S0 与 S1 无依赖关系，可以同时开工**——S0 是搬走，S1 是收敛，动的不是同一批文件。

---

## 6. 待你确认

| # | 问题 | 我的建议 |
|---|---|---|
| **C1** | `ml/`（27061 行）搬不搬？ | 本期不动，S3 之后单独评估。它按 ADR-0009 已经是零耦合旁挂，不构成主链负担 |
| **C2** | `scoring/`（ETF/基金评分，5154 行）怎么办？ | 与个股单策略无关，也不属于 `portfolio_lab`。建议单独开一个决策，不要塞进这次 |
| **C3** | vectorbt 转正式依赖吗？ | 保持可选，但缺失时的报错要指明 `uv sync --extra backtesting` |
| **C4** | `StrategyMeta` 什么时候删？ | S2 之后逐个迁移 107 个调用点，全部迁完再删，不设时限 |
