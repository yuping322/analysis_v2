# 两层优化架构：Alpha 模型层与组合层的重新划界

> **状态**: 待决策（Proposed）· 本文只给取证、契约与迁移路径，不含实现
> **日期**: 2026-09-01
> **前置**: `docs/design/alpha_backend_detailed_design_20260820.md`（T0–T10 后端建设）
> **触及 ADR**: ADR-0007（`Strategy.generate() -> weights` 是策略唯一形态）— 本文提出**收窄**它
> **不触及**: ADR-0005（`execute_weights` 唯一执行核心）· ADR-0009（ml 零耦合）

---

## 0. 结论摘要

四条批评里，三条经代码取证成立，一条需要先消歧再落地。

| # | 批评 | 取证结论 |
|---|---|---|
| 1 | 组合做在策略层，现在做到因子层了 | **成立，但问题比"放错层"更重**：因子合成有 **5 份并行实现**，分布在 3 个层，没有唯一家 |
| 2 | 策略层接口不对，应统一成 alpha + 个股 + 参数 | **成立**。`Strategy.generate() -> weights` 把打分/选股/配权焊死在一起，T3/T4 造好的 `ConstraintSet` + `PortfolioBuilder` **在主链上一个调用点都没有** |
| 3 | 应该是两层优化：因子层 + 模型组合层 | **成立且当前完全缺失**。现有只有单层：`strategies/search.py` 在整策略上做参数搜索，没有"模型"这个中间实体 |
| 4 | 模型相关性要防塌陷 | **半成立**。相关性惩罚只存在于**因子**合成（`corr_penalized`），**模型**之间没有任何相关性约束，也没有有效模型数诊断 |

**消歧点（需要你拍板，见 §7-D1）**：第 1 条的"组合"有两种读法——
(a) **因子合成**（多因子 → 一个 alpha 打分），(b) **组合构建**（alpha → 权重）。
两者当前都错位，但归属结论不同：

- 因子合成 → 归 **Layer 1 `factors/`**（它只吃因子面板、吐分数面板，不需要任何策略概念）
- 组合构建 → 归 **Layer 2 `backtesting/portfolio/`**（T4 已在此，位置正确，只是没接线）
- 策略层 → **只剩装配**：引用哪个模型、哪个股票池、哪套约束、哪组参数

本文按"两者都要归位"来写。如果你的原意只是其中一条，§6 的迁移路径可以按阶段裁掉。

---

## 1. 现状取证

### 1.1 因子合成的 5 份实现（批评 1）

| # | 位置 | 行数 | 算法 | 层 |
|---|---|---|---|---|
| 1 | `strategies/_runtime/weight/compose.py` | 1196 | equal / ic_weighted / ir_weighted / rolling_ic / risk_parity / inverse_vol / corr_penalized / return_drawdown_ratio / cap_weights / decay_gated | 2.5 |
| 2 | `backtesting/strategy_compose.py:161 compose_factors` | 782 | equal / ic_weighted / rank_composite / pc1_anchor / pca_ridge / regime_conditional | 2 |
| 3 | `backtesting/multi_factor.py:20 multi_factor_backtest` | 121 | `weight_scheme` 参数 | 2 |
| 4 | `ml/platform/components/fusion/weighted_combiners.py:143` | 259 | ICWeighted / IRWeighted / RollingICWeighted | 3 |
| 5 | `factors/cross_section_ops.py:88 build_composite` | — | rank 加权 | 1 |

第 1 份与第 4 份是**已知的、有意的分叉**：`strategies/_runtime/weight/_fusion_adapter.py`
的模块 docstring 明写"strategy shell **fully forks** the fusion algorithm code"，
并配了一个漂移检测器，policy 是"漂移失败**不阻塞 PR**，人工 rebase"。
即：仓库已经承认有两份会漂的同一套数学，并选择容忍。这是 §2 要终结的东西。

### 1.2 策略接口把三件事焊死（批评 2）

`strategies/protocol.py:45`：

```python
def generate(self, factor_panels, close_panel, **kwargs) -> pd.DataFrame:  # date×symbol 权重
```

一个方法内部同时完成：

1. **打分**：`_generate_via_compose` 调 compose op 出 composite（= alpha）
2. **选股**：`protocol.py:244` → `_row_topk_equal_weights(composite, meta.top_k)`
3. **配权**：同一行——**等权 1/k，写死**

后果，逐条可验证：

- `StrategyMeta.constraints: ConstraintSet | None`（`strategies/config.py:176`）
  **是死字段**：全仓 `grep "\.constraints"` 在 `strategies/` 下只有声明与注册
  （`_runtime/fields.py:191`），**没有任何读取点**。
- `PortfolioBuilder`（`backtesting/portfolio/builder.py:107`）的唯一非测试调用方是
  `ml/platform/components/portfolio/qp_optimizer.py:110`。T1–T4 四个任务把优化器
  下沉到主链，**主链自己不用**。
- 设计文档 §4.2 那句"逐日调用，外层循环组装成 date×symbol 矩阵，交给
  `Strategy.generate()` 返回——**回到既有契约**"，正是这个死结的来源：为了不动
  ADR-0007 的契约，优化器只能被塞回策略内部，于是没人塞。

### 1.3 只有一层搜索，没有"模型"这个实体（批评 3）

`strategies/search.py` 的 `SearchConfig(method/n_trials/scoring_metric)` 直接在
`BaseStrategy` 上试参数，评分是 `sharpe_ratio`。也就是：**参数 → 整条回测 → 夏普**，
中间没有"这个模型的 alpha 质量如何"这一层。因子层的评价（`evaluation/` 的 IC/IR/FDR）
与策略层的评价（夏普/回撤）之间没有连接件，参数只能在最外层一次性拉平搜索。

### 1.4 相关性只管因子，不管模型（批评 4）

- 有：`compose.py:551 compute_corr_penalized_weights` + `:601 _CorrPenalizedCompose`
  —— 作用对象是**因子面板两两相关**。
- 无：模型（策略变体）之间的相关性约束、聚类去冗、有效模型数（ENB）诊断。
  `backtesting/optimization.py` 有 MVO / risk parity / Black-Litterman，但输入是
  **资产**收益，不是**模型**收益，且没有被任何多模型配置调用。

---

## 2. 目标架构：Alpha → Model → Portfolio 三段

```
Layer 1  factors/                     因子计算 + 因子合成【唯一家】
         factors/alpha/combine.py     ← 5 份实现收敛到这里
              输出: AlphaPanel  date×symbol 打分，非权重

Layer 2  backtesting/portfolio/       ConstraintSet → PortfolioBuilder → weights
         backtesting/strategy_runner  execute_weights（ADR-0005，不动）

Layer 2.5 strategies/                 装配：模型 + 股票池 + 约束 + 参数
              不含任何合成数学，不含 top-k 等权
```

一句话：**策略层从"算法的家"降级为"配置的家"**。

### 2.1 三个契约

```python
# Layer 1 — factors/alpha/spec.py
@dataclass(frozen=True)
class AlphaSpec:
    """一个 alpha 模型 = 因子集 + 合成方式 + 参数。"""
    name: str
    factors: tuple[str, ...]
    combine: str                       # "ic_weighted" / "equal" / ...（唯一注册表）
    params: dict[str, Any]             # 合成参数：ic_window / halflife / corr_lambda ...
    standardize: str = "zscore"
    neutralize: tuple[str, ...] = ()   # ("industry", "size")

class AlphaModel(Protocol):
    spec: AlphaSpec
    def alpha(self, ctx: StrategyContext) -> pd.DataFrame:  # date×symbol 打分
        ...
```

```python
# Layer 2.5 — strategies/spec.py
@dataclass(frozen=True)
class StrategySpec:
    """策略 = alpha + 个股 + 参数（批评 2 的直译）。"""
    name: str
    alpha: AlphaSpec | tuple[AlphaSpec, ...]   # 单模型或模型族
    universe: UniverseSpec                     # 个股：指数域 / 市值域 / 黑名单 / ST 剔除
    constraints: ConstraintSet                 # 组合约束（T3 已有，此处才被真正消费）
    model_weights: ModelBlendSpec | None = None  # 多模型时的配权（§4）
    execution: ExecutionSpec = ...             # 调仓频率 / 执行滞后 / 成本口径
```

`ConstraintSet` 已有 `risk_aversion` / `te_target` / `turnover_limit` /
`tc_penalty_l1` 等字段——**这些就是批评 2 说的"在组合优化中给到调参数的机会"**，
它们今天已经存在，只是没有调用点。不需要新造字段，需要新造的是**调用点 + 参数空间声明**。

### 2.2 `Strategy.generate()` 怎么办（与 ADR-0007 的关系）

不废除，**收窄为派生形态**：

```python
def generate(self, ctx) -> pd.DataFrame:      # 仍然返回 date×symbol 权重
    a = self.alpha_model.alpha(ctx)           # Layer 1
    mask = self.universe.mask(ctx)            # 个股域（PIT，用 T5 的 Provider）
    return build_weights(a.where(mask), self.constraints, ctx)   # Layer 2 逐日 QP
```

即：`generate()` 从**手写算法**变成**三段装配的固定实现**，策略作者不再重写它。
ADR-0007 的"策略唯一形态"结论保留（对外仍是 `-> weights`），但"策略作者实现
`generate()`"这一条要改成"策略作者声明 `StrategySpec`"。这需要一条新 ADR 修订
ADR-0007，见 §7-D2。

好处：`top_k` 等权不再是唯一配权方式，但可以作为 `ConstraintSet` 的一个退化配置
（`objective="alpha_max"` + `max_holdings=k` + `abs_stock_cap=1/k`）保留，
存量 107 个调用点因此可机械迁移而不改数值。

---

## 3. 两层优化（批评 3）

### 3.1 分层与各自的目标函数

| | L1 因子层 | L2 模型组合层 |
|---|---|---|
| 决策变量 | `AlphaSpec.params`（因子集、合成方式、ic_window、halflife、中性化开关） | 模型间权重 `m`（+ `ConstraintSet` 的 λ / TE / 换手） |
| 目标 | **预测质量**：IC / ICIR / 分层单调性 / 衰减半衰期 | **组合质量**：夏普 / 超额 TE / 换手成本后净值 |
| 数据 | 因子面板 + 前向收益（不过回测引擎） | 各模型的 alpha → 各自过 PortfolioBuilder → 收益序列 |
| 成本 | 秒级（不跑回测） | 分钟级（跑回测） |
| 防过拟合 | FDR（`evaluation/` 已有）+ 样本外 IC 衰减 | 模型数 ≪ 参数点数；相关性惩罚（§4）；walk-forward |

**为什么必须分两层，而不是一层拉平搜索**（这是 §1.3 现状的问题）：

1. **维度**：因子参数与组合参数的笛卡尔积在一层里是乘法关系，两层是加法关系。
2. **信噪比**：组合层的夏普对单个因子参数的梯度被约束/成本淹没，一层搜索会用
   夏普这个高噪指标去挑因子参数——这正是"参数排列组合表现不同"却选不出稳健点的成因。
3. **可归因**：出问题时能分清是 alpha 退化还是约束/成本吃掉了收益。
   `attribution.py` 的 Pure Alpha 口径（设计文档 §6.1）只有在两层分离后才有意义。

### 3.2 L1 的接口

```python
# factors/alpha/optimize.py
def search_alpha_params(
    base: AlphaSpec,
    space: ParamSpace,
    ctx: StrategyContext,
    *,
    objective: Literal["icir", "ic_decay_adj", "monotonicity"] = "icir",
    folds: WalkForwardSpec,
) -> list[AlphaCandidate]:      # 按目标排序的候选模型族，带样本外 IC 曲线
```

**关键**：返回的是**一族候选**而不是单个最优。批评 4 那句"一个模型，几个因子，
不同的参数排列组合表现的不同"——这句话的工程含义就是：L1 的产物天然是 N 个高度
相关的变体，L2 必须知道它们相关，否则就是把同一个赌注下了 N 次。

### 3.3 L2 的接口

```python
# backtesting/model_blend.py
def blend_models(
    alphas: dict[str, pd.DataFrame],      # 模型名 → date×symbol 打分
    spec: ModelBlendSpec,
    ctx: StrategyContext,
) -> pd.DataFrame:                        # 融合后的 date×symbol 打分
```

放 `backtesting/` 而非 `strategies/`：它需要模型收益序列（要跑执行核心），
但不需要任何策略注册表概念；且 `strategies/` 依赖 `backtesting/` 方向合法。

**两种融合口径必须二选一并写死**（否则又是两份实现）：

- **分数级融合**（推荐）：先融合 alpha，再一次 QP → 一个组合。换手低、约束一次满足。
- **权重级融合**：各模型各自 QP，再对权重加权平均。约束**不保证**在合并后仍成立
  （凸集的凸组合仍在凸集内——线性约束成立，但换手/持仓数约束不成立）。

建议：**默认分数级**；权重级仅在多资产/多账户隔离时使用，并强制融合后重新投影到
可行域。见 §7-D3。

---

## 4. 相关性与塌陷防护（批评 4）

"塌陷"的准确定义：N 个模型的 alpha 两两相关 → 组合的有效独立赌注数 ≈ 1 →
分散化收益为 0，但你按 N 个模型付了 N 倍的研究成本与过拟合风险。

三道闸，缺一不可：

### 闸 1 — 入池去冗（L1 出口）

对候选族的 alpha 面板算**逐日截面相关的时序均值**矩阵 `C`，层次聚类
（distance = `1 - |C|`），每簇只保留 ICIR 最高的一个。阈值建议 `|ρ| > 0.9` 视为同一模型。
落点：`factors/alpha/dedup.py`。注意 `factors/composite/dedup_research.py` 是同名不同物
（那是一份因子清单，不是去冗算法），迁移时不要混淆。

### 闸 2 — 配权惩罚（L2 目标函数）

```
max_m   μᵀm  −  (γ/2)·mᵀ C m  −  κ·‖m‖₂²
s.t.    m ≥ 0,  Σm = 1,  m ≤ m_cap
```

- `C`：模型 alpha 的相关矩阵（不是模型收益的协方差——收益已被约束扭曲，
  相关性会被系统性低估）
- `m_cap`：单模型权重上限，硬性防独大（建议 0.4）
- `κ‖m‖₂²`：向等权收缩，等价于对 `C` 的估计误差做 Ledoit-Wolf 式保护
  （`backtesting/optimization.py:16 ledoit_wolf_shrinkage` 可直接复用）

`compose.py:551 compute_corr_penalized_weights` 已经是这个形状的因子版——
**迁到 Layer 1 后，模型层复用同一个函数**，不写第二份。这是"5 份实现收敛"的直接收益。

### 闸 3 — 事后诊断（必须进验收）

| 指标 | 定义 | 红线 |
|---|---|---|
| 有效模型数 ENB | `exp(−Σ p_i ln p_i)`，`p` 为主成分方差占比 | `< 0.5·N` 报警 |
| 最大成对相关 | `max_{i≠j} \|C_ij\|` | `> 0.9` 拒绝入池 |
| 权重集中度 HHI | `Σ m_i²` | `> 0.5` 报警 |
| 融合后 vs 最优单模型 | 样本外夏普之比 | `< 1.0` 说明融合无增益，退回单模型 |

最后一行是**唯一诚实的验收**：如果融合打不过最好的单个模型的样本外表现，
整个 L2 层就是负价值，应当关掉。

---

## 5. 参数排列组合的治理

"一个模型，几个因子，不同的参数排列组合表现的不同"——治理办法是把**变体族**
做成一等公民，而不是让它散落成 N 个注册表条目：

```python
@dataclass(frozen=True)
class ParamSpace:
    grid: dict[str, tuple[Any, ...]]        # {"ic_window": (20, 60, 120), ...}
    def expand(self) -> tuple[AlphaSpec, ...]: ...
```

- 注册表里注册的是 **`StrategySpec` + `ParamSpace`**，展开的 N 个变体**不入注册表**
  （否则 `ALL_STRATEGIES` 会被参数噪声淹没，ADR-0004 的可比性也失去意义）。
- 变体的评价结果落 `data_cache/temp/evaluation/`，只有**被闸 1 选中的代表**
  才升格为具名模型。
- **参数稳健性优先于参数最优**：选 `argmax` 邻域内表现平坦的参数点，而不是尖峰。
  具体判据：候选点及其网格邻居的 ICIR 均值 − 0.5·标准差。

---

## 6. 迁移路径（不破坏现有契约）

每阶段独立可验收，任何一阶段停下来仓库都是自洽的。

| 阶段 | 内容 | 验收 |
|---|---|---|
| **M1** | 建 `factors/alpha/combine.py`，把 `compose.py` 的 10 个 op **原样搬**（不改数学）；`strategies/_runtime/weight/compose.py` 改为 re-export 薄壳 | 现有策略回测结果**逐值不变**（`tests/parity/` 口径） |
| **M2** | `backtesting/strategy_compose.py` / `multi_factor.py` / `ml/.../fusion/` / `cross_section_ops.build_composite` 全部改为调 M1；删 `_fusion_adapter.py` 漂移检测器 | 4 处调用点改完；漂移检测器删除即证明分叉消失 |
| **M3** | 落 `AlphaSpec` / `AlphaModel` / `StrategySpec`；`generate()` 改为三段装配；`top_k` 等权表达为退化 `ConstraintSet` | `StrategyMeta.constraints` 有真实读取点；等权路径逐值不变 |
| **M4** | L1 `search_alpha_params` + `ParamSpace` + 闸 1 去冗 | 给定一个因子集能产出去冗后的候选族与样本外 IC 曲线 |
| **M5** | L2 `blend_models` + 闸 2 + 闸 3 诊断 | §4 四项诊断全产出；融合 vs 最优单模型的样本外对比进报告 |

**M1+M2 是不可分割的包**：只做 M1 会变成第 6 份实现。

**与 T0–T10 的关系**：T3/T4（ConstraintSet / PortfolioBuilder）是 M3 的前置，**已完成**；
T5（PIT Provider）是 `UniverseSpec` 的前置，**已完成**；T6（风险模型）是 QP 里
风险项的前置，**已完成**。也就是说 M3 缺的**只是接线**，不缺零件。

---

## 7. 待决策项

| # | 问题 | 建议 |
|---|---|---|
| **D1** | 批评 1 的"组合"指因子合成还是组合构建？ | 两者都归位：合成 → `factors/`，构建 → `backtesting/portfolio/`，策略层只装配 |
| **D2** | ADR-0007 怎么处理？ | 新写一条 ADR 修订它：`generate() -> weights` 保留为**对外形态**，但策略作者改为声明 `StrategySpec`，不再手写 `generate()` |
| **D3** | 模型融合走分数级还是权重级？ | 默认分数级（约束只需满足一次）；权重级需强制重投影，仅多账户场景开放 |
| **D4** | 变体是否进 `ALL_STRATEGIES`？ | 不进。注册 `StrategySpec + ParamSpace`，变体是展开产物 |
| **D5** | L2 相关矩阵用 alpha 相关还是模型收益相关？ | alpha 相关（收益已被约束扭曲，会低估相关性）；模型收益相关作为诊断并列输出 |
| **D6** | M1 搬迁期间 `ml/platform` fusion 怎么办？ | 按 ADR-0009，ml 侧改为 import `factors/alpha/`（方向合法），删副本；漂移检测器随之删除 |
