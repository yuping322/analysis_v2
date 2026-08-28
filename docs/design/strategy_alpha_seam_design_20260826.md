# 策略 alpha 接缝与优化器接管 — 技术方案

> **状态**: 技术方案（待评审） | **类别**: 架构 | **日期**: 2026-08-26
> **前置**: `alpha_backend_detailed_design_20260820.md`（后端三层详细设计）· `docs/plans/backend_tasks/T3_constraint_set.md`（约束契约）· `T4_portfolio_builder.md`（求解器）· `T6_risk_model.md`（风险模型）
> **定位**: T3/T4/T6 的**接线任务**——三者已各自落地，但策略层至今没有任何一条代码路径能到达它们。本方案补上这条路径。
> **范围**: 只给设计与契约，不含实现。实现分两期，验收标准见 §10。

---

## 0. 问题陈述

当前策略层的权重生成是**"打分 → 挑前 N 名 → 平分钱"**：分数只用于排名次，排完名次分数本身被丢弃。第 1 名和第 30 名，一个 0.95 一个 0.51，最终拿到的资金完全相同（都是 `1/top_k`）。

约束（个股上限、行业暴露、换手）全部以**事后修补**的方式施加：先算出等权权重，再由 overlay 链逐层裁剪。这带来三个后果：

1. **约束互相破坏** — `industry_cap` 砍完再归一，换手约束就不成立了；没有任何一层能保证所有约束同时满足
2. **分数信息浪费** — alpha 的强弱差异在 top-K 等权这一步被完全抹平
3. **实现发散** — 每个策略各写各的权重逻辑，约束语义不可比、不可复用（§2.1）

与此同时，一套完整的**事前约束优化器**已经在仓库里：`backtesting/portfolio/builder.py::PortfolioBuilder` + `constraints.py::ConstraintSet`（T3/T4 产物），支持个股上下限、主动偏离、风格 bounds/软惩罚、行业偏离、换手上限、L1/L2 交易成本、TE 目标、min/max holdings、三种目标函数，并做了因子结构展开使 n≈4000 可解。

**但它今天唯一的调用方是 ml 侧的 `ml/platform/components/portfolio/qp_optimizer.py`。策略层没有任何一条路径能到达它。**

更能说明问题的是：`StrategyMeta.constraints: ConstraintSet | None` 字段**已经存在**（`strategies/config.py:176`），并已在 `_runtime/fields.py:190` 注册为 T3 阶段的 FieldSpec，带 validator。但全仓库检索，**没有任何一处读取它**。接口预留完成，接线从未落地。

本方案就是补上这段接线。

---

## 1. 设计目标与非目标

**核心原则**：策略层只做一件事——把多个因子压缩成一个 alpha 分数。选几只、每只多少权重、行业暴露多少，都是优化器的事。

**目标**

- 在策略协议上开出显式接缝：`alpha()` 产出分数，`generate()` 产出权重
- 让 `PortfolioBuilder` 能接管 `alpha() → weights` 这一段，约束在求解时生效而非事后修补
- 存量策略**行为逐值不变**，无需修改任何一个 `StrategyMeta`

**非目标**（明确不做，避免范围蔓延）

- 不强制所有策略统一。形不成横截面分数的策略（择时类、行业轮动、ETF 小池子）继续走原路径，见 §3.2
- 不迁移 `industry_rotation` / `hybrid_rotation` / `curated_combo` 的自写权重逻辑（第二期评估）
- 不动 ml 侧 `QPOptimizerComponent`
- 不实现完整多因子风险模型的数据链（§8 给出两步走，本方案只交付第一步）
- 不接 `te_target` / `style_bounds`（`ConstraintSet` 支持，但需要基准权重与风格暴露的完整数据链）

**成功判据**

1. 全部存量注册策略在不修改 meta 的前提下，权重矩阵与改动前**逐元素相等**
2. 一个策略填上 `weight_op="qp"` + `constraints=ConstraintSet(...)` 后，输出权重可**逐条验证**满足 `abs_stock_cap` / `turnover_limit` / `industry_dev`
3. 求解器缺失、风险模型缺失、约束不可行——三种情况均显式失败，无静默降级（承接 T1 原则）

---

## 2. 现状盘点

### 2.1 四条 composite → weights 路径，语义各不相同

| 位置 | 逻辑 |
|---|---|
| `protocol.py:244` `_generate_via_compose` | 现代声明式路径：ComposeOp 融合 → `_row_topk_equal_weights` |
| `protocol.py:282` `_generate_legacy_rank_pct` | 遗留路径：`sum(rank_pct(f_i) * w_i)` → `_row_topk_equal_weights` |
| `adapters.py:246` `C7Adapter.generate` | 取 `result["composite"]` → `_row_topk_equal_weights` |
| `_runtime/conditional/dispatch.py:166,245` | 条件分支路径 → `topk_equal_weights` |

四条路径的**共同点**是终点都是同一个等权函数（`_runtime/selection.py:21`，写死 `1/n`）；**不同点**是分数的量纲各不相同（`rank_pct` 是 0~1，`zscore` 是 ±3，`raw` 是任意）。

此外，`strategy_class` 类策略完全绕过上述路径，自行产出权重：

- `industry_rotation.py:260` — `1.0/len(top_symbols)` + 自带 `risk_overlay`
- `hybrid_rotation.py:73` — 自带 `max_single_weight=0.25` clip，两个权重矩阵按行拼接
- `curated_combo.py:113` — tier 权重硬编码 `{0: 0.6, 1: 0.25, 2: 0.15}`

### 2.2 事后 overlay 链

`_runtime/overlays/__init__.py::OVERLAY_ORDER`：

```
calendar_cash → regime_cash → breadth → universe → industry_cap → near_limit_up
```

全部在权重矩阵产出**之后**修改权重。其中 `universe` / `industry_cap` / `near_limit_up` 会改变权重的**相对结构**，`calendar_cash` / `regime_cash` 是整行等比缩放。这个区别在 §7 决定了两者的不同处理方式。

### 2.3 风险模型没有生产调用方

`factors/risk_model/pipeline.py::run_risk_model_pipeline` 全仓库检索结果：

- 唯一调用方：`tests/risk/test_risk_model_pipeline.py:107`
- `RiskModelHistory` 唯一提及：`backtesting/attribution.py:556` 的一句注释
- `core/config.py` 中无对应路径常量，无 CLI 命令，无缓存产物

即 T6 交付了算法但没有交付**数据链**。这是本方案最大的隐藏前置，处理方式见 §8。

---

## 3. 核心决策：`alpha()` / `generate()` 拆分

### 3.1 接缝形态

在策略协议上把"合成分数"和"分配权重"拆成两个方法：

```python
def alpha(self, factor_panels, close_panel, **kwargs) -> pd.DataFrame:
    """横截面可比的 alpha 分数，date × symbol。

    契约：
      - 同一行（同一天）内跨 symbol 可比
      - **不是收益率量纲**，标定由调用方负责（见 §4）
      - NaN 表示当日该标的无有效分数（不参与配置）
    """
    ...

def generate(self, factor_panels, close_panel, **kwargs) -> pd.DataFrame:
    """默认行为：alpha → 等权 top-K，保持向后兼容。"""
    composite = self.alpha(factor_panels, close_panel, **kwargs)
    return _row_topk_equal_weights(composite, self._top_k)
```

优化器路径则绕过默认 `generate()`，直接消费 `alpha()`：

```python
alpha_panel = strategy.alpha(factor_panels, close_panel)
weights = solve_alpha_panel(alpha_panel, risk_history, constraints, ...)
```

**为什么接缝放在协议上而不是放在一个 meta 字段（如 `weight_op` 注册表）**：放在协议上，任何策略——包括 `strategy_class` 类——只要能形成横截面分数就能实现 `alpha()` 接入优化器；放在 meta 字段上则只有声明式策略能受益。

### 3.2 `alpha()` 必须是可选的

`industry_rotation.generate()`（`industry_rotation.py:124`）与 `hybrid_rotation.generate()`（`hybrid_rotation.py:131`）在其算法内部**从不形成横截面分数**——前者是"选行业 → 成分股等权"，后者是"两个权重矩阵按行拼接"。强制它们实现 `alpha()` 只能产出一个人造分数，是负价值。

因此 `alpha()` **不进** `Strategy` 基础协议，单独定义：

```python
@runtime_checkable
class AlphaStrategy(Protocol):
    """能产出横截面 alpha 分数的策略。可选能力，非 Strategy 必需。"""

    def alpha(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        **kwargs: Any,
    ) -> pd.DataFrame: ...
```

装配时 `isinstance(s, AlphaStrategy)` 判定，不满足者走不了优化器路径，编译期显式报错而非静默回退。

**这是"不强制统一，按规范写的才能统一到一套上来"的落地形式**：`AlphaStrategy` 就是那份规范，实现它是入场券。

### 3.3 覆盖范围

`WeightedCompositeStrategy` 有两条内部路径（`protocol.py:167-168` 的分支），`alpha()` 必须**同时覆盖**，否则现代路径（10 个 ComposeOp 那套）反而用不上优化器：

```python
def alpha(self, factor_panels, close_panel, **kwargs):
    if self._meta is not None and (
        self._meta.directional_weights or self._meta.weight_compose.op != "equal"
    ):
        return self._alpha_via_compose(factor_panels, close_panel, **kwargs)
    return self._alpha_legacy_rank_pct(factor_panels, close_panel, **kwargs)
```

即把现有两个 `_generate_*` 方法各自**从中间切一刀**：切点之前（合成 composite）归 `alpha()`，切点之后（top-K + reindex + rebalance mask）归 `generate()`。

一期覆盖 `WeightedCompositeStrategy` 两条路径。`adapters.py:246`（C7Adapter）与 `conditional/dispatch.py` 二期再切——前者取 `result["composite"]` 已经是现成分数，切分平凡；后者涉及分支合并语义，需单独讨论。

---

## 4. alpha 标定层

### 4.1 为什么需要

`alpha()` 产出的是分数不是收益率。看 `PortfolioBuilder` 的目标函数（`portfolio/translate.py:439`）：

```
maximize  alpha'w − (λ/2)·risk(w) − tc_l1·‖w−w_prev‖₁ − tc_l2·‖w−w_prev‖² − style_pen·‖B_style'a‖²
```

分两种情况分析分数直接代入的后果：

**平移无害。** 在 `sum(w)=1` 约束下，给 alpha 整体加常数 c：`(alpha+c)'w = alpha'w + c`，与 w 无关，最优解不变。因此"rank_pct 全为正"本身**不构成问题，标定层不需要做中心化**。

**缩放有害，且不能靠调 λ 补救。** alpha 放大 k 倍，若目标里只有 `alpha'w` 和风险项，等价于 λ 缩小 k 倍——可以靠调 λ 吸收。但目标里还有 `tc_penalty_l1` / `tc_penalty_l2` / `style_penalty`，**这三项的单位是收益率**（每单位换手/暴露的成本），它们不随 alpha 缩放。于是：

- rank_pct 的横截面价差 ≈ 1.0
- 5 日真实预期收益价差 ≈ 0.02
- 相差约 50 倍 → 换手成本惩罚被相对稀释 50 倍 → **优化器无节制换手**

这个偏差调 λ 补不回来（λ 只影响风险项）。

**次生代价**：同一个 `risk_aversion=2.0`，对 rank_pct 策略和 zscore 策略含义完全不同，跨策略不可比，调参经验无法复用。

### 4.2 契约

```python
def calibrate_alpha(
    score: pd.DataFrame,
    close_panel: pd.DataFrame,
    mode: str,
    *,
    horizon: int = 5,
    ic: float | pd.Series | None = None,
    spread: float = 0.02,
) -> pd.DataFrame:
    """把横截面分数缩放到收益率量纲。不做中心化（§4.1）。"""
```

| mode | 变换 | 适用 |
|---|---|---|
| `none` | 原样返回 | 默认；调用方自证 alpha 已是收益率量纲 |
| `zscore_ic` | 逐日 zscore × IC × 前瞻波动率估计 | 主推；有 IC 估计时的标准口径 |
| `rank_spread` | rank_pct 线性映射到 `[−spread/2, +spread/2]` | 无可靠 IC 时的粗口径 |

`zscore_ic` 的形式为 `alpha_i = z_i · IC · σ_i`，其中 `σ_i` 是标的 i 的 `horizon` 期收益波动率估计（自 `close_panel` 滚动计算）。这是 Grinold-Kahn 的标准形式，IC 由调用方给定（可取自 `evaluation` 的因子评估产物），不在本层估计——**估计 IC 需要前瞻收益，放在标定层会引入前视偏差风险**。

标定层是纯函数、无外部依赖、易测。

### 4.3 归属

放在 `backtesting/portfolio/calibrate.py`，**不放在策略层**。理由与 §1 的核心原则一致：策略不知道自己的 IC，标定需要收益数据，那是研究期产物，不是策略的职责。

---

## 5. 逐日求解循环 `solve_alpha_panel`

### 5.1 这才是本方案的主要新代码

单日调用是平凡的：

```python
result = PortfolioBuilder(constraints).build(alpha=alpha.loc[date], risk_model=model, ...)
```

面板级循环则要处理五件事：

**(1) 只在调仓日求解。** 否则 250 次求解扔掉 245 次；更严重的是 `prev_weights` 链会**错**——应该链到上一个**调仓日**的解，不是上一个自然日。

现状 `_generate_via_compose` 是先算满全部日期再 `apply_rebalance_mask` 采样（`_runtime/selection.py:42`）。新循环必须反过来：先确定调仓日历，只在这些日期求解，再 ffill 到日频。

配套小重构：`selection.py` 抽出 `rebalance_dates(index, rebalance_days, anchor) -> DatetimeIndex`，`apply_rebalance_mask` 改用它（纯重构，行为不变），求解循环共用同一日历，保证两条路径调仓日对齐。

**(2) `tradable` 逐日掩码。** 停牌/ST/退市，取自 `context.security_status_provider.at(date)`（`strategies/context.py:49`）。

**(3) `industry` 逐日分类。** 取自 `context.industry_provider.at(date, level)`（`strategies/context.py:57`）。

**(4) 不可行处理。** `PortfolioBuilder` 内部已有 `_MAX_RELAX_ATTEMPTS = 3` 的松弛重试。重试后仍 `InfeasibleConstraints`：**直接抛出，不静默持有上期**。静默持仓会把坏掉的约束集藏起来，违反 T1 确立的"不静默降级"原则（架构测试 `test_no_silent_optimizer_fallback` 守着这条线）。异常携带 `ConstraintDiagnostics`，调用方能看到是哪组约束冲突。

**(5) 拼装。** 逐日权重向量 → date × symbol 矩阵 → ffill 到日频 → 对齐 `close_panel` 的行列。

### 5.2 契约与归属

```python
def solve_alpha_panel(
    alpha: pd.DataFrame,                  # date × symbol，已标定
    risk_model_at: Callable[[pd.Timestamp], RiskModel],
    constraints: ConstraintSet,
    *,
    rebalance_days: int = 5,
    tradable_at: Callable[[pd.Timestamp], pd.Series] | None = None,
    industry_at: Callable[[pd.Timestamp], pd.Series] | None = None,
    benchmark_weights_at: Callable[[pd.Timestamp], pd.Series] | None = None,
    anchor: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """逐调仓日求解，返回 date × symbol 日频权重矩阵。"""
```

**归属：`backtesting/portfolio/panel.py`（新增）。**

关键论证：这个循环的输入是 `alpha: DataFrame` + 若干 callable + `ConstraintSet`，输出是 DataFrame——**它完全不需要 import `analysis_v2.strategies`**。放在 `backtesting/portfolio/` 有三个好处：

1. 不违反 CLAUDE.md 硬规则 1（`backtesting/` 不得 import `strategies`）——本模块确实不 import
2. ml 侧 `QPOptimizerComponent` 未来可复用同一个循环，消除第二份实现
3. `strategies` 层只剩一行调用

以 callable 而非 provider 对象传入依赖，是为了让本模块不必知道 `strategies.context` 里的 Protocol 定义（那在 Layer 2.5，`backtesting` 在 Layer 2，反向依赖）。适配由策略层完成。

---

## 6. 装配入口

### 6.1 推荐方案 A：meta 字段驱动（待确认）

`StrategyMeta` 增加两个字段：

```python
weight_op: str = "topk_equal"        # topk_equal | qp
alpha_calibration: str = "none"      # none | zscore_ic | rank_spread
```

`constraints` 字段**已存在**，无需新增，只需开始读取。

`compiler.py::run_registered_strategy` 按 `weight_op` 分流：

```python
if meta.weight_op == "qp":
    if not isinstance(strategy, AlphaStrategy):
        raise CompileError(f"strategy {name!r}: weight_op='qp' 要求实现 alpha()")
    if meta.constraints is None:
        raise CompileError(f"strategy {name!r}: weight_op='qp' 要求 constraints")
    if context.risk_model_provider is None:
        raise CompileError(f"strategy {name!r}: weight_op='qp' 要求 risk_model_provider")
    score = strategy.alpha(context.factor_panels, context.close_panel, context=context)
    alpha = calibrate_alpha(score, context.close_panel, meta.alpha_calibration)
    weights = solve_alpha_panel(alpha, context.risk_model_provider.model_at,
                                meta.constraints, rebalance_days=meta.rebalance_days, ...)
else:
    weights = strategy.generate(...)            # 原路径，一字不改
    weights = apply_rebalance_mask(weights, meta.rebalance_days)
weights = apply_overlays(weights, meta, context)
```

**选 A 的理由**：`constraints` 已经躺在 `StrategyMeta` 上并注册为 FieldSpec，说明 T3 当初就是按"约束属于策略定义"设计的；且同一个策略名在研究回测与生产回测走同一条路，不会出现"研究时优化、上线时等权"的静默漂移。

### 6.2 备选方案 B：调用方入口

`run_registered_strategy` 保持永远等权，另开独立入口：

```python
def run_optimized_strategy(name, context, constraints, *, calibration="zscore_ic") -> StrategyBacktest
```

**B 的理由**：策略定义完全不知道优化器存在，更贴近"策略只做一件事"的原则；同一策略可以用多份约束跑多条产品线，不必为每条产品线注册一个 meta。

**A 与 B 不互斥**——B 可以在 A 之上实现为一个"临时覆盖 meta.constraints"的薄壳。**建议一期先做 A，B 视需要追加。此项待评审确认。**

### 6.3 `StrategyContext` 增加风险模型 provider

```python
risk_model_provider: RiskModelProvider | None = None
```

```python
@runtime_checkable
class RiskModelProvider(Protocol):
    def model_at(self, date: pd.Timestamp) -> RiskModel: ...
```

`factors/risk_model/pipeline.py::RiskModelHistory` 已有 `model_at(date) -> RiskModel`（`pipeline.py:48`），鸭子类型直接满足，**不需要适配器**。

---

## 7. Overlay 与事前约束的冲突治理

QP 刚解出满足 `turnover_limit` 的权重，`industry_cap` overlay 一裁剪再归一，换手立刻超限。这是事后修补与事前约束的根本冲突。

**处理方式：不修改任何 overlay 代码，改为编译期显式拒绝。**

`compiler.py::_validate_meta_for_compile` 增加校验——当 `weight_op == "qp"` 且 meta 同时配置了任一**结构性 overlay** 时抛 `CompileError`：

| overlay | config key | 与 qp 共存 | 替代方案 |
|---|---|---|---|
| `universe` | `universe_filter` | ✗ 拒绝 | `constraints.blacklist` 或 `tradable_at` |
| `industry_cap` | `industry_cap_pct` | ✗ 拒绝 | `constraints.industry_dev` / `industry_overrides` |
| `near_limit_up` | `near_limit_up_filter` | ✗ 拒绝 | `tradable_at` |
| `breadth` | `breadth_gate` | ✗ 拒绝 | 属择时语义，见下 |
| `calendar_cash` | `calendar_cash_months` | ✓ 放行 | — |
| `regime_cash` | `regime_cash_gate` | ✓ 放行 | — |

**放行的两个是整行等比缩放**（`w → c·w`，c 为标量），不改变权重相对结构，因此不破坏个股上限之外的任何相对约束；它们会破坏 `sum(w)=1`，但那正是"降低总仓位"的本意。

`breadth` 归入拒绝是因为它是仓位/择时语义而非横截面配置语义，与优化器职责正交——建议由策略在 `alpha()` 之外单独表达。

Fail fast 而非静默出错，与仓库既有风格一致（T1、`_validate_meta_for_compile` 现有的四类失败）。

---

## 8. 风险模型：两步走

§2.3 已确认 `run_risk_model_pipeline` 无任何生产调用方。它需要五个面板：`raw_style_panels`、`market_cap_panel`、`industry_panel`、`returns_panel`、`liquidity_panel`。补齐这条数据链的工作量可能**超过本方案主体**，因此拆开：

**第一步（本方案交付）——简化风险模型跑通链路。**

`ml/platform/components/portfolio/qp_optimizer.py:51` 已有现成写法 `_identity_risk_model()`：单位暴露矩阵 + 样本协方差，构造出形状合法的 `RiskModel`。`backtesting/optimization.py:16` 另有现成的 Ledoit-Wolf 收缩可提升协方差稳定性。

在 `backtesting/portfolio/panel.py` 提供：

```python
def sample_risk_model_at(
    returns_panel: pd.DataFrame, date: pd.Timestamp, *, lookback: int = 252,
    shrinkage: bool = True,
) -> RiskModel:
    """样本协方差 + Ledoit-Wolf 收缩构造的简化 RiskModel。

    仅供链路验证与小规模标的池使用。风格/行业暴露约束在此模型下**无意义**
    （暴露矩阵为单位阵），调用方若配置了 style_bounds/industry_dev 应改用
    完整多因子风险模型。
    """
```

这一步足以验证 `alpha()` 拆分、`solve_alpha_panel`、约束语义、不可行诊断的全部行为，且对 ETF / 行业轮动这类 20~80 标的的池子**本来就够用**。

**第二步（不在本方案范围）——完整多因子风险模型数据链。**

需要：`data sync` 增加风格因子面板落盘 → 新增 `analysis-v2 risk-model build` CLI 子命令 → 缓存产物写入 `data_cache/`（需在 `core/config.py` 增加路径常量）→ `RiskModelHistory` 从缓存重建。建议单独立项，作为 T6 的补完。

**风险披露**：第一步的简化模型下，`style_bounds` / `style_penalty` / `industry_dev` 三项约束**不产生有意义的约束效果**（暴露矩阵是单位阵）。方案要求在 `sample_risk_model_at` 与 `solve_alpha_panel` 中对此组合发出显式警告，避免使用者误以为约束已生效。

---

## 9. 模块树与变更清单

```
analysis_v2/
├── backtesting/portfolio/
│   ├── panel.py            【新增】solve_alpha_panel + sample_risk_model_at
│   ├── calibrate.py        【新增】calibrate_alpha
│   ├── builder.py          【不变】
│   └── constraints.py      【不变】
├── strategies/
│   ├── protocol.py         【改】AlphaStrategy 协议；WeightedCompositeStrategy
│   │                             两条路径切分为 alpha() + generate()
│   ├── config.py           【改】StrategyMeta 加 weight_op / alpha_calibration
│   ├── context.py          【改】RiskModelProvider 协议 + 字段
│   ├── compiler.py         【改】qp 分流；overlay 冲突校验
│   └── _runtime/
│       ├── fields.py       【改】两个新字段注册 FieldSpec
│       └── selection.py    【改】抽出 rebalance_dates（纯重构）
```

| 变更 | 文件 | 类型 | 量级 |
|---|---|---|---|
| `AlphaStrategy` 协议 | `strategies/protocol.py` | 新增 | +10 |
| 两条路径切分 `alpha()` / `generate()` | `strategies/protocol.py` | 改 | ~50 |
| `solve_alpha_panel` 逐日循环 | `backtesting/portfolio/panel.py` | 新增 | +120 |
| `sample_risk_model_at` 简化风险模型 | `backtesting/portfolio/panel.py` | 新增 | +40 |
| `calibrate_alpha` 标定 | `backtesting/portfolio/calibrate.py` | 新增 | +60 |
| `rebalance_dates` 抽出 | `_runtime/selection.py` | 重构 | ~15 |
| 两个新字段 + FieldSpec | `config.py` / `fields.py` | 改 | +35 |
| `RiskModelProvider` | `strategies/context.py` | 改 | +12 |
| qp 分流 + overlay 冲突校验 | `strategies/compiler.py` | 改 | +45 |
| 回归测试（默认路径逐值不变） | `tests/strategies/` | 新增 | +80 |
| 标定层单测 | `tests/backtesting/` | 新增 | +50 |
| QP 路径约束验证 | `tests/backtesting/` | 新增 | +100 |
| 失败路径测试（三种显式失败） | `tests/strategies/` | 新增 | +60 |

合计：新增约 460 行，改动约 145 行，测试约 290 行。

---

## 10. 分期与验收

### 一期：`alpha()` 拆分（可独立交付、独立验收）

只做 §3 的协议拆分与 §5.1(1) 的 `rebalance_dates` 重构，不引入优化器。

**验收**：
1. 全部注册策略的权重矩阵与改动前**逐元素相等**（用 `pandas.testing.assert_frame_equal`，抽取不少于 8 个覆盖两条内部路径的策略）
2. `isinstance(WeightedCompositeStrategy(...), AlphaStrategy)` 为真；`isinstance(IndustryRotation(...), AlphaStrategy)` 为假
3. `alpha()` 输出与 `generate()` 内部 composite 在切点处一致
4. `ruff check` + `mypy analysis_v2/` 通过

一期风险最低，即使二期不做也有独立价值（`alpha()` 可直接喂给 `evaluation` 做 IC 分析，无需先转成权重）。

### 二期：优化器接管

**验收**：
1. 构造 20 标的算例，`abs_stock_cap=0.08` + `turnover_limit=0.30`，逐日核验输出权重满足两项约束
2. `industry_dev` 在给定 `industry_at` 下逐日核验成立
3. 三种显式失败各有测试覆盖：缺 `alpha()` / 缺 `constraints` / 缺 `risk_model_provider`
4. 约束不可行时抛 `InfeasibleConstraints` 且 `diagnostics` 指出冲突组
5. `weight_op="qp"` 与 `industry_cap_pct` 共存时抛 `CompileError`
6. 标定：`rank_spread` 输出的横截面价差 ≈ `spread`；`zscore_ic` 输出量纲为收益率
7. 一期的逐元素相等回归**继续通过**

---

## 11. 分层合规检查

| 依赖 | 合规 | 依据 |
|---|---|---|
| `strategies/` → `backtesting.portfolio` | ✓ | Layer 2.5 → Layer 2；`_runtime/fields.py:30` 已有先例 |
| `strategies/` → `factors.risk_model` | ✓ | Layer 2.5 → Layer 1 |
| `backtesting/portfolio/panel.py` → `strategies` | — | **不存在**，见 §5.2 论证 |
| 涉及 `ml/` | — | 不涉及，ADR-0009 无影响 |
| 涉及 qsearch | — | 不涉及，ADR-0006 无影响 |

相关架构测试均应继续通过：`test_backtesting_does_not_import_strategies_or_ml`、`test_backtesting_portfolio_does_not_import_strategies_or_ml`、`test_strategies_does_not_import_ml`、`test_no_silent_optimizer_fallback`、`test_constraint_set_has_no_solver_dependency`。

---

## 12. 风险与回滚

| 风险 | 影响 | 缓解 |
|---|---|---|
| 切分 `alpha()` 引入行为漂移 | 高 — 全部存量策略 | 逐元素相等回归测试作为一期硬验收；切点选在 composite 产出后、top-K 前，中间无副作用 |
| 简化风险模型误导使用者 | 中 | §8 要求对 style/industry 约束组合发出显式警告 |
| 逐日求解性能 | 中 | 只在调仓日求解（`rebalance_days=5` 下降至 1/5）；`builder.py` 已按 n≈4000 做因子结构展开与 CLARABEL 选型 |
| `prev_weights` 链语义 | 中 | 一期不涉及；二期用调仓日历显式链接，测试覆盖跨调仓日的换手核验 |
| 二期不做导致一期成为悬空接口 | 低 | 一期的 `alpha()` 对 `evaluation` 独立有用，非悬空 |

**回滚**：一期与二期均为纯增量——二期回滚只需将 `weight_op` 恢复默认值，无数据迁移；一期回滚为单 commit revert。

---

## 13. 开放问题（待评审确认）

1. **§6 装配入口选 A 还是 B**，或一期 A、二期补 B。本文按 A 撰写。
2. **`alpha()` 的命名**。严格说 `alpha()` 返回的是分数而非 alpha（收益率量纲的才是），更精确的名字是 `score()`。本文沿用 `alpha()` 并以 docstring 明确量纲，代价是术语略松。
3. **IC 的来源**。`zscore_ic` 需要外部传入 IC。是每个策略在 meta 里静态声明一个标量，还是从 `evaluation` 的评估产物动态读取？后者更准但引入新的数据依赖与前视风险管理问题。
4. **`min_holdings` 的两段式**。`builder.py` 模块 docstring 已说明它只能施加 `abs_stock_floor`，第二段 `strategies/risk/min_holdings.py::enforce_min_holdings` 需由调用方补。qp 路径下这一段放在 `solve_alpha_panel` 之后、overlay 之前，需确认与 `MinHoldingsWrapper`（`compiler.py:112` 现有的 production 组自动包装）不重复施加。
