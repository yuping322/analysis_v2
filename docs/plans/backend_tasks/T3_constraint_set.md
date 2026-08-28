# T3 · ConstraintSet 约束契约

> **依赖**: 无 | **可并行**: 是（纯数据结构，不需要求解器） | **规模**: S | **层**: Layer 2
> **一句话**: 把九家管理人的全部约束类型抽象成一个声明式数据结构，与求解方法完全解耦。

---

## 1. 问题

九家的产品线差异**六成落在约束上**（见 `quant_manager_capability_gap_20260820.md` §0.5）。而现有两个优化器的约束表达能力：

| | `backtesting/optimization.py:169-174` | `ml/platform/.../qp_optimizer.py` |
|---|---|---|
| 约束字段 | 5 个 | 5 个 |
| 相对基准 | ❌ 全是绝对权重口径 | ❌ |
| 风格暴露 | ❌ | ❌ |
| 行业偏离 | 🟡 绝对区间，非主动偏离 | ❌ **签名收 `sector_map`/`benchmark_sector_weights` 但 `_optimize_cvxpy` 从未使用**（`:161-173`） |
| 成分占比 | ❌ | ❌ |

即：**九家的约束一条都表达不了**。

---

## 2. 目标与非目标

**目标**：定义 `ConstraintSet`——一个 frozen dataclass，能表达九家任一产品线的约束，且不含任何求解器细节。

**非目标**
- 不实现求解（T4）；
- 不实现约束到 cvxpy 表达式的翻译（T4）；
- 不引入求解器依赖——**本任务的代码不 import cvxpy**。

**这个边界很重要**：约束"是什么"与"怎么解"分离，是组件契约不变性的核心（见落地方案 §9.1——约束是可行域描述，是数学对象；求解器是实现选择）。

---

## 3. 设计

### 3.1 数据结构

完整字段定义见 `docs/design/alpha_backend_detailed_design_20260820.md` §4.1。摘要：

```python
@dataclass(frozen=True)
class ConstraintSet:
    benchmark: str | None = None
    # 个股
    active_stock_dev: float | None = None
    abs_stock_cap: float | pd.Series | None = None
    abs_stock_floor: float = 0.0
    # 风格
    style_bounds: float | dict[str, float] | None = None
    style_penalty: float | None = None
    # 行业
    industry_dev: float | None = None
    industry_overrides: dict[str, tuple[float, float]] | None = None
    # 结构
    constituent_min: float | None = None
    bucket_fit: float | None = None
    # 持仓
    min_holdings: int | None = None
    max_holdings: int | None = None
    mcap_bounds: tuple[float, float] | None = None
    blacklist: frozenset[str] | None = None
    # 交易
    turnover_limit: float | None = None
    tc_penalty_l1: float = 0.0
    tc_penalty_l2: float = 0.0
    # 目标
    objective: Literal["utility", "sharpe", "alpha_max"] = "utility"
    risk_aversion: float = 1.0
    te_target: float | None = None
    # 方向（组件契约的唯一放宽点，见落地方案 §9.5）
    allow_short: bool = False
```

### 3.2 校验器

沿用 `core/contracts.py` 的既有模式（五个 `validate_*` 已有先例）：

```python
def validate_constraint_set(cs: ConstraintSet) -> ConstraintSet:
    """静态合法性检查——不涉及具体数据，不涉及求解。"""
```

检查项：
- 数值范围（各偏离上限 > 0，占比 ∈ [0,1]，`min_holdings ≤ max_holdings`）；
- **逻辑互斥**：`benchmark is None` 时不得设 `active_stock_dev` / `industry_dev` / `constituent_min` / `bucket_fit`（这些都是相对基准的概念）；
- `style_bounds` 与 `style_penalty` 可并存但至少一个为 None 时给出提示；
- `allow_short=True` 时 `abs_stock_floor` 必须为负或 None。

### 3.3 配置装配

`ConstraintSet` 挂到 `strategies/config.py::StrategyMeta`（既有结构，107 个策略在用），一份 YAML → 一条产品线，注册进 `ALL_STRATEGIES`（ADR-0004）。

```python
@dataclass
class StrategyMeta:
    ...                                    # 既有字段不动
    constraints: ConstraintSet | None = None   # 新增
```

### 3.4 九家配置映射（本任务的验收标准）

| 产品线 | 配置 |
|---|---|
| 蒙玺 A500 指增 | `active_stock_dev=0.01, style_bounds=0.3, industry_dev=0.02, constituent_min=0.80, min_holdings=300, max_holdings=600` |
| 量派 300 中性多头腿 | `style_bounds=0.1, industry_dev=0.02, abs_stock_cap=0.01, constituent_min=0.80, objective="sharpe"` |
| 衍复 中证全指指增 | `active_stock_dev=0.02, style_bounds=0.3, bucket_fit=0.25, min_holdings=4000` |
| 龙旗 双创精选 | `abs_stock_cap=<分层 Series>, style_penalty=..., benchmark=None` |
| 聚宽 2000 指增 | `abs_stock_cap=0.005, style_bounds={"Size":0.2,"*":0.5}, industry_dev=0.05, mcap_bounds=(20e8, inf)` |
| 明汯 300 指增 | `abs_stock_cap=0.05, industry_dev=0.02, industry_overrides={"银行":(-0.05,0.02),"非银金融":(-0.05,0.02)}, constituent_min=0.90` |
| 诚奇 500 指增 | `abs_stock_cap=0.001, industry_dev=0.08, style_bounds=0.3, constituent_min=0.70` |
| 鲁民投 红利指增 | `industry_dev=0.03, style_bounds=0.5, constituent_min=0.70, min_holdings=180, te_target=0.015` |
| 量派 CTA | `allow_short=True, abs_stock_cap=0.06, benchmark=None` |

**九条全部能只靠配置表达，不写代码——这是本任务的通过线。**

---

## 4. 实施步骤

1. 定义 dataclass + 字段文档；
2. 实现 `validate_constraint_set`；
3. 把 §3.4 九条配置写成测试 fixture；
4. `StrategyMeta` 增加 `constraints` 字段（默认 None，向后兼容）；
5. 契约测试。

---

## 5. 验收判据

| # | 检查 | 判据 |
|---|---|---|
| 1 | 九家配置 | §3.4 九条全部可构造且通过校验 |
| 2 | 无求解器依赖 | `backtesting/portfolio/constraints.py` 的 import 中无 cvxpy/scipy.optimize |
| 3 | 互斥检查 | `benchmark=None` 且设 `industry_dev` → 抛 `ContractError` |
| 4 | 向后兼容 | 107 个既有 StrategyMeta 全部不受影响 |
| 5 | frozen | 实例不可变（尝试赋值抛异常） |

---

## 6. 测试计划

- **契约测试**（`tests/contract/`）：九条配置 fixture 逐一构造并校验；
- **互斥测试**：参数化覆盖每条互斥规则；
- **回归测试**：既有策略注册表加载不变。

---

## 7. 风险与回滚

| 风险 | 应对 |
|---|---|
| 字段设计不全，T4 时发现表达不了某约束 | §3.4 的九条映射就是防这个。若仍有遗漏，新增字段是**向后兼容的扩展**，不是破坏性变更 |
| 过度设计，加了没人用的字段 | 每个字段必须能指到至少一家管理人的具体要求，否则删掉 |

**回滚**：纯新增（`constraints` 字段有默认值），无破坏性。
