# T2 · QP 优化器下沉主链

> **依赖**: T1 | **可并行**: 与 T3/T5/T7/T8/T9 并行 | **规模**: S | **层**: Layer 2
> **一句话**: 把 `ml/platform` 里的 cvxpy QP 搬到 `backtesting/portfolio/`，让主链能用，并消除两份实现。

---

## 1. 问题

现有 QP 优化器位于 `analysis_v2/ml/platform/components/portfolio/qp_optimizer.py:32`。

**主链用不了**：ADR-0009 规定 `strategies/` 与 `ml/` 零耦合，`tests/test_architecture.py::test_backtesting_does_not_import_strategies_or_ml` 从测试层面强制 `backtesting/` 不得 import `ml`。因此主链（strategies → backtesting）**没有任何可用的优化器**——`ml/build_weights.py:124-176` 走的是 `TopNEqualWeightOptimizer(n_stocks=30)`，默认 30 只等权。

`backtesting/optimization.py` 里那个 scipy SLSQP 版本不能替代：约束字段只有 5 个（`:169-174`），且 `max_position_count` 用 `np.sum(w > 1e-6)` 表达（不可微），n 稍大即不可解。

---

## 2. 目标与非目标

**目标**
1. QP 优化器落位 `backtesting/portfolio/`，主链可直接使用；
2. `ml/` 侧不保留副本，改为引用主链（`ml → backtesting` 方向合法：ADR-0005 规则 4 本就要求 ml 委托主链执行核心）；
3. 迁移前后**行为等价**（同输入同输出）。

**非目标**
- 不补新约束（那是 T4）；
- 不改目标函数；
- 不做大规模优化（那是 T4）。

**本任务是纯搬迁 + 接线，刻意不掺功能变更**，以便行为等价可验证。

---

## 3. 设计

### 3.1 落位

```
analysis_v2/backtesting/portfolio/
├── __init__.py          导出 PortfolioBuilder, BuildResult
├── builder.py           搬迁 QPOptimizer 的求解逻辑
└── backends.py          求解器后端选择（cvxpy/osqp，为 T4 预留）
```

**为什么是 `backtesting/` 而不是 `strategies/`**：优化器是计算原语，不含策略语义；`strategies/`（Layer 2.5）可以调用它，反之不行。符合 ADR-0003 单向依赖。

### 3.2 接口

搬迁阶段保持现有签名，仅重命名与补类型：

```python
class PortfolioBuilder:
    def __init__(self, constraints: ConstraintSet, backend: str = "cvxpy"): ...
    def build(self, alpha: pd.Series, *, covariance, prev_weights, tradable, ...) -> BuildResult: ...
```

T3 完成后 `constraints` 换成 `ConstraintSet`；本任务若 T3 未就绪，先用现有的散参数，**并在 docstring 标注待替换**。

### 3.3 ml 侧处理

`ml/platform/components/portfolio/qp_optimizer.py`：
- 删除 `QPOptimizer` 实现体；
- `QPOptimizerComponent`（平台组件包装）保留，内部改为 `from analysis_v2.backtesting.portfolio import PortfolioBuilder`；
- 保持组件对外行为不变，避免破坏既有 ml 管线。

---

## 4. 实施步骤

1. 建 `backtesting/portfolio/` 包，搬迁求解逻辑（**逐行搬，不优化不重构**）；
2. 补类型标注，通过 mypy；
3. 写行为等价测试（见 §6）——**先写测试再删旧代码**；
4. 改 `QPOptimizerComponent` 为引用主链；
5. 删除 ml 侧实现体；
6. 新增架构测试。

---

## 5. 验收判据

| # | 检查 | 判据 |
|---|---|---|
| 1 | 主链可用 | `from analysis_v2.backtesting.portfolio import PortfolioBuilder` 在 `strategies/` 中成功 |
| 2 | 行为等价 | 固定随机种子，20 组随机输入下新旧实现权重差 < 1e-8 |
| 3 | 无副本 | `grep -rn "class QPOptimizer" analysis_v2/` 仅一处命中 |
| 4 | ml 管线不破 | 既有 ml 相关测试全绿 |
| 5 | 架构测试 | `backtesting/portfolio` 不 import `ml`、不 import `strategies` |

---

## 6. 测试计划

**行为等价测试（本任务的核心）**

在删除旧实现前，把旧实现复制一份到 `tests/fixtures/legacy_qp_optimizer.py` 作为**参照实现**，写参数化对拍测试：20 组随机 (alpha, Σ, prev_weights, tradable) 输入，断言新旧输出逐元素接近。测试保留在仓库中，作为后续 T4 改造的回归保护。

**架构测试**：加入 `tests/test_architecture.py`，沿用 `test_backtesting_does_not_import_strategies_or_ml` 的写法。

---

## 7. 风险与回滚

| 风险 | 应对 |
|---|---|
| ml 侧有隐式依赖被打破 | 先跑全量 ml 测试建立基线，迁移后逐条对比 |
| 搬迁过程中"顺手优化" | **明令禁止**。任何逻辑改动放 T4。本任务的 diff 应当只有位置和类型标注 |

**回滚**：单 commit 回滚。参照实现留在测试目录，可随时对拍。
