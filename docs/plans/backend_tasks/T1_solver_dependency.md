# T1 · 求解器依赖治理

> **依赖**: 无 | **可并行**: 是 | **规模**: XS | **层**: 全局
> **一句话**: 把 cvxpy/osqp 变成正式依赖，并废除"缺依赖就悄悄换算法"的行为。

---

## 1. 问题

`analysis_v2/ml/platform/components/portfolio/qp_optimizer.py` 在两处静默降级：

```python
# :83-100  cvxpy 未安装
except ImportError:
    logger.warning("cvxpy not installed, falling back to TopNEqualWeightOptimizer")
    fallback = TopNEqualWeightOptimizer(...)
    return fallback.optimize(alpha, tradable_mask, prev_weights)

# :101-113  任意异常
except Exception as e:
    logger.error("QP optimization failed: %s, falling back to equal weight", e)
    ...

# :178-188  求解返回 None
if w.value is None:
    logger.warning("QP solve failed (status=%s), falling back to equal weight", prob.status)
    ...
```

而 `pyproject.toml` 的 dependencies 与全部 optional-extras 中**都没有 cvxpy**。

**后果**：默认安装环境下，任何调用 QP 优化器的代码实际跑的是等权 TopN。回测不报错、日志只有一条 warning、结果看起来正常——但它不是你以为的那个算法。这比崩溃危险得多：崩溃会被立刻发现，静默降级会污染所有下游结论。

---

## 2. 目标与非目标

**目标**
1. cvxpy + osqp 进入正式依赖声明；
2. 删除三处静默降级，改为显式异常；
3. 用架构测试守住"不得新增静默降级"。

**非目标**
- 不改优化器的数学逻辑（那是 T4）；
- 不改优化器的位置（那是 T2）；
- 不引入 MOSEK 等商业求解器。

---

## 3. 设计

### 3.1 依赖声明

```toml
# pyproject.toml [project] dependencies
"cvxpy>=1.4",
"osqp>=0.6",
```

**放正式依赖而非 extra 的理由**：组合构建是后端的核心能力，不是可选功能。放 extra 会导致"装了 extra 的人和没装的人跑出不同结果"——正是本任务要消灭的问题。

### 3.2 异常类型

新增到 `analysis_v2/core/exceptions.py`（复用既有异常模块，不新建）：

```python
class SolverUnavailable(RuntimeError):
    """求解器未安装或不可用。"""

class SolverFailed(RuntimeError):
    """求解器返回非最优状态。附带 problem status 与约束诊断。"""

class InfeasibleConstraints(SolverFailed):
    """约束集互斥，无可行解。"""
```

### 3.3 替换后的行为

| 原行为 | 新行为 |
|---|---|
| `ImportError` → 等权 TopN | 抛 `SolverUnavailable`，消息含安装指引 |
| 任意 `Exception` → 等权 TopN | 不吞异常，向上抛 |
| `w.value is None` → 等权 TopN | 抛 `SolverFailed`，消息含 `prob.status` |

`TopNEqualWeightOptimizer` **保留**——它是一个合法的独立优化器选项，只是不再作为隐式回退。调用方想用它必须显式选择。

---

## 4. 实施步骤

1. `pyproject.toml` 增加 cvxpy/osqp 依赖 → 验证 `uv sync` 通过；
2. `core/exceptions.py` 增加三个异常类 → 验证 import；
3. 替换 `qp_optimizer.py` 三处 fallback → 单测覆盖三条异常路径；
4. 全仓扫描其他静默降级点（`grep -rn "falling back\|fallback" analysis_v2/`），逐个评估是否同类问题，形成清单（本任务只处理优化器这三处，其余记录待办）；
5. 新增架构测试。

---

## 5. 验收判据

| # | 检查 | 判据 |
|---|---|---|
| 1 | `uv sync` 后 `import cvxpy` | 成功 |
| 2 | 卸载 cvxpy 后调用 QP 优化器 | 抛 `SolverUnavailable`，**不返回任何权重** |
| 3 | 构造互斥约束调用 | 抛 `SolverFailed`（含 status），不返回等权结果 |
| 4 | `grep -rn "fallback.*EqualWeight" analysis_v2/` | 零命中 |
| 5 | 架构测试 | 通过 |

---

## 6. 测试计划

**单元测试**
- `test_solver_unavailable_raises`：monkeypatch 使 `import cvxpy` 抛 ImportError，断言 `SolverUnavailable`；
- `test_solve_failure_raises`：构造 infeasible 问题，断言 `SolverFailed`；
- `test_no_silent_equal_weight`：断言异常路径下**没有**返回值。

**架构测试**（加入 `tests/test_architecture.py`，沿用既有模式）
- `test_no_silent_optimizer_fallback`：静态扫描 `backtesting/` 与 `ml/platform/`，禁止 `except ImportError` 块内出现 optimizer 构造。

---

## 7. 风险与回滚

| 风险 | 应对 |
|---|---|
| 现有调用方依赖了静默降级行为（即实际一直在跑等权） | 这正是要暴露的问题。先跑一遍全量测试，把因此失败的用例列出来单独评估——**失败即是发现** |
| cvxpy 安装在某些环境有编译问题 | cvxpy 提供 wheel，主流平台无需编译；若确有环境问题，记录并评估，但不因此退回静默降级 |

**回滚**：单 commit 可回滚，无数据迁移、无契约变更。
