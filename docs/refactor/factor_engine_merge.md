# 因子引擎合并方案

## 1. 现状分析

当前"表达式求值"分散在三处，职能不明、边界模糊：

| 文件 | 层 | 行数 | 职能 | 问题 |
|---|---|---|---|---|
| `core/expr_eval.py` | L0 | 98 | 安全 AST 求值，提供 `safe_eval()` | L0 本不该知表达式引擎。除 `cap_stratification.py` 外无其他消费者，纯胶水代码 |
| `factors/expression/evaluator.py` | L1 | 5475 | 统一表达式求值器 | 真正的表达式前端。Python 语法 + MyLanguage 语法 + Panel |
| `factor_batch/expr_evaluator.py` | L1/L2 | 11882 | numba 内核表达式求值 | 完全独立实现，OPERATOR_MAP 与 factors/expression 高度重叠 |

### 调用关系

```
core/expr_eval.py::safe_eval()
  └─ 委托 factors/expression/evaluator.py::evaluate_panel_expression()
      └─ 自建 safe_dict，pandas-based 滚动运算

factor_batch/expr_evaluator.py::ExprEvaluator.evaluate()
  └─ 自建 OPERATOR_MAP → numba kernels（indicators/kernels/）
  └─ 只在 factor_batch/ 内部使用，__init__.py 已声明移除公开导出
```

---

## 2. 目标架构

```
factors/expression/                  ← 唯一的表达式前端
  ├─ evaluator.py                    ← 公开 API：evaluate_panel_expression()
  ├─ evaluate_expression()           ← Python 语法
  ├─ evaluate_formula()              ← MyLanguage 语法
  └─ compute.py                      ← 计算调度
       └→ [可选] numba backend       ← 通过 factor_batch/ 路由

factor_batch/                        ← 计算后端（numba 路线）
  ├─ expr_evaluator.py               ← 仅保留 OPERATOR_MAP + numba kernel 路由
  ├─ pipeline.py                     ← 批量计算管线
  ├─ batch_engine.py                 ← 批量计算引擎
  └─ panel_utils.py                  ← 面板工具（含 ts-reorder / cs-group 工具）

core/                                ← 删除 expr_eval.py，不再提供求值能力
```

---

## 3. 合并方案

### Step 1: 删除 `core/expr_eval.py`

- 将 `safe_eval()` 的使用者 `evaluation/cap_stratification.py` 改为直接调用 `factors.expression.evaluator.evaluate_panel_expression()`
- 删除 `core/expr_eval.py`
- 清理 `core/__init__.py` 中相关导出

### Step 2: 裁剪 `factor_batch/expr_evaluator.py`

当前文件包含五部分：

| 部分 | 操作 |
|---|---|
| AST 验证 `_ALLOWED_NODES`, `_validate()` | **删除** — 与 `factors/expression/evaluator.py::_validate_ast()` 重复 |
| `OPERATOR_MAP` 注册表 | **保留** — numba kernel 的路由表 |
| `ExprEvaluator` 类：`_eval_node`, `_eval_name`, `_eval_unary`, `_eval_binary`, `_eval_call`, `evaluate`, `evaluate_batch` | **删除** — 与 factors/expression 的 AST 遍历前端重复 |
| 算子分派 `_apply_elementwise`, `_apply_timeseries`, `_cross_sectional` | **保留** — numba 内核的调用入口 |
| 内置算子 `_ELEMENTWISE_BINARY`, `_ELEMENTWISE_UNARY` | **保留并合并** 到 `factors/expression/functions.py` |

### Step 3: 提取公共工具函数到 `core/panel.py`

`ExprEvaluator` 类中构建时间序列索引映射的逻辑（`_ts_sorted`, `_ts_to_orig`, `_orig_to_ts`）是纯数据准备工具，应从 `expr_evaluator.py` 抽出到 `core/panel.py`，供 factor_batch、factors/expression、mining 等模块共用。

### Step 4: 远期 — numba 后端桥接

在 `factors/expression/compute.py` 中新增一个路由开关：

```python
# factors/expression/compute.py（新增）
_NUMBA_BACKEND_AVAILABLE = False

def enable_numba_backend():
    global _NUMBA_BACKEND_AVAILABLE
    _NUMBA_BACKEND_AVAILABLE = True
```

表达式编译为可执行计划后，可选择性分派到 numba 后端。默认关闭，不改变现有行为。

---

## 4. 执行计划

### Phase 1: 引擎瘦身（安全，可回滚）

| # | 步骤 | 文件 | 验证 |
|---|---|---|---|
| 1 | `cap_stratification.py` 导入从 `core.expr_eval.safe_eval` 改为 `factors.expression.evaluator.evaluate_panel_expression` | `evaluation/cap_stratification.py` | pytest |
| 2 | **删除** `core/expr_eval.py` | — | `rg "from.*expr_eval"` 零命中 |
| 3 | **裁剪** `factor_batch/expr_evaluator.py`：删 AST 前端，留 OPERATOR_MAP + _apply_* + _ELEMENTWISE_* | `factor_batch/expr_evaluator.py` | ruff, mypy |
| 4 | 提取 ts-reorder / cs-group 工具函数到 `core/panel.py` | 新建 `core/panel.py` | pytest |

### Phase 2: numba 后端路由（远期优化）

| # | 步骤 |
|---|---|
| 5 | `factors/expression/compute.py` 新增 `enable_numba_backend()` 开关 |
| 6 | 编写 benchmark 对比 pandas-rolling vs numba-kernel |
| 7 | 默认关闭，仅在显式调用时启用 |

---

## 5. 风险与缓解

| 风险 | 影响 | 缓解 |
|---|---|---|
| `core/expr_eval.py` 有其他隐式消费者 | 运行时 import error | 合并前 `rg "from.*expr_eval"`、`rg "safe_eval"` 确认零命中 |
| `factor_batch/expr_evaluator.py` 有外部使用者 | build 失败 | 当前 `__init__.py` 已移除公开导出；再 `rg "from.*factor_batch.*expr_evaluator"` 确认 |
| 提取 ts-reorder 工具时破坏 ExprEvaluator 内部 call chain | 裁剪后的 expr_evaluator 无法工作 | 提取步骤放在裁剪之前做，提取后让 ExprEvaluator 委托到 core/panel.py |
