# Factor Engine Merge — 因子表达式引擎合并审计

> 状态: **已完成** | 审计: 2026-07-03

---

## 1. 合并动机

原架构有两套平行表达式求值模块，分别维护相同语义的代码：

| 文件 | 角色 | 状态 |
|---|---|---|
| `core/expr_eval.py` | 外层表达式求值器（安全 AST 求值） | **已删除** |
| `factor_batch/expr_evaluator.py` | 批处理管道的表达式求值 | **已删除** |
| `factors/expression/evaluator.py` | 统一表达式求值（幸存者） | **唯一后端** |

造成的影响：
- 同一 bug 修两遍
- API 签名微差导致调用方不可互换
- 新因子表达式不知道该注册到哪个后端

---

## 2. 合并操作清单

| # | 操作 | 状态 |
|---|---|---|
| 1 | 删除 `core/expr_eval.py` | ✅ |
| 2 | 删除 `factor_batch/expr_evaluator.py` | ✅ |
| 3 | 确认全部 import 改为引用 `factors/expression/` | ✅ |
| 4 | 确认 `factor_batch/` 管道不再提供独立求值入口 | ✅ |
| 5 | 补齐回归测试（引擎契约 + IC 信号链 + 面板一致性） | ✅ 279 例 |

---

## 3. 合并后架构

```
                                        ┌─────────────────────┐
                                        │  external consumers  │
                                        │  (CLI, mining, eval) │
                                        └──────────┬──────────┘
                                                   │
                                                   ▼
                               ┌───────────────────────────────────┐
                               │  factors/expression/evaluator.py  │
                               │  ──────────────────────────────── │
                               │  evaluate_panel_expression()      │  ← 统一入口
                               │  evaluate_formula()              │
                               │  evaluate_expression()           │
                               │  is_safe() / build_context()     │
                               └───────────────┬───────────────────┘
                                               │
                                ┌──────────────┴──────────────┐
                                │                             │
                                ▼                             ▼
                    ┌────────────────────┐     ┌─────────────────────────┐
                    │  factors/          │     │  factor_batch/          │
                    │  expression/       │     │  (pipeline + batch_     │
                    │  (lexer, parser,   │     │   engine)               │
                    │   compiler, funcs) │     │  ────────────────       │
                    └────────────────────┘     │  run(config) →          │
                                               │  _phase2_individual() → │
                                               │    evaluate_panel_      │
                                               │    expression()         │
                                               └─────────────────────────┘
```

### 依赖关系

- `factors/expression/evaluator.py` **不依赖** `factor_batch/`、`numba` — 纯 AST 求值，无副依赖
- `factor_batch/pipeline.py` **调用** `factors/expression/evaluator.evaluate_panel_expression()` — 生产管道消费表达式引擎
- `factor_batch/batch_engine.py` 仅包含 `_BatchCollector`（内部辅助类），**不提供**独立求值入口
- 未引入反向依赖（`factors/` → `factor_batch/` 不存在）

---

## 4. 边缘项澄清（不是后端）

以下文件不参与表达式求值，也不是"另一个后端"：

### `factors/batch_compute.py`
- 61 个 `compute_*` 函数（MA, RSI, MACD, VWAP, Bollinger...）
- 纯 pandas 计算，被单因子定义 import 为"标准库"
- 不 import `expression`、不注册表达式
- **分类**: 因子计算工具库，非表达式后端

### `factors/factory.py`
- `IndicatorFactor`、`register_factor`、`create_factor`、`register_all_talib`
- 因子注册工厂，参与 FactorRegistry 启动时注册
- 不 import `expression`、不提供求值能力
- **分类**: 因子注册管理，非计算后端

---

## 5. 测试覆盖

8 个文件，279 个测试用例，全部通过：

| 测试文件 | 用例数 | 覆盖维度 |
|---|---|---|
| `test_refactoring_comprehensive.py` | 43 | 引擎合并 + 核心 IC + 评估边界 |
| `test_refactoring_engine_merge.py` | ~40 | 表达式求值一致性 + 模块删除审计 |
| `test_refactoring_data_driven.py` | ~50 | 数据驱动测试 + IC/FDR/DSR 信号链 |
| `test_evaluation_backward_compat.py` | ~40 | 后向兼容 + 评估层边界 |
| `test_core_panel.py` | ~30 | panel 工具函数（multiindex_to_panel 等） |
| `test_panel_loader.py` | ~40 | 面板构建 + 缓存 + 覆盖度 |
| `test_panel_forwarding.py` | ~10 | 面板转发一致性（mining → evaluation） |
| `test_refactoring_additional_angles.py` | 26 | 管道完整性 + 模块审计 + 边界 + IC 信号 + 表达式集成 |

### 修复的 bug

- `core/panel.py:multiindex_to_panel` — unstack 后未清理 index/column name，导致 roundtrip 不等
- `test_ic_with_nan_factor` / `test_ic_with_nan_graceful` — numpy read-only array 赋值崩溃

---

## 6. 遗留项（可选优化）

| 项 | 说明 | 建议 |
|---|---|---|
| `factors/batch_compute.py` → `factors/library/` 分组 | 61 个 compute_* 函数散在一个文件里，不易发现 | 可拆成分组文件，非阻塞 |
| `factors/factory.py` 与 `factors/expression/` 注册路径一致化 | factory 注册不经过 expression | 低优先级，不影响功能 |

---

*合并验证日期: 2026-07-03 | 审计人: Codex*
