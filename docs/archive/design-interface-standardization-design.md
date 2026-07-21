# 接口标准化方案 — 只做两件事
> **状态**: 活跃 | **类别**: 架构 | **更新**: 2026-07-02

> 日期: 2026-07-01 | 状态: 设计 v1
> 配套: `docs/code_as_training_data_roadmap_20260701.md`

---

## 原则

不新建抽象层，不引入新 Protocol。只做两件事：

1. **CLI 统一**：所有命令返回 `CommandResult`，`register()` 签名对齐
2. **消除重复入口**：每个业务模块保留且只保留一个入口

---

## 事一：CLI 统一

### 现在的问题

| 文件 | register 签名 | 返回值 | 实现函数签名 |
|------|-------------|--------|------------|
| `research.py` | `(subparsers) -> None` | `None` / `int` | `_run_*_impl(**kwargs) -> int` |
| `data.py` | `(subparsers) -> None` | `None` / `int` | `_run_*_impl(**kwargs) -> int` |
| `backtest.py` | `(subparsers) -> None` | `None` / `int` | 同上 |
| `signal.py` | `(subparsers) -> None` | `None` / `int` | 同上 |
| `timing.py` | `(subparsers) -> None` | `None` / `int` | 同上 |
| `evaluation.py` | `(subparsers) -> None` | `None` / `int` | 同上 |
| `pool.py` | `(subparsers) -> None` | `None` / `int` | 同上 |
| `viz.py` | `(subparsers) -> None` | `None` / `int` | 同上 |
| `alpha_lab.py` | `(subparsers) -> None` | `None` / `int` | 同上 |
| `external.py` | `(subparsers) -> None` | `None` / `int` | 同上 |
| `news.py` | `(subparsers) -> None` | `None` / `int` | 同上 |
| `cmd_unified.py` | `(subparsers) -> None` | `None` / `int` | 同上 |

**15 个文件，全部没有统一返回值**。有些返回 `int`（exit code），有些 `None`，有些 `str`。

### 改法

只需要加一个返回值 dataclass + 统一 `register()` 签名，不改函数签名：

```python
# cli_commands/_shared.py 或新建 _command_result.py

@dataclass
class CommandResult:
    """CLI 命令返回值 — 所有 _run_*_impl 统一返回这个"""
    success: bool
    message: str                      # 用户可读的消息
    exit_code: int = 0                # 0=成功, 非0=错误
    output_paths: list[str] | None = None  # 产出的文件路径
```

**迁移**：在每个 `_run_*_impl()` 结尾把 `return 0` 改成 `return CommandResult(success=True, message="...")`，调用方改为检查 `result.success`。

不改 `register()` 签名，不改 argparse 参数，不改 `__init__.py` 加载逻辑。

---

## 事二：消除重复入口

### 2a. 因子评估：4 入口→1 入口

| 文件 | 行数 | 处理方式 |
|------|------|---------|
| `evaluation/unified.py` | 542 | **保留** + 实现 `evaluate(input)->EvalOutput` 方法 |
| `evaluation/core.py` | 333 | 包一层转调 `unified.py`，标 `@deprecated` |
| `evaluation/full_evaluator.py` | 347 | 同上 |
| `evaluation/fast_batch_evaluator.py` | 610 | 同上（`fast_ic_eval` 逻辑合入 `unified.py` 的 batch 模式） |
| `evaluation/types.py` | 399 | 并入 `unified_types.py`(244)，删 `types.py` |
| `evaluation/ic_stability.py` | — | IC 计算统一走 `core/ic_core.py` |
| `evaluation/neutralized_ic.py` | — | 同上 |
| `evaluation/scoring.py` | — | 同上 |

**最终**：`unified.py` 是唯一入口，`core/ic_core.py` 是唯一 IC 源。其他文件保留但标 `@deprecated`，等调用方迁移完后删除。

**新的 `EvalOutput`**（加在 `unified_types.py` 尾部，不新建文件）：

```python
@dataclass
class EvalOutput:
    """评估输出 — UnifiedEvaluator 的统一返回类型"""
    success: bool
    certificate: FactorCertificate | None = None
    metrics: dict[str, float] = field(default_factory=dict)  # IC IR 等
    message: str = ""
```

### 2b. DSL 求值：4 入口→1 入口

| 入口 | 文件 | 处理方式 |
|------|------|---------|
| `evaluate_expression()` | `evaluator.py:262` | **保留**，其他 3 个转为调用它 |
| `evaluate_formula()` | `evaluator.py:319` | 转为调用 `evaluate_expression()` |
| `evaluate_panel_expression()` | `evaluator.py:411` | 转为调用 `evaluate_expression()` |
| `compute_formula()` | `compute.py:18` | 转为调用 `evaluate_expression()` |

**最终**：`evaluator.evaluate_expression()` 是唯一 DSL 求值入口。

### 2c. 数据获取：多个 Mixin→统一 router

当前 11 个 adapter 继承 `MarketDataMixin/ValuationMixin/FinancialMixin/MacroMixin`。不新建抽象层，只做一件事：

- `router.py` 是唯一入口（已实现 `AutoDataSource`），所有模块只通过 `DataSource.get_stock_daily()` 等调数据
- adapter 层的 Mixin 继承体系不动

---

## 执行计划

| 步骤 | 内容 | 不影响现有代码？ |
|------|------|---------------|
| 1 | `cli_commands/_shared.py` 加 `CommandResult`，逐个改 `_run_*_impl()` 返回 | 是（调用方检查 `==0` 和检查 `.success` 等价） |
| 2 | `unified_types.py` 加 `EvalOutput` | 是（新增，import 可用） |
| 3 | `core.py` / `full_evaluator.py` 标 `@deprecated`，转调 unified | 是（接口不变） |
| 4 | `fast_batch_evaluator.py` 逻辑合入 `unified.py` | 是（旧文件保留） |
| 5 | `types.py` → 并入 `unified_types.py`，删 `types.py` | 需要改 import |
| 6 | `ic_stability.py` / `neutralized_ic.py` / `scoring.py` 的 IC 计算→统一走 `core/ic_core.py` | 需要改 import |
| 7 | DSL 4 个求值入口→统一走 `evaluate_expression()` | 是（函数签名不变，内部调转） |

---

## "一次做对"的验证

| 验证 | 方法 |
|------|------|
| CL 统一后不破 | `pytest tests/` 全绿 |
| 入口收敛后不破 | `git grep "from.*evaluation.core import"` 0 个新增，只减不增 |
| 唯一 IC 源 | `git grep "rank_ic\|pearson_ic" -- analysis_v2/evaluation/` 只出现在 `core/ic_core.py` 和 import 行 |
| 不新增文件 | 只改现有文件，不新增 protocols.py 或抽象层 |

---

## 不变的部分

按 `code_as_training_data_roadmap_20260701.md` 的 5 模块定义，以下**不动**：

- `factors/*.py` 的 433 个因子类 — 19 种 `compute()` 签名保留现状，接口标准化不是一个单独的目标
- `data/*_adapter.py` 的 11 个 adapter — 继承体系不动
- `failure_kb/`、`mining/`、`ml/`、`backtesting/` — 不在 5 模块中
- `core/` 下辅助工具 — 无业务语义

