# Evaluation 架构清理方案

> 基于 2026-07-03 重组后的代码库现状，对齐原 7 点计划。

## 一、当前状态速览

| # | 原问题 | 重组后状态 | 剩余工作 |
|---|--------|-----------|---------|
| ① 架构收敛 | 4 个入口并行 | ✅ `UnifiedEvaluator` 唯一留存 | 无 |
| ② 领域拆分 | evaluation 混装因子+评分 | ✅ `scoring/` 独立顶层模块 | 无 |
| ③ IC 去重 | ~20 文件散落 IC | ✅ `core/ic_core.py` SST + 架构测试 | 无 |
| ④ 配置统一 | 20+ Config 类 3 种风格 | ✅ 三层 Pydantic 树就位 | 无 |
| ⑤ 统计补强 | PBO/DSR/Shrinkage 未实现 | 不写新代码 → 跳过 | 资料收集可先做 |
| ⑥ 报告统一 | 5 模块手动编排 | ✅ `FactorReport.run()` + `create_full_sheet()` | 见下表 |
| ⑦ 工程纪律 | commit 混乱/测试目录分离 | ✅ commit-msg hook + 测试目录已合并 | 无 |

## 二、尚存的具体问题

### 问题 A（P0）：`create_tear_sheet` 导入链断裂

重组后 `evaluation/__init__.py` 删除了 `create_tear_sheet` 的 lazy import，但：
- `reporting/__init__.py` 仍 `from .reporting import create_tear_sheet`
- `analysis_v2/__init__.py` 仍 `"create_tear_sheet": (".evaluation", False)`

链：

```
from analysis_v2 import create_tear_sheet
  → analysis_v2/__init__ 尝试 from .evaluation import create_tear_sheet
    → evaluation/__init__ 的 __getattr__ 找不到 → AttributeError ✗
```

验证：`from analysis_v2.evaluation import create_tear_sheet` → ImportError。

**修复方案**：两条路选一。
- 方案 A1：`create_tear_sheet` 没人用，直接从 `analysis_v2/__init__.py` 的 `_LAZY` 删掉这条。纯删除，不写新代码。
- 方案 A2：如果有人用（待确认），加回 `evaluation/__init__.py` 的 `_LAZY` 表。

### 问题 B（P1）：`reporting.py` 11 个废弃重复函数

文件 `evaluation/reporting/reporting.py`（~350 行）有 12 个函数：

| 函数 | 废弃？ | 重复对象 | 外部消费者？ |
|------|--------|----------|-------------|
| `plot_ic_timeseries` | ✅ `DeprecationWarning` | `visualization/charts/factor_ic.py` | 无 |
| `plot_ic_distribution` | ✅ | 同上 | 无 |
| `plot_ic_qq` | ✅ | 同上 | 无 |
| `plot_monthly_ic_heatmap` | ✅ | 同上 | 无 |
| `plot_quantile_returns_bar` | ✅ | 同上 | 无 |
| `plot_cumulative_returns` | ✅ | 同上 | 无 |
| `plot_spread_timeseries` | ✅ | 同上 | 无 |
| `plot_decay_curve` | ✅ | 同上 | 无 |
| `plot_information_table` | ✅ | 同上 | 无 |
| `create_tear_sheet` | ✅ | `FactorReport.run()` + `create_full_sheet()` | 无（导入链已断） |
| `create_summary_table` | ✅ | `FactorReport.summary()` | 无 |
| `_setup_cjk_font()` | ❌ 唯一未废弃 | 工具函数 | 需确认 |

**修复方案**：
1. 确认 `_setup_cjk_font()` 是否有外部消费者 → 有则保留，无则一并删
2. 删除 11 个废弃函数（含实现 + deprecation warning + 文档字符串）
3. 更新 `reporting/__init__.py`：从 `from .reporting import` 行删掉 `create_tear_sheet`, `create_summary_table`；从 `__all__` 删掉对应条目
4. 如果 12 个函数全删完，`reporting.py` 清空 → 删除整个文件

### 问题 C（P2）：`analysis_v2/__init__.py` 清理

`analysis_v2/__init__.py` 的 `_LAZY` 表当前有：

```python
"create_tear_sheet": (".evaluation", False),   # ❌ 链断了，需修
"create_summary_table": (".evaluation", False), # ✅ 已通（我修好了）
```

如果方案选 A1（直接删 `create_tear_sheet`），则同时更新这里。

## 三、明确不做的

| 项 | 原因 |
|----|------|
| PBO Gate | 写新代码。等下次 feature 阶段 |
| Bayesian Shrinkage | 同上 |
| VIF Gate | 同上 |
| `backtesting/metrics.py` 统一 `core/metrics.py` | `ddof=0` vs `ddof=1` 是设计差异，改会带行为回归风险 |
| `FactorReport.run_all()` 别名 | 已有 `run()` + `create_full_sheet()` 覆盖，加别名属于新代码 |
| 监控时间序列增强 | 需要新代码 |
| 测试组织再调整 | 已合并到 `tests/evaluation/`，边缘 case 测试的归类是长期工作 |

## 四、执行顺序

```
P0  问题 A：修复 create_tear_sheet 导入链
     → 验证：from analysis_v2.evaluation import create_tear_sheet 正常或明确不可用

P1  问题 B：清理 reporting.py 的 11 个废弃重复函数
     → 验证：reporting.py 只剩 _setup_cjk_font()（或整个文件消失）
     → 验证：reporting/__init__.py 不再 re-export 废弃函数
     → 验证：from analysis_v2.evaluation.reporting import X 不影响正常消费者

P2  问题 C：清理 analysis_v2/__init__.py 的废弃条目
     → 验证：导入链干净，无 stale 引用
```

## 五、验收标准

每步完成后：
1. `python3 -c "from analysis_v2.evaluation.reporting import FactorReport; print('ok')"` ✅
2. `python3 -c "from analysis_v2.evaluation import UnifiedEvaluator; print('ok')"` ✅
3. `python3 -m pytest tests/test_architecture.py -v` → 2 passed ✅
4. `ruff check analysis_v2/evaluation/ && ruff format --check analysis_v2/evaluation/` → no errors ✅
5. 被删函数的文档已经在 `visualization/charts/factor_ic.py` 和 `FactorReport` 中有完整等价实现
