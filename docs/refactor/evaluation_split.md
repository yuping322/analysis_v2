# Evaluation 拆分方案：纯统计 vs 回测报告
> **状态**: 活跃 | **类别**: 重构 | **更新**: 2026-07-02

---

## 1. 现状分析

### 1.1 evaluation/ 当前结构

`evaluation/` 模块目前 123 个 `.py` 文件（含子目录），承担双重职责：

```
evaluation/
├── statistics/                                    Layer 1 纯统计
│   ├── ic_stability.py          ✓ 纯统计
│   ├── neutralized_ic.py        ✓ 纯统计
│   ├── fdr.py                   ✓ FDR 控制
│   ├── dsr.py                   ✓ DSR 计算
│   ├── orthogonality.py         ✓ 正交性
│   ├── scoring.py               ✓ 评分
│   ├── quality_gate.py          ✓ 质量门
│   ├── enhanced_metrics.py      ✓ 增强指标
│   ├── factor_correlation.py    ✓ 相关分析
│   ├── adversarial.py           ✓ 对抗验证
│   ├── anti_overfit.py          ✓ 过拟合检测
│   ├── overfitting.py           ✓ 过拟合检测
│   ├── family_map.py            ✓ 家族映射
│   ├── factor_quality/          ✓ 因子质量
│   ├── composite/               ✓ 复合因子
│   └── data_quality/            ✓ 数据质量
│
├── gates/                                         门控框架（混合）
│   ├── base.py                  ✓ 基类（纯）
│   ├── adversarial_gate.py      ✓ 纯统计
│   ├── anti_overfit_gate.py     ✓ 纯统计
│   ├── calendar_gate.py         ✓ 纯统计
│   ├── calibration_gate.py      ✓ 纯统计
│   ├── cross_asset_gate.py      ✓ 纯统计
│   ├── cross_pool_gate.py       ✓ 纯统计
│   ├── dsr_gate.py              ✓ 纯统计
│   ├── fdr_gate.py              ✓ 纯统计
│   ├── oos_gate.py              ✗ 依赖 oos_certificate → backtesting
│   ├── quality_gate.py          ✓ 纯统计
│   ├── regime_gate.py           ✓ 纯统计
│   └── wq_gate.py               ? 需确认
│
├── reports/                                       Layer 2/3 回测报告
│   ├── factor_report.py         ✗ 导入 backtesting.runner, backtesting.types
│   ├── report_builder.py        ✗ 依赖 factor_report
│   ├── reporting.py             ✗ tear sheet / summary table
│   ├── unified.py               ✗ 导入 backtesting.runner（lazy）
│   ├── oos_certificate.py       ✗ 导入 backtesting.walk_forward
│   ├── evaluation_backtest_bridge.py  ✗ IC vs 回测对比
│   ├── strategy_comparator.py   ✗ 使用 BacktestResult
│   └── strategy_lifecycle/      ✗ 策略生命周期
│
└── utils/                                         工具（混合）
    ├── panel_utils.py           ✓ 面板格式转换（L0 级别）
    ├── _utils.py                ✓ 通用工具
    ├── _constants.py            ✓ 常量
    ├── unified_types.py         ✓ 统一类型定义（被报告和统计共同引用）
    ├── audit.py                 ✓ 审计
    ├── batch_audit.py           ✓ 批量审计
    ├── pit_audit.py             ✓ PIT 审计
    ├── monitoring.py            ✓ 监控
    ├── capacity_analysis.py     ✓ 容量分析
    ├── candidate.py             ? 候选因子（被 mining 引用）
    ├── certificate.py           ✓ 证书
    └── trace.py                 ✓ 追踪
```

### 1.2 违反单依赖的问题

```
Layer 1 (evaluation) ──导入──→ Layer 2 (backtesting)
  ├─ factor_report.py
  ├─ unified.py
  ├─ oos_certificate.py
  └─ gates/oos_gate.py

Layer 1 (evaluation) ──导入──→ Layer 1 (mining)   ← 反向依赖！
  ├─ ic_stability.py ──→ mining.factor_panel.build_factor_panel
  └─ cap_stratification.py ──→ mining.explore.panel.build_explore_panel
```

根据架构设计，单向依赖应为：Layer N → Layer N-1。当前 `evaluation` 违反了这一约束（既向上依赖 backtesting，又向下被逆依赖）。

---

## 2. 目标架构

```
Layer 1  计算层   <- 保持单向依赖
├── evaluation/       <- 纯因子统计
│   ├── ic_stability.py, neutralized_ic.py
│   ├── fdr.py, dsr.py, orthogonality.py
│   ├── scoring.py, quality_gate.py
│   ├── factor_correlation.py
│   ├── adversarial.py, anti_overfit.py
│   ├── family_map.py
│   ├── gates/       <- 保留纯统计门控
│   │   └── (adversarial_gate, anti_overfit_gate, calendar_gate,
│   │        calibration_gate, cross_asset_gate, cross_pool_gate,
│   │        dsr_gate, fdr_gate, quality_gate, regime_gate)
│   ├── composite/, factor_quality/, data_quality/
│   └── unified_types.py, _constants.py       ← 公共类型定义（被所有人引用）

Layer 2  执行层
├── backtesting/       <- 不变
├── signals/           <- 不变
└── research/          <- 新模块：回测报告 + 策略评估
    ├── factor_report.py       ← 从 evaluation 迁入
    ├── report_builder.py      ← 从 evaluation 迁入
    ├── reporting.py           ← 从 evaluation 迁入
    ├── unified.py             ← 从 evaluation 迁入
    ├── oos_certificate.py     ← 从 evaluation 迁入
    ├── evaluation_backtest_bridge.py  ← 从 evaluation 迁入
    ├── strategy_comparator.py ← 从 evaluation 迁入
    ├── strategy_lifecycle/    ← 从 evaluation 迁入
    └── gates/
        └── oos_gate.py        ← 从 evaluation 迁入

Layer 0  基础层
├── core/
│   ├── panel.py       <- 新建：面板格式转换工具
│   └── ic_core.py     <- 不变：IC 计算核心
└── data/              <- 不变
```

---

## 3. 分界明细

### 3.1 留在 evaluation/ 的模块（纯因子统计，Layer 1）

| 文件/子目录 | 保留理由 | 需调整的依赖 |
|---|---|---|
| `ic_stability.py` | 纯 IC 稳定性统计 | 删除 -> `mining.factor_panel` 的导入 |
| `neutralized_ic.py` | 中性化 IC 计算 | 无 |
| `fdr.py` | FDR 控制 | 无 |
| `dsr.py` | DSR（Decile Spread Ratio） | 无 |
| `orthogonality.py` | 正交性分析 | 无 |
| `scoring.py` | 因子评分 | 无 |
| `quality_gate.py` | 质量门控 | 无 |
| `factor_correlation.py` | 因子相关性 | 无 |
| `adversarial.py` | 对抗验证 | 无 |
| `anti_overfit.py` | 过拟合检测 | 无 |
| `overfitting.py` | 过拟合检测 | 无 |
| `family_map.py` | 因子家族映射 | 无 |
| `enhanced_metrics.py` | 增强指标 | 无 |
| `factor_returns.py` | 因子收益 | 无 |
| `composite/` | 复合因子 | 无 |
| `factor_quality/` | 因子质量 | 无 |
| `data_quality/` | 数据质量 | 无 |
| `factor_comparison/` | 因子对比 | 无 |
| `regime/` | 市场状态分类 | 无 |
| `market_assessment/` | 市场评估 | 无 |
| `gates/base.py` 及 10 个纯统计 Gate | 门控框架 | 需移除 `oos_gate.py` |
| `audit.py`, `batch_audit.py`, `pit_audit.py` | 审计 | 无 |
| `monitoring.py` | 监控 | 无 |
| `capacity_analysis.py` | 容量分析 | 无 |
| `candidate.py`, `certificate.py` | 候选因子/证书 | 无 |
| `trace.py` | 追踪 | 无 |
| `thresholds.py`, `temporal_scoring.py` | 阈值/时间评分 | 无 |
| `fast_batch_evaluator.py` | 批量评估 | 无 |
| `data_validation.py`, `calibration.py`, `calibration_drift.py` | 数据校验 | 无 |
| `panel_utils.py` | **移入 core/panel.py** | 后面详述 |
| `unified_types.py` | 公共类型（被统计+报告共用） | **留在 evaluation 并导出到 research** |
| `_utils.py`, `_constants.py` | 工具/常量 | 无 |

### 3.2 迁入 research/ 的模块（回测报告，Layer 2/3）

| 文件/子目录 | 迁入理由 | 新位置 |
|---|---|---|
| `factor_report.py` | 导入 `backtesting.runner`, `backtesting.types` | `research/factor_report.py` |
| `report_builder.py` | 依赖 factor_report，构建 HTML/JSON | `research/report_builder.py` |
| `reporting.py` | tear sheet / summary table（用户报告） | `research/reporting.py` |
| `unified.py` | 导入 `backtesting.runner`（lazy） | `research/unified.py` |
| `oos_certificate.py` | 导入 `backtesting.walk_forward` | `research/oos_certificate.py` |
| `evaluation_backtest_bridge.py` | IC 预测 vs 回测真实收益的对比 | `research/evaluation_backtest_bridge.py` |
| `strategy_comparator.py` | 多策略比较（需要 BacktestResult） | `research/strategy_comparator.py` |
| `strategy_lifecycle/` | 策略生命周期管理（生产流程） | `research/strategy_lifecycle/` |
| `gates/oos_gate.py` | 依赖 oos_certificate → backtesting | `research/gates/oos_gate.py` |
| `unified_types.py` | 跨模块引用的类型 | 留在 evaluation 并 re-export |

### 3.3 关于 unified_types.py 的处理

`unified_types.py` 定义了 `FactorSpec`, `FactorCertificate`, `UnifiedConfig` 等公共类型，被 evaluation 统计模块和待迁出的报告模块共同引用。

**方案**：留在 `evaluation/` 不变，`research/` 中引用 `evaluation.unified_types`。这遵循"稳定的、被多人引用的类型定义在低层"原则。

如果后续 unified_types 膨胀，可抽出到 `core/types.py`（已有），或 `core/schemas/`。

---

## 4. 反向依赖修复：面板构建下沉

### 4.1 问题描述

`evaluation/ic_stability.py` 和 `evaluation/cap_stratification.py` 分别从 `mining/` 导入面板构建函数：

```python
# evaluation/ic_stability.py
from analysis_v2.mining.factor_panel import build_factor_panel as bfp

# evaluation/cap_stratification.py
from analysis_v2.mining.explore.panel import build_explore_panel
```

这违反了"evaluation（Layer 1）不可依赖 mining（同层非邻居）"的约定。

### 4.2 根因分析

`mining/factor_panel.build_factor_panel` 做的事情（~200 行）：

1. 读取缓存 Parquet 文件（数据访问，属 `data/` 层）
2. 添加前向收益（计算衍生）
3. winsorize / standardize（预处理，属 `factors/preprocess.py`）
4. 返回 MultiIndex Panel

它不是"挖掘特有"逻辑，而是"从缓存读取因子数据"的数据加载操作，可以归属到 `data/` 层或 `core/` 层的 Panel 构建工具。

### 4.3 修复方案

#### Step A: `evaluation/panel_utils.py` → `core/panel.py`

将 `evaluation/panel_utils.py` 中 5 个纯格式转换函数下沉到 `core/panel.py`：

```python
# core/panel.py (新建)
def build_factor_panel(...)     # 格式转换（无 IO）
def build_returns_panel(...)    # 前向收益计算（纯计算）
def align_panels(...)           # 对齐
def panel_to_multiindex(...)    # 格式转换
def multiindex_to_panel(...)    # 格式转换
```

这些函数 0 依赖 evaluation 或 mining 模块，只使用 numpy/pandas。

#### Step B: 分解 `mining/factor_panel.py`

将缓存读取逻辑抽出到 `data/panel_loader.py`：

```python
# data/panel_loader.py (新建)
def load_factor_panel_from_cache(
    start_date: str,
    end_date: str,
    cache_dir: str | None = None,
) -> pd.DataFrame:
    """从 Parquet 缓存读取因子面板。"""

def add_forward_returns(
    panel: pd.DataFrame,
    horizon: int = 1,
) -> pd.DataFrame:
    """添加上下文感知的前向收益。"""
```

`mining/factor_panel.py` 保持对 `data/panel_loader.py` + `core/panel.py` 的调用，不再包含原始 IO 逻辑。

#### Step C: 修改 `evaluation/ic_stability.py`

原代码：

```python
from analysis_v2.mining.factor_panel import build_factor_panel as bfp
panel = bfp(start_date=..., end_date=..., ...)
```

新代码：

```python
from analysis_v2.core.panel import build_factor_panel
from analysis_v2.factors.preprocess import winsorize_panel, standardize_panel
from analysis_v2.data.panel_loader import load_factor_panel_from_cache

# 数据加载
raw = load_factor_panel_from_cache(start_date, end_date)
# 格式转换
panel = build_factor_panel(raw)
# 预处理（如果需要）
winsorize_panel(panel, ...)
standardize_panel(panel, ...)
```

#### Step D: 修改 `evaluation/cap_stratification.py`

将 lazy import 改为从 `data/panel_loader.py` 或接受面板参数：

```python
# 原
from analysis_v2.mining.explore.panel import build_explore_panel

# 新
from analysis_v2.data.panel_loader import load_factor_panel_from_cache
```

### 4.4 下沉后依赖关系

```
mining/factor_panel.py
  └─ data/panel_loader.py
      └─ core/panel.py         ← 格式转换
      └─ factors/preprocess.py  ← winsorize/standardize

evaluation/ic_stability.py
  ├─ core/panel.py             ← 格式转换（无 mining 依赖）
  └─ data/panel_loader.py      ← 缓存读取（可选）

evaluation/cap_stratification.py
  └─ core/panel.py             ← 格式转换
```

如此，`evaluation` 不再依赖 `mining`，单向依赖链恢复：

```
Layer 0: core/, data/
Layer 1: factors/, indicators/, evaluation/
Layer 2: backtesting/, signals/, timing_engine/
Layer 3: research/, cli_commands/, ml/, mining/, scoring/
```

---

## 5. EVALUATION 与 RESEARCH 的接口设计

### 5.1 research/ 的公共 API

```python
# research/__init__.py (新建)
from analysis_v2.research.unified import UnifiedEvaluator
from analysis_v2.research.oos_certificate import (
    OOSCertificate,
    generate_oos_certificate,
)
from analysis_v2.research.factor_report import FactorReport
from analysis_v2.research.evaluation_backtest_bridge import (
    ICvsBacktestComparison,
    compare_ic_vs_backtest,
)
from analysis_v2.research.strategy_comparator import (
    ComparisonResult,
    compare_results,
    run_comparison_report,
)

__all__ = [
    "UnifiedEvaluator",
    "OOSCertificate",
    "generate_oos_certificate",
    "FactorReport",
    "ICvsBacktestComparison",
    "compare_ic_vs_backtest",
    "ComparisonResult",
    "compare_results",
    "run_comparison_report",
]
```

### 5.2 CLI 命令的导入路径更新

现有 CLI 命令 `analysis-v2 evaluate` 导入路径需要更新：

```python
# 原
from analysis_v2.evaluation.unified import UnifiedEvaluator
from analysis_v2.evaluation.unified_types import FactorSpec, UnifiedConfig

# 新
from analysis_v2.research.unified import UnifiedEvaluator
from analysis_v2.evaluation.unified_types import FactorSpec, UnifiedConfig
```

### 5.3 用户脚本的迁移步骤

1. 原 `from analysis_v2.evaluation import UnifiedEvaluator` → 继续可用（代理导入）
2. 新 `from analysis_v2.research import UnifiedEvaluator` → 推荐路径
3. 两年后删除 evaluation 中的代理导入

### 5.4 向后兼容策略

在 `evaluation/__init__.py` 中为迁出的模块提供 DeprecationWarning 代理导入：

```python
# evaluation/__init__.py (追加)
import warnings

def __getattr__(name: str):
    _moved = {
        "UnifiedEvaluator": ".research.unified",
        "OOSCertificate": ".research.oos_certificate",
        "generate_oos_certificate": ".research.oos_certificate",
        "FactorReport": ".research.factor_report",
        "evaluation_backtest_bridge": ".research.evaluation_backtest_bridge",
        "strategy_comparator": ".research.strategy_comparator",
        "strategy_lifecycle": ".research.strategy_lifecycle",
    }
    if name in _moved:
        import importlib
        warnings.warn(
            f"`{name}` moved to analysis_v2.research — "
            "use `from analysis_v2.research import ...` instead. "
            "This re-export will be removed in v3.0.",
            DeprecationWarning, stacklevel=2,
        )
        mod = importlib.import_module(_moved[name], __package__)
        return getattr(mod, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
```

---

## 6. 执行计划

### Phase 1: 面板工具下沉（基础，无 Breaking Change）

| # | 步骤 | 文件 |
|---|---|---|
| 1 | 新建 `core/panel.py`，拷贝 `evaluation/panel_utils.py` 的 5 个纯函数 | `core/panel.py` |
| 2 | 新建 `data/panel_loader.py`，从 `mining/factor_panel.py` 抽出缓存读取逻辑 | `data/panel_loader.py` |
| 3 | 更新 `evaluation/ic_stability.py`：改用 `core.panel` + `data.panel_loader` | `evaluation/ic_stability.py` |
| 4 | 更新 `evaluation/cap_stratification.py`：去掉 `mining.explore.panel` 的 lazy import | `evaluation/cap_stratification.py` |
| 5 | `mining/factor_panel.py` 改为调用 `data/panel_loader.py` + `core/panel.py` | `mining/factor_panel.py` |
| 6 | 更新 `mining/explore/panel.py` 同理 | `mining/explore/panel.py` |

**验证**：`pytest tests/ -v -m "not slow"`、`ruff check . && mypy analysis_v2/`

### Phase 2: 迁移回测报告到 research/

| # | 步骤 | 涉及文件 |
|---|---|---|
| 7 | 新建 `research/` 顶层模块 | `research/__init__.py` |
| 8 | 创建 `research/gates/` | `research/gates/__init__.py` |
| 9 | 复制 `unified_types.py` 的引用（保留原位置） | — |
| 10 | 移动 9 个 report 文件 | 见下表 |
| 11 | 更新 `research/__init__.py` 公开 API | `research/__init__.py` |
| 12 | 更新 `evaluation/__init__.py` 添加 DeprecationWarning 代理 | `evaluation/__init__.py` |
| 13 | 更新 CLI 命令导入路径 | `cli_commands/evaluate/*.py` |
| 14 | 更新测试文件导入路径 | `tests/*.py` |

文件迁移清单：

| 原路径 | 新路径 |
|---|---|
| `evaluation/factor_report.py` | `research/factor_report.py` |
| `evaluation/report_builder.py` | `research/report_builder.py` |
| `evaluation/reporting.py` | `research/reporting.py` |
| `evaluation/unified.py` | `research/unified.py` |
| `evaluation/oos_certificate.py` | `research/oos_certificate.py` |
| `evaluation/evaluation_backtest_bridge.py` | `research/evaluation_backtest_bridge.py` |
| `evaluation/strategy_comparator.py` | `research/strategy_comparator.py` |
| `evaluation/strategy_lifecycle/` | `research/strategy_lifecycle/` |
| `evaluation/gates/oos_gate.py` | `research/gates/oos_gate.py` |

### Phase 3: 清理与验证

| # | 步骤 | 验证方式 |
|---|---|---|
| 15 | `rg "from.*evaluation.*[backtesting|mining]"` 检查 | 零命中 |
| 16 | `rg "import.*backtesting" analysis_v2/evaluation/` 检查 | 零命中 |
| 17 | `rg "import.*mining" analysis_v2/evaluation/` 检查 | 零命中 |
| 18 | 全量测试 | `pytest -v` |
| 19 | 类型检查 | `mypy analysis_v2/ --strict` |

---

## 7. 风险与缓解

| 风险 | 影响 | 缓解 |
|---|---|---|
| `unified.py` 在 evaluation 中有大量隐式使用者 | 导入警告泛滥 | Phase 2 的 DeprecationWarning 策略 + 两年过渡期 |
| `research/` 新模块需写完备的 `__init__.py` | Layer 2/3 模块可读性 | 新建时参考 `signal/__init__.py` 或 `backtesting/__init__.py` 的写法 |
| `data/panel_loader.py` 新增公共依赖 | 挖掘/评估同时必须更新 | 先写 data/panel_loader.py 并确保 mining 通过它工作 |
| `core/panel.py` 可能与现有的 `core/transform.py` 重叠 | 接口混乱 | `core/panel.py` 只放 MultiIndex panel 格式转换；`core/transform.py` 放逐列运算函数 |
| 用户脚本中的 `from analysis_v2.evaluation import X` 坏掉 | 用户受阻 | DeprecationWarning 代理导入确保 2 年兼容期 |
| `data/panel_loader.py` 产生新的导入循环 | 模块加载失败 | 确保 loader 只依赖 `core/` + `data/_error.py`，不依赖 `factors/` 或 `evaluation/` |

---

## 8. 迁移后目录结构（最终状态）

```
analysis_v2/
├── core/
│   ├── config.py
│   ├── types.py
│   ├── panel.py              ← 新增（面板格式转换）
│   ├── ic_core.py
│   ├── transform.py
│   └── ...
│
├── data/
│   ├── panel_loader.py       ← 新增（缓存读取 + 前向收益）
│   └── ...
│
├── evaluation/               ← Layer 1：纯因子统计
│   ├── __init__.py           （部分公开 API 标记 Deprecated，走代理）
│   ├── ic_stability.py
│   ├── neutralized_ic.py
│   ├── fdr.py / dsr.py / orthogonality.py
│   ├── scoring.py / quality_gate.py
│   ├── factor_correlation.py
│   ├── adversarial.py / anti_overfit.py / overfitting.py
│   ├── family_map.py
│   ├── enhanced_metrics.py / factor_returns.py
│   ├── gates/                （保留纯统计 Gate，缺 oos_gate）
│   ├── composite/
│   ├── factor_quality/
│   ├── data_quality/
│   ├── factor_comparison/
│   ├── regime/
│   ├── market_assessment/
│   ├── monitor.py / audit.py / trace.py
│   └── unified_types.py / _constants.py
│
├── research/                 ← Layer 2/3：回测报告 + 策略评估（新增）
│   ├── __init__.py
│   ├── factor_report.py      ← 迁入
│   ├── report_builder.py     ← 迁入
│   ├── reporting.py          ← 迁入
│   ├── unified.py            ← 迁入
│   ├── oos_certificate.py    ← 迁入
│   ├── evaluation_backtest_bridge.py  ← 迁入
│   ├── strategy_comparator.py         ← 迁入
│   ├── strategy_lifecycle/            ← 迁入
│   └── gates/
│       └── oos_gate.py       ← 迁入
│
├── backtesting/              ← Layer 2（不变）
├── factors/                  ← Layer 1（按因子引擎方案重组后）
├── mining/                   ← Layer 3（可通过 data/panel_loader 访问数据）
├── ml/                       ← Layer 3
├── signals/                  ← Layer 2
└── ...
```
