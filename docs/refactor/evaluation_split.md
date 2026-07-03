# Evaluation 内部分组方案

---

## 1. 现状

当前 `evaluation/` 67 个 `.py` 文件，纯统计与回测报告混在一起、平铺在顶层：

```
evaluation/
├── ic_stability.py              ← 纯统计
├── neutralized_ic.py            ← 纯统计
├── fdr.py                       ← 纯统计
├── dsr.py                       ← 纯统计
├── orthogonality.py             ← 纯统计
├── scoring.py                   ← 纯统计
├── quality_gate.py              ← 纯统计
├── adversarial.py               ← 纯统计
├── anti_overfit.py              ← 纯统计
├── overfitting.py               ← 纯统计
├── factor_correlation.py        ← 纯统计
├── family_map.py                ← 纯统计
├── enhanced_metrics.py          ← 纯统计
├── factor_returns.py            ← 纯统计
├── composite/                   ← 纯统计
├── factor_quality/              ← 纯统计
├── data_quality/                ← 纯统计
├── regime/                      ← 纯统计
├── market_assessment/           ← 纯统计
├── audit.py / batch_audit.py / pit_audit.py  ← 纯统计
├── monitoring.py                ← 纯统计
├── capacity_analysis.py         ← 纯统计
├── candidate.py / certificate.py/ trace.py  ← 纯统计
├── panel_utils.py               ← 工具（被 mining 引用）
├── unified_types.py / _constants.py / _utils.py  ← 公共类型
├── gates/                       ← 门控框架
│   ├── base.py                  ← 纯
│   ├── adversarial_gate.py / anti_overfit_gate.py  ← 纯
│   ├── calendar_gate.py / calibration_gate.py      ← 纯
│   ├── cross_asset_gate.py / cross_pool_gate.py    ← 纯
│   ├── dsr_gate.py / fdr_gate.py / quality_gate.py / regime_gate.py / wq_gate.py  ← 纯
│   └── oos_gate.py              ← **依赖 backtesting**（lazy import）
├── factor_report.py             ← **依赖 backtesting**（lazy import）
├── report_builder.py            ← 依赖 factor_report
├── reporting.py                 ← tear sheet / summary table
├── unified.py                   ← **依赖 backtesting**（lazy import）
├── oos_certificate.py           ← **依赖 backtesting**
├── evaluation_backtest_bridge.py← IC vs 回测对比
├── strategy_comparator.py       ← 多策略比较
└── strategy_lifecycle/          ← 策略生命周期
```

## 2. 问题

1. **平铺 67 文件，查找困难**——IC 相关的放在不同文件里散落各处
2. **依赖边界不透明**——哪些模块 import 了 backtesting 只能靠搜
3. **`panel_utils.py` 被 `evaluation/` 和 `mining/` 共用**——引发了 eval → mining 的反向依赖
4. **`mining/factor_panel.py` 被 `evaluation/ic_stability.py` import**——反向依赖

## 3. 方案：内部分组

不动目录结构，只在 `evaluation/` 内部分三组：

```
evaluation/
├── __init__.py                  # 公开 API（不变）
├── unified_types.py             # 公共类型（不变）
├── _constants.py / _utils.py    # 工具（不变）
│
├── statistics/                  # Layer 1：纯因子统计，不 import backtesting
│   ├── __init__.py
│   ├── ic_stability.py
│   ├── neutralized_ic.py
│   ├── fdr.py
│   ├── dsr.py
│   ├── orthogonality.py
│   ├── scoring.py
│   ├── quality_gate.py
│   ├── adversarial.py / anti_overfit.py / overfitting.py
│   ├── factor_correlation.py / family_map.py
│   ├── enhanced_metrics.py / factor_returns.py
│   ├── composite/               # 子目录整个迁入
│   ├── factor_quality/          # 子目录整个迁入
│   ├── data_quality/            # 子目录整个迁入
│   ├── regime/                  # 子目录整个迁入
│   ├── market_assessment/       # 子目录整个迁入
│   ├── audit.py / batch_audit.py / pit_audit.py
│   ├── monitoring.py
│   ├── capacity_analysis.py
│   ├── candidate.py / certificate.py / trace.py
│   └── thresholds.py / temporal_scoring.py
│
├── gates/                       # Layer 1：门控框架
│   ├── __init__.py
│   ├── base.py                  # Gate 基类
│   ├── adversarial_gate.py / anti_overfit_gate.py
│   ├── calendar_gate.py / calibration_gate.py
│   ├── cross_asset_gate.py / cross_pool_gate.py
│   ├── dsr_gate.py / fdr_gate.py / quality_gate.py
│   ├── regime_gate.py / wq_gate.py
│   └── oos_gate.py              # lazy import backtesting（唯一的例外）
│
├── panel_utils.py               → **下沉到 core/panel.py**
│
└── reporting/                   # Layer 1→2 桥梁：可 import backtesting
    ├── __init__.py
    ├── factor_report.py
    ├── report_builder.py
    ├── reporting.py
    ├── unified.py
    ├── oos_certificate.py
    ├── evaluation_backtest_bridge.py
    ├── strategy_comparator.py
    └── strategy_lifecycle/
```

### 依赖规则

```
statistics/   不能 import backtesting     ← CI 检查
gates/        不能 import backtesting     ← oos_gate.py 例外（lazy import）
reporting/    可以 import backtesting     ← 唯一入口
```

CI 验证命令：

```bash
# 验证 statistics/ 和 gates/ 没有引入 backtesting
rg "from.*backtesting" analysis_v2/evaluation/statistics/ analysis_v2/evaluation/gates/
# 预期：只匹配到 gates/oos_gate.py 的 lazy import
```

---

## 4. 反向依赖修复

### 4.1 `evaluation/panel_utils.py` → `core/panel.py`

当前 `panel_utils.py` 的 5 个函数只依赖 numpy/pandas，0 依赖 evaluation 其他模块：

- `build_factor_panel()` — 格式转换
- `build_returns_panel()` — 前向收益计算
- `align_panels()` — 面板对齐
- `panel_to_multiindex()` / `multiindex_to_panel()` — 格式转换

全部下沉到 `core/panel.py`，`evaluation/__init__.py` 中保留代理导入。

### 4.2 `mining/factor_panel.py` → `data/panel_loader.py`

`mining/factor_panel.build_factor_panel()` 被 `evaluation/ic_stability.py` import。它做的事：

1. 遍历 `data_cache/factors/` 目录读 Parquet ← 数据访问
2. 添加前向收益 ← 计算
3. winsorize / standardize ← 调用 factors/preprocess.py

它不是 mining 特有的。把步骤 1 抽出为 `data/panel_loader.py`：

```python
# data/panel_loader.py（新建）
def load_factor_panel_from_cache(
    start_date, end_date, cache_dir=None
) -> pd.DataFrame:
    """从 Parquet 缓存读取因子面板。"""

def add_forward_returns(
    panel, horizon=1
) -> pd.DataFrame:
    """添加上下文感知的前向收益。"""
```

`mining/factor_panel.py` 改为调 `data/panel_loader` 而非直接做 IO。
`evaluation/ic_stability.py` 改为调 `core/panel.build_factor_panel` + 自行处理缓存读取。

### 4.3 下沉后的依赖关系

```
Before:
  evaluation/ic_stability.py  ──→ mining/factor_panel.py       ← 反向依赖
  evaluation/cap_stratification.py  ──→ mining/explore/panel.py

After:
  evaluation/ic_stability.py  ──→ core/panel.py, data/panel_loader.py  ← 正向
  mining/factor_panel.py      ──→ data/panel_loader.py, core/panel.py  ← 正向
  evaluation/cap_stratification.py  ──→ core/panel.py
```

---

## 5. 不做的清单

为了最小化改动，以下不做：

| 不做 | 理由 |
|---|---|
| 不新建 `research/` 顶层模块 | 只内部分组，不增加结构复杂度 |
| 不移动 `backtesting/` | 物理位置不动，只在 reporting/ 中使用 |
| 不删 `gates/` 目录结构 | 只在内部重新分组，gate 文件不动 |
| 不拆分 `composite/`、`factor_quality/` 等子目录 | 它们整个迁入 `statistics/` 即可 |
| 不改 `evaluation/__init__.py` 的公开 API | 所有 `from evaluation import X` 继续可用 |

---

## 6. 执行计划

| # | 操作 | 验证 |
|---|---|---|
| 1 | 新建 `core/panel.py`，拷贝 `evaluation/panel_utils.py` 的 5 个纯函数 | pytest |
| 2 | 新建 `data/panel_loader.py`，从 `mining/factor_panel.py` 抽出缓存读取 | pytest |
| 3 | 更新 `evaluation/ic_stability.py`：不再 import mining | pytest |
| 4 | 更新 `evaluation/cap_stratification.py`：不再 lazy import mining | pytest |
| 5 | `mining/factor_panel.py` 改为调 `data/panel_loader` | pytest |
| 6 | 新建 `evaluation/statistics/`，迁入 ~40 个统计文件 | pytest |
| 7 | 新建 `evaluation/reporting/`，迁入 ~9 个报告文件 | pytest |
| 8 | 更新 `evaluation/__init__.py`：修正导入路径 | `from evaluation import X` 所有公开 API 可用 |
| 9 | 更新 `tests/` 中所有 `from evaluation` 导入 | ruff 零报错 |
| 10 | CI 加一行 `rg "from.*backtesting" evaluation/statistics/ evaluation/gates/` 检查 | 零命中（oos_gate 例外说明） |

---

## 7. 迁移后 evaluation/ 完整目录

```
evaluation/
├── __init__.py                   ← 公开 API（不变）
├── unified_types.py              ← 公共类型
├── _constants.py / _utils.py     ← 工具
│
├── statistics/                   ← Layer 1：纯因子统计
│   ├── __init__.py
│   ├── ic_stability.py
│   ├── neutralized_ic.py
│   ├── fdr.py
│   ├── dsr.py
│   ├── orthogonality.py
│   ├── scoring.py
│   ├── quality_gate.py
│   ├── adversarial.py
│   ├── anti_overfit.py
│   ├── overfitting.py
│   ├── factor_correlation.py
│   ├── family_map.py
│   ├── enhanced_metrics.py
│   ├── factor_returns.py
│   ├── audit.py / batch_audit.py / pit_audit.py
│   ├── monitoring.py
│   ├── capacity_analysis.py
│   ├── candidate.py / certificate.py / trace.py
│   ├── thresholds.py / temporal_scoring.py
│   ├── data_validation.py / calibration.py / calibration_drift.py
│   ├── fast_batch_evaluator.py
│   ├── composite/
│   │   ├── __init__.py
│   │   ├── builder.py / clustering.py / core.py / evaluation.py
│   ├── factor_quality/
│   │   ├── __init__.py
│   │   ├── basic.py / cleaning.py / compare.py / comprehensive.py
│   ├── data_quality/
│   │   ├── __init__.py
│   │   ├── comparator.py / compare.py / consistency.py / coverage.py
│   │   ├── inventory.py / report.py / scan.py / scoring_core.py
│   │   ├── scoring_rules.py / scoring_utils.py / source_check.py
│   │   ├── source_registry.py / sources.py / spot_check.py
│   │   ├── symbols.py / trust.py / validation.py / verify.py
│   ├── regime/
│   │   ├── __init__.py
│   │   ├── all_weather.py / classifier.py / config.py
│   │   ├── heatmap.py / market_state.py
│   ├── market_assessment/
│   │   ├── __init__.py
│   │   ├── analyst_supplement.py / blind_spot.py / charts.py
│   │   ├── dim_framework.py / dim_metrics.py / dim_report.py
│   │   ├── dim_significance.py / factor_audit.py / factor_loader.py
│   │   ├── four_dim_report.py / run_all.py
│   └── factor_comparison/
│       ├── __init__.py
│       ├── commercial_compare.py / full_compare.py
│
├── gates/
│   ├── __init__.py
│   ├── base.py
│   ├── adversarial_gate.py
│   ├── anti_overfit_gate.py
│   ├── calendar_gate.py
│   ├── calibration_gate.py
│   ├── cross_asset_gate.py
│   ├── cross_pool_gate.py
│   ├── dsr_gate.py
│   ├── fdr_gate.py
│   ├── oos_gate.py              ← lazy import backtesting
│   ├── quality_gate.py
│   ├── regime_gate.py
│   └── wq_gate.py
│
└── reporting/                    ← 可 import backtesting
    ├── __init__.py
    ├── factor_report.py
    ├── report_builder.py
    ├── reporting.py
    ├── unified.py
    ├── oos_certificate.py
    ├── evaluation_backtest_bridge.py
    ├── strategy_comparator.py
    └── strategy_lifecycle/
        ├── __init__.py
        ├── config.py
        ├── funnel.py
        ├── funnel_report_generator.py
        ├── reporter.py
        └── tracker.py
```

---

## 8. 执行状态 (2026-07-03 最终)

| # | 操作 | 状态 | 备注 |
|---|---|---|---|
| 1 | 新建 `core/panel.py`，5 个纯函数 | ✅ | `build_factor_panel`, `build_returns_panel`, `align_panels`, `panel_to_multiindex`, `multiindex_to_panel` |
| 2 | 新建 `data/panel_loader.py`，缓存读取 | ✅ | 实际命名为 `build_factor_panel`（与计划名略有差异，功能一致） |
| 3 | 更新 `evaluation/ic_stability.py` | ✅ | 不再 import mining，改为从 `data/panel_loader` 导入 |
| 4 | 更新 `evaluation/cap_stratification.py` | ✅ | 不再 lazy import mining |
| 5 | `mining/factor_panel.py` 改为转发层 | ✅ | 转发到 `data/panel_loader.build_factor_panel` |
| 6 | 新建 `evaluation/statistics/` (~40 文件) | ✅ | 全部纯统计文件迁入 |
| 7 | 新建 `evaluation/reporting/` (~9 文件) | ✅ | 报告/证书文件迁入 |
| 8 | 更新 `evaluation/__init__.py` | ✅ | 向后兼容 + lazy imports |
| 9 | 更新 `tests/` 导入 | ✅ | 使用新路径，ruff 零报错 |
| 10 | CI 依赖检查 | ✅ | 零命中（2 个已知例外已记录） |

### 已知偏差

- `market_assessment/`, `certificate.py`, `package_protocol.py`, `eight_dimensions.py`, `evaluate_defense_alpha_theme.py` 原计划放 `statistics/`，实际放在 `reporting/`——它们包含报告/图表代码，放在 Layer 1 违反分层规则。这是设计修正。
- `data/panel_loader.py` 函数名用 `build_factor_panel` 而非 `load_factor_panel_from_cache`，因为原 mining 代码统一用这个命名。
