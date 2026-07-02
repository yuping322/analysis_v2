# 模块依赖图

## 依赖方向（单向：上 ← 下）

```
Layer 2: 应用层
┌──────────────────────────────────────────────────────────────────────────┐
│  cli_commands/    mining/    ml/    scoring/    visualization/          │
│  evaluation.reporting/                                                   │
└──────────────────────────┬───────────────────────────────────────────────┘
                           │ ↑ 调用
Layer 1: 领域层
┌──────────────────────────┼───────────────────────────────────────────────┐
│  evaluation/             │ backtesting/   signals/   timing_engine/     │
│  ├── statistics/ (纯统计) │                                                │
│  ├── gates/ (门控, 纯)    │                                                │
│  └── reporting/ (有回测)  │  ← backtesting 只被 reporting/ 调用            │
└──────────────────────────┼───────────────────────────────────────────────┘
                           │ ↑ 调用
Layer 0: 基础设施
┌──────────────────────────┼───────────────────────────────────────────────┐
│  core/     data/     data_download/     factors/     indicators/        │
│  ↑              ↑                    ↑                                  │
│  └──panel.py    └──panel_loader.py   └──expression/                     │
│  （格式转换）      （缓存读取+前向收益）   （表达式引擎）                    │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 详细依赖：evaluation/ 内部

```
                  evaluation/__init__.py
                  （重新导出 40+ 公开 API）
                   │
      ┌────────────┼────────────────────────────┐
      │            │                            │
      ▼            ▼                            ▼
statistics/    gates/                      reporting/
（纯统计）      （门控框架）                  （报告，依赖回测）
      │            │                            │
      │ 只能依赖    │ 唯一例外：                 │ 可以依赖
      │ L0 模块    │ oos_gate.py → backtesting │ backtesting/
      │            │ （lazy import）            │
      ▼            ▼                            ▼
  core/panel.py   core/ic_core.py          backtesting/
  data/panel_loader.py                    （完全允许）

  不可依赖
  ──────────
  🚫 backtesting/
  🚫 mining/
  🚫 ml/
```

---

## Evaluation 模块内部依赖路径

```mermaid
graph TD
    subgraph evaluation/
        __init__ --> statistics
        __init__ --> reporting
        __init__ --> gates

        subgraph statistics/
            ic_stability --> data/panel_loader.py[data/panel_loader: build_factor_panel]
            ic_stability --> core/ic_core.py
            neutralized_ic --> core/ic_core.py
            fdr --> scipy
            dsr --> numpy/pandas
            orthogonality --> numpy
            factor_correlation --> core/ic_core.py
            quality_gate --> pandas
            factor_quality --> core/panel.py[core/panel: build_factor_panel]
            data_quality --> data/storage.py
            cap_stratification --> core/panel.py
            scoring --> statistics/thresholds.py
        end

        subgraph reporting/
            unified --> statistics
            unified --> gates
            unified --> backtesting
            factor_report --> statistics
            factor_report --> backtesting
            oos_certificate --> backtesting
            strategy_comparator --> backtesting
            report_builder --> factor_report
            evaluation_backtest_bridge --> backtesting
        end

        subgraph gates/
            base --> statistics
            oos_gate -.->|lazy import| backtesting
            adversarial_gate --> statistics/adversarial.py
            fdr_gate --> statistics/fdr.py
            quality_gate --> statistics/quality_gate.py
        end
    end

    subgraph data/
        panel_loader.py[panel_loader: build_factor_panel] --> core
        panel_loader.py --> factors/preprocess.py
    end

    subgraph core/
        panel.py[panel: 格式转换函数]
        ic_core.py[ic_core: IC 计算核心]
    end

    subgraph mining/
        factor_panel.py -.->|重新导出| data/panel_loader.py
    end
```

---

## 反向依赖修复结果

### 修复前（不符合单向依赖）

```
evaluation/statistics/ic_stability.py
    ──→ mining/factor_panel.py              ✗ 反向依赖

evaluation/statistics/cap_stratification.py
    ──→ mining/explore/panel.py             仅在 main() 中，module-level 无依赖
```

### 修复后（当前状态）

```
evaluation/statistics/ic_stability.py
    ──→ data/panel_loader.py                ✓ 正向依赖

mining/factor_panel.py
    ──→ data/panel_loader.py                ✓ 正向依赖（重新导出）

cap_stratification.py main()
    ──→ mining/explore/panel.py             ✓ 仅在 CLI 入口，不污染 module level
```

### 验证命令（CI 用）

```bash
# 验证 statistics/ + gates/ 没有引入回测依赖（oos_gate.py 的 lazy import 例外）
rg "from.*backtesting" analysis_v2/evaluation/statistics/ analysis_v2/evaluation/gates/
# 预期 0 条

# 验证 statistics/ 没有引入 mining 依赖
rg "from.*mining" analysis_v2/evaluation/statistics/
# 预期 0 条（仅 cap_stratification.py main() 可忽略）
```

---

## 目录结构（当前 evaluation/）

```
evaluation/
├── __init__.py                   ← 公开 API（40+ 导出）
├── unified_types.py              ← 公共类型
├── _constants.py / _utils.py     ← 工具
│
├── statistics/                   ← Layer 1：纯因子统计
│   ├── ic_stability.py           ← 稳定性分析（原 import mining → 已修复）
│   ├── neutralized_ic.py         ← 中性化 IC
│   ├── fdr.py / dsr.py           ← FDR 控制 / 衰减率
│   ├── orthogonality.py          ← 正交性分析
│   ├── scoring.py / thresholds.py← 评分 / 阈值
│   ├── quality_gate.py           ← 因子质量门控
│   ├── adversarial.py / anti_overfit.py / overfitting.py
│   ├── factor_correlation.py / family_map.py
│   ├── factor_returns.py / enhanced_metrics.py
│   ├── monitoring.py / capacity_analysis.py
│   ├── audit.py / batch_audit.py / pit_audit.py
│   ├── candidate.py / certificate.py / trace.py
│   ├── cap_stratification.py      ← 市值分层
│   ├── composite/                ← 复合因子
│   ├── factor_quality/           ← 因子质量验证
│   ├── data_quality/             ← 数据质量检查
│   ├── regime/                   ← 市场状态
│   ├── market_assessment/        ← 市场评估
│   └── factor_comparison/        ← 因子比较
│
├── gates/                        ← 门控框架（Layer 1）
│   ├── base.py / adversarial_gate.py / anti_overfit_gate.py
│   ├── calendar_gate.py / calibration_gate.py
│   ├── cross_asset_gate.py / cross_pool_gate.py
│   ├── dsr_gate.py / fdr_gate.py / quality_gate.py
│   ├── regime_gate.py / wq_gate.py
│   └── oos_gate.py               ← 唯一允许 import backtesting（lazy）
│
└── reporting/                    ← Layer 1→2 桥梁
    ├── factor_report.py          ← 因子完整报告
    ├── report_builder.py         ← 报告构建器
    ├── reporting.py              ← Tear sheet / 摘要
    ├── unified.py                ← UnifiedEvaluator 编排器
    ├── oos_certificate.py        ← OOS 证书
    ├── evaluation_backtest_bridge.py ← IC vs 回测对比
    ├── strategy_comparator.py    ← 多策略比较
    └── strategy_lifecycle/       ← 策略生命周期
```

## data/ 新增的 panel_loader.py

```
data/
├── panel_loader.py               ← 新建：从 Parquet 缓存读取因子面板
│                                   + 前向收益计算
│                                   + winsorize / standardize
│
└── ... (其他数据适配器)
```

这个文件是 **数据层的一部分** (Layer 0)，可以被 evaluation/ 和 mining/ 共同使用而不产生跨层反向依赖。

---

## 三层架构是否过重？

从使用角度，实际约束只有两条：

1. **statistics/ + gates/ 不能依赖 backtesting** ✅ CI 可检查
2. **statistics/ 不能依赖 mining** ✅ 已修复

这两条足够清晰，不需要额外抽象。三层对于 60k+ 行的项目来说并不重——二八原则下 80% 的模块只在 L0-L1 活动，L2 只有 CLI 和应用层入口。
