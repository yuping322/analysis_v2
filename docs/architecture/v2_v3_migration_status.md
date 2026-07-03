# v2/v3/v4 → platform 迁移状态

## 概述

`analysis_v2/ml/v2/`, `v3/`, `v4/` 中的因子生成与评估逻辑已完成到
`analysis_v2/ml/platform/` 的迁移。旧目录保留以供现有运行脚本引用，
但所有新开发应使用 platform 组件框架。

## 已迁移到 platform 的模块

| 旧位置 | 新位置 (ml/platform/) | 状态 |
|--------|-----------------------|------|
| `v2/evaluation/` — metrics, bootstrap, stability, capacity, freshness | `evaluators/` — v2_metrics, bootstrap, stability, capacity, freshness | ✅ |
| `v2/family/redundancy.py` | `evaluators/dedup.py` | ✅ |
| `v2/optimization/` — grid_search, sensitivity, portfolio_tuning, overfitting_detection | `components/optimization/` | ✅ |
| `v2/portfolio/` — optimizer, qp_optimizer | `components/portfolio/` | ✅ |
| `v2/synthesis/` — cross_family, intra_family, regime_overlay, horizon_calibration, residual_overlay | `components/synthesis/` | ✅ |
| `v2/research/` — 研究脚本 | 部分 → `components/`, 多数保留原地 | 📌 |
| `v3/rules/` — tradability, RSRS gating, event trading, regime gating, risk guard, rule_diagnostics | `components/rules/` | ✅ |
| `v3/backtest/` — engine_daily, corporate_action, transaction_cost | `components/backtest/` | ✅ |
| `v3/portfolio/` — optimizer, position_manager, rebalance, risk_model_proxy | `components/portfolio/` + `bridge.py` | ✅ |
| `v3/evaluation/` — attribution, metrics_daily, stability | `evaluators/` — attribution, metrics_daily, stability | ✅ |
| `v3/ml/` — feature_store, model_training, model_inference | `ml/` | ✅ |
| `v2/results/persistence.py` | `registry/` (ALChampionRegistry) | ✅ |

## 保留在旧目录的代码

| 路径 | 原因 |
|------|------|
| `v2/research/*.py` | 一次性研究脚本，不纳入 platform 抽象 |
| `v2/rule_library/` | 规则库引擎，已由 platform rules/ 替代 |
| `v3/common/`, `v3/data/` | 数据下载/缓存逻辑，已由 platform data/ + adapters/ 替代 |
| `v3/live/predictor.py` | 实盘预测器，尚未迁移 |
| `v3/pipelines/` | 旧版管道，已由 pipeline/alpha_lab/ 替代 |
| `v4/` | 轻量入口版，大部分功能已被 platform 覆盖 |

## Bridge 机制

`bridge.py` 提供从 platform 组件到旧 v2/v3 工具的适配：

- `PipelineBacktest`: 将 pipeline 输出 → vectorbt 回测

未来方向：逐步消除 bridge，改为 platform 原生实现。

## 推荐开发路径

```
新因子研究   → platform/evaluators/ + platform/pipeline/alpha_lab/
新回测策略   → platform/components/ + platform/protocols/
新挖掘算法   → platform/mining/ + platform/pipeline/alpha_lab/
旧脚本迁移   → 先跑 bridge，逐步重写为 platform Component
```

## 运行指令

```bash
# Platform 管道（推荐）
uv run analysis-v2 ml alpha-lab --help

# 回归测试
uv run pytest tests/ml_platform/ -v --tb=short
uv run pytest tests/regression/ -v --tb=short

# 综合验证（13+ 个角度）
uv run pytest tests/ml_platform/test_comprehensive_verification.py -v --tb=short

# 旧代码（仅供回溯）
uv run python -m analysis_v2.ml.v3.pipelines.run_backtest_daily  # ❌ 不再维护
```
